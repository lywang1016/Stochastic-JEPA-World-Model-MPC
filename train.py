"""Train the fixed K1 model with five observed frames and a ten-step rollout."""

import argparse
import csv
import json
import math
import os
import signal
import time
from dataclasses import asdict

import numpy as np
import torch

from jepa import autotune as at
from jepa import data as ds
from jepa.losses import Weights, batch, joint
from jepa.metrics import evaluate
from jepa.model import ModelConfig, PlusJEPA

# Six epochs on the original 24-epoch learning rate schedule.
EPOCHS = 6
SCHEDULE_EPOCHS = 24
BATCH_SIZE = 64


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    p.add_argument("--resume", action="store_true", help="Continue from runs/k1/last.pt")
    p.add_argument(
        "--reference",
        action="store_true",
        help="Use the original 16/64 then 32/320 schedule without probing",
    )
    p.add_argument(
        "--micro", type=int, choices=[8, 16, 32, 64], help="Fix the microbatch (default: auto)"
    )
    p.add_argument("--chunk", type=int, help="Fix the EMA encoder chunk (default: auto)")
    p.add_argument(
        "--recompute",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Force or disable activation checkpointing (default: auto)",
    )
    p.add_argument(
        "--reserve",
        type=float,
        default=0.10,
        help="Fraction of available memory to leave free during auto selection",
    )
    p.add_argument("--fp32", action="store_true", help="Disable automatic BF16 on CUDA")
    return p


def reference_plan(epoch):
    return at.Plan(16, 64, False) if epoch == 1 else at.Plan(32, 320, False)


def training_probe(device, train, val, bf16, plan):
    """Isolated warm-up and steady-state update, plus one validation batch."""
    with torch.random.fork_rng(devices=[device] if device.type == "cuda" else []):
        torch.random.default_generator.manual_seed(42)
        model = PlusJEPA(ModelConfig(checkpoint_blocks=plan.recompute)).to(device)
        optimizer = torch.optim.AdamW(model.trainable_parameters(), lr=0.0002, weight_decay=0.01)
        weights = Weights()
        ids = next(batches(len(train["map_id"]), BATCH_SIZE, 0, 1, 42))[1]
        for step in (1, 2):
            update(
                model,
                optimizer,
                train,
                ids,
                device,
                plan.micro,
                plan.chunk,
                rate(step, SCHEDULE_EPOCHS * (len(train["map_id"]) // BATCH_SIZE)),
                bf16,
                weights,
            )
        part = {key: value if key == "wall" else value[: plan.micro] for key, value in val.items()}
        evaluate(model, part, device, plan.micro, bf16)


def select_plan(device, train, val, bf16, plans, reserve):
    if device.type == "cpu":
        return at.host_plan(plans, reserve)

    def accept(plan):
        return at.cuda_trial(
            device, reserve, str(plan), lambda: training_probe(device, train, val, bf16, plan)
        )

    return at.choose_training(plans, accept)


def rate(step, total):
    warm = min(500, total - 1)
    if step <= warm:
        return 0.0002 * step / warm
    return 0.00002 + 0.00009 * (1 + math.cos(math.pi * (step - warm) / (total - warm)))


def batches(n, effective, start, end, seed):
    per = n // effective
    for ep in range(start // per, (end - 1) // per + 1):
        order = np.random.default_rng([seed, ep, 91]).permutation(n).reshape(per, effective)
        for j in range(max(0, start - ep * per), min(per, end - ep * per)):
            yield ep * per + j + 1, order[j]


def atomic(path, writer):
    tmp = path.with_name("." + path.name + ".tmp")
    try:
        writer(tmp)
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def log_csv(path, rows):
    if not rows:
        return

    def write(p):
        with p.open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)

    atomic(path, write)


def update(model, optimizer, train, group, device, micro, chunk, lr, bf16, weights):
    model.train()
    optimizer.zero_grad(set_to_none=True)
    stats = {}
    for i in range(0, len(group), micro):
        pack = batch(train, group[i : i + micro], device)
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=bf16):
            loss, terms = joint(model, pack, chunk=chunk, w=weights)
        factor = micro / len(group)
        (factor * loss).backward()
        for k, v in terms.items():
            stats[k] = stats.get(k, 0) + factor * v
        del pack, loss
    norm = torch.nn.utils.clip_grad_norm_(
        model.trainable_parameters(), 5.0, error_if_nonfinite=True
    )
    stats["grad"] = norm.detach()
    nums = torch.stack(list(stats.values())).float().cpu().tolist()
    if not np.isfinite(nums).all():
        raise FloatingPointError("Bad loss or gradients")
    for pg in optimizer.param_groups:
        pg["lr"] = lr
    optimizer.step()
    model.update_target(0.99)
    return dict(zip(stats, nums))


def main(args):
    torch.set_num_threads(min(4, at.host_threads(), torch.get_num_threads()))
    device = at.device_for(args.device)
    bf16 = device.type == "cuda" and not args.fp32 and torch.cuda.is_bf16_supported()
    if not 0 <= args.reserve < 1:
        raise ValueError("Use --reserve in [0, 1).")
    if args.chunk is not None and args.chunk < 1:
        raise ValueError("--chunk must be positive")
    if args.reference and (args.micro or args.chunk or args.recompute is not None):
        raise ValueError("--reference cannot be combined with manual plan overrides.")
    folder = ds.RUN
    last = folder / "last.pt"
    if args.resume and not last.is_file():
        raise FileNotFoundError("Missing runs/k1/last.pt. Start without --resume.")
    if not args.resume and folder.exists() and any(folder.iterdir()):
        raise FileExistsError("Existing training run. Use --resume or move runs/k1/ aside.")
    meta = ds.meta()
    train = ds.read("train")
    val = ds.read("val")
    if not len(train["map_id"]) or len(train["map_id"]) % BATCH_SIZE:
        raise ValueError("Invalid train size")
    if args.resume:
        # Check before spending time on probes. Load only metadata via memory mapping.
        saved = torch.load(last, map_location="cpu", weights_only=True, mmap=True)
        if saved["config"]["bf16"] != bf16:
            raise ValueError(
                "Resume requires matching precision. Use --fp32 for an FP32 checkpoint."
            )
        complete = saved["step"] >= len(train["map_id"]) // BATCH_SIZE * EPOCHS
        del saved
    else:
        complete = False
    plans = list(at.training_plans(args.micro, args.chunk, args.recompute))
    fixed = bool(args.micro and args.chunk)
    auto = not (args.reference or fixed or complete)
    if device.type == "cuda":
        print(f"CUDA | {torch.cuda.get_device_name(device)} | BF16={bf16}", flush=True)
    resume = args.resume
    while True:
        if auto:
            plan = select_plan(device, train, val, bf16, plans, args.reserve)
        elif fixed:
            plan = at.Plan(args.micro, args.chunk, bool(args.recompute))
        else:
            plan = None
        if not complete:
            print(
                f"Selected | {plan or 'original schedule'} | effective batch {BATCH_SIZE}",
                flush=True,
            )
        # An OOM inside AdamW can leave weights partially updated. Never retry on that object.
        handlers = {sig: signal.getsignal(sig) for sig in (signal.SIGINT, signal.SIGTERM)}
        try:
            return fit(device, bf16, train, val, meta, plan, resume)
        except torch.cuda.OutOfMemoryError:
            if device.type != "cuda" or not auto:
                raise
            # Avoid retrying a nearly identical batch after a runtime memory spike.
            remaining = plans[plans.index(plan) + 1 :]
            plans = [
                p
                for p in remaining
                if p.micro != plan.micro
                or p.recompute != plan.recompute
                or p.chunk <= plan.chunk // 2
            ]
            if not plans:
                raise
        finally:
            for sig, handler in handlers.items():
                signal.signal(sig, handler)
        at.release()
        resume = last.is_file()
        print(
            "CUDA OOM | discarding partial update, restoring "
            + ("last.pt" if resume else "initial seed")
            + " and trying smaller plans",
            flush=True,
        )


def fit(device, bf16, train, val, meta, plan, resume):
    seed = 42
    folder = ds.RUN

    n = len(train["map_id"])
    effective = BATCH_SIZE
    if n % effective:
        raise ValueError("Invalid train size")
    per = n // effective
    total = SCHEDULE_EPOCHS * per
    end = EPOCHS * per
    cfg = ModelConfig(checkpoint_blocks=bool(plan and plan.recompute))
    weights = Weights()
    config = {
        "schema": "plus_k1.train.v1",
        "K": 1,
        "H": 10,
        "history": 5,
        "model": asdict(cfg),
        "weights": asdict(weights),
        "seed": seed,
        "updates_per_epoch": per,
        "planned": total,
        "effective": effective,
        "hashes": {k: v["sha256"] for k, v in meta["files"].items()},
        "bf16": bf16,
        "optimizer": "AdamW",
        "peak_lr": 0.0002,
        "min_lr": 0.00002,
        "warmup": 500,
        "ema": 0.99,
        "clip": 5.0,
        "selection": "val H1-H10 mean summed marginal occupancy BCE",
        "decay": 0.01,
    }
    torch.manual_seed(seed)
    model = PlusJEPA(cfg).to(device)
    opt = torch.optim.AdamW(model.trainable_parameters(), lr=0.0002, weight_decay=0.01)
    history = {"step": 0, "best_step": 0, "best": None, "train": [], "val": []}
    if resume:
        ck = torch.load(folder / "last.pt", map_location="cpu", weights_only=True)
        old = ck["config"].copy()
        if old.pop("smoke", False):
            raise ValueError("Incompatible training checkpoint")
        old["model"]["checkpoint_blocks"] = cfg.checkpoint_blocks
        if config != old or ck["step"] != ck["history"]["step"]:
            raise ValueError("Incompatible run, checkpoint or data")
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["optimizer"])
        torch.set_rng_state(ck["cpu_rng"])
        if device.type == "cuda" and ck["cuda_rng"] is not None:
            torch.cuda.set_rng_state(ck["cuda_rng"], device)
        history = ck["history"]
        del ck
    start = history["step"]
    if end <= start:
        print("Training already complete at", start)
        return
    folder.mkdir(parents=True, exist_ok=True)
    config_file = folder / "config.json"
    timeline = history.setdefault("execution", [])
    timeline.append(
        dict(
            first_update=start + 1,
            device=str(device),
            gpu=torch.cuda.get_device_name(device) if device.type == "cuda" else None,
            plan=asdict(plan) if plan else "reference",
        )
    )

    def plan_for(epoch):
        return plan or reference_plan(epoch)

    config_info = {
        **config,
        "epochs": EPOCHS,
        "target_updates": end,
        "execution": timeline,
        "batches": [
            dict(epoch=epoch, **asdict(plan_for(epoch)))
            for epoch in range(start // per + 1, EPOCHS + 1)
        ],
        "torch": str(torch.__version__),
        "numpy": str(np.__version__),
        "device": device.type,
    }
    atomic(config_file, lambda p: p.write_text(json.dumps(config_info, indent=2) + "\n"))
    print(
        f"K1 | history 5 | H10 | {device} | BF16={bf16} | {start + 1}..{end} updates | {folder}",
        flush=True,
    )
    pending = []

    def stop(signum, frame):
        if pending:
            raise KeyboardInterrupt
        pending.append(signum)
        print("Stopping after this update. Saving last.pt.", flush=True)

    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, stop)
    t0 = time.monotonic()
    for step, ids in batches(n, effective, start, end, seed):
        epoch = (step - 1) // per + 1
        selected = plan_for(epoch)
        micro, chunk = selected.micro, selected.chunk
        if step == start + 1 or (step - 1) % per == 0:
            print(
                f"Epoch {epoch}/{EPOCHS} | {micro} x {effective // micro} | EMA chunk {chunk} | recompute={selected.recompute}",
                flush=True,
            )
        before = time.monotonic()
        lr = rate(step, total)
        values = update(model, opt, train, ids, device, micro, chunk, lr, bf16, weights)
        seconds = time.monotonic() - before
        history["step"] = step
        val_now = step == end or step % 512 == 0 or step == 64
        save = val_now or pending or step % 256 == 0 or step == start + 1
        if save or step % 20 == 0:
            row = dict(step=step, epoch=(step - 1) // per + 1, lr=lr, seconds=seconds, **values)
            history["train"].append(row)
            peak = (
                f" | {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB"
                if device.type == "cuda"
                else ""
            )
            print(
                f"{step}/{end} loss {values['loss']:.4f} occ {values['dynamic']:.4f} "
                f"heading {values['heading']:.4f} motion {values['motion']:.4f} "
                f"grad {values['grad']:.2f} | {seconds:.2f} s/update{peak}",
                flush=True,
            )
        improved = False
        if val_now:
            metrics, _, _ = evaluate(model, val, device, micro, bf16)
            history["val"].append(dict(step=step, **metrics))
            if history["best"] is None or metrics["occ_bce"] < history["best"]:
                history.update(best_step=step, best=metrics["occ_bce"])
                improved = True
            print(
                f"VAL {step} | BCE {metrics['occ_bce']:.4f} Brier H1/H10 "
                f"{metrics['h1_brier']:.4f}/{metrics['h10_brier']:.4f} | count {metrics['count_acc']:.2%} "
                f"| robot {metrics['robot_acc']:.2%} | best {history['best_step']}",
                flush=True,
            )
        if save or pending:
            base = {"config": config, "step": step, "model": model.state_dict()}
            if improved:
                atomic(folder / "best.pt", lambda p, base=base: torch.save(base, p))
            full = dict(
                **base,
                optimizer=opt.state_dict(),
                history=history,
                cpu_rng=torch.get_rng_state(),
                cuda_rng=torch.cuda.get_rng_state(device) if device.type == "cuda" else None,
            )
            atomic(folder / "last.pt", lambda p, full=full: torch.save(full, p))
            log_csv(folder / "train.csv", history["train"])
            log_csv(folder / "validation.csv", history["val"])
            summary = {
                "step": step,
                "best": history["best"],
                "best_step": history["best_step"],
                "target_updates": end,
                "latest": history["val"][-1] if history["val"] else None,
            }
            atomic(
                folder / "summary.json",
                lambda p, summary=summary: p.write_text(json.dumps(summary, indent=2) + "\n"),
            )
        if pending:
            break
    print(
        "K1",
        "COMPLETE" if step == end else "PAUSED",
        f"{step}/{end}",
        f"{time.monotonic() - t0:.1f}s",
        folder,
    )


if __name__ == "__main__":
    main(parser().parse_args())
