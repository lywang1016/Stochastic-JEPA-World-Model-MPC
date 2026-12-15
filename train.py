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
    p.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    p.add_argument("--resume", action="store_true", help="Continue from runs/k1/last.pt")
    p.add_argument(
        "--micro",
        type=int,
        choices=[8, 16, 32],
        help="Override the default microbatch schedule (16 then 32)",
    )
    p.add_argument("--chunk", type=int, help="Override the EMA chunk size (64 then 320)")
    p.add_argument(
        "--recompute", action="store_true", help="Use activation checkpointing to save memory"
    )
    p.add_argument("--fp32", action="store_true", help="Disable automatic BF16 on CUDA")
    return p


def batch_plan(args, epoch):
    # These were the two phases of the same training run. The effective batch is fixed.
    micro = args.micro or (16 if epoch == 1 else 32)
    chunk = args.chunk or (64 if epoch == 1 else 320)
    return micro, chunk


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
    torch.set_num_threads(min(4, torch.get_num_threads()))
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA is unavailable. Install a compatible CUDA build of PyTorch or use --device cpu."
        )
    bf16 = device.type == "cuda" and not args.fp32 and torch.cuda.is_bf16_supported()
    if args.chunk is not None and args.chunk < 1:
        raise ValueError("--chunk must be positive")
    seed = 42
    meta = ds.meta()
    folder = ds.RUN
    if args.resume and not (folder / "last.pt").is_file():
        raise FileNotFoundError("Missing runs/k1/last.pt. Start without --resume.")
    if not args.resume and folder.exists() and any(folder.iterdir()):
        raise FileExistsError("Existing training run. Use --resume or move runs/k1/ aside.")
    train = ds.read("train")
    val = ds.read("val")
    n = len(train["map_id"])
    effective = BATCH_SIZE
    if n % effective:
        raise ValueError("Invalid train size")
    per = n // effective
    total = SCHEDULE_EPOCHS * per
    end = EPOCHS * per
    cfg = ModelConfig(checkpoint_blocks=args.recompute)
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
    if args.resume:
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
    config_info = {
        **config,
        "epochs": EPOCHS,
        "target_updates": end,
        "batches": [
            {
                "epoch": epoch,
                "micro": batch_plan(args, epoch)[0],
                "chunk": batch_plan(args, epoch)[1],
            }
            for epoch in range(1, EPOCHS + 1)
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
        micro, chunk = batch_plan(args, epoch)
        if step == start + 1 or (step - 1) % per == 0:
            print(
                f"Epoch {epoch}/{EPOCHS} | {micro} x {effective // micro} | EMA chunk {chunk}",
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
