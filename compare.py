"""Optional paired comparisons of K1 occupancy forecasts and closed-loop MPC."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from jepa import autotune as at
from jepa import data
from jepa.evaluation import forecast_report
from jepa.metrics import evaluate
from mpc import benchmark, rollout, scenes, scores
from mpc.graph import RISK, geometry
from mpc.learned import restore
from mpc.physics import library


def digest_code():
    root = data.ROOT
    files = [
        Path(__file__),
        *root.glob("jepa/*.py"),
        *root.glob("mpc/*.py"),
        root / "mpc/physics.cpp",
    ]
    h = hashlib.sha256()
    for path in sorted(files):
        h.update(path.name.encode())
        h.update(path.read_bytes())
    return h.hexdigest()


def write_json(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def select_batches(predictor, test, heldout, reserve):
    """Measure the two FP32 kernels separately. They need different scratch space."""
    dev = predictor.device
    ntest = len(test["map_id"])
    nmpc = min(len(heldout["goal"]), benchmark.LEARNED_MAPS * 8) * len(rollout.arms("D"))
    if dev.type == "cpu":
        budget = at.host_budget(reserve)
        print(f"CPU | available budget {budget:.2f} GiB | using RAM estimates", flush=True)
        return min(ntest, max(1, int(budget / 0.14))), min(nmpc, max(1, int(budget / 0.12)))

    def occupancy(n):
        # Exercise the same decoder heads, per-root scores and calibration as the full report.
        sample = {key: value if key == "wall" else value[:n] for key, value in test.items()}
        evaluate(predictor.net, sample, dev, batch=n, detail=True)

    def closed_loop(n):
        ids = np.arange(n) % len(heldout["goal"])
        frames = scenes.observe(heldout, ids, 0, heldout["robot"][ids, scenes.T - 4 : scenes.T + 1])
        walls, robot, _ = scenes.perceive(frames)
        geo = geometry(walls, heldout["goal"][ids])
        previous = predictor.batch
        try:
            predictor.batch = n
            predictor(frames, geo, robot)
        finally:
            predictor.batch = previous

    def probe(name, limit, run):
        def accept(n):
            return at.cuda_trial(dev, reserve, f"{name} batch={n}", lambda: run(n))

        return at.largest_batch(limit, accept)

    with torch.random.fork_rng(devices=[dev]):
        return probe("test", ntest, occupancy), probe("MPC", nmpc, closed_loop)


def with_fallback(name, sizes, path, automatic, run):
    """Retry the affected stage. Already audited MPC chunks remain usable."""
    while True:
        try:
            return run(sizes[name])
        except torch.cuda.OutOfMemoryError:
            if not automatic or sizes[name] <= 1:
                raise
        at.release()
        sizes[name] //= 2
        print(f"CUDA OOM | retrying {name} with batch {sizes[name]}", flush=True)
        write_json(path, sizes)


def compare(predictor, info, d, test, folder, threads):
    """Keep the model test split separate from the independent planning maps."""
    cfg = {
        "model": info,
        "code": digest_code(),
        "dataset": data.meta(),
        "holdout": scenes.scene_digest(d),
        "numpy": str(np.__version__),
        "weight": RISK,
        "history": 5,
        "max_horizon": 10,
        "limit": scenes.LIMIT,
        "K": 1,
    }
    key = hashlib.sha256(json.dumps(cfg, sort_keys=True).encode()).hexdigest()[:16]
    out = folder / f"step{info['step']}_{key}"
    cache = out / "cache"
    cache.mkdir(parents=True, exist_ok=True)
    print(f"Output | {out}", flush=True)
    automatic = info.get("automatic", False) and predictor.device.type == "cuda"
    batch_file = cache / "batches.json"
    sizes = dict(test=info.get("eval_batch", min(32, predictor.batch)), mpc=info["batch"])
    if batch_file.exists():
        sizes = json.loads(batch_file.read_text())
    else:
        write_json(batch_file, sizes)
    forecast_file = out / "forecast.json"
    if forecast_file.is_file():
        forecasts = json.loads(forecast_file.read_text(encoding="utf-8"))
    else:
        print(f"Occupancy test | {len(test['map_id'])} K1 histories", flush=True)
        forecasts, rows, bins, metrics = with_fallback(
            "test",
            sizes,
            batch_file,
            automatic,
            lambda n: forecast_report(predictor, test, batch=n),
        )
        write_csv(out / "horizons.csv", rows)
        write_csv(out / "calibration.csv", bins)
        np.savez_compressed(out / "per_root.npz", map_id=test["map_id"], **metrics)
        write_json(forecast_file, forecasts)
    m = forecasts["metrics"]
    print(
        f"Brier H1-H10 | JEPA {m['brier']:.5f} | uniform {m['uniform_brier']:.5f} | "
        f"persistence {m['persistence_brier']:.5f}",
        flush=True,
    )

    logs = {}
    for family in ("static", "E"):
        logs.update(benchmark.evaluate_family(d, family, cache, threads=threads))

    def run_mpc(n):
        predictor.batch = n
        return benchmark.evaluate_family(d, "D", cache, predictor=predictor, threads=threads)

    logs.update(with_fallback("mpc", sizes, batch_file, automatic, run_mpc))
    logs = {k: logs[k] for k in sorted(logs, key=lambda name: (len(name) != 1, name))}
    table, paired = scores.metrics(logs, d)
    scores.print_table(table, "MPC holdout")
    write_csv(out / "holdout.csv", table)
    write_csv(out / "paired.csv", paired)
    rollout.save_logs(
        out / "holdout_traces.npz",
        logs,
        map_id=d["map_id"],
        goal=d["goal"],
        start=d["robot"][:, scenes.T],
    )
    summary = {
        "config": cfg,
        "final_batches": sizes,
        "physics_threads": threads,
        "forecast": forecasts,
        "roots": len(d["goal"]),
        "maps": len(d["wall"]),
        "outcomes": [row for row in table if row["group"] == "all"],
        "paired": paired,
    }
    write_json(out / "summary.json", summary)
    print("Saved", out / "summary.json")
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    p.add_argument("--checkpoint", type=Path, default=data.BEST)
    p.add_argument("--batch", type=int, help="Fix both FP32 batch sizes and skip auto selection")
    p.add_argument(
        "--reference", action="store_true", help="Use the original test batch 32 and MPC batch 64"
    )
    p.add_argument(
        "--reserve", type=float, default=0.10, help="Fraction of available memory to leave free"
    )
    p.add_argument(
        "--threads", type=int, help="Threads for physics E (default: available CPUs, up to 16)"
    )
    args = p.parse_args()
    if any(v is not None and v < 1 for v in (args.threads, args.batch)):
        p.error("Use positive thread and batch counts.")
    if not 0 <= args.reserve < 1:
        p.error("Use --reserve in [0, 1).")
    if args.batch and args.reference:
        p.error("Choose --reference or --batch.")
    dev = at.device_for(args.device)
    predictor, info = restore(args.checkpoint, dev, 1)
    library()
    test, heldout = data.read("test"), scenes.load()
    threads = args.threads or (6 if args.reference else min(at.host_threads(), 16))
    if args.batch:
        eval_batch = mpc_batch = args.batch
    elif args.reference:
        eval_batch, mpc_batch = 32, 64
    else:
        eval_batch, mpc_batch = select_batches(predictor, test, heldout, args.reserve)
    predictor.batch = mpc_batch
    info.update(
        batch=mpc_batch, eval_batch=eval_batch, automatic=not (args.batch or args.reference)
    )
    print(
        f"Selected | test batch {eval_batch} | MPC batch {mpc_batch} | physics threads {threads}",
        flush=True,
    )
    compare(predictor, info, heldout, test, data.ROOT / "runs" / "comparison", threads)


if __name__ == "__main__":
    main()
