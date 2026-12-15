"""Optional paired comparisons of K1 occupancy forecasts and closed-loop MPC."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from jepa import data
from jepa.evaluation import forecast_report
from mpc import benchmark, rollout, scenes, scores
from mpc.graph import RISK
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
    forecast_file = out / "forecast.json"
    if forecast_file.is_file():
        forecasts = json.loads(forecast_file.read_text(encoding="utf-8"))
    else:
        print(f"Occupancy test | {len(test['map_id'])} K1 histories", flush=True)
        forecasts, rows, bins, metrics = forecast_report(predictor, test)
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
    for family in ("static", "E", "D"):
        logs.update(
            benchmark.evaluate_family(
                d, family, cache, predictor=predictor if family == "D" else None, threads=threads
            )
        )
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
    p.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    p.add_argument("--checkpoint", type=Path, default=data.BEST)
    p.add_argument("--batch", type=int, default=64, help="Maximum parallel JEPA rollouts")
    p.add_argument("--threads", type=int, default=6, help="CPU threads for reference E")
    args = p.parse_args()
    if args.threads < 1 or args.batch < 1:
        p.error("Use positive thread and batch counts.")
    predictor, info = restore(args.checkpoint, args.device, args.batch)
    library()  # Check the C++ toolchain before beginning model evaluation.
    compare(
        predictor,
        info,
        scenes.load(),
        data.read("test"),
        data.ROOT / "runs" / "comparison",
        args.threads,
    )


if __name__ == "__main__":
    main()
