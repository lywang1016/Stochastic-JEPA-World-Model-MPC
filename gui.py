#!/usr/bin/env python3
"""Run the native Pygame viewer with the trained K1 model and MPC."""

import argparse
import os
from pathlib import Path

os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
ROOT = Path(__file__).resolve().parent


def load_engine(args):
    from viewer.engine import Engine

    if args.physics:
        from mpc.physics import library

        library()
        print("Physics E | CPU | JEPA is not loaded", flush=True)
        return Engine(None, {"mode": "E", "device": "CPU", "precision": "fp64"})
    from mpc.learned import restore

    predictor, info = restore(args.checkpoint, args.device, 64, args.bf16)
    fields = ("step", "device", "precision", "sha256", "reference")
    return Engine(predictor, {"mode": "D", **{k: info[k] for k in fields}})


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    p.add_argument("--checkpoint", type=Path, default=ROOT / "runs/k1/best.pt")
    p.add_argument("--bf16", action="store_true", help="Opt into BF16 on supported CUDA devices")
    p.add_argument(
        "--physics",
        action="store_true",
        help="Use only the CPU reference E (requires g++)",
    )
    group = p.add_mutually_exclusive_group()
    group.add_argument("--seed", type=int, help="Initial random map seed (default 1377)")
    group.add_argument("--case", type=int, help="Holdout case index, 0 to 4095")
    group.add_argument("--scene", type=Path, help="Resume an exported JSON scene")
    p.add_argument("--future-seed", type=int, help="Independent future seed for a random map")
    p.add_argument(
        "--size",
        type=int,
        nargs=2,
        metavar=("WIDTH", "HEIGHT"),
        help="Initial window size in pixels",
    )
    args = p.parse_args()
    if args.physics and args.bf16:
        p.error("BF16 requires JEPA mode.")
    if args.size and (args.size[0] < 640 or args.size[1] < 400):
        p.error("Choose a size of at least 640 by 400.")
    if args.case is not None and not 0 <= args.case < 4096:
        p.error("Use a case number from 0 to 4095.")
    if args.future_seed is not None and (args.scene or args.case is not None):
        p.error("Use --future-seed with a random scene.")
    for n in (args.seed, args.future_seed):
        if n is not None and not 0 <= n < 2**32:
            p.error("Seeds must be in the range 0 to 4294967295.")
    if not args.physics and not args.checkpoint.is_file():
        p.error(
            f"Missing trained K1 checkpoint {args.checkpoint}. Use --checkpoint to specify the file."
        )
    try:
        from viewer.app import App
        from viewer.session import new_request
    except ModuleNotFoundError as exc:
        if exc.name == "pygame":
            p.error("Pygame not found. Run python3 -m pip install pygame")
        raise
    if args.scene:
        initial = args.scene
    elif args.case is not None:
        initial = new_request({"kind": "case", "id": args.case}, 0)
    else:
        n = 1377 if args.seed is None else args.seed
        initial = new_request(
            {"kind": "random", "seed": n},
            n if args.future_seed is None else args.future_seed,
        )
    app = App(lambda: load_engine(args), initial, *(args.size or (0, 0)))
    return app.run()


if __name__ == "__main__":
    raise SystemExit(main())
