"""Run matched MPC rollouts. Only completed chunks from this run configuration are reusable."""

from time import perf_counter

from . import rollout, scenes, scores
from .physics import Physics

LEARNED_MAPS = 32


def evaluate_family(d, family, cache, predictor=None, threads=6):
    specs = rollout.arms(family)
    cache.mkdir(parents=True, exist_ok=True)
    chunk = 16 if family == "E" else LEARNED_MAPS
    name = {"static": "Static and persistence", "E": "Physics reference", "D": "JEPA"}[family]
    start = perf_counter()
    blocks = []
    for first in range(0, len(d["wall"]), chunk):
        stop = min(first + chunk, len(d["wall"]))
        part = scenes.take(d, first, stop)
        path = cache / f"{family}_{first:04d}_{stop:04d}.npz"
        cached = path.is_file()
        if cached:
            block = rollout.read_logs(path)
            if set(block) != {a.name for a in specs}:
                raise ValueError(f"Incompatible comparison cache {path}")
        elif family == "E":
            # Each local map has its own monotonically advancing posterior.
            with Physics(stop - first, threads) as physics:
                block = rollout.run(part, specs, physics=physics)
        else:
            block = rollout.run(part, specs, predictor=predictor)
        for item in block.values():
            scores.check(item, part)
        if not cached:
            tmp = path.with_suffix(".tmp.npz")
            rollout.save_logs(tmp, block)
            tmp.replace(path)
        blocks.append(block)
        print(
            f"{name} | {stop * 8}/{len(d['goal'])} episodes | "
            f"{'cached' if cached else 'computed'} | {perf_counter() - start:.1f}s",
            flush=True,
        )
    return rollout.combine(blocks)
