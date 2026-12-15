"""Audit raw trajectory logs, evaluate and bootstrap paired map clusters."""

import numpy as np

from jepa import environment as env

from . import scenes as sc
from .graph import geometry


def check(roll, d):
    """Replay every recorded action against the original environment functions."""
    n = len(d["goal"])
    pos = d["robot"][:, sc.T].copy()
    walls = env.wall_table(d["wall"][d["map_id"]])
    end = np.zeros(n, np.uint8)
    for t in range(sc.LIMIT):
        active = end == 0
        idx = np.flatnonzero(active)
        a = roll["action"][:, t]
        if (a[~active] != 255).any() or (a[active] > 4).any():
            raise AssertionError("Recorded actions after terminal or missing command")
        if not len(idx):
            continue
        dest = env.robot_step(walls[idx], pos[idx], a[idx])
        k = sc.T + t
        hit = env.collision(pos[idx], dest, d["cells"][idx, k], d["cells"][idx, k + 1])
        pos[idx] = dest
        end[idx] = np.where(hit, 1, np.where(pos[idx] == d["goal"][idx], 2, 3 if t == 31 else 0))
        fin = end[idx] > 0
        if not (
            np.array_equal(roll["hit"][idx[fin]], hit[fin])
            and (roll["steps"][idx[fin]] == t + 1).all()
        ):
            raise AssertionError("Mismatched collision flags or length")
    if not np.array_equal(roll["end"], end):
        raise AssertionError("Outcome mismatch")
    if not all(
        np.isfinite(roll[k]).all() and roll[k].min() >= 0 and roll[k].max() <= 1.00001
        for k in ("vertex", "swap")
    ):
        raise AssertionError("Risk output out of bounds")


def avg(a):
    return float(a.mean()) if a.size else None


def outcome(r, sel, dist):
    end, hit, steps = (r[k][sel] for k in ("end", "hit", "steps"))
    ok = end == env.GOAL
    wait = (r["action"][sel] == env.WAIT).sum(1)
    score = ok * dist[sel] / steps
    if (score > 1).any():
        raise AssertionError("Navigation faster than static distance")
    return dict(
        n=len(end),
        success=int(ok.sum()),
        collision=int((end == 1).sum()),
        timeout=int((end == 3).sum()),
        success_rate=avg(ok),
        collision_rate=avg(end == 1),
        timeout_rate=avg(end == 3),
        vertex_only=int((hit == 1).sum()),
        swap_only=int((hit == 2).sum()),
        both=int((hit == 3).sum()),
        successful_steps=avg(steps[ok]),
        mean_wait=avg(wait),
        successful_wait=avg(wait[ok]),
        mean_steps=avg(steps),
        success_weighted_efficiency=avg(score),
    )


def paired(logs, distance, maps, boots=4000):
    """Each map is one independent block of eight paired starts."""
    nmap = len(np.unique(maps))
    if not np.array_equal(maps, np.arange(nmap).repeat(8)):
        raise ValueError("Map grouping")
    resample = np.random.default_rng(907).integers(nmap, size=(boots, nmap), dtype=np.int32)

    def pair_metric(num, den=None):
        if den is None:
            den = np.ones(len(num))
        x = num.reshape(nmap, 8).sum(1).astype(float)
        y = den.reshape(nmap, 8).sum(1).astype(float)
        if not y.sum():
            return None, None, None
        dx = x[resample].sum(1)
        dy = y[resample].sum(1)
        lo, hi = np.quantile(dx[dy > 0] / dy[dy > 0], [0.025, 0.975])
        return float(x.sum() / y.sum()), float(lo), float(hi)

    pairs = [
        ("B", "A"),
        ("E", "A"),
        ("E", "B"),
        ("D", "A"),
        ("D", "B"),
        ("D", "C"),
        ("D", "C_area"),
        ("D", "E"),
        ("C_area", "C"),
        ("C", "B"),
        ("C_vertex", "C"),
    ]
    for main in ("D", "E"):
        for alt in ("_H1", "_H3", "_H5", "_vertex"):
            pairs.append((main + alt, main))
    rows = []
    for a, b in pairs:
        if not {a, b} <= logs.keys():
            continue
        x, y = logs[a], logs[b]
        okx, oky = x["end"] == 2, y["end"] == 2
        both = okx & oky
        measures = dict(
            success_pp=(100.0 * (okx.astype(float) - oky), None),
            collision_pp=(100.0 * ((x["end"] == 1).astype(float) - (y["end"] == 1)), None),
            timeout_pp=(100.0 * ((x["end"] == 3).astype(float) - (y["end"] == 3)), None),
            efficient_pp=(
                100.0
                * distance
                * (okx / x["steps"].astype(float) - oky / y["steps"].astype(float)),
                None,
            ),
            paired_success_steps=(both * (x["steps"].astype(float) - y["steps"]), both),
        )
        for label, (num, den) in measures.items():
            estimate, lo, hi = pair_metric(num, den)
            rows.append(
                dict(
                    left=a,
                    right=b,
                    metric=label,
                    delta=estimate,
                    low95=lo,
                    high95=hi,
                    left_only_success=int((okx & ~oky).sum()),
                    right_only_success=int((oky & ~okx).sum()),
                    both_success=int(both.sum()),
                    first_action_diff=avg(x["action"][:, 0] != y["action"][:, 0]),
                )
            )
    return rows


def metrics(logs, d, holdout=True):
    start = d["robot"][:, sc.T]
    n = len(start)
    dist = geometry(d["wall"][d["map_id"]].reshape(n, 64).astype(bool), d["goal"]).dist[
        np.arange(n), start
    ]
    p = d["cells"][:, sc.T]
    two = p[:, 1, 0] != 64
    bar = (p[:, :, 1] != 64).any(1)
    groups = dict(
        all=np.ones(n, bool),
        one_single=~two & ~bar,
        one_bar=~two & bar,
        two_singles=two & ~bar,
        two_with_bar=two & bar,
        static_over10=dist > 10,
        static_at_most10=dist <= 10,
    )
    by_group = []
    for arm, r in logs.items():
        check(r, d)
        for label, sel in groups.items():
            if sel.any():
                by_group.append(dict(arm=arm, group=label, **outcome(r, sel, dist)))
    pairs = paired(logs, dist, d["map_id"]) if holdout else []
    return by_group, pairs


def print_table(group_rows, label):
    print(
        f"\n{label} | planner         success    crash  timeout   steps(ok)   hit: vertex/swap/both"
    )
    for r in group_rows:
        if r["group"] == "all":
            value = r["successful_steps"]
            print(
                f"{r['arm']:22s} {r['success_rate']:8.2%} {r['collision_rate']:8.2%} {r['timeout_rate']:8.2%}   "
                f"{value if value is not None else float('nan'):7.2f}         {r['vertex_only']}/{r['swap_only']}/{r['both']}"
            )
    print(flush=True)
