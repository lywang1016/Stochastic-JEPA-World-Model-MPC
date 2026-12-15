"""Matched stochastic disturbances, separate live histories for all planners."""

from dataclasses import dataclass

import numpy as np

from jepa import environment as env

from . import scenes as sc
from .graph import RISK, geometry, hard, persistence, plan


@dataclass(frozen=True)
class Arm:
    name: str
    horizon: int = 10
    weight: float = RISK
    swap: bool = True


def arms(family):
    if family == "static":
        return [Arm("A"), Arm("B")]
    if family not in ("D", "E"):
        raise ValueError("Unknown planner family")
    other = [Arm("C"), Arm("C_area"), Arm("C_vertex", swap=False)] if family == "D" else []
    return other + [
        Arm(family),
        *(Arm(family + "_H" + str(h), h) for h in (1, 3, 5)),
        Arm(family + "_vertex", swap=False),
    ]


class Roll:
    def __init__(self, d):
        n = len(d["goal"])
        self.pos = np.full((n, 5 + sc.LIMIT), 64, np.uint8)
        self.pos[:, :5] = d["robot"][:, sc.T - 4 : sc.T + 1]
        self.action = np.full((n, sc.LIMIT), 255, np.uint8)
        self.hit = np.zeros(n, np.uint8)
        self.end = np.zeros(n, np.uint8)
        self.steps = np.zeros(n, np.uint8)
        self.vertex = np.zeros((n, sc.LIMIT), np.float32)
        self.swap = np.zeros_like(self.vertex)

    def execute(self, d, ids, t, choice):
        # Dynamics are replayed on a common tape. Only this simulator can read t+1.
        u = self.pos[ids, 4 + t]
        a = choice.action
        w = env.wall_table(d["wall"][d["map_id"][ids]])
        v = env.robot_step(w, u, a)
        if ((u == v) & (a != env.WAIT)).any() or (self.end[ids] != 0).any():
            raise ArithmeticError("Illegal action or episode already over")
        k = sc.T + t
        hit = env.collision(u, v, d["cells"][ids, k], d["cells"][ids, k + 1])
        self.pos[ids, 5 + t] = v
        self.action[ids, t] = a
        self.vertex[ids, t] = choice.vertex
        self.swap[ids, t] = choice.swap
        self.hit[ids] = hit
        self.steps[ids] = t + 1
        self.end[ids] = np.where(
            hit != 0,
            env.CRASH,
            np.where(
                v == d["goal"][ids], env.GOAL, env.TIMEOUT if t + 1 >= sc.LIMIT else env.ACTIVE
            ),
        )

    def result(self):
        if (self.end == 0).any():
            raise RuntimeError("Incomplete rollout")
        return dict(
            action=self.action,
            steps=self.steps,
            hit=self.hit,
            end=self.end,
            vertex=self.vertex,
            swap=self.swap,
        )


def combine(chunks):
    return {
        arm: {k: np.concatenate([c[arm][k] for c in chunks]) for k in chunks[0][arm]}
        for arm in chunks[0]
    }


def save_logs(path, results, **other):
    np.savez_compressed(
        path, **other, **{name + "__" + k: v for name, r in results.items() for k, v in r.items()}
    )


def read_logs(path):
    out = {}
    with np.load(path, allow_pickle=False) as z:
        for key in z.files:
            if "__" in key:
                arm, k = key.split("__")
                out.setdefault(arm, {})[k] = z[key]
    return out


def run(d, specs, predictor=None, physics=None):
    """All matching (episode, image history) pairs share a single forecast at each step.
    Exact physics ignores robot pixels, so it shares one forecast per live episode.
    """
    n = len(d["goal"])
    ii = np.arange(n)
    x = sc.observe(d, ii, 0, d["robot"][:, sc.T - 4 : sc.T + 1])
    wall, _, _ = sc.perceive(x)
    g = geometry(wall, d["goal"])
    states = [Roll(d) for _ in specs]
    learned = predictor is not None
    if not specs or len(set(a.name for a in specs)) != len(specs):
        raise ValueError("Specify unique experiment names")
    expected = "CD" if learned else ("E" if physics is not None else "AB")
    if any(a.name[0] not in expected for a in specs):
        raise ValueError("Wrong forecast source for the requested comparison")
    if learned and physics is not None:
        raise ValueError("Keep model and physical reference separate")
    for t in range(sc.LIMIT):
        groups = [np.flatnonzero(s.end == env.ACTIVE) for s in states]
        if not any(map(len, groups)):
            break
        ids = np.concatenate(groups)
        past = np.concatenate([s.pos[i, t : t + 5] for s, i in zip(states, groups, strict=True)])
        # Merging only perfectly identical image histories within one episode.
        keys = ids.astype(np.int64)
        if learned:
            for c in past.T:
                keys = (keys << 6) + c
        _, pick, back = np.unique(keys, return_index=True, return_inverse=True)
        uniq = ids[pick]
        images = sc.observe(d, uniq, t, past[pick])
        w, robot, history = sc.perceive(images)
        if not np.array_equal(w, g.wall[uniq]) or not np.array_equal(robot, past[pick, -1]):
            raise ArithmeticError("Perception disagrees with visible state")
        if learned:
            flow = predictor(images, g.take(uniq), robot)
        elif physics is not None:
            flow = physics(d["map_id"][uniq], w, history, t)
        else:
            flow = persistence(history)
        offset = 0
        for arm, roll, i in zip(specs, states, groups, strict=True):
            if not len(i):
                continue
            u = back[offset : offset + len(i)]
            offset += len(i)
            subg = g.take(i)
            h = min(arm.horizon, sc.LIMIT - t)
            f = None if arm.name == "A" else flow[u, :h]
            if arm.name.startswith("C"):
                f = hard(f, history[u, -1].sum(-1), subg.wall, arm.name == "C_area")
            choice = plan(subg, roll.pos[i, t + 4], f, h, arm.weight, arm.swap)
            roll.execute(d, i, t, choice)
    return {s.name: r.result() for s, r in zip(specs, states, strict=True)}
