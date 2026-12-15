"""Reconstruct a deterministic prefix. A predictor never receives a simulator object."""

from dataclasses import dataclass
from functools import lru_cache
from itertools import product

import numpy as np

from jepa import environment as env
from mpc import graph, scenes

LIMIT = scenes.LIMIT
PAD = env.PAD
MAX_SEED = 2**32 - 1


def integer(x, lo, hi, label):
    if type(x) is not int or not lo <= x <= hi:
        raise ValueError(f"{label} must be an integer from {lo} to {hi}.")
    return x


def cell(x):
    return integer(x, 0, 63, "Cell index")


def geometry(wall, goal):
    try:
        return graph.geometry(wall.reshape(1, 64), np.array([goal]))
    except ValueError as ex:
        raise ValueError(
            "Connect all free cells. Remove enclosed pockets or dividing walls."
        ) from ex


@dataclass
class Start:
    wall: np.ndarray  # [8,8]
    goal: int
    past: np.ndarray  # [5] robot history
    bodies: np.ndarray  # [5,2,2] occupied material cells
    headings: np.ndarray | None  # [5,2] display / simulator only
    tape: np.ndarray | None = None  # Only the fixed holdout has a recorded future


@lru_cache(maxsize=1)
def holdout():
    return scenes.load()


def fixed_start(idx):
    d = holdout()
    i = integer(idx, 0, len(d["goal"]) - 1, "Case number")
    k = scenes.T
    return Start(
        d["wall"][d["map_id"][i]],
        int(d["goal"][i]),
        d["robot"][i, k - 4 : k + 1],
        d["cells"][i, k - 4 : k + 1],
        None,
        d["cells"][i, k + 1 : k + LIMIT + 1],
    )


def random_start(seed):
    rng = np.random.default_rng([seed, 10])
    for _ in range(100):
        wall = env.static_map(rng)
        w = env.wall_table(wall[None])
        try:
            p, h, u, _ = env.spawn(wall, rng)
        except ValueError:
            continue
        ps, hs, us = [p], [h], [u]
        for intent in env.sample_intents(rng, (scenes.T, 2)):
            m = env.advance(w, p[None], h[None], intent[None])
            nxt = env.NEXT[u].astype(int)
            ok = ~w[0, nxt]
            candidates = nxt[ok]
            hits = env.collision(np.full_like(candidates, u), candidates, p[None], m.cells)
            if not (hits == 0).any():
                break
            u = int(rng.choice(candidates[hits == 0]))
            p, h = m.cells[0], m.heading[0]
            ps.append(p)
            hs.append(h)
            us.append(u)
        else:
            # Prefer interesting travel distances in the demo, independent of the future.
            d = geometry(wall, u).dist[0]
            available = np.flatnonzero(~w[0, :64] & (d > 0) & ~np.isin(np.arange(64), p))
            far = available[d[available] >= 5]
            goal = int(rng.choice(far if len(far) else available))
            return Start(
                wall,
                goal,
                np.array(us[-5:], np.uint8),
                np.stack(ps[-5:]),
                np.stack(hs[-5:]),
            )
    raise ValueError("Could not generate a safe history. Try a different seed.")


def predecessor(w, robot, p, h, rng):
    """One exact reverse *support* step. This is not a Bayesian prior over histories.

    A moving body ends with its actual heading. Its only possible previous
    footprint is one step opposite that heading. A stopped body stays put.
    Enumerate those cases and check the original *simultaneous* kernel.
    """
    options = []
    for body, hd in zip(p, h):
        if body[0] == PAD:
            options.append([(body, 0, env.PAUSE)])
            continue
        positions = [body]
        before = env.NEXT[body, env.OPP[hd]]
        if not ((before == PAD) & (body != PAD)).any():
            positions.append(before)
        options.append(list(product(positions, range(4), range(4))))
    pairs = list(product(*options))
    prev = np.array([[x[0] for x in pair] for pair in pairs], np.uint8)
    oldh = np.array([[x[1] for x in pair] for pair in pairs], np.uint8)
    intent = np.array([[x[2] for x in pair] for pair in pairs], np.uint8)
    overlap = (prev[:, 0, :, None] == prev[:, 1, None, :]) & (prev[:, 0, :, None] != PAD)
    ok = ~overlap.any((1, 2)) & ~(((w[0, prev] & (prev != PAD)) | (prev == robot)).any((1, 2)))
    prev, oldh, intent = prev[ok], oldh[ok], intent[ok]
    out = env.advance(np.broadcast_to(w, (len(prev), 65)), prev, oldh, intent)
    good = np.flatnonzero((out.cells == p).all((1, 2)) & (out.heading == h).all(1))
    # Waiting with unchanged heading is always in the valid set.
    weights = np.array(env.PROBS)[intent[good]].prod(axis=1)
    pick = rng.choice(good, p=weights / weights.sum())
    return prev[pick], oldh[pick]


def custom_start(spec, seed):
    robot, goal = cell(spec.get("robot")), cell(spec.get("goal"))
    if robot == goal:
        raise ValueError("Place the robot and goal on different cells.")
    walls, bodies = spec.get("walls"), spec.get("bodies")
    if not isinstance(walls, list) or len(walls) > 64:
        raise ValueError("Invalid wall layout.")
    if not isinstance(bodies, list) or len(bodies) not in (1, 2):
        raise ValueError("Place one or two moving obstacles.")
    used = set(map(cell, walls))
    if robot in used or goal in used:
        raise ValueError("The robot and goal must be outside walls.")
    wall = np.zeros((8, 8), np.uint8)
    wall.reshape(-1)[list(used)] = 1
    used.update([robot, goal])
    p, h = np.full((2, 2), PAD, np.uint8), np.zeros(2, np.uint8)
    for j, body in enumerate(bodies):
        cells = body.get("cells") if isinstance(body, dict) else None
        if not isinstance(cells, list) or len(cells) not in (1, 2):
            raise ValueError("Use a single cell or a pair of adjacent cells.")
        cells = sorted(map(cell, cells))
        if len(cells) == 2 and cells[1] not in env.NEXT[cells[0], :4]:
            raise ValueError("Each two-cell obstacle must be horizontal or vertical.")
        if used.intersection(cells):
            raise ValueError("Keep walls, obstacles, robot and goal separate.")
        used.update(cells)
        p[j, : len(cells)] = cells
        h[j] = integer(body.get("heading"), 0, 3, "Initial heading")
    geometry(wall, goal)
    w = env.wall_table(wall[None])
    ps, hs = [p], [h]
    rng = np.random.default_rng([seed, 11])
    for _ in range(4):
        p, h = predecessor(w, robot, p, h, rng)
        ps.append(p)
        hs.append(h)
    return Start(wall, goal, np.full(5, robot, np.uint8), np.stack(ps[::-1]), np.stack(hs[::-1]))


def make_start(spec):
    if not isinstance(spec, dict):
        raise TypeError("Invalid scene format.")
    kind = spec.get("kind")
    if kind == "case":
        return fixed_start(spec.get("id"))
    seed = integer(spec.get("seed"), 0, MAX_SEED, "Scene seed")
    if kind == "random":
        return random_start(seed)
    if kind == "custom":
        return custom_start(spec, seed)
    raise ValueError("Unknown scene type.")


def frame(bot, bodies, headings):
    return {
        "robot": int(bot),
        "bodies": [
            {
                "cells": p[p != PAD].tolist(),
                "heading": None if headings is None else int(headings[i]),
            }
            for i, p in enumerate(bodies)
            if p[0] != PAD
        ],
    }


@dataclass
class Live:
    images: np.ndarray
    goal: int
    frames: list
    path: list
    hit: int
    status: str
    event: dict | None


def simulate(start, moves, branch):
    """Materialize only executed positions. Keep future intentions private."""
    if not isinstance(moves, list) or len(moves) > LIMIT:
        raise ValueError("A trace can contain at most 32 actions.")
    integer(branch, 0, MAX_SEED, "Future seed")
    w = env.wall_table(start.wall[None])
    ps, us = list(start.bodies), list(start.past)
    hs = [None] * 5 if start.headings is None else list(start.headings)
    status, hit, event = "active", 0, None
    # Keep the RNG draw size fixed for reproducible prefixes.
    intents = env.sample_intents(np.random.default_rng([branch, 12]), (LIMIT, 2))
    for t, a in enumerate(moves):
        if status != "active":
            raise ValueError("Episode over. Rewind to continue.")
        integer(a, 0, 4, "Action")
        u = np.array([us[-1]], np.uint8)
        v = env.robot_step(w, u, np.array([a]))
        if v[0] == u[0] and a != env.WAIT:
            raise ValueError("The trace contains a blocked move.")
        old = ps[-1][None]
        if start.tape is not None:
            p, h = start.tape[t], None
        else:
            out = env.advance(w, old, hs[-1][None], intents[t : t + 1])
            p, h = out.cells[0], out.heading[0]
            event = {
                "wall": bool(out.hit_wall[0].any()),
                "peer": bool(out.hit_peer[0]),
                "stopped": bool(out.stopped_pair[0]),
            }
        hit = int(env.collision(u, v, old, p[None])[0])
        us.append(v[0])
        ps.append(p)
        hs.append(h)
        if hit:
            status = "crash"
        elif v[0] == start.goal:
            status = "goal"
        elif t + 1 == LIMIT:
            status = "timeout"
    images = env.render_batch(
        start.wall[None], np.array([us[-5:]], np.uint8), np.stack(ps[-5:])[None]
    )
    return Live(
        images,
        start.goal,
        [frame(*args) for args in zip(us[-5:], ps[-5:], hs[-5:])],
        list(map(int, us[4:])),
        hit,
        status,
        event,
    )
