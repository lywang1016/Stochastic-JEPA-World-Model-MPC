"""Receding-horizon time-expanded graph. All costs are in robot steps."""

from typing import NamedTuple

import numpy as np

from jepa import environment as env

RISK = 20.0
REVERSE = np.array([1, 0, 3, 2, 4])


class Geometry(NamedTuple):
    goal: np.ndarray
    wall: np.ndarray
    dest: np.ndarray
    valid: np.ndarray
    dist: np.ndarray

    def take(self, idx):
        return Geometry(*(x[idx] for x in self))


def geometry(wall, goal):
    """Exact static distance-to-go. Invalid moves are removed; WAIT is explicit."""
    n = len(goal)
    if wall.shape != (n, 64) or np.any((goal < 0) | (goal >= 64)) or wall[np.arange(n), goal].any():
        raise ValueError("Bad map or goal")
    wall = wall.astype(bool)
    dest = env.NEXT[:64].astype(np.intp)
    valid = ~np.column_stack((wall, np.ones(n, bool)))[:, dest] & ~wall[:, :, None]
    dest = np.where(valid, dest, 0)
    row = np.arange(n)[:, None, None]
    dist = np.full((n, 64), 1000, np.int32)
    dist[np.arange(n), goal] = 0
    for _ in range(64):
        new = np.minimum(dist, 1 + np.where(valid, dist[row, dest], 1000).min(-1))
        if np.array_equal(dist, new):
            break
        dist = new
    if (dist[~wall] >= 1000).any():
        raise ValueError("Disconnected free space")
    return Geometry(np.asarray(goal), wall, dest, valid, dist)


def static_path(g, robot, horizon=10):
    """Deterministic shortest reference path. Pad with WAIT after arrival."""
    ids = np.arange(len(robot))
    pos = robot
    actions = np.empty((len(robot), horizon), np.int64)
    for t in range(horizon):
        v = g.dest[ids, pos]
        a = np.where(g.valid[ids, pos], g.dist[ids[:, None], v], 1000).argmin(1)
        pos = v[ids, a]
        actions[:, t] = a
    return actions


def hard(flow, area, walls, top=False):
    """Binary marginal baseline, modal incoming motion per selected destination."""
    p = flow.sum(-1)
    if top:
        order = np.argsort(-np.where(walls[:, None], -1.0, p), axis=-1, kind="stable")
        occ = np.argsort(order, axis=-1) < area[:, None, None]
    else:
        occ = (p >= 0.5) & ~walls[:, None]
    out = np.zeros_like(flow)
    np.put_along_axis(out, flow.argmax(-1, keepdims=True), occ[..., None], axis=-1)
    return out


def persistence(history, horizon=10):
    f = np.zeros((len(history), horizon, 64, 5), np.float32)
    f[:, :, :, 4] = history[:, -1, None, :]
    return f


class Choice(NamedTuple):
    action: np.ndarray  # [N]
    costs: np.ndarray  # [N,5] best proxy cost of each initial move
    vertex: np.ndarray  # [N] at selected H1 destination
    swap: np.ndarray  # [N] selected reverse edge
    plan: np.ndarray  # [N,H] optimal open-loop path at this time


def plan(g, robot, flow, horizon=10, weight=RISK, use_swap=True):
    """flow[b,h-1,c,m] = P(occupied at destination c, actual incoming motion m).
    For u -> v use occ[v] and flow[u, opposite(action)]. Never charge a WAIT swap.
    Minimize the capped sum as a surrogate, without independence assumptions.
    """
    n = len(robot)
    if not (1 <= horizon <= 10 and np.isfinite(weight) and weight >= 0):
        raise ValueError("Use H1..H10 and a nonnegative finite risk weight")
    if flow is not None:
        flow = flow[:, :horizon]
        if flow.shape != (n, horizon, 64, 5) or not np.isfinite(flow).all() or flow.min() < 0:
            raise ValueError("Invalid joint flow")
        p = flow.sum(-1)
        if p.max() > 1 + 1e-5:
            raise ValueError("Invalid occupancy")
    ids = np.arange(n)
    r = ids[:, None, None]
    if np.any((robot < 0) | (robot >= 64)) or g.wall[ids, robot].any():
        raise ValueError("Bad start")
    value = g.dist.astype(float)
    moves = np.empty((horizon, n, 64), np.uint8)
    for t in reversed(range(horizon)):
        q = 1.0 + value[r, g.dest]
        if flow is not None:
            v = p[:, t][r, g.dest]
            if use_swap:
                e = np.take(flow[:, t], REVERSE, axis=-1)
                e[:, :, 4] = 0.0
                q += weight * np.minimum(1.0, v + e)
            else:
                q += weight * v
        q[~g.valid] = np.inf
        q[ids, g.goal, :] = np.inf
        q[ids, g.goal, 4] = 0.0
        # Tie order UP DOWN LEFT RIGHT WAIT, insensitive to roundoff in exact sums.
        m = q.min(-1)
        moves[t] = (q <= m[..., None] + 1e-10).argmax(-1)
        value = m
    a = moves[0, ids, robot]
    path = np.empty((n, horizon), np.uint8)
    pos = robot
    for t in range(horizon):
        path[:, t] = moves[t, ids, pos]
        pos = g.dest[ids, pos, path[:, t]]
    vertex = swap = np.zeros(n)
    if flow is not None:
        vertex = p[ids, 0, g.dest[ids, robot, a]]
        swap = (
            np.where(a == env.WAIT, 0.0, flow[ids, 0, robot, REVERSE[a]])
            if use_swap
            else np.zeros(n)
        )
    return Choice(a, q[ids, robot], vertex, swap, path)
