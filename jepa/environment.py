"""Stochastic grid physics. Cell id = 8*y+x, +y down. Pure NumPy, no learner inputs here."""

from __future__ import annotations

from dataclasses import dataclass
from typing import NamedTuple

import numpy as np

N, PIX, HISTORY, SAVED_HISTORY = 8, 4, 5, 8
UP, DOWN, LEFT, RIGHT, STAY = range(5)
WAIT = STAY
FORWARD, TURN_LEFT, TURN_RIGHT, PAUSE = range(4)
NONE, VERTEX, EDGE = 0, 1, 2  # collision flags, may be combined
ACTIVE, CRASH, GOAL, TIMEOUT = range(4)
PAD = 64
ACTIONS = ("UP", "DOWN", "LEFT", "RIGHT", "WAIT")
INTENTS = ("FORWARD", "LEFT", "RIGHT", "PAUSE")
PROBS = (0.7, 0.1, 0.1, 0.1)
DELTA = ((0, -1), (0, 1), (-1, 0), (1, 0), (0, 0))
OPP = np.array([1, 0, 3, 2, 4], np.uint8)
# table indexed by [heading, relative intent]
TURN = np.array([[0, 2, 3, 4], [1, 3, 2, 4], [2, 1, 0, 4], [3, 0, 1, 4]], np.uint8)
NEXT = np.full((65, 5), PAD, np.uint8)
for i in range(64):
    for j, (dx, dy) in enumerate(DELTA):
        x, y = i % 8 + dx, i // 8 + dy
        if 0 <= x < 8 and 0 <= y < 8:
            NEXT[i, j] = y * 8 + x


def static_map(rng):
    """Sample 2..4 connected groups of size 1..4."""
    cells = set(range(64))

    def pick(s):
        return sorted(s)[int(rng.integers(len(s)))]

    for _ in range(1000):
        remain = cells.copy()
        for _ in range(int(rng.integers(2, 5))):
            size = int(rng.integers(1, 5))
            g = {pick(remain)}
            while len(g) < size:
                b = {int(v) for i in g for v in NEXT[i, :4]} & (remain - g)
                if not b:
                    break
                g.add(pick(b))
            if len(g) != size:
                break
            remain -= g
        else:
            todo = [min(remain)]
            seen = set(todo)
            while todo:
                for v in NEXT[todo.pop(), :4]:
                    w = int(v)
                    if w in remain and w not in seen:
                        todo.append(w)
                        seen.add(w)
            if seen == remain:
                wall = np.zeros(64, np.uint8)
                wall[list(cells - remain)] = 1
                return wall.reshape(8, 8)
    raise RuntimeError("Map generation failed")


def sample_intents(rng, shape):
    # One independent draw per body, never one draw per occupied cell.
    return np.maximum(rng.integers(10, size=shape, dtype=np.int16) - 6, 0).astype(np.uint8)


def wall_table(wall):
    """[B,8,8] -> [B,65]. The pad entry also denotes an illegal destination."""
    w = np.asarray(wall)
    if w.ndim != 3 or w.shape[1:] != (8, 8) or not np.isin(w, [0, 1]).all():
        raise ValueError("wall must be binary [B,8,8]")
    return np.column_stack((w.reshape(-1, 64), np.ones(len(w)))).astype(bool)


def _conflict(p, q):
    """Destination overlap or opposing traversal of the same unit edge. Exclude padding."""
    a, b = p[:, 0, :, None], p[:, 1, None, :]
    c, d = q[:, 0, :, None], q[:, 1, None, :]
    return (((c == d) | ((a == d) & (b == c))) & (a != PAD) & (b != PAD)).any((1, 2))


class Moves(NamedTuple):
    cells: np.ndarray
    heading: np.ndarray
    motion: np.ndarray
    hit_wall: np.ndarray
    hit_peer: np.ndarray
    stopped_pair: np.ndarray


def advance(walls, p, heading, intent):
    """Batched kernel. p[B,2,2] contains ordered material cells, PAD for absent parts.
    heading and intent are [B,2]. Absent bodies use heading 0 and motion 4.
    First resolve static constraints, then simultaneous body conflicts, once per body.
    """
    r = np.arange(len(p))[:, None, None]
    valid = p != PAD
    moving = (intent != PAUSE) & valid[:, :, 0]
    desired = np.where(moving, TURN[heading, intent], STAY).astype(np.uint8)
    f = NEXT[p, desired[:, :, None]]
    rev = OPP[desired]
    b = NEXT[p, rev[:, :, None]]
    wall = (walls[r, f] & valid).any(2)
    blocked = (walls[r, b] & valid).any(2)
    bounce = np.where(blocked[:, :, None], p, b)
    q = np.where(wall[:, :, None], bounce, f)
    peer = _conflict(p, q)
    # A paused body is not pushed. A wall-reflected mover cannot reflect twice.
    extra = peer[:, None] & moving & ~wall
    q = np.where(extra[:, :, None], bounce, q)
    stop = peer & _conflict(p, q)
    q = np.where(stop[:, None, None], p, q)
    hd = np.where(moving, np.where(wall | extra, rev, desired), heading).astype(np.uint8)
    motion = np.where(q[:, :, 0] == p[:, :, 0], STAY, hd).astype(np.uint8)
    return Moves(q, hd, motion, wall, peer, stop)


def robot_step(walls, robot, actions):
    dest = NEXT[robot, actions]
    return np.where(walls[np.arange(len(robot)), dest], robot, dest).astype(np.uint8)


def collision(before, after, p, q):
    """Vertex collision and edge swap against every material cell, including trailing ends."""
    u, v = before[:, None, None], after[:, None, None]
    vertex = (v == q).any((1, 2))
    swap = ((u != v) & (u == q) & (v == p)).any((1, 2))
    return vertex.astype(np.uint8) + 2 * swap.astype(np.uint8)


def render_batch(wall, robots, bodies):
    """uint8 [B,L,1,32,32]. Robot covers only 3x3 of a 4x4 tile, preserving its contents."""
    n, t = robots.shape
    image = np.zeros((n, t, 65), np.uint8)
    image[:, :, :64] = wall.reshape(n, 1, 64) * 85
    np.put_along_axis(image, bodies.reshape(n, t, 4).astype(np.int64), 170, axis=2)
    image = image[:, :, :64].reshape(n, t, 8, 8).repeat(4, 2).repeat(4, 3)
    row = np.arange(n)[:, None]
    col = np.arange(t)[None, :]
    y = 4 * (robots // 8)
    x = 4 * (robots % 8)
    for dy in range(3):
        for dx in range(3):
            image[row, col, y + dy, x + dx] = 255
    return image[:, :, None]


def spawn(wall, rng):
    """Initial body count and per-body length are independent fair draws. No heading glyph."""
    free = ~wall.reshape(-1).astype(bool)
    count = int(rng.integers(1, 3))
    shape = rng.choice([0, 1, 8], size=count, p=[0.5, 0.25, 0.25])
    p = np.full((2, 2), PAD, np.uint8)
    for j, delta in enumerate(shape):
        ok = np.flatnonzero(free)
        if delta:
            other = NEXT[ok, RIGHT if delta == 1 else DOWN]
            ok = ok[(other != PAD) & free[np.minimum(other, 63)]]
        if not len(ok):
            raise ValueError("No legal placement for the sampled shape")
        c = int(rng.choice(ok))
        p[j, 0] = c
        free[c] = False
        if delta:
            p[j, 1] = c + delta
            free[c + delta] = False
    h = np.zeros(2, np.uint8)
    h[:count] = rng.integers(0, 4, size=count)
    robot, goal = rng.choice(np.flatnonzero(free), 2, replace=False)
    return p, h, int(robot), int(goal)


@dataclass(frozen=True)
class Event:
    intents: tuple
    motion: tuple
    wall_hit: tuple
    peer_hit: bool
    pair_stopped: bool
    collision: int
    end: int


class GridEnv:
    """Interactive navigation. Observe only the image. Audit state is available separately."""

    def __init__(self, wall, bodies, heading, robot, goal, seed=0, max_steps=32):
        self.walls = wall_table(np.asarray(wall)[None])
        self.wall = self.walls[0, :64].astype(np.uint8).reshape(8, 8)
        if not 1 <= len(bodies) <= 2 or len(heading) != len(bodies):
            raise ValueError("One or two bodies, one heading each")
        p = np.full((2, 2), PAD, np.uint8)
        h = np.zeros(2, np.uint8)
        for j, (body, d) in enumerate(zip(bodies, heading)):
            b = sorted(body)
            if (
                len(b) not in (1, 2)
                or any(not isinstance(v, (int, np.integer)) or v not in range(64) for v in b)
                or d not in range(4)
                or not isinstance(d, (int, np.integer))
            ):
                raise ValueError("Invalid body or heading")
            if len(b) == 2 and b[1] not in NEXT[b[0], [RIGHT, DOWN]]:
                raise ValueError("Rigid domino must occupy adjacent cells")
            p[j, : len(b)] = b
            h[j] = d
        points = p[p != PAD].tolist() + [robot, goal]
        if (
            any(not isinstance(i, (int, np.integer)) or i not in range(64) for i in points)
            or len(set(points)) != len(points)
            or self.walls[0, points].any()
            or max_steps <= 0
        ):
            raise ValueError("Invalid initial scene")
        self.initial = (p, h, int(robot))
        self.count = len(bodies)
        self.goal, self.seed, self.limit = int(goal), seed, max_steps
        self.reset()

    @classmethod
    def random(cls, seed=0, max_steps=32):
        a, b = np.random.SeedSequence(seed).spawn(2)
        rng = np.random.default_rng(a)
        wall = static_map(rng)
        p, h, r, g = spawn(wall, rng)
        bodies = [z[z != PAD] for z in p if z[0] != PAD]
        return cls(wall, bodies, h[: len(bodies)], r, g, seed=b, max_steps=max_steps)

    def reset(self, seed=None):
        if seed is not None:
            self.seed = seed
        self.rng = np.random.default_rng(self.seed)
        p, h, r = self.initial
        self.cells, self.heading, self.robot = p.copy(), h.copy(), r
        self.t, self.end = 0, ACTIVE
        return self.observe()

    def observe(self):
        return render_batch(self.wall[None], np.array([[self.robot]]), self.cells[None, None])[0, 0]

    def step(self, action, intents=None):
        if self.end != ACTIVE:
            raise RuntimeError("Episode ended. Reset before taking another action.")
        if not isinstance(action, (int, np.integer)) or action not in range(5):
            raise ValueError("Bad robot action")
        if intents is None:
            intents = sample_intents(self.rng, self.count)
        if len(intents) != self.count or any(
            not isinstance(z, (int, np.integer)) or z not in range(4) for z in intents
        ):
            raise ValueError("Supply one relative intent per body")
        u = np.full((1, 2), PAUSE, np.uint8)
        u[0, : self.count] = intents
        out = advance(self.walls, self.cells[None], self.heading[None], u)
        prior = np.array([self.robot])
        robot = robot_step(self.walls, prior, np.array([action]))
        hit = int(collision(prior, robot, self.cells[None], out.cells)[0])
        self.cells, self.heading, self.robot = out.cells[0], out.heading[0], int(robot[0])
        self.t += 1
        self.end = (
            CRASH
            if hit
            else GOAL
            if self.robot == self.goal
            else TIMEOUT
            if self.t >= self.limit
            else ACTIVE
        )
        return Event(
            tuple(map(int, intents)),
            tuple(map(int, out.motion[0, : self.count])),
            tuple(map(bool, out.hit_wall[0, : self.count])),
            bool(out.hit_peer[0]),
            bool(out.stopped_pair[0]),
            hit,
            self.end,
        )
