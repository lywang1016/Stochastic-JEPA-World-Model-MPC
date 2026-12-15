"""Paired rollouts. A policy never sees future states, obstacle IDs or heading."""

import hashlib

import numpy as np

from jepa import data as ds
from jepa import environment as env

T = ds.T0
LIMIT = 32
FRESH = ds.DATA / "holdout.npz"
KEYS = ("wall", "map_id", "cells", "robot", "goal")


def take(data, left=0, right=None):
    """Contiguous range of maps; 8 independent starts per map."""
    if right is None:
        right = len(data["wall"])
    if not 0 <= left < right <= len(data["wall"]):
        raise ValueError("Invalid map range")
    sub = {k: data[k][left * 8 : right * 8] for k in KEYS if k != "wall"}
    sub["wall"] = data["wall"][left:right]
    sub["map_id"] = sub["map_id"] - left
    if not np.array_equal(sub["map_id"], np.arange(right - left).repeat(8)):
        raise ValueError("Unexpected scene order")
    sub["robot"] = sub["robot"][:, : T + 1]
    return sub


def scene_digest(data):
    h = hashlib.sha256()
    for k in KEYS:
        a = np.ascontiguousarray(data[k])
        h.update(str((k, a.shape, a.dtype.str)).encode())
        h.update(a.tobytes())
    return h.hexdigest()


def observe(d, idx, t, past):
    """Only the last 5 rendered frames. Past is the actual robot history of each policy."""
    j = T + t
    if t < 0 or t >= LIMIT or past.shape != (len(idx), 5):
        raise ValueError("Expected 5 observations and a live step")
    return env.render_batch(d["wall"][d["map_id"][idx]], past, d["cells"][idx, j - 4 : j + 1])


def perceive(images):
    """Parse exactly visible quantities using the simulator's unobscured patch corner."""
    if images.dtype != np.uint8 or images.shape[1:] != (5, 1, 32, 32):
        raise ValueError("Use uint8 [N,5,1,32,32]")
    corner = images[:, :, 0, 3::4, 3::4].reshape(-1, 5, 64)
    bot = images[:, -1, 0, 0::4, 0::4].reshape(-1, 64) == 255
    if not np.all(bot.sum(-1) == 1) or not np.isin(corner, [0, 85, 170]).all():
        raise ValueError("Invalid grid frame")
    return corner[:, -1] == 85, bot.argmax(-1), corner == 170


def load():
    """The generated holdout is also used by the GUI, even when comparisons are skipped."""
    info = ds.meta()["holdout"]
    if ds.digest(FRESH) != info["sha256"]:
        raise ValueError("Holdout data do not match the generated manifest.")
    with np.load(FRESH, allow_pickle=False) as z:
        d = take(z)
    if len(d["wall"]) != info["maps"] or scene_digest(d) != info["scene"]:
        raise ValueError("Holdout content does not match the generated manifest.")
    return d
