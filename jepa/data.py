"""K1-only storage and input boundary. Time 7 is the root. Labels never feed the rollout."""

import hashlib
import json
from pathlib import Path

import numpy as np

from jepa import environment as env

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
RUN = ROOT / "runs" / "k1"
BEST = RUN / "best.pt"
SCHEMA = "phase2a_plus.fixed_k1.v1"
T0 = 7
H = 10
SPLITS = ("train", "val", "test")


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for buf in iter(lambda: f.read(1048576), b""):
            h.update(buf)
    return h.hexdigest()


def meta(folder=DATA):
    path = Path(folder) / "manifest.json"
    if not path.is_file():
        raise FileNotFoundError("Missing dataset. Run python3 generate_data.py first.")
    m = json.loads(path.read_text(encoding="utf-8"))
    if (
        m["schema"] != SCHEMA
        or m["K"] != 1
        or m["history_saved"] != 8
        or m["steps"] != 32
        or m["intents"] != list(env.PROBS)
    ):
        raise ValueError("Incompatible K1 H10 data")
    return m


def read(split, folder=DATA):
    if split not in SPLITS:
        raise ValueError(split)
    m = meta(folder)
    file = Path(folder) / (split + ".npz")
    if digest(file) != m["files"][split]["sha256"]:
        raise ValueError("Archive hash mismatch")
    with np.load(file, allow_pickle=False) as z:
        return {n: z[n] for n in z.files}


def frames(d, idx, first, last):
    wall = d["wall"][d["map_id"][idx]]
    return env.render_batch(wall, d["robot"][idx, first:last], d["cells"][idx, first:last])


def inputs(d, idx, history=5, horizon=H):
    if not 1 <= history <= 8 or not 1 <= horizon <= 32:
        raise ValueError("Invalid horizon or history")
    return frames(d, idx, T0 + 1 - history, T0 + 1), d["actions"][idx, :horizon].astype(np.int64)


def labels(d, idx, horizon=H):
    """Destination labels H0..H. An overlapping tile inherits actual material motion."""
    b = len(idx)
    t = horizon + 1
    window = slice(T0, T0 + t)
    pos = d["cells"][idx, window].reshape(b, t, 4).astype(np.int64)

    def fill(v):
        target = np.zeros((b, t, 65), np.int64)
        np.put_along_axis(target, pos, v, axis=-1)
        return target[:, :, :64].copy()

    return {
        "robot": d["robot"][idx, window].astype(np.int64),
        "static": d["wall"][d["map_id"][idx]].reshape(b, 64).astype(np.float32),
        "dynamic": fill(1).astype(np.float32),
        "heading": fill(d["heading"][idx, window].repeat(2, -1)),
        "motion": fill(d["motion"][idx, window].repeat(2, -1)),
        "count": (d["cells"][idx, T0, 1, 0] != 64).astype(np.int64),
    }
