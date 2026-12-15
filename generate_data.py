"""One fixed future per root in every split. Never truncate physics at a navigation terminal."""

import json
import tempfile
from pathlib import Path

import numpy as np

from jepa import data as ds
from jepa import environment as env

PER = 8
MAPS = (16384, 256, 512)
SEED = 42
HOLDOUT_SEED = 20261215
HOLDOUT_MAPS = 512
L = ds.T0 + 32


def canonical(w):
    return min(np.rot90(q, k).tobytes() for k in range(4) for q in (w, w[:, ::-1]))


def maps(n, rng, seen):
    a = []
    while len(a) < n:
        wall = env.static_map(rng)
        key = canonical(wall)
        if key not in seen:
            a.append(wall)
            seen.add(key)
    return np.stack(a)


def draw_free(rng, walls, p):
    """Uniform free robot/goal location for each row."""
    n = len(p)
    result = np.empty(n, np.uint8)
    ix = np.arange(n)
    while len(ix):
        ids = rng.integers(64, size=len(ix), dtype=np.uint8)
        result[ix] = ids
        ix = ix[walls[ix, ids] | (p[ix] == ids[:, None]).any(1)]
    return result


def collect(w, streams):
    spawn, moves, prefix, action, future, goals = streams
    n = len(w) * PER
    mid = np.repeat(np.arange(len(w), dtype=np.int32), PER)
    walls = env.wall_table(w[mid])
    a = {"wall": w, "map_id": mid}
    p = a["cells"] = np.full((n, L + 1, 2, 2), 64, np.uint8)
    hd = a["heading"] = np.zeros((n, L + 1, 2), np.uint8)
    motion = a["motion"] = np.full_like(hd, env.STAY)
    for j in range(n):
        p[j, 0], hd[j, 0], _, _ = env.spawn(w[mid[j]], spawn)
    u = a["intent"] = np.concatenate(
        (env.sample_intents(moves, (n, 7, 2)), env.sample_intents(future, (n, 32, 2))), axis=1
    )
    u[p[:, 0, 1, 0] == 64, :, 1] = env.PAUSE
    hit = a["wall_hit"] = np.zeros_like(u, dtype=bool)
    peer = a["peer_hit"] = np.zeros((n, L), bool)
    pair = a["pair_stopped"] = np.zeros_like(peer)
    for t in range(L):
        result = env.advance(walls, p[:, t], hd[:, t], u[:, t])
        p[:, t + 1], hd[:, t + 1], motion[:, t + 1], hit[:, t], peer[:, t], pair[:, t] = result
    # Only the robot prefix is resampled. Do not bias obstacle count, turns, or size.
    robot = a["robot"] = np.empty((n, L + 1), np.uint8)
    past = a["history_actions"] = np.empty((n, 7), np.uint8)
    ix = np.arange(n)
    for _ in range(100):
        if not len(ix):
            break
        wt = walls[ix]
        past[ix] = prefix.integers(5, size=(len(ix), 7), dtype=np.uint8)
        robot[ix, 0] = draw_free(prefix, wt, p[ix, 0].reshape(-1, 4))
        bad = np.zeros(len(ix), bool)
        for t in range(7):
            robot[ix, t + 1] = env.robot_step(wt, robot[ix, t], past[ix, t])
            bad |= env.collision(robot[ix, t], robot[ix, t + 1], p[ix, t], p[ix, t + 1]) != 0
        ix = ix[bad]
    if len(ix):
        raise RuntimeError("Failed to generate collision-free robot history")
    a["goal"] = draw_free(goals, walls, np.column_stack((p[:, 7].reshape(n, 4), robot[:, 7])))
    actions = a["actions"] = action.integers(5, size=(n, 32), dtype=np.uint8)
    col = a["collision"] = np.empty((n, 32), np.uint8)
    end = a["end"] = np.zeros(n, np.uint8)
    length = a["length"] = np.full(n, 32, np.uint8)
    for j in range(32):
        t = j + 7
        robot[:, t + 1] = env.robot_step(walls, robot[:, t], actions[:, j])
        col[:, j] = env.collision(robot[:, t], robot[:, t + 1], p[:, t], p[:, t + 1])
        finish = (end == 0) & ((col[:, j] != 0) | (robot[:, t + 1] == a["goal"]))
        length[finish] = j + 1
        end[finish] = np.where(col[finish, j] != 0, env.CRASH, env.GOAL)
    end[end == 0] = env.TIMEOUT
    return a


def build(folder):
    """Generate three disjoint model splits, then a separate MPC holdout."""
    from mpc.scenes import scene_digest, take

    manifest = {
        "schema": ds.SCHEMA,
        "K": 1,
        "seed": SEED,
        "history_saved": ds.T0 + 1,
        "steps": 32,
        "roots_per_map": PER,
        "intents": list(env.PROBS),
        "files": {},
    }
    seen = set()
    for i, (split, num) in enumerate(zip(ds.SPLITS, MAPS, strict=True)):
        rng = [np.random.default_rng([SEED, i, z]) for z in range(7)]
        dataset = collect(maps(num, rng[0], seen), rng[1:])
        path = folder / f"{split}.npz"
        np.savez_compressed(path, **dataset)
        manifest["files"][split] = {"sha256": ds.digest(path), "maps": num, "roots": num * PER}
        print(f"{split} | {num:,} maps | {num * PER:,} roots | K1", flush=True)
        del dataset
    rng = [np.random.default_rng([HOLDOUT_SEED, 73, z]) for z in range(7)]
    holdout = take(collect(maps(HOLDOUT_MAPS, rng[0], seen), rng[1:]))
    path = folder / "holdout.npz"
    np.savez_compressed(path, **holdout)
    manifest["holdout"] = {
        "seed": HOLDOUT_SEED,
        "sha256": ds.digest(path),
        "scene": scene_digest(holdout),
        "maps": HOLDOUT_MAPS,
        "roots": HOLDOUT_MAPS * PER,
    }
    print(f"MPC holdout | {HOLDOUT_MAPS:,} maps | {HOLDOUT_MAPS * PER:,} episodes", flush=True)
    (folder / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")


def main():
    if ds.DATA.exists() and any(ds.DATA.iterdir()):
        manifest = ds.meta()
        files = {**manifest["files"], "holdout": manifest["holdout"]}
        if (
            manifest["seed"] != SEED
            or manifest["holdout"]["seed"] != HOLDOUT_SEED
            or any(
                ds.digest(ds.DATA / f"{split}.npz") != info["sha256"]
                for split, info in files.items()
            )
        ):
            raise ValueError("Incompatible data. Move data/ aside and rerun generate_data.py.")
        print("Data already generated and verified.", ds.DATA)
        return
    with tempfile.TemporaryDirectory(dir=ds.ROOT, prefix=".generating-") as tmp:
        folder = Path(tmp) / "data"
        folder.mkdir()
        build(folder)
        folder.replace(ds.DATA)
    print("Saved", ds.DATA)


if __name__ == "__main__":
    main()
