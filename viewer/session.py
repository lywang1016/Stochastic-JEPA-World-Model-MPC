"""Session state and local files. The inference worker never touches the display."""

import json
import secrets
from copy import deepcopy
from datetime import datetime
from pathlib import Path

from .simulator import MAX_SEED, integer


def seed():
    return secrets.randbelow(1_000_000_000)


def occupied(frame):
    return {i for b in frame["bodies"] for i in b["cells"]}


def new_request(spec, branch, previous=None):
    previous = previous or {}
    return {
        "spec": deepcopy(spec),
        "branch": branch,
        "moves": [],
        "horizon": previous.get("horizon", 10),
        "weight": previous.get("weight", 20),
    }


def read_scene(path):
    path = Path(path)
    if path.suffix.lower() != ".json" or not path.is_file() or path.stat().st_size > 65536:
        raise ValueError("Choose a saved scene JSON file under 64 KiB.")
    try:
        saved = json.loads(path.read_text(encoding="utf-8"))
        if saved["format"] != "plus.gui.1" or not isinstance(saved["model"], dict):
            raise ValueError
        request = saved["request"]
        q = {key: request[key] for key in ("spec", "moves", "branch", "horizon", "weight")}
        integer(q["weight"], 0, 100, "Risk weight")
        if not isinstance(q["moves"], list) or not isinstance(q["spec"], dict):
            raise TypeError
        # Only accept the scene fields associated with this scene type.
        spec = q["spec"]
        allowed = {
            "random": ("seed",),
            "case": ("id",),
            "custom": ("seed", "robot", "goal", "walls", "bodies"),
        }
        q["spec"] = {k: spec[k] for k in ("kind", *allowed[spec["kind"]])}
    except (TypeError, ValueError, KeyError, RecursionError) as exc:
        raise ValueError("Invalid file. Use a K1 H10 scene export.") from exc
    return q, saved["model"]


def file_name(folder, kind, suffix):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    return folder / f"{kind}_{datetime.now():%Y%m%d_%H%M%S_%f}.{suffix}"


def save_scene(root, q, model):
    spec = q["spec"]
    path = file_name(
        root / "scenes",
        f"{spec['kind']}_{spec.get('id', spec.get('seed'))}_t{len(q['moves']):02d}",
        "json",
    )
    payload = {"format": "plus.gui.1", "request": q, "model": model}
    with path.open("x", encoding="utf-8") as out:
        json.dump(payload, out, indent=2, allow_nan=False)
    return path


class Session:
    """A committed view, a rewindable prefix, and an optional forecast frozen for inspection."""

    def __init__(self):
        self.q = None
        self.frames = {}
        self.pin = None
        self.h = 1
        self.history = False
        self.observation = 4

    @property
    def state(self):
        return self.frames[len(self.q["moves"])]

    @property
    def live(self):
        return self.q is not None and self.state["status"] == "active"

    @property
    def last(self):
        return self.state if self.live else self.frames[self.state["t"] - 1]

    @property
    def reference(self):
        return self.pin or self.last

    def verification(self, h):
        ref = self.reference
        t = ref["t"] + h
        if t > self.state["t"] or t not in self.frames:
            return None
        actual = occupied(self.frames[t]["frames"][-1])
        brier = sum(
            (p - int(i in actual)) ** 2 for i, p in enumerate(ref["forecast"]["prob"][h - 1])
        )
        return actual, brier

    def toggle_pin(self):
        if self.pin:
            self.pin = None
            if not self.live:
                self.h = 1
        elif self.live:
            self.pin = self.state
        self.history = False

    def commit(self, q, operation, view, previous=None):
        t = view["t"]
        if operation in ("new", "branch", "import"):
            keep_pin = operation == "branch" and self.pin and self.pin["t"] == 0
            self.pin = view if keep_pin else None
            self.history = False
            if operation != "branch":
                self.h = 1
            self.frames = {}
        self.frames = {n: v for n, v in self.frames.items() if n < t}
        if previous is not None:
            self.frames[t - 1] = previous
        if self.pin and self.pin["t"] > t:
            self.pin = None
        self.q = q
        self.frames[t] = view
        self.observation = 4
        if not self.live:
            self.history = False
            if not self.pin:
                self.h = 1


def infer(engine, q, need_previous=False):
    view = engine.view(q)
    previous = None
    if need_previous and view["status"] != "active":
        previous = engine.view({**q, "moves": q["moves"][:-1]})
    return view, previous


PIECES = (
    ((0, 0),),
    ((0, 0), (1, 0)),
    ((0, 0), (1, 0), (2, 0)),
    ((0, 0), (0, 1), (1, 1)),
    ((0, 0), (1, 0), (2, 0), (3, 0)),
    ((0, 0), (1, 0), (0, 1), (1, 1)),
    ((0, 0), (1, 0), (2, 0), (1, 1)),
    ((0, 0), (0, 1), (0, 2), (1, 2)),
    ((1, 0), (2, 0), (0, 1), (1, 1)),
)


class Editor:
    """Edit the current layout, never the running simulator or its recorded trace."""

    def __init__(self, session):
        self.tool = "Wall"
        self.size = 0
        self.heading = 3
        self.select_shape(0)
        self.undo = []
        self.value = self.copy(session.state)
        self.source = deepcopy(self.value)
        self.note = ""
        if session.q["spec"]["kind"] == "case":
            self.note = "Recorded headings are unavailable. Check the suggested arrows."
        if self.value["robot"] is None or self.value["goal"] is None:
            self.note = "Place a new robot or goal to resolve overlapping cells."

    @staticmethod
    def copy(state):
        now = state["frames"][-1]
        prev = state["frames"][-2]
        bodies = deepcopy(now["bodies"])
        for b, old in zip(bodies, prev["bodies"]):
            if b["heading"] is None:
                b["heading"] = {-8: 0, 8: 1, -1: 2, 1: 3}.get(b["cells"][0] - old["cells"][0], 3)
        robot = now["robot"] if now["robot"] not in occupied(now) else None
        goal = (
            state["goal"] if state["goal"] not in occupied(now) and state["goal"] != robot else None
        )
        return {
            "kind": "custom",
            "walls": state["walls"].copy(),
            "robot": robot,
            "goal": goal,
            "bodies": bodies,
        }

    def select_shape(self, i):
        self.shape = i
        self.piece = PIECES[i]
        self.tool = "Wall"

    def transform(self, mirror=False):
        v = [(-x, y) if mirror else (-y, x) for x, y in self.piece]
        x0, y0 = map(min, zip(*v))
        self.piece = tuple((x - x0, y - y0) for x, y in v)
        self.tool = "Wall"

    def snapshot(self):
        self.undo.append(deepcopy(self.value))
        self.undo = self.undo[-100:]
        self.note = ""

    def restore(self):
        if self.undo:
            self.value = self.undo.pop()
        self.note = ""

    def clear(self, copy=False):
        self.snapshot()
        self.value = (
            deepcopy(self.source)
            if copy
            else {
                "kind": "custom",
                "walls": [],
                "robot": None,
                "goal": None,
                "bodies": [],
            }
        )

    def footprint(self, i, tool):
        parts = ((0, 0),)
        if tool == "Wall":
            parts = self.piece
        elif tool == "Obstacle" and self.size:
            parts = ((0, 0), (1, 0) if self.size == 1 else (0, 1))
        return [i + x + y * 8 if i % 8 + x < 8 and i // 8 + y < 8 else -1 for x, y in parts]

    def check(self, i, erase=False, commit=False):
        v = self.value
        tool = "Erase" if erase else self.tool
        body = next((b for b in v["bodies"] if i in b["cells"]), None)
        if tool == "Erase":
            if commit:
                for obj in ("robot", "goal"):
                    if v[obj] == i:
                        v[obj] = None
                if i in v["walls"]:
                    v["walls"].remove(i)
                if body:
                    v["bodies"].remove(body)
            return body["cells"] if body else [i], ""
        if tool == "Obstacle" and body:
            if commit:
                body["heading"] = self.heading
            return body["cells"], ""
        cells = self.footprint(i, tool)
        if -1 in cells:
            return cells, "That shape would cross the boundary."
        blocked = occupied(v)
        if tool != "Wall":
            blocked.update(v["walls"])
        for obj in ("robot", "goal"):
            if tool.lower() != obj:
                blocked.add(v[obj])
        if blocked.intersection(cells):
            return cells, "Cell in use. Right-click to erase it."
        if tool == "Obstacle" and len(v["bodies"]) >= 2:
            return cells, "Two obstacles already placed. Erase one first."
        if commit:
            if tool == "Wall":
                v["walls"] = sorted(set(v["walls"]).union(cells))
            elif tool == "Obstacle":
                v["bodies"].append({"cells": cells, "heading": self.heading})
            else:
                v[tool.lower()] = i
        return cells, ""

    def export(self, history_seed):
        if self.value["robot"] is None or self.value["goal"] is None:
            raise ValueError("Place both a robot and a goal.")
        if not self.value["bodies"]:
            raise ValueError("Place one or two moving obstacles.")
        integer(history_seed, 0, MAX_SEED, "History seed")
        return {**deepcopy(self.value), "seed": history_seed}
