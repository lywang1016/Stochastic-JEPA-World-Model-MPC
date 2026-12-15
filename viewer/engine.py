"""Read-only model adapter. Only visible frames and reference goals cross the boundary."""

import json
import math
from functools import lru_cache
from time import perf_counter

import numpy as np

from jepa import environment as env
from mpc import graph, scenes

from .simulator import LIMIT, integer, make_start, simulate


@lru_cache(maxsize=24)
def _start(spec_json):
    return make_start(json.loads(spec_json))


def physics_forecast(wall, hist, elapsed):
    from mpc.physics import Physics

    # E's spawn prior assumes a legal second placement for every first placement.
    # Each wall removes at most two of the 56 horizontal (or vertical) pairs.
    if wall.sum() > 24:
        raise ValueError("Reference E needs more open space. Use at most 24 wall cells.")
    # E's C++ cache expects monotone time and a fixed wall per ID. A fresh
    # handle allows editing maps, rewinding and multi-tab use in any order.
    with Physics(1, 1) as model:
        return model(np.zeros(1, int), wall, hist, elapsed)


class Engine:
    def __init__(self, predictor, info):
        if predictor is None and info.get("mode") != "E":
            raise ValueError("A trained predictor is required in JEPA mode")
        self.info = info
        self.predictor = predictor
        self.forecast = lru_cache(maxsize=64)(self._forecast)

    def _forecast(self, pixels, goal, elapsed):
        # Only a copy of five images, the goal and E's elapsed clock.
        x = np.frombuffer(pixels, dtype=np.uint8).reshape(1, 5, 1, 32, 32).copy()
        wall, robot, hist = scenes.perceive(x)
        g = graph.geometry(wall, np.array([goal]))
        tick = perf_counter()
        if self.predictor is not None:
            flow = self.predictor(x, g, robot)
        else:
            flow = physics_forecast(wall, hist, elapsed)
        dt = (perf_counter() - tick) * 1000
        if (
            flow.shape != (1, 10, 64, 5)
            or not np.isfinite(flow).all()
            or flow.min() < 0
            or flow.sum(-1).max() > 1.00001
        ):
            raise ArithmeticError("Invalid motion field")
        return flow, dt

    def view(self, request):
        if not isinstance(request, dict):
            raise TypeError("Invalid scene data.")
        spec = request.get("spec")
        moves = request.get("moves", [])
        branch = request.get("branch", 0)
        horizon = integer(request.get("horizon", 10), 1, 10, "Planning horizon")
        weight = request.get("weight", graph.RISK)
        if type(weight) not in (int, float) or not 0 <= weight <= 100 or not math.isfinite(weight):
            raise ValueError("Risk weight must be between 0 and 100.")
        start = _start(json.dumps(spec, sort_keys=True))
        live = simulate(start, moves, branch)
        wall, bot, _ = scenes.perceive(live.images)
        g = graph.geometry(wall, np.array([live.goal]))
        t, u = len(moves), int(bot[0])
        result = {
            "t": t,
            "walls": np.flatnonzero(wall).tolist(),
            "goal": live.goal,
            "path": live.path,
            "frames": live.frames,
            "status": live.status,
            "hit": live.hit,
            "event": live.event,
            "dist": np.where(wall[0], -1, g.dist[0]).tolist(),
            "forecast": None,
        }
        if live.status != "active":
            return result

        before = self.forecast.cache_info().hits
        flow, dt = self.forecast(
            live.images.tobytes(), live.goal, t if self.predictor is None else 0
        )
        cached = self.forecast.cache_info().hits != before
        eff = min(LIMIT - t, horizon)
        choice = graph.plan(g, bot, flow, horizon=eff, weight=float(weight), use_swap=True)
        prob = flow[0].sum(-1)
        rows = []
        for a in range(5):
            if not g.valid[0, u, a]:
                rows.append(None)
                continue
            v = int(g.dest[0, u, a])
            swap = float(flow[0, 0, u, env.OPP[a]]) if a != env.WAIT else 0.0
            rows.append(
                {
                    "v": v,
                    "vertex": float(prob[0, v]),
                    "swap": swap,
                    "cost": float(choice.costs[0, a]),
                }
            )
        plan, route = [], [u]
        for a in map(int, choice.plan[0]):
            plan.append(a)
            route.append(int(g.dest[0, route[-1], a]))
            if route[-1] == live.goal:
                break
        result["forecast"] = {
            "flow": flow[0].tolist(),
            "prob": prob.tolist(),
            "rows": rows,
            "action": int(choice.action[0]),
            "plan": plan,
            "route": route,
            "horizon": eff,
            "ms": round(dt, 2),
            "cached": cached,
        }
        return result
