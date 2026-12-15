"""Live view, time-indexed probabilities and MPC controls."""

import itertools
import math

import pygame as pg

from .paint import (
    ACTION,
    BLUE,
    CARD,
    DARK,
    DIM,
    EDGE,
    HEAT,
    INK,
    MINT,
    ORANGE,
    QUIET,
    RED,
    SOFT,
    TOP,
    WALL,
    WHITE,
    WORLD,
    W,
    heat,
    pct,
    ramp,
)
from .session import occupied

SLIDERS = {"horizon": (1246, 627, 182, 28), "weight": (1246, 661, 182, 28)}
SPEED = (0.5, 1, 2, 4)


def logo(c, x, y):
    c.box((x, y, 36, 36), MINT, 10)
    c.path(
        [
            (x + 9, y + 25),
            (x + 9, y + 15),
            (x + 17, y + 15),
            (x + 17, y + 9),
            (x + 26, y + 9),
        ],
        DARK,
        2.5,
    )
    c.path([(x + 22, y + 5), (x + 26, y + 9), (x + 22, y + 13)], DARK, 2.5)
    c.dot(x + 9, y + 25, 3, DARK)
    c.box((x + 18, y + 18, 9, 9), DARK, 2)


def status(st):
    if st["hit"]:
        return ("", "Vertex collision", "Edge swap", "Vertex + swap")[st["hit"]]
    return {"goal": "Goal reached", "timeout": "Time limit", "active": "Paused"}[st["status"]]


def header(c, app):
    s = app.session
    st = s.state
    info = app.engine.info
    spec = s.q["spec"]
    c.box((0, 0, W, 68), TOP)
    c.path([(0, 67), (W, 67)], EDGE)
    logo(c, 28, 16)
    c.txt("JEPA", 77, 34, 23, INK, True)
    c.path([(149, 23), (149, 45)], "#3b4e67")
    c.txt("Motion planner", 165, 34, 20, INK, True)
    c.badge(354, 34, "8x8", DIM, "#233149")
    learned = info["mode"] == "D"
    label = (
        ("K1   /   H10   /   " + info["device"].replace("NVIDIA GeForce ", ""))
        if learned
        else "Physics E   /   JEPA not loaded"
    )
    c.dot(440, 34, 4, MINT if learned else ORANGE)
    c.txt(label, 454, 34, 14, DIM if learned else ORANGE, limit=375)
    c.button("random", (889, 15, 144, 38), "Random", "random", tip="Generate a new map   [G]")
    c.button(
        "edit",
        (1043, 15, 156, 38),
        "Build scene",
        "edit",
        "active",
        tip="Open the scene editor   [E]",
    )
    c.button(
        "scenes",
        (1209, 15, 126, 38),
        "Scenes",
        "folder",
        tip="Seeds, fixed cases and saved files   [O]",
    )
    c.button(
        "save",
        (1345, 15, 94, 38),
        "Save",
        "save",
        tip="Save scene and executed actions   [L]",
    )
    c.button(
        "help",
        (1450, 15, 58, 38),
        icon="help",
        tip="Quick guide and keyboard shortcuts   [F1]",
    )
    c.button(
        "play",
        (28, 85, 113, 37),
        "Pause" if app.playing else "Play",
        "pause" if app.playing else "play",
        "accent",
        s.live,
        tip="Toggle playback   [Space]",
    )
    c.button(
        "next",
        (149, 85, 99, 37),
        "Step",
        "step",
        enabled=s.live,
        tip="Execute the next action   [N]",
    )
    c.button(
        "back",
        (256, 85, 42, 37),
        icon="back",
        enabled=bool(st["t"]),
        tip="Undo one step   [Left]",
    )
    c.button(
        "reset",
        (306, 85, 42, 37),
        icon="reset",
        enabled=bool(st["t"]),
        tip="Restart with the same future   [R]",
    )
    c.button(
        "speed",
        (356, 85, 74, 37),
        f"{SPEED[app.speed]:g}x",
        tip="Change playback speed   [, / .]",
    )
    c.txt(f"t = {st['t']:02d}", 469, 103, 16, INK, True, mono=True)
    for i in range(32):
        c.box((548 + i * 10, 101, 7, 5), MINT if i < st["t"] else "#2c3b4e", 2)
    c.txt("32", 881, 103, 14, DIM, mono=True)
    label = {"custom": "Custom", "case": "Test case", "random": "Random"}[spec["kind"]]
    c.right(label + "  #" + str(spec.get("id", spec.get("seed"))), 1283, 103, 15, DIM)
    c.button(
        "branch",
        (1304, 85, 204, 37),
        "Resample future",
        "branch",
        "flat",
        spec["kind"] != "case",
        "Keep the initial five frames and draw new future actions   [V]",
    )


def world(c, app):
    s = app.session
    st = s.state
    now = st["frames"][-1]
    f = st["forecast"]
    c.icon("grid", 57, 166)
    c.txt("Live world", 78, 166, 18, INK, True)
    tag = ("Playing" if app.playing else "Ready" if not st["t"] else "Paused") if f else status(st)
    color = RED if st["hit"] or st["status"] == "timeout" else MINT if app.playing or not f else DIM
    c.badge(
        200,
        166,
        tag,
        color,
        SOFT if color == MINT else "#432932" if color == RED else "#243244",
    )
    c.button(
        "path",
        (359, 151, 70, 31),
        "Path",
        style="active" if app.show_path else "flat",
        tip="Show the route and executed trail   [T]",
    )
    c.button(
        "dist",
        (435, 151, 97, 31),
        "Distance",
        style="active" if app.dist else "flat",
        tip="Static shortest distance to goal   [B]",
    )
    WORLD.draw(c, st["walls"], dist=st["dist"] if app.dist else None)
    if app.show_path:
        trail = [WORLD.center(i) for i in st["path"]]
        if len(trail) > 1:
            c.path(trail, "#588cca", 3)
            for a, b in trail:
                c.dot(a, b, 3.5, BLUE)
        if f:
            path = [WORLD.center(i) for i in f["route"]]
            for k, ((x, y), (u, v)) in enumerate(itertools.pairwise(path)):
                if (u, v) == (x, y):
                    c.dot(x, y, 25, None, MINT, 2)
                    continue
                for n in range(5):
                    c.path(
                        [
                            (x + (u - x) * t, y + (v - y) * t)
                            for t in (n * 0.2 + 0.02, n * 0.2 + 0.124)
                        ],
                        MINT,
                        2.6,
                    )
                c.dot(u, v, 4.5, SOFT, MINT, 2)
                if k == 0:
                    c.arrow(
                        x * 0.36 + u * 0.64,
                        y * 0.36 + v * 0.64,
                        f["action"],
                        MINT,
                        8,
                        2.8,
                    )
    c.goal(*WORLD.center(st["goal"]))
    for b in now["bodies"]:
        c.body(b, WORLD)
    c.robot(*WORLD.center(now["robot"]), bool(st["hit"]))
    if st["goal"] in occupied(now) or now["robot"] == st["goal"]:
        c.dot(*WORLD.center(st["goal"]), 25, None, MINT, 2.6)
    if f:
        for i, row in enumerate(f["rows"]):
            if row and pg.Rect(1120, 338 + i * 34, 368, 32).collidepoint(c.mouse):
                x, y = WORLD.center(row["v"])
                c.box((x - 24, y - 24, 48, 48), None, 7, WHITE, 2)
    c.icon("robot", 97, 660)
    c.txt("Robot", 112, 660, 13, DIM)
    c.icon("flag", 188, 660, MINT)
    c.txt("Goal", 202, 660, 13, DIM)
    c.icon("block", 269, 660)
    c.txt("Obstacle", 284, 660, 13, DIM)
    for j in range(3):
        c.box((389 + j * 8, 659, 5, 2), MINT, 1)
    c.txt("Plan", 420, 660, 13, DIM)
    e = st["event"] or {}
    note = f"Goal distance  {st['dist'][now['robot']]}"
    if not f:
        note = status(st)
    elif e.get("stopped"):
        note = "Conflict resolved by stopping"
    elif e.get("peer"):
        note = "Obstacle contact"
    elif e.get("wall"):
        note = "Wall contact"
    count = len(now["bodies"])
    c.center(
        f"{count} obstacle{'s' if count != 1 else ''}   /   {len(occupied(now))} occupied   /   {note}",
        288,
        683,
        13,
        QUIET,
    )


def forecast(c, app):
    s = app.session
    ref = s.reference
    f = ref["forecast"]
    p = f["prob"][s.h - 1]
    verified = s.verification(s.h)
    hover = HEAT.at(c.mouse)
    c.icon("layers", 594, 166)
    c.txt("Occupancy", 614, 166, 18, INK, True)
    c.badge(743, 166, f"H+{s.h}")
    c.button(
        "motion",
        (837, 151, 94, 31),
        "Numbers" if app.motion else "Motion",
        style="active" if app.motion else "flat",
        tip="Toggle incoming motion and occupancy   [M]",
    )
    c.button(
        "pin",
        (937, 151, 131, 31),
        "Pinned" if s.pin else "Pin forecast",
        "pin",
        "active" if s.pin else "flat",
        bool(s.pin) or s.live,
        "Freeze this forecast while MPC continues replanning   [P]",
    )
    HEAT.draw(c, ref["walls"], p)
    for i, v in enumerate(p):
        if i in ref["walls"]:
            continue
        x, y = HEAT.center(i)
        ink = DARK if v > 0.095 else WHITE
        if v >= 0.005:
            if app.motion:
                vals = f["flow"][s.h - 1][i]
                a = vals.index(max(vals))
                if a == 4:
                    c.dot(x, y, 4, ink)
                else:
                    c.arrow(x, y, a, ink, 10, 2.6)
            else:
                label = f"{v:.0%}" if v >= 0.0995 else f"{v:.1%}"
                c.center(label, x, y, 16 if len(label) < 4 else 14, ink, True, True)
        if verified and i in verified[0]:
            c.box((x - 24, y - 24, 48, 48), None, 6, WHITE, 3)
        if s.h < len(f["route"]) and i == f["route"][s.h]:
            c.dot(x - 17, y - 17, 6, "#122f51", BLUE, 2.6)
        if hover == i:
            c.box((x - 25, y - 25, 50, 50), None, 6, WHITE, 1.5)
    for j in range(216):
        c.box((615 + 2 * j, 649, 2, 6), ramp(j / 215))
    for v in (0, 1, 5, 10, 25, 50, 100):
        x = 615 + 432 * math.sqrt(v / 100)
        c.center(f"{v}%", x, 665, 12, DIM, mono=True)
    suffix = f"Expected occupancy  {sum(p):.2f} cells"
    if verified:
        suffix = f"White outline = observed   /   Brier {verified[1]:.3f}"
    elif not s.live:
        suffix = "No observation after episode end"
    elif s.pin:
        suffix = f"{ref['t'] + s.h - s.state['t']} steps to observation"
    c.center(
        f"t = {ref['t']} to {ref['t'] + s.h}    /    {suffix}",
        824,
        684,
        13,
        MINT if verified else DIM,
    )


def tooltip(c, app):
    s = app.session
    i = HEAT.at(c.mouse)
    if i is None:
        return
    x, y = c.mouse
    x += 19
    y = min(666, y + 15)
    f = s.reference["forecast"]
    p = f["prob"][s.h - 1][i]
    label = "Wall" if i in s.state["walls"] else "Cell"
    show = p > 1e-8 and label == "Cell"
    c.box((x, y, 225, 213 if show else 48), "#0c1420", 10, "#40546d")
    c.txt(f"{label} ({i % 8}, {i // 8})", x + 14, y + 24, 15, INK, True)
    c.right(f"{p:.3%}", x + 211, y + 24, 15, MINT, True, True)
    if not show:
        return
    c.txt("Motion given occupancy", x + 14, y + 51, 13, DIM)
    for j, v in enumerate(f["flow"][s.h - 1][i]):
        cy = y + 82 + j * 28
        c.txt(ACTION[j] if j < 4 else "Still", x + 14, cy, 14, INK)
        c.box((x + 71, cy - 2, 67, 4), EDGE, 2)
        if v / p > 0.01:
            c.box((x + 71, cy - 2, 67 * v / p, 4), MINT, 2)
        c.right(pct(v / p), x + 211, cy, 13, DIM, mono=True)


def decision(c, app):
    s = app.session
    st = s.state
    live = s.live
    f = s.last["forecast"]
    a = f["action"]
    c.icon("fork", 1130, 166)
    c.txt("MPC decision", 1151, 166, 18, INK, True)
    latency = "Cached" if f["cached"] else f"{f['ms']:.1f} ms"
    c.right(latency if live else "Finished", 1486, 166, 14, DIM, mono=True)
    c.path([(1100, 192), (1508, 192)], EDGE)
    c.box((1121, 207, 49, 49), SOFT if not st["hit"] else "#482932", 12)
    if live:
        c.arrow(1145, 231, a, MINT, 12, 3)
    elif st["status"] == "goal":
        c.icon("check", 1145, 231, MINT)
    else:
        c.icon("close", 1145, 231, RED)
    c.txt("Next action" if live else "Episode over", 1184, 216, 13, DIM)
    c.txt(ACTION[a] if live else status(st), 1184, 241, 21 if live else 18, INK, True)
    c.right("Total cost" if live else "Steps", 1485, 216, 13, DIM)
    c.right(
        f"{f['rows'][a]['cost']:.3f}" if live else str(st["t"]),
        1485,
        242,
        22,
        INK,
        True,
        True,
    )
    c.txt("First action costs" if live else "Previous decision", 1122, 284, 15, INK, True)
    c.button("about", (1374, 270, 119, 29), "Cost guide", "info", "flat", size=13)
    for text, x in zip(["Action", "Vertex", "Swap", "Total"], [1132, 1304, 1382, 1478]):
        if text == "Action":
            c.txt(text, x, 318, 13, DIM)
        else:
            c.right(text, x, 318, 13, DIM)
    for j, row in enumerate(f["rows"]):
        x, y = 1120, 338 + j * 34
        if a == j:
            c.box((x, y, 368, 32), SOFT, 7)
        elif row and pg.Rect(x, y, 368, 32).collidepoint(c.mouse):
            c.box((x, y, 368, 32), "#202f42", 6)
        color = MINT if a == j else DIM if row else QUIET
        c.arrow(1140, y + 16, j, color, 6.5)
        c.txt(ACTION[j], 1157, y + 16, 14, color, a == j)
        if row:
            for field, tx in [("vertex", 1304), ("swap", 1382)]:
                v = row[field]
                c.right(
                    pct(v),
                    tx,
                    y + 16,
                    14,
                    ORANGE if v >= 0.1 and j != a else color,
                    a == j,
                    True,
                )
            c.right(
                f"{row['cost']:.3f}",
                1478,
                y + 16,
                14,
                MINT if j == a else INK,
                a == j,
                True,
            )
        else:
            for tx in [1304, 1382]:
                c.right("-", tx, y + 16, 14, QUIET)
            c.right("Blocked", 1478, y + 16, 13, QUIET)
    c.txt("Current plan" if live else "Executed actions", 1122, 532, 15, INK, True)
    moves = f["plan"] if live else s.q["moves"][-10:]
    expected = f["route"][-1] == st["goal"]
    label = (
        (
            f"Goal in {len(moves)} step" + ("s" if len(moves) != 1 else "")
            if expected
            else f"H{f['horizon']}   /   Execute first"
        )
        if live
        else "Last 10 or fewer"
    )
    c.right(label, 1485, 532, 13, DIM)
    for j, act in enumerate(moves):
        x = 1122 + j * 36.6
        is_h = live and not s.pin and s.h == j + 1
        c.box(
            (x, 554, 32, 32),
            SOFT if live and j == 0 else "#1e2b3d",
            7,
            "#6b91b3" if is_h else None,
        )
        c.arrow(x + 16, 570, act, MINT if not j and live else DIM, 7)
        if live:
            c.add(
                f"plan{j}",
                (x, 554, 32, 32),
                f"H+{j + 1}   /   {ACTION[act]}    Show this step in the current forecast",
            )
    c.path([(1121, 603), (1486, 603)], EDGE)
    for key, (x, y, w, h) in SLIDERS.items():
        value = app.drag_value if app.drag == key else s.q[key]
        v = (value - 1) / 9 if key == "horizon" else value / 100
        offset = round(w * v)
        c.txt("Horizon" if key == "horizon" else "Risk weight", 1122, y + h / 2, 14, DIM)
        c.box((x, y + 12, w, 4), "#35475e", 2)
        if offset:
            c.box((x, y + 12, offset, 4), MINT if live else QUIET, 2)
        c.dot(x + offset, y + 14, 8, "#def9f6" if live else QUIET, "#32635e", 2)
        c.right(
            ("H" if key == "horizon" else "") + str(value),
            1485,
            y + h / 2,
            15,
            INK,
            True,
            True,
        )
        if live:
            c.add(key, (x - 8, y, w + 16, h))


def strip(c, app):
    s = app.session
    c.box((28, 713, 1480, 174), CARD, 15, EDGE)
    for k, x, label, active in (
        ("future", 50, "Forecast", not s.history),
        ("past", 174, "Input history", s.history),
    ):
        c.txt(label, x, 738, 16, INK if active else DIM, True)
        c.add(k, (x - 4, 719, 118, 35))
        if active:
            c.box((x, 753, 99 if k == "future" else 111, 2), MINT, 1)
    if s.history:
        msg = "Five grayscale frames    /    Select one to enlarge"
    elif s.pin:
        msg = f"Pinned at t = {s.pin['t']}    /    White outlines show observations"
    elif not s.live:
        msg = "Final forecast before the episode ended"
    else:
        msg = "Select a step to inspect the probability map"
    c.txt(msg, 335, 738, 14, DIM)
    cur = s.observation if s.history else s.h - 1
    count = 5 if s.history else 10
    for d, key, x in [(-1, "left", 1418), (1, "right", 1459)]:
        c.button(
            "frame" + key,
            (x, 723, 36, 30),
            icon=key,
            style="flat",
            enabled=0 <= cur + d < count,
        )
    for j in range(count):
        w = 1450 // count
        x, y = 48 + w * j, 763
        r = (x, y, w - 9, 111)
        active = j == cur
        hover = pg.Rect(r).collidepoint(c.mouse)
        c.box(
            r,
            SOFT if active else "#1c2e41" if hover else "#101925",
            9,
            MINT if active else "#546e87" if hover else EDGE,
            1.5 if active else 1,
        )
        c.add(f"thumb{j}", r)
        mid = x + (w - 9) / 2
        if s.history:
            draw_observation(c, s.state, j, mid - 40, y + 6, 80)
            text = f"t = {s.state['t'] + j - 4}"
        else:
            p = s.reference["forecast"]["prob"][j]
            actual = s.verification(j + 1)
            for i in range(64):
                a, b = mid - 40 + (i % 8) * 10, y + 6 + (i // 8) * 10
                c.box(
                    (a, b, 9, 9),
                    WALL if i in s.state["walls"] else heat(p[i]),
                    0,
                    WHITE if actual and i in actual[0] else None,
                )
            text = f"H+{j + 1}"
        c.center(text, mid, y + 98, 13, MINT if active else DIM, True, True)
    spec = s.q["spec"]
    info = app.engine.info
    mode = (
        f"JEPA   /   Step {info['step']:,}   /   {info['precision'].upper()}"
        if info["mode"] == "D"
        else "Physics E   /   CPU reference"
    )
    rng = "Fixed trajectory" if spec["kind"] == "case" else f"Future seed  {s.q['branch']}"
    c.txt(mode + "     /     " + rng, 30, 907, 13, DIM)
    c.right(
        "Space   Play / Pause       Left / Right   Step       R   Reset       P   Pin       F1   Help",
        1505,
        907,
        13,
        DIM,
    )


def draw_observation(c, st, j, x, y, size):
    frame = st["frames"][j]
    occ = occupied(frame)
    step = size / 8
    for i in range(64):
        u = x + (i % 8) * step
        v = y + (i // 8) * step
        fill = "#555555" if i in st["walls"] else "#aaaaaa" if i in occ else "#000000"
        c.box((u, v, step, step), fill)
        if frame["robot"] == i:
            c.box((u, v, step * 0.75, step * 0.75), WHITE)


def dashboard(c, app):
    header(c, app)
    for x, w in [(28, 520), (564, 520), (1100, 408)]:
        c.box((x, 138, w, 560), CARD, 15, EDGE)
    world(c, app)
    forecast(c, app)
    decision(c, app)
    strip(c, app)
