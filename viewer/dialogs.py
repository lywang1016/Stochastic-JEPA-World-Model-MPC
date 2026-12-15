"""Scene builder, local scene files and help. All controls are drawn in Pygame."""

from .paint import ACTION, BG, CARD, DIM, DRAFT, EDGE, INK, MINT, ORANGE, QUIET, RED
from .panels import draw_observation
from .session import PIECES


def sheet(c, x, y, w, h, title):
    c.overlay()
    c.box((x, y, w, h), CARD, 18, "#384b64")
    c.txt(title, x + 27, y + 33, 22, INK, True)
    c.button(
        "close",
        (x + w - 63, y + 14, 40, 38),
        icon="close",
        style="flat",
        tip="Close   [Esc]",
    )
    c.path([(x, y + 65), (x + w, y + 65)], EDGE)


def field(c, app, key, x, y, w):
    focus = app.focus == key
    border = MINT if focus else "#394e66"
    c.box((x, y, w, 39), BG, 7, border)
    if focus and app.replace and app.fields[key]:
        c.box((x + 9, y + 6, 10 * len(app.fields[key]) + 6, 27), "#245857", 4)
    text = app.fields[key] + ("|" if focus and not app.replace else "")
    c.txt(text, x + 12, y + 20, 16, MINT if focus else INK, mono=True)
    c.add("field_" + key, (x, y, w, 39))


def editor(c, app):
    e = app.editor
    spec = e.value
    sheet(c, 210, 88, 1116, 752, "Build scene")
    c.txt("Initial layout", 250, 179, 16, INK, True)
    c.right("8 x 8   /   t = 0", 750, 179, 14, DIM, mono=True)
    DRAFT.draw(c, spec["walls"])
    if spec["goal"] is not None:
        c.goal(*DRAFT.center(spec["goal"]))
    for b in spec["bodies"]:
        c.body(b, DRAFT)
    if spec["robot"] is not None:
        c.robot(*DRAFT.center(spec["robot"]))
    i = DRAFT.at(c.mouse)
    if i is not None:
        ids, msg = e.check(i, app.erasing)
        tint = (
            RED
            if msg or app.erasing or e.tool == "Erase"
            else ORANGE
            if e.tool == "Obstacle"
            else MINT
        )
        for j in ids:
            if j < 0:
                continue
            x, y = DRAFT.center(j)
            c.box((x - 27, y - 27, 54, 54), None, 8, tint, 2.4)
            if e.tool == "Obstacle" and not app.erasing and not msg:
                c.arrow(x, y, e.heading, tint, 9, 2.5)
    c.button(
        "undo",
        (269, 714, 115, 36),
        "Undo",
        "reset",
        enabled=bool(e.undo),
        tip="Undo the last edit   [Ctrl+Z]",
    )
    c.button("clear", (396, 714, 120, 36), "Clear")
    c.button("copy", (528, 714, 221, 36), "Copy current layout")
    c.path([(778, 174), (778, 755)], EDGE)
    c.txt("Place an object", 805, 184, 16, INK, True)
    for k, (tool, icon) in enumerate(
        [
            ("Robot", "robot"),
            ("Goal", "flag"),
            ("Erase", "erase"),
            ("Wall", "grid"),
            ("Obstacle", "block"),
        ]
    ):
        x, y, w = (805 + k * 165, 207, 155) if k < 3 else (805 + (k - 3) * 248, 256, 237)
        name = {"Wall": "Static wall", "Obstacle": "Moving obstacle"}.get(tool, tool)
        c.button(
            "tool" + tool,
            (x, y, w, 39),
            name,
            icon,
            "active" if e.tool == tool else "normal",
        )
    c.txt("Wall shape", 805, 326, 16, INK, True)
    c.button("rotate", (1040, 309, 129, 32), "Rotate   R", "reset", "flat")
    c.button("mirror", (1176, 309, 109, 32), "Mirror   F", style="flat")
    for k, shape in enumerate(PIECES):
        active = k == e.shape
        if active:
            shape = e.piece
        w = max(i for i, _ in shape) + 1
        h = max(j for _, j in shape) + 1
        x = 805 + k * 54
        c.button(f"shape{k}", (x, 350, 48, 48), style="active" if active else "normal")
        for dx, dy in shape:
            c.box(
                (x + 24 + (dx - w / 2) * 8, 374 + (dy - h / 2) * 8, 7, 7),
                MINT if active else DIM,
                1,
            )
    c.txt("Moving obstacle", 805, 431, 16, INK, True)
    c.right(f"{len(spec['bodies'])} of 2 placed", 1287, 431, 14, DIM)
    for k, (size, label) in enumerate(
        [(0, "Single cell"), (1, "Horizontal pair"), (8, "Vertical pair")]
    ):
        c.button(
            "size" + str(size),
            (805 + k * 165, 451, 155, 38),
            label,
            style="active" if size == e.size else "normal",
        )
    c.txt("Heading", 805, 517, 15, DIM, True)
    for k in range(4):
        c.button(
            f"head{k}",
            (805 + k * 124, 539, 113, 36),
            ACTION[k],
            ACTION[k],
            "active" if e.heading == k else "normal",
        )
    c.txt("History seed", 805, 616, 15, INK, True)
    field(c, app, "history", 977, 597, 248)
    c.button(
        "newHistory",
        (1239, 597, 50, 39),
        icon="random",
        tip="Use a different legal four-step history",
    )
    for j, t in enumerate(
        [
            "Click to place. Drag to paint walls. Right-click to erase.",
            "Select a heading, then click an obstacle to redirect it.",
            "Paired cells translate together without rotating.",
            "The robot waits in the four reconstructed past frames.",
        ]
    ):
        c.txt(t, 805, 661 + 24 * j, 14, DIM, limit=491)
    c.path([(210, 769), (1326, 769)], EDGE)
    c.txt(
        e.note or "Keep all free cells connected. Place one or two obstacles.",
        240,
        805,
        14,
        ORANGE if e.note else DIM,
        limit=735,
    )
    c.button("close2", (1001, 785, 114, 40), "Cancel")
    c.button("start", (1127, 785, 169, 40), "Start planning", "play", "accent")


def manager(c, app):
    sheet(c, 350, 102, 836, 722, "Scenes")
    c.txt("Generate from seeds", 379, 197, 17, INK, True)
    c.txt("Scene seed", 379, 232, 14, DIM)
    c.txt("Future seed", 645, 232, 14, DIM)
    field(c, app, "seed", 379, 251, 244)
    field(c, app, "future", 645, 251, 244)
    c.button("bySeed", (911, 251, 245, 39), "Generate", "random", "accent")
    c.path([(379, 309), (1156, 309)], EDGE)
    c.txt("Holdout test case", 379, 339, 17, INK, True)
    c.txt("Case ID   /   0 to 4095", 379, 371, 14, DIM)
    field(c, app, "case", 379, 391, 244)
    c.button("byCase", (645, 391, 244, 39), "Open case", "folder", enabled=app.holdout)
    c.txt(
        "Try #1377 to inspect a wait." if app.holdout else "Case file unavailable.",
        913,
        411,
        14,
        DIM,
    )
    c.txt(
        "Uses the recorded obstacle trajectory. The robot replans live with the current model.",
        379,
        454,
        14,
        DIM,
    )
    c.path([(379, 478), (1156, 478)], EDGE)
    c.txt("Saved scenes", 379, 512, 17, INK, True)
    c.button("savefile", (980, 493, 176, 37), "Save current", "save")
    if not app.files:
        c.center("No saved scenes yet.", 768, 608, 17, INK, True)
        c.center(
            "Select Save current or drop a scene JSON file into this window.",
            768,
            644,
            15,
            DIM,
        )
    for j, path in enumerate(app.files[app.page * 4 : app.page * 4 + 4]):
        y = 548 + 45 * j
        c.box((379, y, 777, 40), BG, 6)
        name = path.name if path.name.isascii() else "Saved scene"
        c.txt(name, 394, y + 20, 14, INK, mono=True, limit=605)
        c.button(f"load{j}", (1046, y + 4, 105, 32), "Load", "folder", "flat")
    c.txt("Drop a JSON file here to restore any exported scene.", 379, 755, 14, DIM)
    c.txt("runs/gui/scenes/", 379, 785, 13, QUIET, mono=True)
    n = max(1, (len(app.files) + 3) // 4)
    c.button("pagePrev", (980, 744, 42, 36), icon="left", enabled=app.page > 0)
    c.center(f"{app.page + 1} / {n}", 1067, 762, 14, DIM, mono=True)
    c.button("pageNext", (1114, 744, 42, 36), icon="right", enabled=app.page + 1 < n)


def observation(c, app):
    s = app.session
    t = s.state["t"] + s.observation - 4
    sheet(c, 458, 99, 620, 730, f"Input frame   /   t = {t}")
    draw_observation(c, s.state, s.observation, 512, 187, 512)
    c.center(
        "32 x 32 grayscale     /     white robot, light obstacles, dark walls",
        768,
        723,
        14,
        DIM,
    )
    c.center("No goal, heading, object ID or future position is encoded.", 768, 750, 14, DIM)
    c.button("frameleft", (485, 775, 125, 34), "Previous", "left", enabled=s.observation > 0)
    c.center(f"{s.observation + 1} / 5", 768, 792, 14, INK, mono=True)
    c.button("frameright", (926, 775, 125, 34), "Next", "right", enabled=s.observation < 4)


def guide(c, app):
    sheet(c, 247, 98, 1042, 732, "Using the motion planner")
    c.path([(908, 189), (908, 790)], EDGE)
    lines = [
        (
            "Read the map",
            [
                "The blue line shows the path already traveled. The dashed line",
                "is the current plan. A ring marks a wait. Orange arrows are true",
                "headings for display only. Fixed cases omit unknown headings.",
            ],
        ),
        (
            "Check a forecast",
            [
                "Select H+3, pin the forecast and take three steps. The white",
                "outlines show the realized occupancy. Brier sums squared errors",
                "over all 64 cells. One outcome cannot establish calibration.",
                "The blue dot marks the planned position for the selected step.",
                "Hover for exact values. Values below 0.5% have no label.",
                "Motion shows the most likely incoming move given occupancy.",
            ],
        ),
        (
            "How MPC chooses an action",
            [
                "Vertex is the next-step probability of occupying the destination.",
                "Swap is the probability of an obstacle traversing the edge in",
                "reverse. These events can overlap. The risk cost is a proxy.",
                "Step cost = 1 + weight x min(1, vertex + swap).",
                "Total includes the best continuation and the remaining static",
                "distance to the goal. Only the first action is executed.",
            ],
        ),
    ]
    y = 197
    for heading, body in lines:
        c.txt(heading, 279, y, 17, MINT, True)
        y += 31
        for line in body:
            c.txt(line, 279, y, 15, INK, limit=607)
            y += 25
        y += 20
    c.txt("Keyboard shortcuts", 936, 197, 17, MINT, True)
    rows = [
        ("Space", "Play or pause"),
        ("N / Right", "Step forward"),
        ("Left", "Step backward"),
        ("R", "Restart scene"),
        ("G", "Random scene"),
        ("V", "Resample future"),
        ("E", "Build scene"),
        ("O", "Open scenes"),
        ("L", "Save scene"),
        ("S", "Save PNG"),
        ("P", "Pin or release"),
        ("[   ]", "Previous or next frame"),
        ("1-9 / 0", "Set H1 to H10"),
        ("T / B", "Path or distances"),
        ("M", "Motion or numbers"),
        (",   .", "Slower or faster"),
        ("F11", "Full screen"),
        ("Esc", "Close dialog or exit"),
    ]
    for k, (key, desc) in enumerate(rows):
        y = 237 + 30 * k
        c.box((936, y - 12, 102, 24), "#202f43", 5)
        c.center(key, 987, y, 13, INK, True, True)
        c.txt(desc, 1051, y, 14, DIM, limit=220)


def render(c, app):
    if app.modal == "editor":
        editor(c, app)
    elif app.modal == "scenes":
        manager(c, app)
    elif app.modal == "input":
        observation(c, app)
    elif app.modal == "help":
        guide(c, app)
