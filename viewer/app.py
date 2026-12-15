"""SDL event loop. The only worker runs inference, never Pygame calls."""

import traceback
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import monotonic

import pygame as pg

from mpc import scenes

from . import dialogs, panels
from .paint import (
    BG,
    CARD,
    DIM,
    DRAFT,
    EDGE,
    HEAT,
    INK,
    MINT,
    ORANGE,
    RED,
    Canvas,
    H,
    W,
    font,
)
from .session import (
    Editor,
    Session,
    file_name,
    infer,
    new_request,
    read_scene,
    save_scene,
    seed,
)
from .simulator import MAX_SEED

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "runs" / "gui"


def safe_message(exc):
    if isinstance(exc, FileNotFoundError):
        return "Required file missing. Check the file path in the terminal."
    if isinstance(exc, OSError):
        return "File operation failed. Check the path and permissions."
    message = str(exc).splitlines()[0] if str(exc) else "Could not complete this operation."
    if not message.isascii():
        return "Could not complete this operation. See the terminal for details."
    return message


def scene_label(info):
    return tuple(info.get(k) for k in ("mode", "sha256", "precision"))


class App:
    def __init__(self, engine_factory, initial, width=0, height=0, output=OUT):
        pg.display.init()
        pg.font.init()
        pg.display.set_caption("JEPA  |  K1 H10  |  Motion planner")
        desk = pg.display.get_desktop_sizes()[0]
        factor = min(1, (desk[0] - 48) / W, (desk[1] - 108) / H)
        self.window_size = (width or round(W * factor), height or round(H * factor))
        self.fullscreen = False
        self.window = pg.display.set_mode(self.window_size, pg.RESIZABLE)
        self.canvas = Canvas()
        panels.logo(self.canvas, 0, 0)
        pg.display.set_icon(self.canvas.surface.subsurface((0, 0, 72, 72)).copy())
        self.mouse = (-1, -1)
        self.session = Session()
        self.engine = None
        self.initial = initial
        self.out = Path(output)
        self.holdout = scenes.FRESH.is_file()
        self.worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="jepa")
        self.job = self.worker.submit(engine_factory)
        self.operation = "boot"
        self.job_start = monotonic()
        self.job_drawn = False
        self.pending = None
        self.import_info = None
        self.exit = False
        self.fatal = ""
        self.dirty = True
        self.clock = pg.time.Clock()
        self.playing = False
        self.next_time = 0
        self.speed = 1
        self.show_path = True
        self.dist = False
        self.motion = False
        self.modal = None
        self.drag = None
        self.drag_value = None
        self.painting = False
        self.erasing = False
        self.last_cell = None
        self.focus = None
        self.fields = {}
        self.replace = False
        self.page = 0
        self.files = []
        self.editor = None
        self.notification = ""
        self.until = 0
        self.warn = False
        self.hover_since = monotonic()
        self.tipped = False
        self.shot = False
        self.last_saved = None

    def notify(self, text, warn=False):
        self.notification = text
        self.until = monotonic() + (5 if warn else 3)
        self.warn = warn
        self.dirty = True

    def report(self, exc):
        self.playing = False
        text = safe_message(exc)
        if self.session.q is None:
            self.fatal = text
        elif self.modal == "editor":
            self.editor.note = text
        else:
            self.notify(text, True)
        self.dirty = True

    def submit(self, q, op, source=None):
        if self.job is not None:
            return
        if op != "step":
            self.playing = False
        self.pending = q
        self.operation = op
        self.import_info = source
        self.job = self.worker.submit(infer, self.engine, q, op == "import")
        self.job_start = monotonic()
        self.job_drawn = False
        self.notification = ""
        self.dirty = True

    def poll(self):
        now = monotonic()
        if self.job is not None:
            if self.job.done():
                task, self.job = self.job, None
                try:
                    result = task.result()
                    if self.operation == "boot":
                        self.engine = result
                        if isinstance(self.initial, Path):
                            q, source = read_scene(self.initial)
                            self.submit(q, "import", source)
                        else:
                            self.submit(self.initial, "new")
                    else:
                        self.session.commit(self.pending, self.operation, *result)
                        self.modal = None
                        self.focus = None
                        self.painting = self.erasing = False
                        if self.import_info and scene_label(self.import_info) != scene_label(
                            self.engine.info
                        ):
                            self.notify(
                                "Trace restored. The active checkpoint, model or precision differs from the saved run.",
                                True,
                            )
                        if not self.session.live:
                            self.playing = False
                        self.next_time = self.job_start + 1 / panels.SPEED[self.speed]
                except Exception as exc:  # noqa: BLE001 - errors are shown without invalidating the last good scene
                    if self.session.q is None or not isinstance(exc, ValueError):
                        traceback.print_exc()
                    self.report(exc)
                self.dirty = True
            elif now - self.job_start > 0.25 and not self.job_drawn:
                self.job_drawn = True
                self.dirty = True
        if self.playing and self.job is None and now >= self.next_time:
            self.advance()
        if self.notification and now >= self.until:
            self.notification = ""
            self.dirty = True
        if not self.tipped and now - self.hover_since > 0.48:
            self.tipped = True
            if self.canvas.hit(self.mouse) in self.canvas.tips:
                self.dirty = True

    def advance(self):
        s = self.session
        if not s.live or self.job is not None:
            return
        a = s.state["forecast"]["action"]
        self.submit({**s.q, "moves": [*s.q["moves"], a]}, "step")

    def open(self, name):
        self.playing = False
        self.focus = None
        self.modal = name
        self.drag = None
        self.painting = self.erasing = False
        self.notification = ""
        self.dirty = True
        q = self.session.q
        spec = q["spec"]
        if name == "editor":
            self.editor = Editor(self.session)
            value = spec["seed"] if spec["kind"] == "custom" and not q["moves"] else seed()
            self.fields = {"history": str(value)}
        if name == "scenes":
            self.fields = {
                "seed": str(spec.get("seed", 1377)),
                "future": str(q["branch"]),
                "case": str(spec.get("id", 1377)),
            }
            self.page = 0
            self.refresh_files()

    def refresh_files(self):
        self.files = sorted(
            (self.out / "scenes").glob("*.json"),
            key=lambda p: p.stat().st_mtime_ns,
            reverse=True,
        )

    def save(self):
        self.playing = False
        path = save_scene(self.out, self.session.q, self.engine.info)
        self.last_saved = path
        print("Saved scene", path, flush=True)
        if self.modal == "scenes":
            self.refresh_files()
            self.page = 0
        self.notify("Scene saved   /   " + path.name)

    def load(self, path):
        q, info = read_scene(path)
        self.submit(q, "import", info)

    def number(self, key):
        value = self.fields[key]
        bound = 4095 if key == "case" else MAX_SEED
        if not value.isdigit() or not 0 <= int(value) <= bound:
            label = "Case ID" if key == "case" else "Seed"
            raise ValueError(f"{label} must be an integer from 0 to {bound}.")
        return int(value)

    def choose_field(self, name):
        self.focus = name
        self.replace = True
        self.dirty = True

    def select_frame(self, delta):
        s = self.session
        if s.history:
            s.observation = max(0, min(4, s.observation + delta))
        else:
            s.h = max(1, min(10, s.h + delta))

    def editor_click(self, k):
        e = self.editor
        e.note = ""
        if k == "clear":
            e.clear()
        elif k == "copy":
            e.clear(True)
        elif k == "undo":
            e.restore()
        elif k == "newHistory":
            self.fields["history"] = str(seed())
        elif k == "mirror":
            e.transform(True)
        elif k == "rotate":
            e.transform()
        elif k.startswith("tool"):
            e.tool = k[4:]
        elif k.startswith("shape"):
            e.select_shape(int(k[5:]))
        elif k.startswith("head"):
            e.heading = int(k[4:])
            e.tool = "Obstacle"
        elif k.startswith("size"):
            e.size = int(k[4:])
            e.tool = "Obstacle"
        elif k == "start":
            spec = e.export(self.number("history"))
            self.submit(new_request(spec, seed(), self.session.q), "new")

    def manager_click(self, k):
        q = self.session.q
        if k == "savefile":
            self.save()
        elif k == "pagePrev":
            self.page = max(0, self.page - 1)
        elif k == "pageNext":
            self.page += 1
        elif k == "byCase" and self.holdout:
            self.submit(new_request({"kind": "case", "id": self.number("case")}, 0, q), "new")
        elif k == "bySeed":
            self.submit(
                new_request(
                    {"kind": "random", "seed": self.number("seed")},
                    self.number("future"),
                    q,
                ),
                "new",
            )
        elif k.startswith("load"):
            self.load(self.files[self.page * 4 + int(k[4:])])

    def click(self, k):
        self.dirty = True
        if k and k.startswith("field_"):
            self.choose_field(k[6:])
            return
        self.focus = None
        if not k:
            return
        if k in ("close", "close2"):
            self.open(None)
            return
        if k in ("frameleft", "frameright"):
            self.select_frame(-1 if k == "frameleft" else 1)
            return
        if self.modal == "editor":
            self.editor_click(k)
            return
        if self.modal == "scenes":
            self.manager_click(k)
            return
        if self.modal:
            return
        s = self.session
        q = s.q
        if k == "play" and s.live:
            self.playing = not self.playing
            self.next_time = monotonic()
        elif k == "next":
            self.playing = False
            self.advance()
        elif k in ("back", "reset") and q["moves"]:
            self.submit({**q, "moves": q["moves"][:-1] if k == "back" else []}, k)
        elif k == "random":
            self.submit(new_request({"kind": "random", "seed": seed()}, seed(), q), "new")
        elif k == "branch" and q["spec"]["kind"] != "case":
            self.submit({**q, "moves": [], "branch": seed()}, "branch")
        elif k == "speed":
            self.speed = (self.speed + 1) % len(panels.SPEED)
        elif k == "edit":
            self.open("editor")
        elif k == "scenes":
            self.open("scenes")
        elif k == "save":
            self.save()
        elif k in ("help", "about"):
            self.open("help")
        elif k == "dist":
            self.dist = not self.dist
        elif k == "path":
            self.show_path = not self.show_path
        elif k == "motion":
            self.motion = not self.motion
        elif k == "pin":
            s.toggle_pin()
        elif k in ("future", "past"):
            s.history = k == "past"
        elif k.startswith("thumb"):
            j = int(k[5:])
            if s.history:
                s.observation = j
                self.open("input")
            else:
                s.h = j + 1
        elif k.startswith("plan"):
            s.pin = None
            s.history = False
            s.h = int(k[4:]) + 1
        elif k in panels.SLIDERS and s.live:
            self.playing = False
            self.drag = k
            self.slide(self.mouse[0])

    def slide(self, x):
        a, _, width, _ = panels.SLIDERS[self.drag]
        pos = min(1, max(0, (x - a) / width))
        self.drag_value = 1 + round(pos * 9) if self.drag == "horizon" else round(pos * 100)

    def paint(self, i):
        if i is None or i == self.last_cell:
            return
        e = self.editor
        if self.last_cell is not None and (self.erasing or e.tool in ("Erase", "Wall")):
            if not self.erasing and e.tool == "Wall" and e.shape != 0:
                return
            # Fill skipped grid cells in a fast brush stroke.
            x, y = self.last_cell % 8, self.last_cell // 8
            dx, dy = i % 8 - x, i // 8 - y
            n = max(abs(dx), abs(dy))
            for k in range(1, n):
                e.check(
                    round(x + dx * k / n) + 8 * round(y + dy * k / n),
                    self.erasing,
                    True,
                )
        self.last_cell = i
        _, e.note = e.check(i, self.erasing, True)

    def key(self, event):
        key = event.key
        if key == pg.K_F11:
            self.fullscreen = not self.fullscreen
            if self.fullscreen:
                self.window_size = self.window.get_size()
                self.window = pg.display.set_mode((0, 0), pg.FULLSCREEN)
            else:
                self.window = pg.display.set_mode(self.window_size, pg.RESIZABLE)
            self.dirty = True
            return
        if key == pg.K_ESCAPE:
            if self.modal and self.job is None:
                self.open(None)
            elif not self.modal:
                self.exit = True
            return
        if self.job or not self.session.q:
            if key == pg.K_SPACE:
                self.playing = False
            return
        if self.drag:
            return
        self.dirty = True
        if key == pg.K_s and not self.focus:
            self.shot = True
            self.notification = ""
            return
        if self.focus:
            if self.modal == "editor" and key in (pg.K_r, pg.K_f):
                self.click("rotate" if key == pg.K_r else "mirror")
                return
            if key in (pg.K_RETURN, pg.K_KP_ENTER):
                self.click(
                    "start"
                    if self.modal == "editor"
                    else "byCase"
                    if self.focus == "case"
                    else "bySeed"
                )
            elif key == pg.K_TAB:
                fields = list(self.fields)
                self.choose_field(fields[(fields.index(self.focus) + 1) % len(fields)])
            elif key == pg.K_a and event.mod & pg.KMOD_CTRL:
                self.replace = True
            elif key in (pg.K_BACKSPACE, pg.K_DELETE):
                self.fields[self.focus] = (
                    "" if self.replace or key == pg.K_DELETE else self.fields[self.focus][:-1]
                )
                self.replace = False
            elif event.unicode in "0123456789" and event.unicode:
                prev = "" if self.replace else self.fields[self.focus]
                self.fields[self.focus] = (prev + event.unicode)[:10]
                self.replace = False
            return
        if self.modal == "editor":
            if key == pg.K_r:
                self.click("rotate")
            elif key == pg.K_f:
                self.click("mirror")
            elif key == pg.K_z and event.mod & pg.KMOD_CTRL:
                self.click("undo")
            elif key == pg.K_RETURN:
                self.click("start")
            return
        if self.modal == "input":
            if key in (pg.K_LEFT, pg.K_LEFTBRACKET):
                self.select_frame(-1)
            elif key in (pg.K_RIGHT, pg.K_RIGHTBRACKET):
                self.select_frame(1)
            return
        if self.modal:
            return
        keys = {
            pg.K_SPACE: "play",
            pg.K_n: "next",
            pg.K_RIGHT: "next",
            pg.K_LEFT: "back",
            pg.K_r: "reset",
            pg.K_g: "random",
            pg.K_v: "branch",
            pg.K_b: "dist",
            pg.K_t: "path",
            pg.K_m: "motion",
            pg.K_p: "pin",
            pg.K_e: "edit",
            pg.K_l: "save",
            pg.K_o: "scenes",
            pg.K_F1: "help",
            pg.K_LEFTBRACKET: "frameleft",
            pg.K_RIGHTBRACKET: "frameright",
        }
        if key in keys:
            self.click(keys[key])
        elif key == pg.K_COMMA:
            self.speed = max(0, self.speed - 1)
        elif key == pg.K_PERIOD:
            self.speed = min(3, self.speed + 1)
        elif pg.K_0 <= key <= pg.K_9 and self.session.live:
            self.submit({**self.session.q, "horizon": key - pg.K_0 or 10}, "adjust")

    def viewport(self):
        w, h = self.window.get_size()
        scale = min(w / W, h / H)
        r = pg.Rect(0, 0, max(1, round(W * scale)), max(1, round(H * scale)))
        r.center = w // 2, h // 2
        return r

    def logical(self, pos):
        r = self.viewport()
        return (pos[0] - r.x) * W // r.w, (pos[1] - r.y) * H // r.h

    def event(self, event):
        if event.type == pg.QUIT:
            self.exit = True
            return
        if event.type in (
            pg.WINDOWRESIZED,
            pg.WINDOWEXPOSED,
            pg.WINDOWRESTORED,
            pg.VIDEORESIZE,
        ):
            self.dirty = True
            return
        if event.type == pg.WINDOWFOCUSLOST:
            self.playing = False
            self.drag = None
            self.painting = self.erasing = False
            self.dirty = True
            return
        if event.type == pg.KEYDOWN:
            self.key(event)
            return
        if event.type == pg.DROPFILE and not self.job and self.session.q:
            self.load(Path(event.file))
            return
        if event.type == pg.MOUSEWHEEL and self.session.q and self.modal in (None, "input"):
            if event.y:
                self.select_frame(-1 if event.y > 0 else 1)
            self.dirty = True
            return
        if event.type not in (pg.MOUSEMOTION, pg.MOUSEBUTTONDOWN, pg.MOUSEBUTTONUP):
            return
        self.mouse = self.logical(event.pos)
        self.tipped = False
        self.hover_since = monotonic()
        self.dirty = True
        if event.type == pg.MOUSEBUTTONUP:
            self.painting = self.erasing = False
            if self.drag and event.button == 1:
                key = self.drag
                self.slide(self.mouse[0])
                self.drag = None
                if self.session.q[key] != self.drag_value:
                    self.submit({**self.session.q, key: self.drag_value}, "adjust")
            return
        if self.job or not self.session.q:
            if (
                self.playing
                and event.type == pg.MOUSEBUTTONDOWN
                and self.canvas.hit(self.mouse) == "play"
            ):
                self.playing = False
            return
        if event.type == pg.MOUSEMOTION:
            if self.drag:
                self.slide(self.mouse[0])
            if (
                self.painting
                and self.modal == "editor"
                and (self.erasing or self.editor.tool in ("Erase", "Wall"))
            ):
                self.paint(DRAFT.at(self.mouse))
            return
        if self.modal == "editor" and event.button in (1, 3) and DRAFT.at(self.mouse) is not None:
            self.focus = None
            self.painting = True
            self.erasing = event.button == 3
            self.last_cell = None
            self.editor.snapshot()
            self.paint(DRAFT.at(self.mouse))
        elif event.button == 1:
            self.click(self.canvas.hit(self.mouse))

    def render(self):
        c = self.canvas
        c.begin(self.mouse)
        if not self.session.q:
            c.box((400, 340, 736, 245), CARD, 19, EDGE)
            panels.logo(c, 750, 370)
            c.center("JEPA    /    Motion planner", 768, 441, 24, INK, True)
            if self.fatal:
                c.center(self.fatal, 768, 490, 16, RED, limit=690)
                c.center(
                    "Check the terminal for details. Press Esc to exit.",
                    768,
                    533,
                    15,
                    DIM,
                )
            else:
                c.center(
                    "Loading the predictor and planning the first step...",
                    768,
                    503,
                    16,
                    DIM,
                )
        else:
            panels.dashboard(c, self)
            if self.modal:
                dialogs.render(c, self)
            elif HEAT.at(self.mouse) is not None and not self.shot:
                panels.tooltip(c, self)
            tip = c.tips.get(c.hit(self.mouse))
            if self.tipped and tip and not self.shot and not self.drag:
                x, y = self.mouse
                width = font(14).size(tip)[0] // 2 + 32
                left = min(W - width - 10, x + 12)
                top = y + 24 if y < 830 else y - 55
                c.box((left, top, width, 36), BG, 7, "#4b5e77")
                c.center(tip, left + width / 2, top + 18, 14, INK)
        if self.job_drawn and self.job:
            c.box((0, 0, W, 3), MINT)
        if self.notification:
            color = ORANGE if self.warn else MINT
            c.box((333, 879, 870, 40), "#10212e", 9, color, 1)
            c.center(self.notification, 768, 899, 15, color, True, limit=840)
        r = self.viewport()
        self.window.fill(BG)
        self.window.blit(pg.transform.smoothscale(c.surface, r.size), r)
        pg.display.flip()
        self.dirty = False
        if self.shot:
            self.shot = False
            try:
                path = file_name(self.out / "screenshots", "jepa", "png")
                pg.image.save(pg.transform.smoothscale(c.surface, (W, H)), str(path))
                print("Saved screenshot", path, flush=True)
                self.notify("PNG saved   /   " + path.name)
            except (OSError, pg.error) as exc:
                self.report(exc)

    def tick(self):
        self.poll()
        for event in pg.event.get():
            try:
                self.event(event)
            except (
                OSError,
                ValueError,
                TypeError,
                IndexError,
                RuntimeError,
                pg.error,
            ) as exc:
                if not isinstance(exc, ValueError):
                    traceback.print_exc()
                self.report(exc)
        if self.dirty and not self.exit:
            self.render()

    def close(self):
        pg.display.quit()
        self.worker.shutdown(wait=True, cancel_futures=True)

    def run(self):
        try:
            while not self.exit:
                self.tick()
                self.clock.tick(60)
        finally:
            self.close()
        return 1 if self.fatal else 0
