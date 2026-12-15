"""Native Pygame drawing primitives. Logical coordinates are independent of window size."""

import itertools
import math
from functools import lru_cache

import pygame as pg

W, H = 1536, 928
AA = 2
BG = "#0b111b"
TOP = "#101824"
CARD = "#141e2c"
EDGE = "#2a384c"
CELL = "#1d2c40"
WALL = "#465a74"
INK = "#edf4ff"
DIM = "#9bafc6"
QUIET = "#7088a4"
MINT = "#5ce6ca"
SOFT = "#173933"
BLUE = "#77b4ff"
ORANGE = "#ffae69"
RED = "#ff9a91"
DARK = "#082a28"
WHITE = "#ffffff"
ACTION = ("Up", "Down", "Left", "Right", "Wait")
DELTAS = ((0, -1), (0, 1), (-1, 0), (1, 0), (0, 0))
RAMP = (
    (0, (26, 39, 57)),
    (0.10, (29, 64, 89)),
    (0.225, (25, 109, 133)),
    (0.32, (29, 157, 159)),
    (0.5, (95, 221, 179)),
    (0.705, (252, 214, 119)),
    (1, (253, 126, 81)),
)


def ramp(t):
    for (lo, a), (hi, b) in itertools.pairwise(RAMP):
        if t <= hi:
            return tuple(round(x + (y - x) * (t - lo) / (hi - lo)) for x, y in zip(a, b))
    return RAMP[-1][1]


@lru_cache(maxsize=1001)
def shade(n):
    return ramp(math.sqrt(n / 1000))


def heat(v):
    return shade(min(1000, max(0, round(v * 1000))))


def pct(v):
    return "<0.05%" if 0 < v < 0.0005 else f"{v:.1%}"


@lru_cache(maxsize=4)
def typeface(bold, mono):
    families = (
        ("dejavusansmono", "liberationmono", "consolas", "couriernew")
        if mono
        else ("dejavusans", "liberationsans", "arial", "ubuntusans", "ubuntu")
    )
    for name in families:
        path = pg.font.match_font(name, bold=bold)
        if path:
            return path
    return None


@lru_cache(maxsize=100)
def font(size, bold=False, mono=False):
    path = typeface(bold, mono)
    f = pg.font.Font(path, round(AA * size * (1.35 if not path else 1)))
    if not path and bold:
        f.set_bold(True)
    return f


def pt(x, y):
    return round(x * AA), round(y * AA)


def rect(r):
    return pg.Rect(*(round(a * AA) for a in r))


class Canvas:
    def __init__(self):
        self.surface = pg.Surface((W * AA, H * AA)).convert()
        self.shade = pg.Surface(self.surface.get_size())
        self.shade.fill("#040913")
        self.shade.set_alpha(186)
        self.mouse = (-1, -1)
        self.buttons = {}
        self.tips = {}

    def begin(self, mouse):
        self.mouse = mouse
        self.buttons.clear()
        self.tips.clear()
        self.surface.fill(BG)

    def overlay(self):
        self.buttons.clear()
        self.tips.clear()
        self.surface.blit(self.shade, (0, 0))

    def add(self, name, r, tip=""):
        self.buttons[name] = pg.Rect(r)
        if tip:
            self.tips[name] = tip

    def hit(self, pos):
        return next((k for k, r in reversed(self.buttons.items()) if r.collidepoint(pos)), None)

    def box(self, r, fill, rad=0, line=None, width=1):
        rr = rect(r)
        if fill is not None:
            pg.draw.rect(self.surface, fill, rr, border_radius=round(rad * AA))
        if line:
            pg.draw.rect(
                self.surface,
                line,
                rr,
                max(1, round(width * AA)),
                border_radius=round(rad * AA),
            )

    def dot(self, x, y, r, fill, line=None, width=1):
        if fill:
            pg.draw.circle(self.surface, fill, pt(x, y), round(r * AA))
        if line:
            pg.draw.circle(self.surface, line, pt(x, y), round(r * AA), max(1, round(width * AA)))

    def path(self, points, color, width=1):
        p = [pt(*v) for v in points]
        w = max(1, round(width * AA))
        pg.draw.lines(self.surface, color, False, p, w)
        if w >= 3:
            for v in p:
                pg.draw.circle(self.surface, color, v, w // 2)

    def poly(self, points, color):
        pg.draw.polygon(self.surface, color, [pt(*v) for v in points])

    def txt(self, text, x, y, size=15, c=INK, b=False, align="left", mono=False, limit=None):
        text = str(text)
        f = font(size, b, mono)
        if limit and f.size(text)[0] > limit * AA:
            while text and f.size(text + "...")[0] > limit * AA:
                text = text[:-1]
            text += "..."
        if not text:
            return
        glyph = f.render(text, True, c)
        r = glyph.get_rect()
        setattr(
            r,
            {"left": "midleft", "right": "midright", "center": "center"}[align],
            pt(x, y),
        )
        self.surface.blit(glyph, r)

    def center(self, text, x, y, size=15, c=INK, b=False, mono=False, limit=None):
        self.txt(text, x, y, size, c, b, "center", mono, limit)

    def right(self, text, x, y, size=15, c=INK, b=False, mono=False, limit=None):
        self.txt(text, x, y, size, c, b, "right", mono, limit)

    def arrow(self, x, y, a, c=MINT, r=8, width=2):
        if a == 4:
            for dx in (-r * 0.36, r * 0.36):
                self.path([(x + dx, y - r * 0.72), (x + dx, y + r * 0.72)], c, width + 1)
            return
        dx, dy = DELTAS[a]
        u, v = x + r * dx, y + r * dy
        self.path([(x - r * dx, y - r * dy), (u, v)], c, width)
        self.path(
            [
                (x + r * (0.29 * dx + 0.66 * dy), y + r * (0.29 * dy - 0.66 * dx)),
                (u, v),
                (x + r * (0.29 * dx - 0.66 * dy), y + r * (0.29 * dy + 0.66 * dx)),
            ],
            c,
            width,
        )

    def icon(self, s, x, y, col=DIM):
        def stroke(*points, w=1.8):
            self.path([(x + i, y + j) for i, j in points], col, w)

        def disk(i, j, r=2):
            self.dot(x + i, y + j, r, col)

        def square(i, j, d=6):
            self.box((x + i, y + j, d, d), None, 1.7, col, 1.5)

        if s == "play":
            self.poly([(x - 5, y - 8), (x + 8, y), (x - 5, y + 8)], col)
        elif s == "pause":
            self.arrow(x, y, 4, col)
        elif s == "step":
            self.poly([(x - 7, y - 7), (x + 4, y), (x - 7, y + 7)], col)
            stroke((7, -7), (7, 7), w=2.4)
        elif s == "back":
            self.arrow(x, y, 2, col, 7)
        elif s == "reset":
            theta = [-2.7 + i * 0.255 for i in range(22)]
            self.path([(x + 7 * math.cos(a), y + 7 * math.sin(a)) for a in theta], col, 1.8)
            stroke((-7, -9), (-7, -2), (-1, -2))
        elif s == "random":
            self.box((x - 8, y - 8, 16, 16), None, 4, col, 1.7)
            for i, j in [(-4, -4), (-4, 4), (0, 0), (4, 4), (4, -4)]:
                disk(i, j, 1.3)
        elif s == "folder":
            stroke((-9, -7), (-2, -7), (1, -4), (9, -4), (9, 7), (-9, 7), (-9, -7))
            stroke((-9, -2), (9, -2))
        elif s == "edit":
            stroke((-8, 8), (-6, 2), (4, -8), (8, -4), (-2, 6), (-8, 8))
            stroke((2, -6), (6, -2))
        elif s in ("info", "help"):
            self.dot(x, y, 9, None, col, 1.6)
            self.center("i" if s == "info" else "?", x, y - 0.5, 13, col, True)
        elif s == "close":
            stroke((-5, -5), (5, 5))
            stroke((-5, 5), (5, -5))
        elif s == "branch":
            stroke((-5, -8), (-5, 7))
            stroke((-5, 4), (5, -2), (5, -7))
            disk(-5, 7, 2.7)
            disk(5, -7, 2.7)
        elif s == "grid":
            for i in (-8, 2):
                for j in (-8, 2):
                    square(i, j)
        elif s == "layers":
            stroke((-9, -3), (0, -8), (9, -3), (0, 2), (-9, -3))
            stroke((-9, 2), (0, 7), (9, 2))
        elif s == "fork":
            stroke((0, 8), (0, 1), (-7, -6))
            stroke((0, 1), (7, -6))
            stroke((-7, 0), (-7, -6), (-1, -6))
            stroke((1, -6), (7, -6), (7, 0))
        elif s == "pin":
            stroke((-8, 8), (-3, 3))
            stroke(
                (-7, 0),
                (-3, -1),
                (2, -6),
                (2, -8),
                (8, -2),
                (6, -2),
                (1, 3),
                (0, 7),
                (-7, 0),
            )
        elif s == "save":
            stroke((0, -8), (0, 3))
            stroke((-5, -2), (0, 3), (5, -2))
            stroke((-8, 4), (-8, 8), (8, 8), (8, 4))
        elif s == "erase":
            stroke((-8, 2), (3, -8), (9, -2), (-1, 8), (-8, 2))
            stroke((-4, -2), (3, 4))
            stroke((-1, 8), (9, 8))
        elif s == "flag":
            stroke((-6, 8), (-6, -8), (7, -4), (-6, 0))
        elif s == "robot":
            self.dot(x, y, 8, BLUE)
            self.box((x - 5, y - 3, 10, 6), DARK, 2)
            self.dot(x - 2, y, 1, WHITE)
            self.dot(x + 2, y, 1, WHITE)
        elif s == "block":
            self.box((x - 7, y - 7, 14, 14), ORANGE, 3)
        elif s == "left":
            stroke((3, -6), (-3, 0), (3, 6))
        elif s == "right":
            stroke((-3, -6), (3, 0), (-3, 6))
        elif s == "check":
            stroke((-8, 0), (-3, 5), (8, -6), w=2.4)
        elif s in ACTION:
            self.arrow(x, y, ACTION.index(s), col, 7)

    def button(self, name, r, label="", icon="", style="normal", enabled=True, tip="", size=14):
        x, y, w, h = r
        over = enabled and pg.Rect(r).collidepoint(self.mouse)
        if enabled:
            self.add(name, r, tip)
        fill, border, fg = (
            "#263951" if over else "#1c2a3b",
            "#465d79" if over else "#33445b",
            INK,
        )
        if style == "accent":
            fill, border, fg = ("#84f7df" if over else MINT, None, DARK)
        if style == "active":
            fill, border, fg = ("#1d4a41" if over else SOFT, "#317361", MINT)
        if style == "flat":
            fill, border, fg = ("#25364b" if over else None, None, INK if over else DIM)
        if not enabled:
            fill, border, fg = ("#151f2e", "#263346", "#61748d")
        self.box(r, fill, min(8, h // 4), border)
        bold = style == "accent"
        offset = (font(size, bold).size(label)[0] / AA + 9) / 2 if label else 0
        if icon:
            self.icon(icon, x + w / 2 - offset, y + h / 2, fg)
        if label:
            self.center(
                label,
                x + w / 2 + (13 if icon else 0),
                y + h / 2,
                size,
                fg,
                bold,
                limit=w - (34 if icon else 8),
            )

    def badge(self, x, y, label, color=MINT, fill=SOFT, w=None):
        w = w or round(font(13, True).size(label)[0] / AA) + 20
        self.box((x, y - 12, w, 24), fill, 6)
        self.center(label, x + w / 2, y, 13, color, True)
        return w

    def horizon_grid(self, x, y, side, walls, p=None, dist=None):
        step = side / 8
        for j in range(8):
            self.center(j, x + step * (j + 0.5), y - 13, 13, QUIET, mono=True)
            self.center(j, x - 15, y + step * (j + 0.5), 13, QUIET, mono=True)
        for i in range(64):
            a, b = x + i % 8 * step, y + i // 8 * step
            r = (a + 1.5, b + 1.5, step - 3, step - 3)
            if i in walls:
                self.box(r, WALL, 5, "#607690")
                self.surface.set_clip(rect((a + 3, b + 3, step - 6, step - 6)))
                for j in range(-6, 6):
                    self.path(
                        [
                            (a + step / 2 + j * 10 - 32, b + step / 2 + 32),
                            (a + step / 2 + j * 10 + 32, b + step / 2 - 32),
                        ],
                        "#576d87",
                        1,
                    )
                self.surface.set_clip(None)
            else:
                v = heat(p[i]) if p is not None else CELL
                self.box(r, v, 5, "#25364c" if v == CELL else None)
                if dist is not None:
                    self.center(dist[i], a + step / 2, b + step / 2, 15, DIM, True, True)

    def robot(self, x, y, crash=False):
        tint = RED if crash else BLUE
        self.dot(x, y, 22, "#10203a", tint, 2)
        self.dot(x, y, 17, tint)
        self.box((x - 11, y - 6, 22, 13), "#0d2645", 5)
        self.dot(x - 5, y, 2, WHITE)
        self.dot(x + 5, y, 2, WHITE)
        if crash:
            self.path([(x - 15, y + 15), (x + 15, y - 15)], WHITE, 3)

    def goal(self, x, y):
        self.box((x - 21, y - 21, 42, 42), "#153e38", 8, MINT, 2)
        self.path([(x - 7, y - 10), (x - 7, y + 11)], MINT, 2.6)
        self.poly([(x - 7, y - 12), (x + 12, y - 5), (x - 7, y + 2)], MINT)

    def body(self, b, grid):
        x, y = grid.center(b["cells"][0])
        u, v = grid.center(b["cells"][-1])
        self.box((x - 20, y - 20, u - x + 40, v - y + 40), "#f5a25d", 9, "#ffc185", 1.6)
        if len(b["cells"]) == 2:
            for d in range(-15, 16, 6):
                if y == v:
                    self.path([((x + u) / 2, y + d), ((x + u) / 2, y + d + 2)], "#b87336", 1.4)
                else:
                    self.path([(x + d, (y + v) / 2), (x + d + 2, (y + v) / 2)], "#b87336", 1.4)
        if b["heading"] is not None:
            for i in b["cells"]:
                self.arrow(*grid.center(i), b["heading"], "#653717", 9, 2.5)


class Grid:
    def __init__(self, x, y, step):
        self.x, self.y, self.step = x, y, step
        self.r = pg.Rect(x, y, 8 * step, 8 * step)

    def center(self, i):
        return self.x + (i % 8 + 0.5) * self.step, self.y + (i // 8 + 0.5) * self.step

    def at(self, pos):
        if not self.r.collidepoint(pos):
            return None
        return (pos[0] - self.x) // self.step + 8 * ((pos[1] - self.y) // self.step)

    def draw(self, c, walls, p=None, dist=None):
        c.horizon_grid(self.x, self.y, self.r.width, walls, p, dist)


WORLD = Grid(79, 209, 54)
HEAT = Grid(615, 209, 54)
DRAFT = Grid(271, 218, 60)
