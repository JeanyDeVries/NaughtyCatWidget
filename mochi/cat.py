"""Mochi: a desktop cat that lives on top of the taskbar."""
from __future__ import annotations

import json
import math
import random
import time
from dataclasses import dataclass
from pathlib import Path

from PySide6.QtCore import QPoint, QPointF, QRectF, Qt, QTimer
from PySide6.QtGui import QColor, QCursor, QFont, QGuiApplication, QPainter, QPixmap, QTransform
from PySide6.QtWidgets import QWidget

from . import winapi
from .settings import Settings

FRAMES_DIR = Path(__file__).resolve().parent.parent / "assets" / "frames"
WALK_SPEED = 55.0   # logical px / s; matches the stride of the walk cycle
WALK_FPS = 44
RUN_SPEED = 300.0
RUN_FPS = 18
RUN_SEQ = [1, 2, 3, 8, 4, 7, 9]

# Where her mouth is: (forward of centre, above the floor) in sprite pixels.
MOUTH = {"walk": (47, 40), "run": (52, 38), "sit": (32, 62), "lie": (32, 22), "play": (45, 28),
         "lick": (32, 55), "bite": (35, 24), "pet": (40, 45), "jump": (35, 35)}
SHAKE_LEAN = 0.15   # how far her body leans along while shaking something
CHASE_REACH = 600   # how high she jumps for the cursor when playing, in sprite pixels
MOUTH_POSE = {("play", 3): (40, 28), ("bite", 1): (37, 23),
              ("jump", 2): (30, 55), ("jump", 3): (26, 76), ("jump", 4): (22, 84), ("jump", 5): (26, 68)}


@dataclass
class Particle:
    text: str
    x: float
    y: float
    vx: float
    vy: float
    life: float
    color: QColor
    size: int


class Stop(Exception):
    """Raised inside a behaviour to end it early."""


class Mochi(QWidget):
    def __init__(self, settings: Settings):
        super().__init__(None, Qt.FramelessWindowHint | Qt.WindowStaysOnTopHint | Qt.Tool
                         | Qt.WindowDoesNotAcceptFocus | Qt.NoDropShadowWindowHint)
        self.setAttribute(Qt.WA_TranslucentBackground)
        self.setAttribute(Qt.WA_ShowWithoutActivating)
        self.setWindowTitle("Mochi")
        self.settings = settings

        m = json.loads((FRAMES_DIR / "manifest.json").read_text())
        self.n_tweens, self.cell_w, self.cell_h = m["tweens"], m["w"], m["h"]
        self.sprite_floor = m["floor"]
        self.node0, self.n_keys = m["start"], m["count"]
        self.boxes, self.route, self.route_cost = m["boxes"], m["next"], m["dist"]
        self._sheet = QPixmap(str(FRAMES_DIR / "keys.png"))
        self._keys: list[tuple[QPixmap, QPixmap]] = []      # (facing right, facing left)
        self._edges: dict[tuple[int, int], list] = {}       # in-betweens, loaded when first needed
        self.node = self.node0["sit"]                       # pose on screen
        self.hops: list[tuple[int, float]] = []             # poses to morph through: (pose, seconds)
        self.hop_t = 0.0
        self.bridging = False                               # morphing to another animation
        self.rate = 1.0                                     # animation speed; follows walking speed
        self.speed = 0.0
        self.turn = 1.0                                     # facing, but turning smoothly
        self.clock = 0.0
        # watching the cursor
        self.look_u, self.look_v = m["look"]
        self.heads = {self.node0[p]: c for p, c in m["heads"].items()}   # pose -> centre of her head
        self._look_sheets = {self.node0[p]: QPixmap(str(FRAMES_DIR / f"look_{p}.webp")) for p in m["heads"]}
        self._look_cache: dict[tuple, QPixmap] = {}
        self.shake_node = self.node0[m["shake"]["pose"][0]] + m["shake"]["pose"][1]
        self.shake_mouth = m["shake"]["mouth"]              # where her mouth is in each step
        self._shake_sheet = QPixmap(str(FRAMES_DIR / "shake.webp"))
        self.wash_node = self.node0[m["wash"]["pose"][0]] + m["wash"]["pose"][1]
        self.n_lick, self.n_wipe = m["wash"]["lick"], m["wash"]["wipe"]
        self._wash_sheet = QPixmap(str(FRAMES_DIR / "wash.webp"))
        self.washing = False
        self.wash_pos = 0.0                                 # frame of the wash sheet
        self._big = (0, QPixmap())                          # enlarged frame, for breathing
        self.shake: float | None = None                     # head thrown back (-1) .. forward (1)
        self.holding = False                                # cursor in her mouth
        self.looking = False                                # wants to watch the cursor
        self.gaze_on = False                                # head is turned: use the look sheets
        self.gaze = [0.0, 0.0]                              # -1..1: behind her..ahead, up..down
        self.blink_until = 0.0
        self.sway = 0.0                                     # sideways wiggle, in sprite pixels
        self.apply_scale()

        # state
        scr = QGuiApplication.primaryScreen().availableGeometry()
        self.x = float(scr.center().x())
        self.y = float(scr.bottom() + 1)
        self.facing = 1
        self.anim = "sit"
        self.seq = [0]
        self.seq_i = 0
        self.fps = 6.0
        self.loop = True
        self.anim_done = False
        self._frame_t = 0.0
        self.dt = 0.0
        self.particles: list[Particle] = []
        self.behavior = None
        self.behavior_name = ""
        self.stolen_windows: dict[int, tuple[int, int]] = {}
        self.cooldowns = {"mouse": time.monotonic() + 60, "window": time.monotonic() + 120}

        # mouse interaction
        self._press_pos: QPoint | None = None
        self._dragging = False
        self._grab_offset = QPointF()
        self.vy = 0.0
        self.airborne = False         # true while a behaviour lifts her off the floor itself
        self.stroke = 0.0             # how much the cursor has been stroking her lately
        self.pet_phase = 0.0          # drives the "push into the hand" squash
        self._last_cursor: QPoint | None = None

        self._last = time.monotonic()
        self.timer = QTimer(self)
        self.timer.setTimerType(Qt.PreciseTimer)
        self.timer.timeout.connect(self.tick)
        self.timer.start(16)
        self._raise_t = 0.0

        self.start(self.b_sit(4))
        self.sync_window()

    # ------------------------------------------------------------------ assets
    def _cut(self, strip: QPixmap) -> list[tuple[QPixmap, QPixmap]]:
        s, flip = self.settings.scale, QTransform().scale(-1, 1)
        out = []
        for x in range(0, strip.width(), self.cell_w):
            f = strip.copy(x, 0, self.cell_w, self.cell_h)
            if s != 1:
                f = f.scaled(round(self.cell_w * s), round(self.cell_h * s),
                             Qt.IgnoreAspectRatio, Qt.SmoothTransformation)
            out.append((f, f.transformed(flip)))
        return out

    def apply_scale(self) -> None:
        s = self.settings.scale
        self._keys = self._cut(self._sheet)
        self._edges.clear()
        self._look_cache.clear()
        self._washes = self._cut(self._wash_sheet)
        self._shakes = self._cut(self._shake_sheet)
        self.setFixedSize(round(230 * s), round(170 * s))

    def icon_pixmap(self) -> QPixmap:
        n = self.node0["sit"]
        x1, y1, x2, y2 = self.boxes[n]
        return self._sheet.copy(n * self.cell_w + x1, y1, x2 - x1, y2 - y1)

    def _edge(self, a: int, b: int):
        key = (min(a, b), max(a, b))
        if key not in self._edges:
            f = FRAMES_DIR / "edges" / f"{key[0]}_{key[1]}.webp"
            self._edges[key] = self._cut(QPixmap(str(f))) if f.exists() else []
        e = self._edges[key]
        return e if a < b else e[::-1]

    def _look_pixmap(self, side: int) -> QPixmap:
        U, V = self.look_u, self.look_v
        col = round((self.gaze[0] + 1) / 2 * (U - 1))
        row = round((self.gaze[1] + 1) / 2 * (V - 1)) + (V if self.clock < self.blink_until else 0)
        key = (self.node, col, row, side)
        if key not in self._look_cache:
            if len(self._look_cache) > 150:
                self._look_cache.clear()
            s, w, h = self.settings.scale, self.cell_w, self.cell_h
            f = self._look_sheets[self.node].copy(col * w, row * h, w, h)
            if s != 1:
                f = f.scaled(round(w * s), round(h * s), Qt.IgnoreAspectRatio, Qt.SmoothTransformation)
            self._look_cache[key] = f.transformed(QTransform().scale(-1, 1)) if side else f
        return self._look_cache[key]

    def current_pixmap(self) -> QPixmap:
        side = 0 if self.turn > 0 else 1
        if self.gaze_on:
            return self._look_pixmap(side)
        if self.wash_pos and self.node == self.wash_node:
            return self._washes[min(len(self._washes) - 1, int(self.wash_pos))][side]
        if self.shake is not None and not self.hops and self.node == self.shake_node:
            return self._shakes[self.shake_step()][side]
        if not self.hops:
            return self._keys[self.node][side]
        target, dur = self.hops[0]
        k = min(1.0, self.hop_t / dur)
        if len(self.hops) == 1 and self.fps <= 8:
            k = k * k * (3 - 2 * k)             # calm movements start and stop softly
        frames = [self._keys[self.node], *self._edge(self.node, target), self._keys[target]]
        return frames[min(len(frames) - 1, int(k * len(frames)))][side]

    # --------------------------------------------------------------- geometry
    def screen(self):
        """The monitor she is on (going by her x; y only matters for stacked monitors)."""
        def off(scr):
            g = scr.geometry()
            return max(g.left() - self.x, self.x - g.right(), 0), max(g.top() - self.y, self.y - 1 - g.bottom(), 0)
        return min(QGuiApplication.screens(), key=off)

    def screen_rect(self):
        return self.screen().availableGeometry()

    def floor(self) -> float:
        return float(self.screen_rect().bottom() + 1)

    def bounds(self) -> tuple[float, float]:
        """How far she can walk: all monitors that are side by side with hers."""
        area = self.screen().geometry()
        left, right = area.left(), area.right()
        grown = True
        while grown:
            grown = False
            for scr in QGuiApplication.screens():
                g = scr.geometry()
                if g.top() > area.bottom() or g.bottom() < area.top():
                    continue                    # above or below: can't walk there
                if g.left() < left and g.right() >= left - 2:
                    left, grown = g.left(), True
                if g.right() > right and g.left() <= right + 2:
                    right, grown = g.right(), True
        half = 60 * self.settings.scale
        return left + half, right - half

    def mouth_offset(self, pose: int | None = None) -> QPointF:
        pose = self.seq[self.seq_i] if pose is None else pose
        dx, up = MOUTH_POSE.get((self.anim, pose), MOUTH[self.anim])
        s = self.settings.scale
        return QPointF(self.facing * dx * s, -up * s)

    def mouth(self) -> QPointF:
        return QPointF(self.x, self.y) + self.mouth_offset()

    def follow_mouth(self, off: QPointF) -> None:
        """Ease `off` (in place) to the current mouth position, so cargo doesn't jump."""
        k = 1 - math.exp(-12 * self.dt)
        off += (self.mouth_offset() - off) * k

    def sync_window(self) -> None:
        self.move(round(self.x - self.width() / 2), round(self.y - self.height()))

    # -------------------------------------------------------------- animation
    def set_anim(self, name: str, fps: float = 8, seq: list[int] | None = None, loop: bool = True) -> None:
        seq = list(seq) if seq is not None else list(range(self.n_keys[name]))
        self.looking = False
        self.washing = False
        self.shake = None
        other = name != self.anim
        if other and loop and name in ("walk", "run"):
            # start the stride at the moment that looks most like her current pose
            cost = self.route_cost[self.node]
            i = min(range(len(seq)), key=lambda i: cost[self.node0[name] + seq[i]])
            seq = seq[i:] + seq[:i]
        self.anim, self.seq, self.seq_i = name, seq, 0
        self.fps, self.loop = fps, loop
        self.anim_done = False
        self.rate = 1.0
        self._frame_t = 0.0
        self._go_to(self.node0[name] + seq[0], not self.airborne)
        self.bridging = bool(self.hops)

    def _go_to(self, target: int, by_route: bool = False) -> None:
        """Morph to a pose: directly, or along the smoothest route of poses."""
        head, n = [], self.node
        if self.hops and self.hop_t > 0:       # halfway a morph: finish that one first, no pop
            n, dur = self.hops[0]
            short = min(dur, 0.2)
            self.hop_t *= short / dur
            head = [(n, short)]
        else:
            self.hop_t = 0.0
        if not by_route:
            self.hops = head + ([(target, min(1.0 / self.fps, 0.6))] if target != n else [])
            return
        path = []
        while n != target:
            path.append((n, self.route[n][target]))
            n = path[-1][1]
        w0 = self.node0["walk"]
        in_walk = range(w0, w0 + self.n_keys["walk"])
        n = max(1, len(path))
        dur = max(0.3 / n, min(0.14, 0.75 / n))
        self.hops = head + [(b, 1 / 60 if a in in_walk and b in in_walk else dur) for a, b in path]

    def cursor_gaze(self) -> tuple[float, float]:
        """Which way to look to see the cursor."""
        hx, hy = self.heads.get(self.node, (self.cell_w / 2, self.cell_h / 2))
        s, c = self.settings.scale, QCursor.pos()
        dx = (c.x() - self.x) * (1 if self.turn > 0 else -1) / s - (hx - self.cell_w / 2)
        dy = (c.y() - self.y) / s + self.sprite_floor - hy
        far = max(60.0, math.hypot(dx, dy))        # right by her nose: look straight ahead
        return dx / far, dy / far

    def _update_look(self) -> bool:
        """Turn the head. True = still turning back, so other movements have to wait."""
        if self.airborne or self._dragging:
            self.gaze_on = False
            return False
        if self.looking and (self.gaze_on or (not self.hops and self.node in self.heads)):
            if not self.gaze_on:
                self.gaze_on, self.gaze = True, [0.0, 0.0]
                self.blink_until = self.clock + 0.14
            goal, speed = self.cursor_gaze(), 9.0
        elif self.gaze_on:
            goal, speed = (0.0, 0.0), 22.0
            self.blink_until = self.clock + 0.1
            if math.hypot(*self.gaze) < 0.12:
                self.gaze_on = False
                return False
        else:
            return False
        k = 1 - math.exp(-speed * self.dt)
        for i in (0, 1):
            self.gaze[i] += (goal[i] - self.gaze[i]) * k
        return not self.looking

    def _finish_wash(self) -> bool:
        """Interrupted while washing: put the paw down first (quickly). True = still busy."""
        if self.washing or not self.wash_pos:
            return False
        end = self.n_lick if self.wash_pos < self.n_lick else self.n_lick + self.n_wipe
        self.wash_pos += 110 * self.dt
        if self.wash_pos >= end or self.airborne or self._dragging or self.node != self.wash_node:
            self.wash_pos = 0.0
        return bool(self.wash_pos)

    def _advance_anim(self) -> None:
        self.clock += self.dt
        step = self.dt * 12                    # a turn takes about 0.17 s
        was = self.turn > 0
        self.turn += max(-step, min(step, self.facing - self.turn))
        if was != (self.turn > 0):
            self.gaze[0] = -self.gaze[0]       # mirrored now; keep looking the same way

        if self._update_look() or self._finish_wash():
            return
        if self.hops:
            self.hop_t += self.dt
            while self.hops and self.hop_t >= self.hops[0][1]:
                self.hop_t -= self.hops[0][1]
                self.node = self.hops.pop(0)[0]
        if self.bridging:
            if self.hops:
                return
            self.bridging = False
            self.hop_t = 0.0

        self._frame_t += self.dt * self.rate
        period = 1.0 / self.fps
        while self._frame_t >= period:
            self._frame_t -= period
            if self.seq_i + 1 < len(self.seq):
                self.seq_i += 1
            elif self.loop:
                self.seq_i = 0
            else:
                self.anim_done = True
                self._frame_t = 0.0
                break
            target = self.node0[self.anim] + self.seq[self.seq_i]
            if self.hops:                       # finish the previous morph first
                self.node, self.hops = self.hops[-1][0], []
            if self.anim == "walk":             # 24 drawn poses: needs no in-betweens
                self.node = target
            else:
                self._go_to(target)
                self.hop_t = self._frame_t

    def emit(self, text: str, color=QColor(90, 90, 90), size=16, n=1, spread=10.0, up=40.0, life=1.4):
        for _ in range(n):
            p = self.mouth()
            self.particles.append(Particle(text, p.x() - self.facing * 10 + random.uniform(-spread, spread),
                                           p.y() - 20, random.uniform(-8, 8), -up * random.uniform(0.7, 1.3),
                                           life, color, size))

    # ------------------------------------------------------------- behaviours
    # Each behaviour is a generator; it yields once per frame. Helpers below.
    def start(self, gen, name: str = "") -> None:
        self.airborne = False
        self.holding = False
        self.washing = False
        self.shake = None
        self.sway = 0.0
        self.looking = False
        self.behavior = gen
        self.behavior_name = name

    def wait(self, seconds: float, check=None):
        t = 0.0
        while t < seconds:
            if check and check():
                return True
            t += self.dt
            yield
        return False

    def play_once(self, name: str, fps: float = 8, seq: list[int] | None = None):
        self.set_anim(name, fps, seq, loop=False)
        while not self.anim_done:
            yield

    def stride(self, tx: float, run: bool, vmax: float | None = None) -> bool:
        """One frame of walking/running towards x, with gentle start and stop. True = arrived."""
        lo, hi = self.bounds()
        dx = max(lo, min(hi, tx)) - self.x
        if abs(dx) < 2:
            self.speed = 0.0
            return True
        base = RUN_SPEED if run else WALK_SPEED
        facing = 1 if dx > 0 else -1
        if facing != self.facing:
            self.facing, self.speed = facing, 0.0
        name = "run" if run else "walk"
        if self.anim != name:
            self.set_anim(name, RUN_FPS if run else WALK_FPS, RUN_SEQ if run else None)
        if self.bridging:
            self.speed = 0.0
            return False                        # still getting up: no sliding
        # speed up over ~0.3 s, brake when nearly there
        acc = base * 3.5
        target_v = min(vmax or base, math.sqrt(2 * acc * abs(dx)) + 8)
        self.speed += max(-acc * 2 * self.dt, min(acc * self.dt, target_v - self.speed))
        self.rate = max(0.35, self.speed / base)   # paws move as fast as the floor
        self.x += facing * min(abs(dx), self.speed * self.dt)
        return False

    def move_to(self, tx: float, run: bool = False, carry=None):
        self.speed = 0.0
        while not self.stride(tx, run):
            if carry:
                carry()
            yield

    def b_watch(self, duration: float | None = None, anim: str = "sit"):
        """Watch the cursor: head and eyes follow it."""
        duration = duration or random.uniform(10, 22)
        self.set_anim(anim, 4, [0])
        while self.bridging:
            yield
        t = still = behind = 0.0
        blink = random.uniform(2, 5)
        last = QCursor.pos()
        while t < duration and still < 7:           # nothing moving any more: boring
            self.looking = True
            t += self.dt
            c = QCursor.pos()
            still = 0.0 if c != last else still + self.dt
            last = c
            blink -= self.dt
            if blink < 0:
                slow = random.random() < 0.25       # a slow blink means "I like you"
                self.blink_until = self.clock + (0.45 if slow else 0.13)
                blink = random.uniform(2, 6)
            # cursor behind her back for a while: turn round
            behind = behind + self.dt if self.cursor_gaze()[0] < -0.45 else 0.0
            if behind > 0.6:
                behind = 0.0
                self.facing = -self.facing
            yield
        self.looking = False
        while self.gaze_on:
            yield

    def cursor_active(self) -> bool:
        return winapi.idle_seconds() < 3

    def b_sit(self, duration: float | None = None):
        duration = duration or random.uniform(5, 14)
        if random.random() < 0.4 and self.cursor_active():
            yield from self.b_watch(duration)
            return
        t = 0.0
        pose = 0
        self.set_anim("sit", 4, [0])
        while t < duration:
            hold = random.uniform(1.2, 3.2)
            yield from self.wait(hold)
            t += hold
            r = random.random()
            if r < 0.5:                         # blink
                yield from self.play_once("sit", 9, [pose, 4, pose])
            elif r < 0.8:                       # tilt her head, or back again
                pose = 0 if pose == 6 else 6
                self.set_anim("sit", 4, [pose])

    def wash(self, first: int, count: int, seconds: float):
        """One round of the wash sheet: a lick, or a wipe over her face."""
        t = 0.0
        while t < seconds:
            self.washing = True
            self.wash_pos = first + count * t / seconds
            t += self.dt
            yield
        self.wash_pos = 0.0

    def b_lick(self):
        """Wash: lick her paw, wipe her face with it, lick it again, look around."""
        for _ in range(random.randint(2, 3)):
            self.set_anim("lick", 4, [8])
            while self.bridging:
                yield
            for _ in range(random.randint(2, 3)):
                for _ in range(random.randint(3, 6)):
                    yield from self.wash(0, self.n_lick, random.uniform(0.42, 0.56))
                if random.random() < 0.8:
                    yield from self.wait(random.uniform(0.05, 0.25))
                    for _ in range(random.randint(1, 3)):
                        yield from self.wash(self.n_lick, self.n_wipe, random.uniform(0.85, 1.1))
            self.set_anim("lick", 4, [0])
            yield from self.wait(random.uniform(0.9, 1.6))
        if random.random() < 0.4:
            yield from self.play_once("lick", 2, [7, 7])  # tongue out, blep
        yield from self.b_sit(random.uniform(2, 5))

    def b_lie(self, sleepy: bool = False):
        if not sleepy and self.behavior_name == "lie" and random.random() < 0.5:
            yield from self.b_watch(random.uniform(6, 14), "lie")
        yield from self.play_once("lie", 1.2, [0, 0, 1, 2, 2, 3, 4, 5])  # dozing off
        duration = random.uniform(30, 120) if sleepy else random.uniform(8, 25)
        t, zt = 0.0, 0.0
        self.set_anim("lie", 0.25, [5, 6, 7, 6])  # shifting a little in her sleep
        while t < duration or (sleepy and winapi.idle_seconds() > 60):
            t += self.dt
            zt += self.dt
            if zt > 1.6:
                zt = 0
                self.emit("z", QColor(110, 130, 190), size=random.randint(13, 19), up=25, life=2.2)
            yield
        yield from self.play_once("lie", 2, [4, 3, 2, 1, 0])

    def b_wander(self, run: bool = False):
        lo, hi = self.bounds()
        dist = random.uniform(150, 600) * random.choice([-1, 1])
        if not (lo < self.x + dist < hi):
            dist = -dist
        yield from self.move_to(self.x + dist, run)

    def b_zoomies(self):
        lo, hi = self.bounds()
        self.emit("!", QColor(220, 120, 60), size=20, up=30, life=0.8)
        for _ in range(random.randint(2, 4)):
            yield from self.move_to(random.uniform(max(lo, self.x - 1300), min(hi, self.x + 1300)), run=True)
        yield from self.play_once("play", 7, [0, 1, 0])

    def b_play(self):
        for _ in range(random.randint(1, 2)):
            yield from self.wiggle()
            yield from self.pounce(random.uniform(40, 90))
        if random.random() < 0.5:
            yield from self.roll(random.randint(2, 4))
        yield from self.play_once("play", 6, [0])

    def wiggle(self, anim: str = "play"):
        """Crouch and wiggle her bottom, about to pounce."""
        self.set_anim(anim, 6, [0])
        while self.bridging:
            yield
        t = 0.0
        while t < 0.75:
            t += self.dt
            self.sway = 1.4 * math.sin(t * 34) * min(1, t * 4)
            yield
        self.sway = 0.0

    def pounce(self, dist: float):
        """A low leap forward."""
        x0, y0, d = self.x, self.y, self.facing
        self.airborne = True
        try:
            self.set_anim("play", 8, [3, 4], loop=False)
            t, dur = 0.0, 0.36
            while t < dur:
                t = min(dur, t + self.dt)
                k = t / dur
                self.x = x0 + d * dist * k
                self.y = y0 - 26 * self.settings.scale * 4 * k * (1 - k)
                yield
        finally:
            self.airborne = False
            self.y = y0
        yield from self.wait(0.15)

    def roll(self, times: int):
        """Flop over onto her back. The flop itself is quick, like a real cat's."""
        yield from self.play_once("play", 9, [4, 5, 6])
        yield from self.play_once("play", 2.5, [7, 6] * times)
        yield from self.play_once("play", 9, [5])

    def b_jump(self):
        """A little jump on the spot."""
        yield from self.wiggle("jump")
        yield from self.play_once("jump", 10, [1])
        self.airborne = True
        try:
            yield from self.rise(self.y - 130 * self.settings.scale)
        finally:
            self.airborne = False
        self.start(self.b_fall(), "fall")
        yield

    def rise(self, y1: float, x1: float | None = None, aim=None):
        """Leap up to height y1, stretching out on the way. aim() may adjust (x1, y1) in mid-air."""
        x0, y0 = self.x, self.y
        x1 = x0 if x1 is None else x1
        dur = 0.4 + min(0.8, abs(y1 - y0) / 1600)
        self.set_anim("jump", 3 / dur, [2, 3, 4], loop=False)
        t = 0.0
        while t < dur:
            t = min(dur, t + self.dt)
            if aim:
                x1, y1 = aim()
            e = 1 - (1 - t / dur) ** 2
            self.y = y0 + (y1 - y0) * e
            self.x = x0 + (x1 - x0) * e
            yield

    def cursor_height(self) -> float:
        """How far the cursor is above the floor, in sprite pixels."""
        return (self.floor() - QCursor.pos().y()) / self.settings.scale

    def hold_cursor(self, off: QPointF) -> None:
        if winapi.mouse_button_down():
            raise Stop                          # user fights back: let go
        self.holding = True
        self.follow_mouth(off)
        QCursor.setPos(round(self.x + off.x()), round(self.y + off.y()))

    def leap_at_cursor(self):
        """Jump up to the cursor, as high as it is, and bite it. If she gets it she brings it
        down; returns where it hangs from (relative to her), or None when she missed."""
        s = self.settings.scale
        self.facing = 1 if QCursor.pos().x() >= self.x else -1
        yield from self.wiggle("jump")
        yield from self.play_once("jump", 10, [1])
        c = QCursor.pos()
        if winapi.mouse_button_down() or self.cursor_height() < 60:
            return None                         # no longer up there
        d = self.facing = 1 if c.x() >= self.x else -1
        mx, mup = MOUTH_POSE[("jump", 4)]
        lo, hi = self.bounds()
        spot = [float(c.x()), float(c.y())]

        def aim():                              # she can correct a bit in the air, so you can dodge
            c, reach = QCursor.pos(), 260 * s * self.dt
            spot[0] += max(-reach, min(reach, c.x() - spot[0]))
            spot[1] += max(-reach, min(reach, c.y() - spot[1]))
            return max(lo, min(hi, spot[0] - d * mx * s)), min(self.floor() - 25 * s, spot[1] + mup * s)

        self.airborne = True
        off = None
        try:
            x1, y1 = aim()
            yield from self.rise(y1, x1, aim)
            m, c = self.mouth(), QCursor.pos()
            if math.hypot(m.x() - c.x(), m.y() - c.y()) < 50 * s and not winapi.mouse_button_down():
                self.emit("✦", QColor(240, 200, 80), size=16, up=10, life=0.5)
                if self.settings.steal_mouse:
                    off = QPointF(c.x() - self.x, c.y() - self.y)
            self.set_anim("jump", 8, [6])
            self.vy = 0.0
            while self.y < self.floor():
                self.vy += 2200 * self.dt
                self.y = min(self.floor(), self.y + self.vy * self.dt)
                if off is not None:
                    self.hold_cursor(off)
                yield
        finally:
            self.airborne = False
            self.vy = 0.0
        self.set_anim("jump", 8, [7, 0], loop=False)
        while not self.anim_done:
            if off is not None:
                self.hold_cursor(off)
            yield
        return off

    def snatch_cursor(self):
        """Grab the cursor, near the floor. Returns where it hangs from."""
        self.set_anim("play", 8, [3])
        off = self.mouth_offset()
        start = QCursor.pos()
        k = 0.0
        while k < 1:
            if winapi.mouse_button_down():
                raise Stop
            self.holding = True
            k = min(1, k + self.dt / 0.2)
            e = 1 - (1 - k) ** 3
            QCursor.setPos(round(start.x() + (self.x + off.x() - start.x()) * e),
                           round(start.y() + (self.y + off.y() - start.y()) * e))
            yield
        return off

    def shake_step(self) -> int:
        n = len(self.shake_mouth)
        return round((max(-1.0, min(1.0, self.shake or 0.0)) + 1) / 2 * (n - 1))

    def shake_cursor(self, off: QPointF, bursts: int = 3):
        """Cursor between her teeth: shake it from side to side like prey, then let go."""
        s = self.settings.scale
        self.set_anim("play", 8, [3])
        while self.bridging:
            self.hold_cursor(off)
            yield
        grip = 0.0                              # eases the cursor into her teeth
        for n in range(bursts):
            self.emit("grr", QColor(150, 120, 100), size=10, up=30, spread=20, life=0.9)
            swings = random.choice([2, 2.5, 3])
            dur, t = swings / 3.6, 0.0
            while t < dur + 0.22:               # shake, then hold still for a moment
                t += self.dt
                k = min(1.0, t / dur)
                strength = math.sin(math.pi * min(1.0, k * 1.3 + 0.1)) ** 0.5 if k < 0.69 else (1 - k) / 0.31
                self.shake = max(0.0, min(1.0, strength)) * math.sin(2 * math.pi * 3.6 * min(t, dur))
                lean = SHAKE_LEAN * self.shake * (self.sprite_floor - self.shake_mouth[self.shake_step()][1])
                mx, my = self.shake_mouth[self.shake_step()]
                grip = min(1.0, grip + self.dt / 0.15)
                goal = QPointF(self.facing * (mx - self.cell_w / 2 + lean) * s, (my - self.sprite_floor) * s)
                off += (goal - off) * grip
                if winapi.mouse_button_down():
                    raise Stop
                self.holding = True
                QCursor.setPos(round(self.x + off.x()), round(self.y + off.y()))
                yield
        self.shake = None
        self.holding = False

    def b_play_with_cursor(self, timeout: float = 14):
        """Chase the cursor, pounce on it or jump up to it."""
        t = 0.0
        run = False
        self.speed = 0.0
        s = self.settings.scale
        self.emit("?", QColor(220, 120, 60), size=18, up=30, life=0.8)
        while t < timeout:
            dx = QCursor.pos().x() - self.x
            high = self.cursor_height()
            off = None
            if abs(dx) < 110 * s and high < CHASE_REACH:
                self.speed = 0.0
                self.facing = 1 if dx >= 0 else -1
                if high > 70:
                    off = yield from self.leap_at_cursor()
                else:
                    yield from self.wiggle()
                    yield from self.pounce(max(0, abs(dx) - 40 * s))
                    c = QCursor.pos()
                    if self.settings.steal_mouse and not winapi.mouse_button_down() \
                            and self.cursor_height() < 90 and abs(c.x() - self.x - self.facing * 30 * s) < 65 * s:
                        off = yield from self.snatch_cursor()
                    else:
                        yield from self.wait(0.4)    # missed!
                if off is not None:             # got it!
                    yield from self.shake_cursor(off)
                    self.emit("♪", QColor(200, 110, 150), size=18)
                    yield from self.b_sit(random.uniform(2, 4))
                    return
                if random.random() < 0.2:
                    yield from self.roll(2)
                t += 1.2
                continue
            arrived = abs(dx) <= 40
            if not arrived:
                run = abs(dx) > (120 if run else 220)
                far = abs(dx) > 700              # on the other monitor: hurry up
                arrived = self.stride(QCursor.pos().x(), run,
                                      RUN_SPEED * (1.7 if far else 1) if run else WALK_SPEED * 1.4)
            if arrived:
                if self.anim != "sit":
                    self.set_anim("sit", 4, [0])
                else:
                    self.looking = True
            t += self.dt * (0.4 if run and not arrived else 1)
            yield

    def b_steal_mouse(self):
        """Run under the cursor, jump up to it, snatch it and carry it away for a bit."""
        if winapi.mouse_button_down():
            return
        self.emit("!", QColor(220, 90, 60), size=22, up=30, life=0.8)
        s = self.settings.scale
        off, tries, t = None, 0, 0.0
        while off is None:
            dx = QCursor.pos().x() - self.x
            if abs(dx) < (80 * s if self.cursor_height() > 70 else 40 * s):
                if winapi.mouse_button_down() or tries >= 3:
                    return
                tries += 1
                self.speed = 0.0
                if self.cursor_height() > 70:
                    off = yield from self.leap_at_cursor()
                else:
                    off = yield from self.snatch_cursor()
                continue
            if self.stride(QCursor.pos().x(), True, RUN_SPEED * (1.7 if abs(dx) > 700 else 1.2)):
                return                          # as far as she can go, and still no mouse
            t += self.dt
            if t > 14:
                return
            yield

        lo, hi = self.bounds()
        target = lo if self.x - lo > hi - self.x else hi
        target = self.x + max(-500, min(500, target - self.x))
        try:
            yield from self.move_to(target, run=True, carry=lambda: self.hold_cursor(off))
            yield from self.shake_cursor(off, random.randint(2, 4))
        except Stop:
            pass
        self.holding = False
        self.shake = None
        self.emit("♪", QColor(200, 110, 150), size=18)
        yield from self.b_sit(random.uniform(2, 4))

    def b_steal_window(self):
        """Run to a random corner of the active window, leap up, bite it, drop down
        with it and only then carry it off the side of the screen."""
        hwnd = winapi.stealable_foreground_window()
        if not hwnd:
            return
        was_max = winapi.is_zoomed(hwnd)
        rect = winapi.window_rect(hwnd)
        if not rect or not winapi.is_draggable(hwnd):
            return
        mid = ((rect[0] + rect[2]) / 2, (rect[1] + rect[3]) / 2)

        def on(scr):                               # rect is in real pixels
            g, r = scr.geometry(), scr.devicePixelRatio()
            return g.left() <= mid[0] < g.left() + g.width() * r and g.top() <= mid[1] < g.top() + g.height() * r
        scr = next((x for x in QGuiApplication.screens() if on(x)), None)
        if scr is None:
            return
        dpr = scr.devicePixelRatio()
        g = scr.geometry()

        def lx(px): return g.left() + (px - g.left()) / dpr
        def ly(py): return g.top() + (py - g.top()) / dpr
        def px(x): return g.left() + (x - g.left()) * dpr
        def py(y): return g.top() + (y - g.top()) * dpr

        w_ph, h_ph = rect[2] - rect[0], rect[3] - rect[1]
        inset = 12 * dpr
        lo, hi = self.bounds()
        s = self.settings.scale
        mx, mup = MOUTH_POSE[("jump", 4)]          # her mouth at the top of the jump
        avail = scr.availableGeometry()
        fills = was_max or (w_ph >= 0.95 * g.width() * dpr and h_ph >= 0.9 * g.height() * dpr)

        def reach(right: bool, top: bool):
            """(way to face, x, y) for biting this corner, or None if she can't get there."""
            x = lx(rect[2] - inset if right else rect[0] + inset)
            y = ly(rect[1] + 2 * inset if top else rect[3] - inset)
            if fills:                              # its edges are just past those of the screen
                x = max(g.left() + 12, min(g.left() + g.width() - 12, x))
                y = max(g.top() + 24, y)
                x = max(lo - mx * s, min(hi + mx * s, x))
            y = min(y, avail.bottom() - 12)
            if y < avail.top() + (0 if top else 60) or not avail.left() <= x <= avail.right():
                return None
            for face in ((-1, 1) if right else (1, -1)):
                if lo <= x - face * mx * s <= hi:
                    return face, x, y
            return None

        corners = [(right, top) for right in (False, True) for top in (False, True)]
        random.shuffle(corners)
        corner = next((c for c in corners if reach(*c)), None)
        if corner is None:
            return
        d, corner_x, corner_y = reach(*corner)
        # She carries the window ahead of her, so that it slides off-screen.
        go_right = not corner[0]
        grip = (px(corner_x) - rect[0], py(corner_y) - rect[1])   # where in the window her teeth are

        self.emit("!", QColor(220, 90, 60), size=22, up=30, life=0.8)
        yield from self.move_to(corner_x - d * mx * s, run=True)
        self.facing = d
        self.set_anim("sit", 4, [6])               # look up at it
        yield from self.wait(0.6)
        yield from self.wiggle("jump")
        yield from self.play_once("jump", 10, [1])
        # closed, minimised or moved by the user in the meantime? Then never mind.
        if not winapi.is_draggable(hwnd) or winapi.window_rect(hwnd) != rect or winapi.mouse_button_down():
            return

        off = QPointF(d * mx * s, -mup * s)        # mouth relative to the cat, eased between poses

        def carry():
            if not winapi.is_draggable(hwnd):
                raise Stop
            self.follow_mouth(off)
            winapi.move_window(hwnd, px(self.x + off.x()) - grip[0], py(self.y + off.y()) - grip[1])

        self.airborne = True
        try:
            top_y = corner_y + mup * s
            if top_y < self.y - 5:
                yield from self.rise(top_y, corner_x - d * mx * s)
                self.set_anim("jump", 6, [5])      # got it! hang from the corner
            else:
                self.set_anim("bite", 8, [1], loop=False)   # low window: bite from the floor
                off = self.mouth_offset(1)
            self.emit("✦", QColor(240, 200, 80), size=16, up=10, life=0.5)
            self.stolen_windows.setdefault(int(hwnd), (rect[0], rect[1], was_max))
            if self.anim == "jump":
                t = 0.0
                while t < 0.7:                     # dangle: the corner stays put, she swings
                    t += self.dt
                    self.follow_mouth(off)
                    self.x = corner_x - off.x() + 3 * math.sin(t * 14) * (1 - t / 0.7)
                    self.y = min(self.floor(), corner_y - off.y())
                    yield
                self.set_anim("jump", 8, [6])
            self.vy = 0
            while self.y < self.floor():           # her weight pulls the window down
                self.vy += 1500 * self.dt
                self.y = min(self.floor(), self.y + self.vy * self.dt)
                carry()
                yield
            self.vy = 0
        finally:
            self.airborne = False
        if self.anim == "jump":
            self.set_anim("jump", 8, [7, 0], loop=False)
        t = 0.0
        while t < 0.35:
            t += self.dt
            carry()
            yield

        # and off she goes, window in her mouth
        keep = 150
        d = 1 if go_right else -1
        target_corner = (g.left() + g.width() - keep) if go_right else (g.left() + keep)
        self.emit("♪", QColor(200, 110, 150), size=18)
        try:
            yield from self.move_to(target_corner - d * MOUTH["run"][0] * s, run=True, carry=carry)
        except Stop:
            pass
        yield from self.play_once("bite", 6, [1])
        self.facing = -d
        yield from self.b_lick()

    def give_back_windows(self) -> None:
        for hwnd, (x, y, was_max) in list(self.stolen_windows.items()):
            if winapi.is_window(hwnd):
                winapi.move_window(hwnd, x, y)
                if was_max and not winapi.is_zoomed(hwnd):
                    winapi.maximize(hwnd)
        self.stolen_windows.clear()

    # ---------------------------------------------------------------- petting
    def update_hover(self) -> None:
        """Track the cursor stroking over her; enough stroking starts petting."""
        c = QCursor.pos()
        s = self.settings.scale
        x1, y1, x2, y2 = self.boxes[self.node]
        half = self.cell_w / 2
        fx = (c.x() - self.x) * self.facing / s + half      # cursor in sprite pixels
        fy = (c.y() - self.y) / s + self.sprite_floor
        inside = x1 < fx < x2 and y1 < fy < y2
        moved = 0.0
        if inside and not self.holding and self._last_cursor is not None and not winapi.mouse_button_down():
            moved = abs(c.x() - self._last_cursor.x()) + abs(c.y() - self._last_cursor.y())
            moved = min(moved, 80)
        self._last_cursor = c
        self.stroke = min(500.0, max(0.0, self.stroke + moved - 140 * self.dt))
        if self.behavior_name == "petting":
            self.pet_phase += moved * 0.06
        if self.stroke > 110 and self.behavior_name not in ("mouse", "window", "fall", "petting"):
            self.start(self.b_being_petted(), "petting")

    def b_being_petted(self):
        """Hover-stroking: she leans into your hand, rubs, and melts down if you keep going."""
        lying = self.anim == "lie"
        # Already on her feet? Then she doesn't sit down first. (And she keeps facing
        # the way she was: turning round under your hand looks wrong.)
        standing = self.anim in ("walk", "run", "bite")
        mode = None
        enjoy = quiet = heart_t = purr_t = 0.0
        while quiet < 1.6:
            stroking = self.stroke > 30
            if stroking:
                quiet = 0.0
                enjoy += self.dt
            else:
                quiet += self.dt
            if lying or enjoy > 6:
                want = "melted"                 # lying down, blissed out
            elif standing or mode == "rub" or enjoy > 1.5:
                want = "rub"                    # gets up and rubs against your hand
            else:
                want = "enjoy"                  # sits and closes her eyes
            if want != mode:
                mode = want
                if mode == "melted":
                    self.set_anim("pet", 0.8, [6, 7])
                elif mode == "rub":
                    self.set_anim("pet", 2.2, [4, 5])    # same head tilt: a gentle nuzzle
                else:
                    self.set_anim("pet", 2, [0, 1])
            heart_t += self.dt
            purr_t += self.dt
            if stroking and heart_t > 0.55:
                heart_t = 0
                self.emit("♥", QColor(230, 90, 120), size=random.randint(13, 20), up=45, spread=25)
            if stroking and purr_t > 1.3:
                purr_t = 0
                self.emit(random.choice(["prrr", "purr", "prrrr"]), QColor(150, 120, 100), size=10, up=30,
                          spread=30, life=1.6)
            yield
        self.pet_phase = 0.0
        self.behavior_name = "after petting"    # can be petted again right away
        if mode == "melted":
            # stays down and dozes off
            self.set_anim("lie", 1, [2])
            yield from self.wait(1.5)
            yield from self.b_lie()
        else:
            yield from self.play_once("pet", 3, [1, 0])
            yield from self.b_sit(random.uniform(2, 5))

    def b_petted(self):
        """A click: a quick happy head-rub."""
        self.set_anim("pet", 2.5, [0, 1])
        for _ in range(3):
            self.emit("♥", QColor(230, 90, 120), size=random.randint(14, 20), up=45)
            yield from self.wait(0.4)
        yield from self.b_sit(random.uniform(2, 5))

    def b_fall(self):
        self.set_anim("jump", 8, [6])
        while self.y < self.floor():
            self.vy += 2600 * self.dt
            self.y = min(self.floor(), self.y + self.vy * self.dt)
            yield
        self.vy = 0
        yield from self.play_once("jump", 7, [7, 0])
        yield from self.b_sit(random.uniform(1, 3))

    # ------------------------------------------------------------------ brain
    def choose_next(self) -> None:
        now = time.monotonic()
        idle = winapi.idle_seconds()
        if idle > 120 and random.random() < 0.8:
            self.start(self.b_lie(sleepy=True), "sleep")
            return
        lvl = self.settings.naughtiness  # 0 braaf, 1 normaal, 2 chaos
        mouse_w = [0, 5, 18][lvl] if self.settings.steal_mouse and now > self.cooldowns["mouse"] else 0
        win_w = [0, 4, 14][lvl] if self.settings.steal_windows and now > self.cooldowns["window"] else 0
        options = [
            ("sit", 26, lambda: self.b_sit()),
            ("watch", 16 if self.cursor_active() else 0, lambda: self.b_watch()),
            ("lie", 14, lambda: self.b_lie()),
            ("lick", 10, lambda: self.b_lick()),
            ("walk", 22, lambda: self.b_wander(False)),
            ("run", 5, lambda: self.b_wander(True)),
            ("zoomies", 3, lambda: self.b_zoomies()),
            ("play", 6, lambda: self.b_play()),
            ("jump", 3, lambda: self.b_jump()),
            ("chase", 7, lambda: self.b_play_with_cursor()),
            ("mouse", mouse_w, lambda: self.b_steal_mouse()),
            ("window", win_w, lambda: self.b_steal_window()),
        ]
        options = [o for o in options if o[1] > 0]
        name, _, make = random.choices(options, weights=[o[1] for o in options])[0]
        if name == "mouse":
            self.cooldowns["mouse"] = now + [0, 240, 60][lvl]
        if name == "window":
            self.cooldowns["window"] = now + [0, 600, 120][lvl]
        self.start(make(), name)

    def do_now(self, name: str) -> None:
        """Force a behaviour (from the tray menu)."""
        makers = {
            "mouse": self.b_steal_mouse, "window": self.b_steal_window, "sleep": lambda: self.b_lie(True),
            "zoomies": self.b_zoomies, "play": self.b_play_with_cursor, "lick": self.b_lick,
            "jump": self.b_jump, "watch": lambda: self.b_watch(20),
        }
        self.start(makers[name](), name)

    def come_here(self) -> None:
        c = QCursor.pos()
        scr = QGuiApplication.screenAt(c) or QGuiApplication.primaryScreen()
        r = scr.availableGeometry()
        self.x = float(max(r.left() + 60, min(r.right() - 60, c.x())))
        self.y = float(c.y() - 40)
        self.vy = 0
        self.start(self.b_fall(), "fall")

    # ------------------------------------------------------------------- loop
    def tick(self) -> None:
        now = time.monotonic()
        self.dt = min(0.1, now - self._last)
        self._last = now

        if self._dragging:
            c = QCursor.pos()
            self.x = c.x() - self._grab_offset.x()
            self.y = c.y() - self._grab_offset.y()
        else:
            if self.behavior is None:
                self.choose_next()
            try:
                next(self.behavior)
            except (StopIteration, Stop):
                self.behavior = None
            self.update_hover()
            lo, hi = self.bounds()
            self.x = max(lo, min(hi, self.x))  # never off-screen
            # keep her on the floor of whichever screen she's on
            if self.airborne:
                pass
            elif self.behavior_name != "fall" and self.y < self.floor() - 80:
                self.vy = 0
                self.start(self.b_fall(), "fall")
            elif self.behavior_name != "fall" or self.y > self.floor():
                # the next monitor's taskbar may be a little higher or lower: step over it
                gap = self.floor() - self.y
                step = max(120.0, abs(gap) * 8) * self.dt
                self.y += max(-step, min(step, gap))

        self._advance_anim()
        for p in self.particles:
            p.x += p.vx * self.dt
            p.y += p.vy * self.dt
            p.life -= self.dt
        self.particles = [p for p in self.particles if p.life > 0]

        self._raise_t += self.dt
        if self._raise_t > 3:
            self._raise_t = 0
            self.raise_()
        self.sync_window()
        self.update()

    # ------------------------------------------------------------------ input
    def mousePressEvent(self, e):
        if e.button() == Qt.LeftButton:
            self._press_pos = e.globalPosition().toPoint()
            self._grab_offset = QPointF(self._press_pos.x() - self.x, self._press_pos.y() - self.y)

    def mouseMoveEvent(self, e):
        if self._press_pos is None:
            return
        if not self._dragging and (e.globalPosition().toPoint() - self._press_pos).manhattanLength() > 6:
            self._dragging = True
            self.behavior = None
            self.set_anim("jump", 6, [5])   # dangling from your hand

    def mouseReleaseEvent(self, e):
        if e.button() != Qt.LeftButton:
            return
        if self._dragging:
            self._dragging = False
            self.vy = 0
            self.start(self.b_fall(), "fall")
        elif self._press_pos is not None:
            self.start(self.b_petted(), "petted")
        self._press_pos = None

    def contextMenuEvent(self, e):
        tray = getattr(self, "tray_menu", None)
        if tray:
            tray.popup(e.globalPos())

    # ------------------------------------------------------------------ paint
    def paintEvent(self, _):
        p = QPainter(self)
        p.setRenderHint(QPainter.SmoothPixmapTransform)
        p.setRenderHint(QPainter.Antialiasing)
        pm = self.current_pixmap()
        # Small live touches: breathing, pushing into your hand, turning round.
        sx, sy = max(0.45, abs(self.turn)), 1.0
        if self.anim in ("sit", "lie"):
            sy += 0.012 * math.sin(self.clock * 2 * math.pi / 3.2)
        if self.behavior_name == "petting" and self.pet_phase:
            sy += 0.015 * math.sin(self.pet_phase) * min(1.0, self.stroke / 150)
        floor = self.sprite_floor * self.settings.scale
        p.save()
        p.translate(self.width() / 2 + round(self.sway * self.settings.scale), self.height())   # whole pixels: sharp
        p.scale(sx, sy)
        if self.shake is not None and not self.hops:
            p.shear(-SHAKE_LEAN * self.shake * self.facing, 0)     # paws stay put
        if sy != 1.0 and sx > 0.99:
            # stretched a hair: enlarge with hard pixels first, so it doesn't go blurry
            if self._big[0] != pm.cacheKey():
                self._big = (pm.cacheKey(), pm.scaled(pm.width() * 3, pm.height() * 3,
                                                      Qt.IgnoreAspectRatio, Qt.FastTransformation))
            big = self._big[1]
            p.drawPixmap(QRectF(-pm.width() / 2, -floor, pm.width(), pm.height()), big, QRectF(big.rect()))
        else:
            p.drawPixmap(QPointF(-pm.width() / 2, -floor), pm)
        p.restore()
        ox, oy = self.x - self.width() / 2, self.y - self.height()
        for part in self.particles:
            c = QColor(part.color)
            c.setAlphaF(max(0.0, min(1.0, part.life / 0.6)))
            p.setPen(c)
            f = QFont("Segoe UI Symbol", round(part.size * self.settings.scale))
            f.setBold(True)
            p.setFont(f)
            p.drawText(QRectF(part.x - ox - 20, part.y - oy - 20, 40, 40), Qt.AlignCenter, part.text)
        p.end()
