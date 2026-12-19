"""Drawing, matched to the reference reel.

Idle string: a thin near-white line with a faint tint, small ruler ticks along one side, a little ring
and an end cap at each end. While you stretch it: a dotted line between two orange pinch rings.
Plucked: it lights up in its note's colour and vibrates as a braid of travelling waves, with an
electric jitter right after the hit, throwing off sparks and little falling streaks. Hands: green
bones, red joints, white rings on the thumb and index tips.

Glows are drawn on a quarter-size layer, blurred and added (cheap); the sharp lines at full size.
"""
from dataclasses import dataclass
import colorsys
import math
import random

import cv2
import numpy as np

from . import text
from .hands import HAND_LINKS, INDEX_TIP, THUMB_TIP
from .music import note_name
from .synth import BY_KEY

WHITE = (255, 255, 255)
ORANGE = (40, 170, 255)                 # BGR: the ring on a held pinch
BONE = (40, 205, 40)
JOINT = (30, 30, 200)
GLOW_SCALE = 4
VIBRATE_FOR = 1.8                       # s


def note_color(midi):
    """Saturated colour for a note: pitch classes spread round the colour wheel (circle of fifths)."""
    hue = ((midi % 12) * 7 % 12) / 12.0
    r, g, b = colorsys.hsv_to_rgb(hue, 0.75, 1.0)
    return int(b * 255), int(g * 255), int(r * 255)


def _mix(a, b, k):
    return tuple(int(x + (y - x) * k) for x, y in zip(a, b))


def _scale_color(c, k):
    return tuple(int(min(255, x * k)) for x in c)


class WaveSim:
    """A string as N beads on a line (1-D wave equation, ends fixed, damped). Visual only.

    strike() bends it at the hit point towards where the finger was going (a triangle, like a
    plucked string) and gives it a kick there; step() lets it spring back and ring out. The
    fundamental is a few Hz so the motion is visible at 30 FPS; higher notes ring a bit faster.
    """
    N = 40

    def __init__(self, midi):
        pitch = min(max((midi - 48) / 36, 0.0), 1.0)
        self.c = 2 * (3.2 + 2.8 * pitch)          # wave speed for a 3.2-6 Hz fundamental
        self.gamma = 3.0                          # overall damping (amplitude halves in ~0.45 s)
        self.beta = 0.0015                        # extra damping of the small wiggles
        self.u = np.zeros(self.N)
        self.v = np.zeros(self.N)
        self.history = []
        self.plucked_at = None
        self._s = np.linspace(0, 1, self.N)
        self._dx = self._s[1]

    def strike(self, pos, direction, when):
        pos = float(np.clip(pos, 0.05, 0.95))
        s = self._s
        tri = np.where(s < pos, s / pos, (1 - s) / (1 - pos))
        self.u += direction * 0.6 * tri
        self.v += direction * 1.2 * self.c * np.exp(-((s - pos) / 0.06) ** 2)
        self.u[0] = self.u[-1] = self.v[0] = self.v[-1] = 0.0
        self.plucked_at = when

    def step(self, dt):
        dt = min(dt, 0.1)
        self.history = ([self.u.copy()] + self.history)[:2]
        n = max(1, int(math.ceil(dt / (0.5 * self._dx / self.c))))
        h = dt / n
        inv = 1 / self._dx ** 2
        u, v = self.u, self.v
        for _ in range(n):
            lap = np.zeros_like(u)
            lap[1:-1] = (u[2:] - 2 * u[1:-1] + u[:-2]) * inv
            lv = np.zeros_like(v)
            lv[1:-1] = (v[2:] - 2 * v[1:-1] + v[:-2]) * inv
            v += h * (self.c * self.c * lap - self.gamma * v + self.beta * lv)
            v[0] = v[-1] = 0.0
            u += h * v
            u[0] = u[-1] = 0.0

    def shapes(self):
        """Current shape plus the previous two (trails)."""
        return [self.u] + self.history


@dataclass
class Spark:
    x: float
    y: float
    vx: float
    vy: float
    born: float
    life: float
    color: tuple
    size: float
    streak: bool


class Renderer:
    def __init__(self, frame_size, note_style="solfej", dim=0.85):
        self.w, self.h = frame_size
        self.sparks = []
        self.flashes = []                           # (x, y, born, colour): the hit itself
        self.note_style = note_style
        self.labels = False                         # the reel has no text on screen
        self.dim = dim
        self.scale = max(1.0, self.h / 720)
        self._rng = np.random.default_rng(5)

    # -- sparks ---------------------------------------------------------------------------------
    def _spawn(self, p, color, now, speed=1.0, streak_bias=0.4):
        ang = random.uniform(0, 2 * math.pi)
        v = random.uniform(20, 170) * speed * self.scale
        streak = random.random() < streak_bias
        col = random.choice((WHITE, color, _mix(color, WHITE, 0.5)))
        self.sparks.append(Spark(float(p[0]), float(p[1]), math.cos(ang) * v, math.sin(ang) * v - 25 * self.scale,
                                 now, random.uniform(0.5, 1.4), col, random.uniform(1.0, 2.2) * self.scale, streak))

    def burst(self, string, point, strength, now, count=None):
        """Sparks thrown off along the string, most of them near where it was plucked."""
        color = note_color(string.midi)
        self.flashes.append((float(point[0]), float(point[1]), now, color, strength))
        e = string.b - string.a
        t0 = float(np.dot(np.asarray(point) - string.a, e) / max(float(np.dot(e, e)), 1e-9))
        for _ in range(count or int(25 + 45 * strength)):
            t = float(np.clip(random.gauss(t0, 0.25), 0, 1))
            self._spawn(string.a + t * e, color, now, speed=0.6 + strength)

    def trail(self, string, now):
        """A soft sprinkle along a brand-new string."""
        color = note_color(string.midi)
        for t in np.linspace(0.05, 0.95, 16):
            self._spawn(string.a + t * (string.b - string.a), color, now, speed=0.4, streak_bias=0.1)

    def _update_sparks(self, now, dt):
        alive = []
        drag = math.exp(-dt * 2.2)
        for s in self.sparks:
            if now - s.born > s.life:
                continue
            s.x += s.vx * dt
            s.y += s.vy * dt
            s.vx *= drag
            s.vy = s.vy * drag + 70 * dt * self.scale          # they drift down like embers
            alive.append(s)
        self.sparks = alive[-1500:]

    # -- string shape ---------------------------------------------------------------------------
    def strands(self, string, now, dt=0.0):
        """-> (list of polylines, energy). One straight line at rest. After a pluck the string is a
        little physics simulation (WaveSim): it's bent where the finger hit it, springs back through,
        and rings out. The last two shapes are drawn too, as fading trails (the reel's braid)."""
        s = np.linspace(0, 1, WaveSim.N)
        base = string.a[None, :] + s[:, None] * (string.b - string.a)[None, :]
        age = now - string.plucked_at
        if string.length < 2 or age > VIBRATE_FOR:
            string.wave = None
            return [base], 0.0
        sim = string.wave
        if sim is None or sim.plucked_at != string.plucked_at:     # a new hit (also on a ringing string)
            if sim is None:
                sim = string.wave = WaveSim(string.midi)
            sim.strike(string.pluck_pos, string.direction, string.plucked_at)
        if dt > 0:
            sim.step(dt)
        env = math.exp(-age / 0.6) * string.strength
        e = (string.b - string.a) / string.length
        normal = np.array([-e[1], e[0]])
        amp = 2.0 * min(46.0 * self.scale, 0.14 * string.length) * string.strength
        jitter = math.exp(-age / 0.1) * string.strength              # electric crackle right after the hit
        lines = []
        for k, u in enumerate(sim.shapes()):
            d = amp * u
            if jitter > 0.05 and k == 0:
                d = d + jitter * 7 * self.scale * self._rng.standard_normal(WaveSim.N) * np.sin(np.pi * s)
            lines.append(base + d[:, None] * normal[None, :])
        return lines, env

    # -- drawing --------------------------------------------------------------------------------
    def draw(self, frame, field, hands, now, dt, show_hands=True):
        self._update_sparks(now, dt)
        if self.dim < 1:
            cv2.convertScaleAbs(frame, dst=frame, alpha=self.dim)
        gw, gh = self.w // GLOW_SCALE, self.h // GLOW_SCALE
        glow = np.zeros((gh, gw, 3), np.uint8)
        q = 16 / GLOW_SCALE
        shapes = []
        for string in field.strings:
            lines, env = self.strands(string, now, dt)
            color = note_color(string.midi)
            idle = _mix(WHITE, color, 0.28)
            if env > 0.3 and random.random() < 0.5 * env:              # keeps shedding sparks while ringing
                t = random.random()
                self._spawn(string.a + t * (string.b - string.a), color, now, speed=0.5)
            fresh = max(0.0, 1 - (now - string.born) / 0.6)
            g = max(env, 0.35 * fresh)
            for line in lines:
                gcol = _scale_color(color, 0.25 + 0.75 * g) if env > 0 else _scale_color(idle, 0.22 + 0.5 * fresh)
                thick = max(1, int(round((1 + 1.2 * g) * self.scale)))
                cv2.polylines(glow, [np.round(line * q).astype(np.int32)], False, gcol, thick, cv2.LINE_AA, shift=4)
            shapes.append((string, lines, env, color, idle))

        s = field.stretch
        if s is not None and s.a is not None:
            cv2.line(glow, tuple(np.round(s.a / GLOW_SCALE).astype(int)), tuple(np.round(s.b / GLOW_SCALE).astype(int)),
                     (70, 70, 70), 1, cv2.LINE_AA)

        self.flashes = [f for f in self.flashes if now - f[2] < 0.18]
        for x, y, born, color, strength in self.flashes:          # bright pop where the finger hit
            k = 1 - (now - born) / 0.18
            cv2.circle(glow, (int(x / GLOW_SCALE), int(y / GLOW_SCALE)), max(1, int((1.5 + 2 * strength) * k)),
                       _mix(color, WHITE, 0.5), -1, cv2.LINE_AA)
        for sp in self.sparks:
            k = 1 - (now - sp.born) / sp.life
            cv2.circle(glow, (int(sp.x / GLOW_SCALE), int(sp.y / GLOW_SCALE)), 1,
                       _scale_color(sp.color, 0.8 * k), -1, cv2.LINE_AA)

        glow = cv2.GaussianBlur(glow, (0, 0), 2.0)
        glow = cv2.resize(glow, (self.w, self.h), interpolation=cv2.INTER_LINEAR)
        cv2.add(frame, glow, dst=frame)

        for string, lines, env, color, idle in shapes:
            self._string(frame, string, lines, env, color, idle)
        self._sparks(frame, now)
        if s is not None and s.a is not None:
            self._preview(frame, s.a, s.b, field, now)
        self._grabs(frame, field, now)
        if show_hands:
            self.draw_hands(frame, hands, field)

    def _string(self, frame, string, lines, env, color, idle):
        sc = self.scale
        if env > 0:
            core = _mix(WHITE, color, 0.3)
            for k, line in reversed(list(enumerate(lines))):          # trails first, current shape on top
                c = core if k == 0 else _mix(color, WHITE, 0.55 - 0.15 * k)
                cv2.polylines(frame, [np.round(line * 16).astype(np.int32)], False, c,
                              max(1, int(round((1.8 if k == 0 else 1.0) * sc))), cv2.LINE_AA, shift=4)
        else:
            a, b = string.a, string.b
            cv2.line(frame, (int(a[0]), int(a[1])), (int(b[0]), int(b[1])), idle, max(1, int(round(1.5 * sc))),
                     cv2.LINE_AA)
        # ruler ticks on one side (fade out while it vibrates hard)
        if env < 0.35 and string.length > 20:
            u = (string.b - string.a) / string.length
            n = np.array([-u[1], u[0]])
            if n[1] > 0:
                n = -n
            step = 17 * sc
            count = int(string.length / step)
            tick = _scale_color(idle, 0.85)
            for i in range(1, count):
                p = string.a + u * (i * step)
                q = p + n * (5 * sc)
                cv2.line(frame, (int(p[0]), int(p[1])), (int(q[0]), int(q[1])), tick, 1, cv2.LINE_AA)
        # end caps: small ring + a short bar across the string
        u = (string.b - string.a) / max(string.length, 1e-6)
        n = np.array([-u[1], u[0]])
        for end in (string.a, string.b):
            c = (int(end[0]), int(end[1]))
            cv2.circle(frame, c, max(3, int(4 * sc)), WHITE, 1, cv2.LINE_AA)
            p, q = end + n * 7 * sc, end - n * 7 * sc
            cv2.line(frame, (int(p[0]), int(p[1])), (int(q[0]), int(q[1])), idle, 1, cv2.LINE_AA)
        if self.labels:
            self._label(frame, string, color)

    def _sparks(self, frame, now):
        for sp in self.sparks:
            k = 1 - (now - sp.born) / sp.life
            if k <= 0.05:
                continue
            col = _scale_color(sp.color, 0.4 + 0.6 * k)
            if sp.streak:                                   # short falling streak
                v = np.array([sp.vx, sp.vy])
                n = float(np.linalg.norm(v))
                d = v / n * 6 * self.scale if n > 1 else np.array([0, 6 * self.scale])
                cv2.line(frame, (int(sp.x), int(sp.y)), (int(sp.x - d[0]), int(sp.y - d[1])), col, 1, cv2.LINE_AA)
            else:
                cv2.circle(frame, (int(sp.x), int(sp.y)), max(1, int(sp.size * 0.6)), col, -1, cv2.LINE_AA)

    def _label(self, frame, string, color):
        u = (string.b - string.a) / max(string.length, 1e-6)
        n = np.array([-u[1], u[0]])
        if n[1] > 0:
            n = -n
        p = string.mid + n * 24 * self.scale
        label = note_name(string.midi + BY_KEY[string.instrument].shift, self.note_style)
        px = int(15 * self.scale)
        tw, th = text.size(label, px)
        text.put(frame, label, p[0] - tw / 2, p[1] - th / 2, px, _mix(color, WHITE, 0.6), stroke=2,
                 stroke_color=(0, 0, 0))

    def _preview(self, frame, a, b, field, now):
        """While stretching: a dotted line between the pinches (the pinch rings come from draw_hands)."""
        length = float(np.linalg.norm(b - a))
        step = 9 * self.scale
        for i in range(int(length / step) + 1):
            p = a + (b - a) * min(i * step / max(length, 1e-6), 1)
            cv2.circle(frame, (int(p[0]), int(p[1])), max(1, int(1.3 * self.scale)), WHITE, -1, cv2.LINE_AA)
        if self.labels:
            midi = field.preview_midi()
            if midi is not None:
                label = note_name(midi + BY_KEY[field.instrument].shift, self.note_style)
                px = int(26 * self.scale)
                tw, th = text.size(label, px)
                mid = (a + b) / 2
                text.put(frame, label, mid[0] - tw / 2, mid[1] - th - 22 * self.scale, px, WHITE, stroke=3,
                         stroke_color=(0, 0, 0))

    def _grabs(self, frame, field, now):
        """A held string end gets the orange ring (as in the reel); red when it's short enough to delete."""
        for grab in field.grabs.values():
            s = grab.string
            dying = field.too_short(s)
            color = (60, 60, 255) if dying else ORANGE
            points = {"a": [s.a], "b": [s.b], "move": [s.a, s.b]}[grab.end]
            for p in points:
                c = (int(p[0]), int(p[1]))
                cv2.circle(frame, c, int(7 * self.scale), color, 2, cv2.LINE_AA)
                cv2.circle(frame, c, int(11 * self.scale), color, 1, cv2.LINE_AA)
            if dying:
                cv2.line(frame, tuple(np.round(s.a).astype(int)), tuple(np.round(s.b).astype(int)), color,
                         max(2, int(2 * self.scale)), cv2.LINE_AA)
            elif self.labels:
                self._label(frame, s, note_color(s.midi))

    def draw_hands(self, frame, hands, field=None):
        """Green bones, red joints, white rings on thumb and index tips, orange ring on a pinch."""
        sc = self.scale
        bone = max(2, int(round(2.4 * sc)))
        joint = max(3, int(round(4.5 * sc)))
        for hand in hands:
            pts = np.round(hand.points).astype(int)
            for a, b in HAND_LINKS:
                cv2.line(frame, tuple(pts[a]), tuple(pts[b]), BONE, bone, cv2.LINE_AA)
            for p in pts:
                cv2.circle(frame, tuple(p), joint, JOINT, -1, cv2.LINE_AA)
            if hand.pinch:
                pp = hand.pinch_point
                c = (int(pp[0]), int(pp[1]))
                cv2.circle(frame, c, int(6 * sc), ORANGE, 2, cv2.LINE_AA)
                cv2.circle(frame, c, int(10 * sc), ORANGE, 1, cv2.LINE_AA)
            else:
                for tip in (THUMB_TIP, INDEX_TIP):
                    cv2.circle(frame, tuple(pts[tip]), int(7 * sc), WHITE, max(1, int(1.5 * sc)), cv2.LINE_AA)
