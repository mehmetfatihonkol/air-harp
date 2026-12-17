"""Drawing: glowing strings that vibrate when plucked, sparks, the stretch preview and hand skeletons.

Glows are drawn on a quarter-size layer, blurred and added on top (cheap); the sharp string
cores are drawn at full size with anti-aliasing.
"""
from dataclasses import dataclass
import math
import random

import cv2
import numpy as np

from . import text
from .hands import HAND_LINKS, INDEX_TIP, MIDDLE_TIP
from .music import note_name
from .synth import BY_KEY

WHITE = (255, 255, 255)
GLOW_SCALE = 4
POINTS = 44                                         # points along a vibrating string


def _lighten(color, k):
    return tuple(int(c + (255 - c) * k) for c in color)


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


class Renderer:
    def __init__(self, frame_size, note_style="solfej"):
        self.w, self.h = frame_size
        self.sparks = []
        self.note_style = note_style
        self.labels = True
        self.scale = max(1.0, self.h / 720)

    # -- sparks ---------------------------------------------------------------------------------
    def burst(self, string, point, strength, now, count=None):
        """Sparks shooting along the string from where it was plucked."""
        u = (string.b - string.a) / max(string.length, 1e-6)
        n = np.array([-u[1], u[0]])
        color = BY_KEY[string.instrument].color
        for _ in range(count or int(10 + 18 * strength)):
            direction = random.choice((-1, 1))
            speed = random.uniform(120, 650) * (0.6 + strength) * self.scale
            side = random.gauss(0, 40) * self.scale
            v = u * speed * direction + n * side
            self.sparks.append(Spark(float(point[0]), float(point[1]), float(v[0]), float(v[1]), now,
                                     random.uniform(0.35, 0.85), _lighten(color, random.uniform(0.2, 0.8)),
                                     random.uniform(1.5, 3.2) * self.scale))

    def trail(self, string, now):
        """A row of sparks along a brand-new string (it "lights up")."""
        for k in np.linspace(0.05, 0.95, 14):
            p = string.a + k * (string.b - string.a)
            self.burst(string, p, 0.25, now, count=2)

    def _update_sparks(self, now, dt):
        alive = []
        drag = math.exp(-dt * 3.5)
        for s in self.sparks:
            if now - s.born > s.life:
                continue
            s.x += s.vx * dt
            s.y += s.vy * dt
            s.vx *= drag
            s.vy = s.vy * drag + 60 * dt * self.scale          # a little gravity
            alive.append(s)
        self.sparks = alive[-900:]

    # -- strings --------------------------------------------------------------------------------
    @staticmethod
    def string_points(string, now):
        """Polyline of the string, displaced by its standing-wave vibration after a pluck."""
        s = np.linspace(0, 1, POINTS)
        base = string.a[None, :] + s[:, None] * (string.b - string.a)[None, :]
        age = now - string.plucked_at
        if age > 1.6:
            return base, 0.0
        env = math.exp(-age / 0.45) * string.strength
        u = (string.b - string.a) / max(string.length, 1e-6)
        normal = np.array([-u[1], u[0]])
        amp = min(26.0, 0.07 * string.length) * env
        fvis = 7.0 + 6.0 * min(max((string.midi - 48) / 36, 0), 1)      # higher notes shiver faster
        w = 2 * math.pi * fvis * age
        mode2 = math.sin(2 * math.pi * string.pluck_pos)                # where it was plucked shapes it
        disp = amp * (np.sin(np.pi * s) * math.sin(w) + 0.45 * mode2 * np.sin(2 * np.pi * s) * math.sin(2.1 * w))
        return base + disp[:, None] * normal[None, :], env

    def draw(self, frame, field, hands, now, dt, show_hands=True):
        self._update_sparks(now, dt)
        gw, gh = self.w // GLOW_SCALE, self.h // GLOW_SCALE
        glow = np.zeros((gh, gw, 3), np.uint8)
        cores = []
        for string in field.strings:
            pts, env = self.string_points(string, now)
            color = BY_KEY[string.instrument].color
            fresh = max(0.0, 1 - (now - string.born) / 0.5)
            energy = max(env, fresh)
            thick = max(1, int(round((2 + 5 * energy) * self.scale / GLOW_SCALE * 2)))
            gcol = tuple(int(c * (0.35 + 0.4 * energy)) for c in color)
            cv2.polylines(glow, [np.round(pts / GLOW_SCALE * 16).astype(np.int32)], False, gcol,
                          thick, cv2.LINE_AA, shift=4)
            cores.append((pts, color, energy, string))

        s = field.stretch
        preview = None
        if s is not None and s.a is not None:
            midi = field.preview_midi()
            color = BY_KEY[field.instrument].color
            flicker = 0.75 + 0.25 * math.sin(now * 30)
            seg = np.array([s.a, s.b], float)
            cv2.line(glow, tuple(np.round(seg[0] / GLOW_SCALE).astype(int)),
                     tuple(np.round(seg[1] / GLOW_SCALE).astype(int)),
                     tuple(int(c * 0.6 * flicker) for c in color), 2, cv2.LINE_AA)
            preview = (seg, color, None if midi is None else midi + BY_KEY[field.instrument].shift)

        for sp in self.sparks:
            k = 1 - (now - sp.born) / sp.life
            cv2.circle(glow, (int(sp.x / GLOW_SCALE), int(sp.y / GLOW_SCALE)), max(1, int(sp.size / 2)),
                       tuple(int(c * k * 0.7) for c in sp.color), -1, cv2.LINE_AA)

        glow = cv2.GaussianBlur(glow, (0, 0), 2.2)
        glow = cv2.resize(glow, (self.w, self.h), interpolation=cv2.INTER_LINEAR)
        cv2.add(frame, glow, dst=frame)

        for pts, color, energy, string in cores:
            poly = [np.round(pts * 16).astype(np.int32)]
            core = _lighten(color, 0.55 + 0.45 * energy)
            cv2.polylines(frame, poly, False, color, max(2, int(3 * self.scale)), cv2.LINE_AA, shift=4)
            cv2.polylines(frame, poly, False, core, max(1, int(1.4 * self.scale)), cv2.LINE_AA, shift=4)
            for end in (string.a, string.b):
                p = (int(end[0]), int(end[1]))
                cv2.circle(frame, p, int(5 * self.scale), WHITE, -1, cv2.LINE_AA)
                cv2.circle(frame, p, int(5 * self.scale), color, 2, cv2.LINE_AA)
            if self.labels:
                self._label(frame, string, color, energy)

        for sp in self.sparks:
            k = 1 - (now - sp.born) / sp.life
            if k > 0.3:
                cv2.circle(frame, (int(sp.x), int(sp.y)), max(1, int(sp.size * 0.5)),
                           _lighten(sp.color, 0.6), -1, cv2.LINE_AA)

        if preview is not None:
            self._preview(frame, *preview, now)
        if show_hands:
            self.draw_hands(frame, hands)

    def _label(self, frame, string, color, energy):
        mid = string.mid
        u = (string.b - string.a) / max(string.length, 1e-6)
        n = np.array([-u[1], u[0]])
        if n[1] > 0:
            n = -n                                           # label above the string
        p = mid + n * 22 * self.scale
        label = note_name(string.midi + BY_KEY[string.instrument].shift, self.note_style)
        px = int((15 + 2 * round(3.5 * energy)) * self.scale)          # few sizes -> text cache hits
        tw, th = text.size(label, px)
        text.put(frame, label, p[0] - tw / 2, p[1] - th / 2, px, _lighten(color, 0.5 + 0.5 * energy),
                 stroke=2, stroke_color=(0, 0, 0))

    def _preview(self, frame, seg, color, midi, now):
        a, b = seg
        length = float(np.linalg.norm(b - a))
        dashes = max(2, int(length / (14 * self.scale)))
        for i in range(dashes):
            if i % 2:
                continue
            p = a + (b - a) * i / dashes
            q = a + (b - a) * min(i + 1, dashes) / dashes
            cv2.line(frame, (int(p[0]), int(p[1])), (int(q[0]), int(q[1])), _lighten(color, 0.4),
                     max(2, int(2 * self.scale)), cv2.LINE_AA)
        pulse = 0.5 + 0.5 * math.sin(now * 12)
        for end in (a, b):
            cv2.circle(frame, (int(end[0]), int(end[1])), int((9 + 5 * pulse) * self.scale),
                       _lighten(color, 0.3), 2, cv2.LINE_AA)
        if midi is not None:
            label = note_name(midi, self.note_style)
            px = int(30 * self.scale)
            tw, th = text.size(label, px)
            mid = (a + b) / 2
            text.put(frame, label, mid[0] - tw / 2, mid[1] - th - 26 * self.scale, px,
                     _lighten(color, 0.6), stroke=3, stroke_color=(0, 0, 0))

    def draw_hands(self, frame, hands):
        """Green bones and red joints (like the reel), a ring on the pinch."""
        bone = max(2, int(round(self.h / 360)))
        joint = max(3, int(round(self.h / 200)))
        for hand in hands:
            pts = np.round(hand.points).astype(int)
            for a, b in HAND_LINKS:
                cv2.line(frame, tuple(pts[a]), tuple(pts[b]), (70, 220, 60), bone, cv2.LINE_AA)
            for p in pts:
                cv2.circle(frame, tuple(p), joint, (50, 50, 235), -1, cv2.LINE_AA)
            for tip in (INDEX_TIP, MIDDLE_TIP):
                cv2.circle(frame, tuple(pts[tip]), joint + 3, WHITE, 2, cv2.LINE_AA)
            pp = hand.pinch_point
            c = (int(pp[0]), int(pp[1]))
            if hand.pinch:
                cv2.circle(frame, c, int(13 * self.scale), WHITE, -1, cv2.LINE_AA)
                cv2.circle(frame, c, int(13 * self.scale), (90, 210, 255), 3, cv2.LINE_AA)
            elif hand.ratio < 0.7:                               # getting close: hint
                r = int((10 + 30 * (hand.ratio - 0.3)) * self.scale)
                cv2.circle(frame, c, max(6, r), WHITE, 1, cv2.LINE_AA)
