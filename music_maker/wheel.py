"""GTA-style instrument wheel.

Closed: a small pill at the top centre shows the current instrument. Hold your index fingertip on
it for a moment (or press Tab, or click it) and the wheel opens: the picture darkens and blurs
like GTA's slow-motion, and the instruments sit round a ring. Point your index fingertip at a slice
(or pinch to carry the knob onto it): it lights up, you hear it once your finger rests there, and a
ring fills up round it; when the ring is full (pick_dwell, 1 s) that instrument is chosen. Nothing
changes by just passing over slices. Tab takes the highlighted one at once; drop your hands for a
while to close without changing anything.
"""
import math

import cv2
import numpy as np

from . import icons, text
from .hands import INDEX_TIP
from .synth import INSTRUMENTS

WHITE = (250, 250, 250)
DARK = (18, 16, 14)


class InstrumentWheel:
    def __init__(self, frame_size, dwell=0.8, idle_close=1.6, settle=0.15, pick_dwell=1.0):
        self.w, self.h = frame_size
        self.sc = max(1.0, self.h / 720)
        self.dwell = dwell
        self.idle_close = idle_close
        self.open = False
        self.hover = None                   # slice under the fingertip right now (None = not on one)
        self.settle = settle                # s the fingertip must stay on a slice before you hear it
        self.pick_dwell = pick_dwell        # s on the same slice before it's chosen (a ring fills up)
        self.pick_progress = 0.0
        self._off_since = None              # when the pointer slipped off the slice (tracking jitter)
        self.stable = None                  # last slice the fingertip settled on (pinch picks this)
        self.stable_seen = -1e9
        self._since = None                  # (slice, time it arrived there)
        self.drag_point = None              # where the carried knob is while you hold a pinch
        self.opened_at = 0.0
        self.pill_since = None              # when a fingertip arrived on the pill
        self.pill_progress = 0.0
        self.last_seen = 0.0
        self.center = np.array([self.w / 2, self.h / 2 + 10 * self.sc])
        self.r_in, self.r_out = 0.19 * self.h, 0.44 * self.h
        n = len(INSTRUMENTS)
        self.step = 2 * math.pi / n
        pw, ph = int(250 * self.sc), int(40 * self.sc)
        self.pill = (int(self.w / 2 - pw / 2), int(10 * self.sc), pw, ph)

    # -- geometry -------------------------------------------------------------------------------
    def segment_at(self, point):
        """Index of the slice `point` is on, or None if it's in the middle or outside the ring."""
        v = np.asarray(point, float) - self.center
        dist = float(np.linalg.norm(v))
        if dist < 0.85 * self.r_in or dist > 1.1 * self.r_out:
            return None
        angle = (math.atan2(v[1], v[0]) + math.pi / 2) % (2 * math.pi)    # 0 = straight up, clockwise
        return int((angle + self.step / 2) // self.step) % len(INSTRUMENTS)

    def on_pill(self, point):
        x, y, w, h = self.pill
        return x - 10 <= point[0] <= x + w + 10 and y - 10 <= point[1] <= y + h + 25

    # -- control --------------------------------------------------------------------------------
    def show(self, current, now):
        self.open, self.hover, self.opened_at, self.last_seen = True, None, now, now
        self.stable, self.stable_seen, self._since = None, -1e9, None
        self.pick_progress, self._off_since = 0.0, None
        self.pill_since, self.pill_progress = None, 0.0
        self.drag_point = None

    def _track(self, seg, now):
        """Follow the slice under the fingertip. -> slice index when it has just settled (play it).

        Slipping off for a split second (hand tracking wobble) doesn't reset the timer."""
        if seg is None and self._since is not None:
            if self._off_since is None:
                self._off_since = now
            if now - self._off_since < 0.2:
                seg = self._since[0]                      # keep it for a moment
        else:
            self._off_since = None
        self.hover = seg
        if seg is None:
            self._since, self.pick_progress = None, 0.0
            return None
        if self._since is None or self._since[0] != seg:
            self._since = (seg, now)
        self.pick_progress = min(1.0, (now - self._since[1]) / self.pick_dwell)
        if seg == self.stable:
            self.stable_seen = now
            return None
        if now - self._since[1] >= self.settle:
            self.stable, self.stable_seen = seg, now
            return seg
        return None

    def choice(self, now):
        """What a pinch / Tab would take: the slice under the finger, or the one it just left."""
        if self.hover is not None and self.hover == self.stable:
            return self.hover
        if self.stable is not None and now - self.stable_seen < 0.5:
            return self.stable
        return self.hover

    def close(self):
        self.open = False
        self.drag_point = None
        self.pill_since, self.pill_progress = None, 0.0

    def update(self, hands, current, now, new_pinch=False):
        """-> ("open", None), ("hover", i), ("pick", i), ("close", None) or (None, None)."""
        if not self.open:
            tips = [h.points[INDEX_TIP] for h in hands if not h.pinch]
            if any(self.on_pill(p) for p in tips):
                if self.pill_since is None:
                    self.pill_since = now
                self.pill_progress = min(1.0, (now - self.pill_since) / self.dwell)
                if self.pill_progress >= 1.0:
                    self.show(current, now)
                    return "open", None
            else:
                self.pill_since, self.pill_progress = None, 0.0
            return None, None
        if hands:
            self.last_seen = now
        elif now - self.last_seen > self.idle_close:
            self.close()
            return "close", None
        pinching = [h for h in hands if h.pinch]
        if pinching:                                   # carrying the knob: the pinch point is the pointer
            self.drag_point = pinching[0].pinch_point.copy()
            pointers = [self.drag_point]
        else:
            self.drag_point = None
            pointers = [h.points[INDEX_TIP] for h in hands]
        seg = next((g for g in (self.segment_at(p) for p in pointers) if g is not None), None)
        settled = self._track(seg, now)
        if self.hover is not None and self.pick_progress >= 1.0 and now - self.opened_at > 0.3:
            pick = self.hover                         # stayed on it long enough: chosen
            self.close()
            return "pick", pick
        if settled is not None:
            return "hover", settled
        return None, None

    def mouse_move(self, point, now):
        """-> slice index to play when the mouse settles on a new one."""
        if not self.open:
            return None
        return self._track(self.segment_at(point), now)

    def mouse_click(self, point, current, now):
        """-> ("open"|"pick"|"close"|None, index)."""
        if not self.open:
            if self.on_pill(point):
                self.show(current, now)
                return "open", None
            return None, None
        if float(np.linalg.norm(np.asarray(point, float) - self.center)) > self.r_out * 1.15:
            self.close()
            return "close", None
        seg = self.segment_at(point)
        if seg is None:
            return None, None
        self.close()
        return "pick", seg

    # -- drawing --------------------------------------------------------------------------------
    def draw_pill(self, frame, current):
        x, y, w, h = self.pill
        inst = INSTRUMENTS[current]
        roi = frame[y:y + h, x:x + w]
        roi[:] = (roi * 0.35 + np.array(DARK) * 0.65).astype(np.uint8)
        cv2.rectangle(frame, (x, y), (x + w, y + h), (120, 120, 120), 1, cv2.LINE_AA)
        if self.pill_progress > 0:
            cv2.rectangle(frame, (x, y + h - 4), (x + int(w * self.pill_progress), y + h), WHITE, -1)
        px = int(17 * self.sc)
        tw, th = text.size(inst.label, px)
        icons.draw(frame, inst.key, x + 22 * self.sc, y + h / 2, 22 * self.sc, inst.color)
        text.put(frame, inst.label, x + (w - tw) / 2, y + (h - th) / 2 - 1, px, WHITE)
        for sign in (-1, 1):                                    # little < > arrows like GTA
            cx = x + w / 2 + sign * (tw / 2 + 18 * self.sc)
            cy = y + h / 2
            s = 5 * self.sc
            tri = np.array([[cx + sign * s, cy], [cx - sign * s * 0.4, cy - s], [cx - sign * s * 0.4, cy + s]])
            cv2.fillPoly(frame, [np.round(tri).astype(np.int32)], (200, 200, 200), cv2.LINE_AA)

    def draw(self, frame, current, now):
        """Darken + blur the picture (slow-mo look) and draw the ring of instruments."""
        small = cv2.resize(frame, (self.w // 4, self.h // 4), interpolation=cv2.INTER_AREA)
        small = cv2.GaussianBlur(small, (0, 0), 1.6)
        back = cv2.resize(small, (self.w, self.h), interpolation=cv2.INTER_LINEAR)
        cv2.convertScaleAbs(back, dst=frame, alpha=0.45)

        cx, cy = self.center
        overlay = frame.copy()
        n = len(INSTRUMENTS)
        gap = math.radians(1.2)
        for i in range(n):
            a0 = -math.pi / 2 + i * self.step - self.step / 2 + gap
            a1 = a0 + self.step - 2 * gap
            on = i == self.hover
            r_out = self.r_out + (10 * self.sc if on else 0)
            angles = np.linspace(a0, a1, 18)
            outer = np.stack([cx + r_out * np.cos(angles), cy + r_out * np.sin(angles)], 1)
            inner = np.stack([cx + self.r_in * np.cos(angles[::-1]), cy + self.r_in * np.sin(angles[::-1])], 1)
            poly = np.round(np.concatenate([outer, inner]) * 16).astype(np.int32)
            fill = (90, 90, 90) if on else (25, 22, 20)
            cv2.fillPoly(overlay, [poly], fill, cv2.LINE_AA, shift=4)
        cv2.addWeighted(overlay, 0.75, frame, 0.25, 0, dst=frame)

        for i, inst in enumerate(INSTRUMENTS):
            a0 = -math.pi / 2 + i * self.step - self.step / 2 + gap
            a1 = a0 + self.step - 2 * gap
            on = i == self.hover
            r_out = self.r_out + (10 * self.sc if on else 0)
            angles = np.linspace(a0, a1, 18)
            outer = np.stack([cx + r_out * np.cos(angles), cy + r_out * np.sin(angles)], 1)
            inner = np.stack([cx + self.r_in * np.cos(angles[::-1]), cy + self.r_in * np.sin(angles[::-1])], 1)
            poly = np.round(np.concatenate([outer, inner]) * 16).astype(np.int32)
            cv2.polylines(frame, [poly], True, WHITE if on else (90, 90, 90), 2 if on else 1, cv2.LINE_AA, shift=4)
            if on and self.pick_progress > 0:             # fills up while you rest on it, then it's chosen
                ra = r_out + 9 * self.sc
                arc = np.linspace(a0, a0 + (a1 - a0) * self.pick_progress, 24)
                pts = np.stack([cx + ra * np.cos(arc), cy + ra * np.sin(arc)], 1)
                cv2.polylines(frame, [np.round(pts * 16).astype(np.int32)], False, WHITE,
                              max(3, int(5 * self.sc)), cv2.LINE_AA, shift=4)
            # coloured strip on the outer edge, like GTA's ammo bar
            rs = r_out - 6 * self.sc
            strip = np.stack([cx + rs * np.cos(angles), cy + rs * np.sin(angles)], 1)
            cv2.polylines(frame, [np.round(strip * 16).astype(np.int32)], False, inst.color,
                          max(2, int(4 * self.sc)), cv2.LINE_AA, shift=4)
            mid = -math.pi / 2 + i * self.step
            rr = (self.r_in + r_out) / 2
            sx, sy = cx + rr * math.cos(mid), cy + rr * math.sin(mid)
            icon = (34 if on else 28) * self.sc
            icons.draw(frame, inst.key, sx, sy - 14 * self.sc, icon, inst.color if on else (215, 215, 215))
            px = int((15 if on else 13) * self.sc)
            tw, th = text.size(inst.label, px)
            text.put(frame, inst.label, sx - tw / 2, sy + 10 * self.sc, px, WHITE if on else (200, 200, 200))
            if i == current and self.drag_point is None:               # the knob you can pick up
                knob = (int(cx + (self.r_in + 16 * self.sc) * math.cos(mid)),
                        int(cy + (self.r_in + 16 * self.sc) * math.sin(mid)))
                pulse = 0.5 + 0.5 * math.sin(now * 6)
                cv2.circle(frame, knob, int((8 + 2 * pulse) * self.sc), (40, 170, 255), 2, cv2.LINE_AA)
                cv2.circle(frame, knob, int(4 * self.sc), WHITE, -1, cv2.LINE_AA)

        cv2.circle(frame, (int(cx), int(cy)), int(self.r_in - 8 * self.sc), (12, 10, 9), -1, cv2.LINE_AA)
        cv2.circle(frame, (int(cx), int(cy)), int(self.r_in - 8 * self.sc), (80, 80, 80), 1, cv2.LINE_AA)
        shown = INSTRUMENTS[self.hover if self.hover is not None else current]
        icons.draw(frame, shown.key, cx, cy - 42 * self.sc, 52 * self.sc, shown.color)
        px = int(28 * self.sc)
        tw, th = text.size(shown.label, px)
        text.put(frame, shown.label, cx - tw / 2, cy - 2 * self.sc, px, shown.color)
        hint = "üstünde bekle, halka dolunca seçilir"
        hp = int(12 * self.sc)
        hw, hh = text.size(hint, hp)
        text.put(frame, hint, cx - hw / 2, cy + 38 * self.sc, hp, (190, 190, 190))
        if self.drag_point is not None:                                  # the knob you're carrying
            dx, dy = int(self.drag_point[0]), int(self.drag_point[1])
            carried = INSTRUMENTS[self.hover if self.hover is not None else current]
            cv2.circle(frame, (dx, dy), int(26 * self.sc), (20, 18, 16), -1, cv2.LINE_AA)
            cv2.circle(frame, (dx, dy), int(26 * self.sc), (40, 170, 255), 2, cv2.LINE_AA)
            icons.draw(frame, carried.key, dx, dy, 30 * self.sc, carried.color)
