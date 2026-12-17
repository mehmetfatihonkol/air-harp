"""Strings of light: stretching them with pinches and plucking them with your fingertips.

Stretch (like the reel):
  * pinch thumb + index on BOTH hands, pull them apart, release   -> a string between them
  * or pinch with ONE hand, drag, release                           -> a string along the drag
  While you stretch, the string follows your fingers and shows which note it will play
  (longer = lower, like a real string). Release and it stays hanging in the air.

Pluck: sweep the tip of your index or middle finger across a string. Faster = louder.
"""
from dataclasses import dataclass, field
import math

import numpy as np

from .hands import PLUCK_TIPS, tip_speed


@dataclass
class String:
    a: np.ndarray
    b: np.ndarray
    midi: int
    instrument: str
    born: float
    plucked_at: float = -math.inf
    strength: float = 0.0
    pluck_pos: float = 0.5
    last_pluck: dict = field(default_factory=dict)      # hand id -> time (both fingertips share it)
    makers: tuple = ()                                  # hand ids that made it (no instant self-pluck)

    @property
    def length(self):
        return float(np.linalg.norm(self.b - self.a))

    @property
    def mid(self):
        return (self.a + self.b) / 2

    def excite(self, now, strength, pos):
        self.plucked_at, self.strength, self.pluck_pos = now, strength, pos


def segment_cross(p0, p1, a, b, margin=0.04):
    """Does the move p0 -> p1 cross the string a-b? -> position along the string (0..1) or None.

    The very ends (margin) don't count, so touching an end point isn't a pluck."""
    d, e = p1 - p0, b - a
    denom = d[0] * e[1] - d[1] * e[0]
    if abs(denom) < 1e-9:
        return None
    w = a - p0
    u = (w[0] * e[1] - w[1] * e[0]) / denom          # along the finger move
    t = (w[0] * d[1] - w[1] * d[0]) / denom          # along the string
    if 0.0 <= u <= 1.0 and margin <= t <= 1 - margin:
        return float(t)
    return None


@dataclass
class Pluck:
    string: String
    strength: float
    point: np.ndarray


class Stretch:
    """The string being stretched right now (one-hand or two-hand)."""

    def __init__(self, hand_ids, anchor=None):
        self.hand_ids = tuple(hand_ids)
        self.anchor = anchor                 # fixed start point for a one-hand string
        self.a = self.b = None


class StringField:
    def __init__(self, tuning, frame_size, max_strings=18, min_len=0.06, cooldown=0.14, grace=0.35):
        self.tuning = tuning
        self.w, self.h = frame_size
        self.strings = []
        self.max_strings = max_strings
        self.min_len = min_len               # shorter than this (frame widths) is dropped
        self.cooldown = cooldown             # s before the same finger can pluck the same string again
        self.grace = grace                   # s a new string ignores the hands that made it
        self.stretch = None
        self.instrument = "arp"
        self._spent = set()                  # hands that must open their pinch before starting again
        self._mouse_prev = None

    # -- stretching -----------------------------------------------------------------------------
    def preview_midi(self):
        if self.stretch is None or self.stretch.a is None:
            return None
        return self.tuning.midi_for(float(np.linalg.norm(self.stretch.b - self.stretch.a)) / self.w)

    def _commit(self, a, b, now, makers):
        self.stretch = None
        length = float(np.linalg.norm(b - a))
        if length < self.min_len * self.w:
            return None
        string = String(a.copy(), b.copy(), self.tuning.midi_for(length / self.w), self.instrument, now,
                        makers=tuple(makers))
        self.strings.append(string)
        if len(self.strings) > self.max_strings:
            self.strings.pop(0)
        return string

    def _update_stretch(self, hands, now):
        by_id = {h.id: h for h in hands}
        for hand_id in list(self._spent):                  # a pinch must open before it counts again
            if hand_id not in by_id or not by_id[hand_id].pinch:
                self._spent.discard(hand_id)
        pinching = [h for h in hands if h.pinch and h.id not in self._spent]
        s = self.stretch
        if s is None:
            if len(pinching) >= 2:
                s = self.stretch = Stretch([pinching[0].id, pinching[1].id])
            elif len(pinching) == 1:
                s = self.stretch = Stretch([pinching[0].id], anchor=pinching[0].pinch_point.copy())
            else:
                return None
        elif len(s.hand_ids) == 1:                          # second hand joins: two-hand string
            other = [h for h in pinching if h.id != s.hand_ids[0]]
            first = by_id.get(s.hand_ids[0])
            if other and first is not None and first.pinch:
                s.hand_ids, s.anchor = (first.id, other[0].id), None

        held = [by_id.get(i) for i in s.hand_ids]
        if all(h is not None and h.pinch for h in held):
            if s.anchor is not None:
                s.a, s.b = s.anchor, held[0].pinch_point.copy()
            else:
                s.a, s.b = held[0].pinch_point.copy(), held[1].pinch_point.copy()
            return None
        # a pinch opened (or a hand left the picture): the string stays where it is
        self._spent.update(h.id for h in held if h is not None and h.pinch)
        if s.a is None:
            self.stretch = None
            return None
        return self._commit(s.a, s.b, now, s.hand_ids)

    # -- plucking -------------------------------------------------------------------------------
    def _pluck_move(self, key, p0, p1, speed, now, maker=None):
        plucks = []
        if float(np.linalg.norm(p1 - p0)) < 2.0:
            return plucks
        for string in self.strings:
            if maker is not None and maker in string.makers and now - string.born < self.grace:
                continue
            if now - string.last_pluck.get(key, -math.inf) < self.cooldown:
                continue
            pos = segment_cross(p0, p1, string.a, string.b)
            if pos is None:
                continue
            strength = float(np.clip(0.35 + 0.45 * speed, 0.35, 1.0))
            string.last_pluck[key] = now
            string.excite(now, strength, pos)
            plucks.append(Pluck(string, strength, string.a + pos * (string.b - string.a)))
        return plucks

    def update(self, hands, now):
        """Call once per new hand result. -> (new string or None, list of Pluck)."""
        created = self._update_stretch(hands, now)
        busy = set(self.stretch.hand_ids) if self.stretch else set()
        plucks = []
        for hand in hands:
            if hand.pinch or hand.id in busy or not hand.prev:
                continue
            for tip in PLUCK_TIPS:
                speed = tip_speed(hand, tip, self.w)
                plucks += self._pluck_move(hand.id, hand.prev[tip], hand.points[tip], speed, now,
                                           maker=hand.id)
        return created, plucks

    # -- mouse (for testing without hands) ------------------------------------------------------
    def mouse_stretch(self, a, b, now, release=False):
        if release:
            return self._commit(np.asarray(a, float), np.asarray(b, float), now, ("mouse",))
        self.stretch = Stretch(("mouse",), anchor=np.asarray(a, float))
        self.stretch.a, self.stretch.b = np.asarray(a, float), np.asarray(b, float)
        return None

    def mouse_pluck(self, p0, p1, dt, now):
        p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
        speed = float(np.linalg.norm(p1 - p0)) / max(dt, 1e-3) / self.w
        return self._pluck_move(("mouse", 0), p0, p1, speed, now)

    # -- editing --------------------------------------------------------------------------------
    def retune(self):
        """After a scale/root change: every string gets the note for its length again."""
        for s in self.strings:
            s.midi = self.tuning.midi_for(s.length / self.w)

    def undo(self):
        if self.strings:
            self.strings.pop()

    def clear(self):
        self.strings.clear()
        self.stretch = None

    def set_all_instruments(self, key):
        for s in self.strings:
            s.instrument = key

    def add_preset(self, now, count=8):
        """A ready-made harp: horizontal strings, short (high) at the top to long (low) at the bottom."""
        notes = self.tuning.notes
        picks = [notes[round(i * (len(notes) - 1) / (count - 1))] for i in range(count)][::-1]
        cx = self.w / 2
        for i, midi in enumerate(picks):
            length = min(self.tuning.length_for(midi), 0.9) * self.w
            y = self.h * (0.3 + 0.52 * i / (count - 1))
            a, b = np.array([cx - length / 2, y]), np.array([cx + length / 2, y])
            self.strings.append(String(a, b, self.tuning.midi_for(length / self.w), self.instrument, now))
        del self.strings[:-self.max_strings]
