"""Strings of light: stretching them with pinches and plucking them with your fingertips.

Stretch (like the reel):
  * pinch thumb + index on BOTH hands, pull them apart, release   -> a string between them
  * or pinch with ONE hand, drag, release                           -> a string along the drag
  While you stretch, the string follows your fingers and shows which note it will play
  (longer = lower, like a real string). Release and it stays hanging in the air.

Pluck: FLICK your index fingertip across a string (like the reel). Slow moves don't play, so you can
move your hands around between strings without setting them off. Faster flick = louder.

A pinch only counts once it's held for a moment (`hold`): a flick often closes the thumb on the
index for a frame or two, and that must not grab or drag anything.

Grab: pinch ON an end point of a string (hold it still a moment) and move -> that end follows
your fingers, so you make the string longer (lower) or shorter (higher); it re-tunes as you go.
Grab both ends with both hands to resize it like an accordion. Pinch the middle of a string to
move it without changing its note.
Squash a string shorter than the minimum and let go -> it's deleted.

Swing (like the reel): drag a held string fast and it swings and rings, playing its (current) note;
a quick back-and-forth plays it again and again. Slow resizing only sways it, silently.
drag_sound=False (key G) turns the ringing off.
"""
from dataclasses import dataclass, field
import math

import numpy as np

from .hands import PLUCK_TIPS, tip_speed
from .music import note_name


@dataclass(eq=False)                                   # compared by identity (it holds arrays)
class String:
    a: np.ndarray
    b: np.ndarray
    midi: int
    instrument: str
    born: float
    plucked_at: float = -math.inf
    strength: float = 0.0
    pluck_pos: float = 0.5
    direction: float = 1.0                              # which side the finger hit it from (+1 / -1)
    wave: object = None                                 # visual string physics (render.py), None at rest
    last_pluck: dict = field(default_factory=dict)      # hand id -> time (both fingertips share it)
    makers: tuple = ()                                  # hand ids that made it (no instant self-pluck)

    @property
    def length(self):
        return float(np.linalg.norm(self.b - self.a))

    @property
    def mid(self):
        return (self.a + self.b) / 2

    def excite(self, now, strength, pos, direction=1.0):
        self.plucked_at, self.strength, self.pluck_pos = now, strength, pos
        self.direction = 1.0 if direction >= 0 else -1.0


def segment_cross(p0, p1, a, b, extend=0.0):
    """Does the move p0 -> p1 cross the string a-b? -> position along the string (0..1) or None.

    `extend` pixels past each end still count (fingertip tracking wobbles a little), so the string
    plays all the way to its ends."""
    d, e = p1 - p0, b - a
    denom = d[0] * e[1] - d[1] * e[0]
    if abs(denom) < 1e-9:
        return None
    w = a - p0
    u = (w[0] * e[1] - w[1] * e[0]) / denom          # along the finger move
    t = (w[0] * d[1] - w[1] * d[0]) / denom          # along the string
    slack = extend / max(float(np.hypot(e[0], e[1])), 1e-6)
    if 0.0 <= u <= 1.0 and -slack <= t <= 1 + slack:
        return float(np.clip(t, 0.02, 0.98))
    return None


def string_hit(p0, p1, a, b, band=0.0, extend=0.0):
    """Pluck geometry. The fingertip move p0 -> p1 plays the string a-b when it starts OFF the string
    (further than `band` px) and either crosses it or lands ON it (within `band`). Touching the string
    counts, sliding along it or leaving it doesn't. -> position along the string (0..1) or None."""
    e = b - a
    length = float(np.hypot(e[0], e[1]))
    if length < 1e-6:
        return None
    n = np.array([-e[1], e[0]]) / length
    d0, d1 = float(np.dot(p0 - a, n)), float(np.dot(p1 - a, n))
    if abs(d0) <= band:                      # was already on the string (ends: see below)
        for end, t in ((a, 0.02), (b, 0.98)):
            if np.linalg.norm(p0 - end) > extend and np.linalg.norm(p1 - end) <= extend:
                return t
        return None
    pos = segment_cross(p0, p1, a, b, extend)
    if pos is not None:
        return pos
    if band > 0 and abs(d1) <= band:         # arrived on it
        t = float(np.dot(p1 - a, e)) / length ** 2
        slack = extend / length
        if -slack <= t <= 1 + slack:
            return float(np.clip(t, 0.02, 0.98))
    for end, t in ((a, 0.02), (b, 0.98)):    # arrived on an end point (even coming along the string)
        if np.linalg.norm(p0 - end) > extend and np.linalg.norm(p1 - end) <= extend:
            return t
    return None


@dataclass
class Pluck:
    string: String
    strength: float
    point: np.ndarray


@dataclass
class Grab:
    """A string held by a pinch. end: "a" / "b" (one end follows the fingers) or "move" (all of it)."""
    string: String
    end: str
    offset_a: np.ndarray
    offset_b: np.ndarray
    last_point: np.ndarray = None           # where the held point was last update (for its speed)
    last_time: float = None
    last_swing: float = -math.inf           # when it last swung (cooldown)


@dataclass
class Changes:
    """What happened in one update."""
    created: String = None
    plucks: list = field(default_factory=list)
    retuned: list = field(default_factory=list)       # grabbed strings whose note just changed
    released: list = field(default_factory=list)      # grabbed strings that were let go
    removed: list = field(default_factory=list)       # strings squashed too short and let go


def point_segment(p, a, b):
    """-> (distance from p to segment a-b, position 0..1 of the nearest point)."""
    e = b - a
    t = float(np.clip(np.dot(p - a, e) / max(float(np.dot(e, e)), 1e-9), 0, 1))
    return float(np.linalg.norm(p - (a + t * e))), t


class Stretch:
    """The string being stretched right now (one-hand or two-hand)."""

    def __init__(self, hand_ids, anchor=None):
        self.hand_ids = tuple(hand_ids)
        self.anchor = anchor                 # fixed start point for a one-hand string
        self.a = self.b = None
        self.open_since = None               # when a pinch opened (it must stay open to count)


class StringField:
    def __init__(self, tuning, frame_size, max_strings=18, min_len=0.06, cooldown=0.14, grace=0.35,
                 pluck_speed=0.4, after_pinch=0.35, hold=0.18, release_hold=0.2, debug=False,
                 drag_sound=True, swing_speed=0.55, swing_cooldown=0.22):
        self.tuning = tuning
        self.w, self.h = frame_size
        self.strings = []
        self.max_strings = max_strings
        self.min_len = min_len               # shorter than this (frame widths) is dropped
        self.cooldown = cooldown             # s before the same finger can pluck the same string again
        self.grace = grace                   # s a new string ignores the hands that made it
        self.pluck_speed = pluck_speed       # fingertip speed (frame widths / s) a pluck needs: a flick
        self.after_pinch = after_pinch       # s a hand can't pluck after it lets go of a pinch
        self._pinch_ended = {}               # hand id -> time its last pinch opened
        self._speed = {}                     # hand id -> (fingertip speed, time): keeps a flick's peak
        self.hold = hold                     # s a pinch must be held before it grabs / stretches
        self.release_hold = release_hold     # s a pinch must stay open before a held string is let go
        self._open_since = {}                # grabbing hand id -> when its pinch (or the hand) went away
        self._considered = set()             # firm pinches already checked for a grab
        self._firm = set()                   # hands with a firm pinch in the last update
        self.debug = debug                   # print why a touched string didn't play
        self.drag_sound = drag_sound         # a fast drag of a held string makes it ring
        self.swing_speed = swing_speed       # drag speed (frame widths / s) that makes it ring
        self.swing_cooldown = swing_cooldown
        self.stretch = None
        self.instrument = "hava"
        self.grabs = {}                      # hand id -> Grab
        self._spent = set()                  # hands that must open their pinch before starting again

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

    def firm(self, hand, now):
        """A pinch held long enough to mean it (not a thumb brushing the index during a flick)."""
        return hand.pinch and (hand.pinch_since is None or now - hand.pinch_since >= self.hold)

    def _update_stretch(self, hands, now):
        by_id = {h.id: h for h in hands}
        for hand_id in list(self._spent):                  # a pinch must open before it counts again
            if hand_id not in by_id or not by_id[hand_id].pinch:
                self._spent.discard(hand_id)
        pinching = [h for h in hands if self.firm(h, now) and h.id not in self._spent]
        s = self.stretch
        if s is None:
            if len(pinching) >= 2:
                s = self.stretch = Stretch([pinching[0].id, pinching[1].id])
            elif len(pinching) == 1:
                h = pinching[0]
                start = h.pinch_origin if h.pinch_origin is not None else h.pinch_point
                s = self.stretch = Stretch([h.id], anchor=np.array(start, float))
            else:
                return None
        elif len(s.hand_ids) == 1:                          # second hand joins: two-hand string
            other = [h for h in pinching if h.id != s.hand_ids[0]]
            first = by_id.get(s.hand_ids[0])
            if other and first is not None and first.pinch:
                s.hand_ids, s.anchor = (first.id, other[0].id), None

        held = [by_id.get(i) for i in s.hand_ids]
        if all(h is not None and h.pinch for h in held):
            s.open_since = None
            if s.anchor is not None:
                s.a, s.b = s.anchor, held[0].pinch_point.copy()
            else:
                s.a, s.b = held[0].pinch_point.copy(), held[1].pinch_point.copy()
            return None
        # a pinch opened (or a hand dropped out of tracking). Only if it stays like that for
        # release_hold is it a real let-go; a flicker keeps the string as it was.
        if s.open_since is None:
            s.open_since = now
        if now - s.open_since < self.release_hold:
            return None
        self._spent.update(h.id for h in held if h is not None and h.pinch)
        if s.a is None:
            self.stretch = None
            return None
        return self._commit(s.a, s.b, now, s.hand_ids)

    # -- plucking -------------------------------------------------------------------------------
    def _pluck_move(self, key, p0, p1, speed, now, maker=None, blocked=None):
        """Strings the move p0 -> p1 hits. blocked = reason not to play (only printed in debug)."""
        plucks = []
        if float(np.linalg.norm(p1 - p0)) < 2.0:
            return plucks
        for string in self.strings:
            pos = string_hit(p0, p1, string.a, string.b, band=0.008 * self.w, extend=0.025 * self.w)
            if pos is None:
                continue
            why = blocked
            if why is None and maker is not None and maker in string.makers and now - string.born < self.grace:
                why = "string just made by this hand"
            if why is None and now - string.last_pluck.get(key, -math.inf) < self.cooldown:
                why = "cooldown"
            if why is not None:
                if self.debug:
                    print(f"[pluck skipped] {note_name(string.midi)} at {pos:.2f}: {why}")
                continue
            strength = float(np.clip(0.45 + 0.5 * (speed - self.pluck_speed), 0.45, 1.0))
            string.last_pluck[key] = now
            e = string.b - string.a
            normal = np.array([-e[1], e[0]])
            string.excite(now, strength, pos, float(np.sign(np.dot(p1 - p0, normal)) or 1.0))
            plucks.append(Pluck(string, strength, string.a + pos * (string.b - string.a)))
        return plucks

    # -- grabbing ------------------------------------------------------------------------------
    def find_grab(self, point, palm=40.0):
        """Pinch at `point`: which string end (or string middle) does it catch? -> Grab or None."""
        point = np.asarray(point, float)
        taken = {(id(g.string), g.end) for g in self.grabs.values()}
        end_radius = max(0.03 * self.w, 0.5 * palm)
        best = None
        for string in reversed(self.strings):                  # newest first
            for end, pos in (("a", string.a), ("b", string.b)):
                d = float(np.linalg.norm(point - pos))
                if d <= end_radius and (id(string), end) not in taken and (best is None or d < best[0]):
                    best = (d, string, end)
        if best is None:
            body_radius = max(0.028 * self.w, 0.45 * palm)
            for string in reversed(self.strings):
                d, t = point_segment(point, string.a, string.b)
                busy = any(g.string is string for g in self.grabs.values())
                if d <= body_radius and 0.15 <= t <= 0.85 and not busy and (best is None or d < best[0]):
                    best = (d, string, "move")
        if best is None:
            return None
        _, string, end = best
        return Grab(string, end, string.a - point, string.b - point)

    def _move_grab(self, grab, point, changes, now):
        s = grab.string
        point = np.asarray(point, float)
        if grab.end in ("a", "move"):
            s.a = point + grab.offset_a
        if grab.end in ("b", "move"):
            s.b = point + grab.offset_b
        if grab.end != "move":
            midi = self.tuning.midi_for(s.length / self.w)
            if midi != s.midi:
                s.midi = midi
                changes.retuned.append(s)
        self._swing(grab, point, changes, now)

    def _swing(self, grab, point, changes, now):
        """A held string dragged fast swings and rings; dragged slowly it only sways a little."""
        prev, prev_t = grab.last_point, grab.last_time
        grab.last_point, grab.last_time = point.copy(), now
        if prev is None or prev_t is None or now <= prev_t or now - grab.last_swing < self.swing_cooldown:
            return
        s = grab.string
        move = point - prev
        speed = float(np.linalg.norm(move)) / (now - prev_t) / self.w
        e = s.b - s.a
        normal = np.array([-e[1], e[0]]) / max(s.length, 1e-6)
        across = float(np.dot(move, normal))
        direction = -1.0 if across > 0 else 1.0                    # the string lags behind the hand
        pos = {"a": 0.2, "b": 0.8, "move": 0.5}[grab.end]
        if speed >= self.swing_speed and self.drag_sound:
            strength = float(np.clip(0.4 + 0.5 * (speed - self.swing_speed), 0.4, 1.0))
            s.excite(now, strength, pos, direction)
            changes.plucks.append(Pluck(s, strength, s.a + pos * e))
            grab.last_swing = now
        elif speed >= 0.15:
            s.excite(now, 0.25, pos, direction)                     # silent sway
            grab.last_swing = now

    def _end_grab(self, key, changes):
        grab = self.grabs.pop(key)
        s = grab.string
        if s not in self.strings:
            return
        if s.length < self.min_len * self.w:
            self.strings.remove(s)
            changes.removed.append(s)
        else:
            changes.released.append(s)

    def pluck_block(self, hand, busy, now):
        """Rules against accidental plucks. -> None if this hand may play, else the reason."""
        if hand.id in busy or self.firm(hand, now):
            return "pinching"
        if hand.seen_frames < 3:
            return "hand just appeared"
        if hand.ratio < 0.45 and not hand.pinch:                  # thumb closing on the index: about to pinch
            return "about to pinch"
        if now - self._pinch_ended.get(hand.id, -math.inf) < self.after_pinch:
            return "just let go of a pinch"
        return None

    def suspend(self, hands):
        """Hands that are pinching right now (e.g. to pick from the wheel) must open before they count."""
        for h in hands:
            if h.pinch:
                self._spent.add(h.id)
                self._considered.add(h.id)

    def too_short(self, string):
        return string.length < self.min_len * self.w

    def update(self, hands, now):
        """Call once per new hand result. -> Changes."""
        changes = Changes()
        by_id = {h.id: h for h in hands}
        for key in [k for k, g in self.grabs.items() if g.string not in self.strings]:
            del self.grabs[key]                                   # string was undone / cleared
        for key in [k for k in self.grabs if k != "mouse"]:
            hand = by_id.get(key)
            if hand is not None and hand.pinch:
                grab = self.grabs[key]
                if self._open_since.pop(key, None) is not None:     # pinch back after a flicker:
                    p = hand.pinch_point                            # carry on from here, no jump
                    grab.offset_a, grab.offset_b = grab.string.a - p, grab.string.b - p
                self._move_grab(grab, hand.pinch_point, changes, now)
            else:                     # let go only if the pinch stays open (tracking flickers)
                since = self._open_since.setdefault(key, now)
                if now - since >= self.release_hold:
                    del self._open_since[key]
                    self._end_grab(key, changes)
        stretching = set(self.stretch.hand_ids) if self.stretch else set()
        self._considered &= {h.id for h in hands if h.pinch}
        for hand in hands:            # a firm, still pinch on a string end (or middle) grabs it
            if (self.firm(hand, now) and hand.id not in self._considered and hand.id not in self.grabs
                    and hand.id not in stretching and hand.id not in self._spent):
                self._considered.add(hand.id)
                origin = hand.pinch_origin if hand.pinch_origin is not None else hand.pinch_point
                if float(np.linalg.norm(hand.pinch_point - origin)) > 0.04 * self.w:
                    continue                                      # moving while pinching: not a grab
                grab = self.find_grab(origin, hand.palm)
                if grab is not None:
                    p = hand.pinch_point
                    self.grabs[hand.id] = Grab(grab.string, grab.end, grab.string.a - p, grab.string.b - p)
        firm_now = {h.id for h in hands if self.firm(h, now)}
        for hand_id in self._firm - firm_now:                     # a real pinch just opened
            self._pinch_ended[hand_id] = now
        self._firm = firm_now

        changes.created = self._update_stretch([h for h in hands if h.id not in self.grabs], now)
        busy = (set(self.stretch.hand_ids) if self.stretch else set()) | set(self.grabs)
        for hand in hands:
            if not hand.prev:
                continue
            block = self.pluck_block(hand, busy, now)
            for tip in PLUCK_TIPS:
                speed = tip_speed(hand, tip, self.w)
                last, at = self._speed.get(hand.id, (0.0, -math.inf))
                self._speed[hand.id] = (speed, now)
                if now - at < 0.12:
                    speed = max(speed, last)                      # a flick's peak counts for 2 updates
                why = block
                if why is None and speed < self.pluck_speed:      # just moving the hand around
                    why = f"too slow ({speed:.2f} < {self.pluck_speed:.2f} frame widths/s)"
                changes.plucks += self._pluck_move(hand.id, hand.prev[tip], hand.points[tip], speed, now,
                                                   maker=hand.id, blocked=why)
        return changes

    # -- mouse (for testing without hands) ------------------------------------------------------
    def mouse_stretch(self, a, b, now, release=False):
        if release:
            return self._commit(np.asarray(a, float), np.asarray(b, float), now, ("mouse",))
        self.stretch = Stretch(("mouse",), anchor=np.asarray(a, float))
        self.stretch.a, self.stretch.b = np.asarray(a, float), np.asarray(b, float)
        return None

    def mouse_grab(self, point):
        """Left click on a string end/middle: start dragging it. -> True if something was caught."""
        grab = self.find_grab(point)
        if grab is not None:
            self.grabs["mouse"] = grab
        return grab is not None

    def mouse_drag(self, point, now, release=False):
        changes = Changes()
        if "mouse" not in self.grabs:
            return changes
        if self.grabs["mouse"].string not in self.strings:
            del self.grabs["mouse"]
            return changes
        self._move_grab(self.grabs["mouse"], np.asarray(point, float), changes, now)
        if release:
            self._end_grab("mouse", changes)
        return changes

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
        self.grabs.clear()
        self.stretch = None

    def set_all_instruments(self, key):
        for s in self.strings:
            s.instrument = key

    def add_layout(self, notes, now):
        """Horizontal strings for exactly these notes: lowest (longest) at the bottom, highest on top."""
        notes = sorted(notes, reverse=True)
        cx, count = self.w / 2, len(notes)
        for i, midi in enumerate(notes):
            length = min(self.tuning.length_for(midi), 0.92) * self.w
            y = self.h * (0.28 + 0.58 * i / max(count - 1, 1))
            a, b = np.array([cx - length / 2, y]), np.array([cx + length / 2, y])
            self.strings.append(String(a, b, self.tuning.midi_for(length / self.w), self.instrument, now))
        del self.strings[:-self.max_strings]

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
