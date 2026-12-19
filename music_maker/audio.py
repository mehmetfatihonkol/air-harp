"""Low-latency playback (pygame mixer) plus a log of everything played, for recordings.

Notes are mono float arrays; they are panned left/right with the channel volume. Loops (the
drum beat and your recorded layers) play on reserved channels, sample-accurately repeated.
Every sound that is played while a recording is running is logged, so the recording gets a
clean audio track that's mixed afterwards (see recorder.py).
"""
import os
import sys

import numpy as np

from .synth import SR

BEAT_CHANNEL = 0
CHOKE_MS = 40                              # fade when a new note cuts the previous one
LAYER_CHANNELS = (1, 2, 3, 4, 5, 6)


def pan_gains(pan):
    """Constant-power pan: -1 = left, 0 = centre, 1 = right -> (left, right)."""
    pan = float(np.clip(pan, -1, 1))
    angle = (pan + 1) * np.pi / 4
    return float(np.cos(angle) * np.sqrt(2)), float(np.sin(angle) * np.sqrt(2))


def to_int16_stereo(x):
    x = np.asarray(x, np.float32)
    if x.ndim == 1:
        x = np.stack([x, x], axis=1)
    return np.ascontiguousarray((np.clip(x, -1, 1) * 32767).astype(np.int16))


class AudioEngine:
    def __init__(self, enabled=True, channels=48):
        self.enabled = enabled
        self.mixer = None
        self._sounds = {}                  # id(array) -> (array, pygame Sound)
        self.loops = {}                    # channel -> (stereo array, start time)
        self.log = None                    # list of events while recording, else None
        self._mono = {}                    # group -> channel of the note still ringing in it
        try:
            os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
            import pygame
            pygame.mixer.pre_init(SR, -16, 2, 256)          # small buffer -> low latency
            pygame.mixer.init()
            pygame.mixer.set_num_channels(channels)
            pygame.mixer.set_reserved(1 + len(LAYER_CHANNELS))
            self.pygame = pygame
            self.mixer = pygame.mixer
            if pygame.mixer.get_init()[0] != SR:
                print(f"Note: the sound card runs at {pygame.mixer.get_init()[0]} Hz.", file=sys.stderr)
        except Exception as error:
            print(f"No sound ({error}). Install pygame: pip install pygame", file=sys.stderr)
            self.enabled = False

    # -- helpers ------------------------------------------------------------------------------
    def _sound(self, array):
        hit = self._sounds.get(id(array))
        if hit is not None and hit[0] is array:
            return hit[1]
        sound = self.pygame.sndarray.make_sound(to_int16_stereo(array))
        self._sounds[id(array)] = (array, sound)
        if len(self._sounds) > 600:                         # forget the oldest
            for key in list(self._sounds)[:200]:
                del self._sounds[key]
        return sound

    # -- notes --------------------------------------------------------------------------------
    def play(self, mono, volume, pan, now, group=None):
        """Play a mono note. volume 0..1, pan -1..1. group: notes in the same group cut each other
        (one at a time, quick fade). -> (left, right) gains used."""
        left, right = pan_gains(pan)
        left, right = min(1.0, left * volume), min(1.0, right * volume)
        if self.log is not None:
            self.log.append(("note", now, mono, left, right, group))
        if not self.enabled or self.mixer is None:
            return left, right
        try:
            if group is not None and group in self._mono:
                old = self._mono[group]
                if old.get_busy():
                    old.fadeout(CHOKE_MS)
            channel = self.mixer.find_channel(True)          # steals the oldest if all are busy
            if channel is not None:
                channel.play(self._sound(mono))
                channel.set_volume(left, right)
                if group is not None:
                    self._mono[group] = channel
        except Exception as error:
            print(f"Sound error: {error}", file=sys.stderr)
        return left, right

    # -- loops (beat and layers) --------------------------------------------------------------
    def start_loop(self, channel_index, stereo, now):
        self.stop_loop(channel_index, now)
        self.loops[channel_index] = (stereo, now)
        if self.log is not None:
            self.log.append(("loop", now, stereo, channel_index))
        if self.mixer is None:
            return
        try:
            channel = self.mixer.Channel(channel_index)
            channel.play(self._sound(stereo), loops=-1)
            channel.set_volume(1.0, 1.0)
            if not self.enabled:
                channel.pause()
        except Exception as error:
            print(f"Sound error: {error}", file=sys.stderr)

    def stop_loop(self, channel_index, now):
        if channel_index not in self.loops:
            return
        del self.loops[channel_index]
        if self.log is not None:
            self.log.append(("stop", now, None, channel_index))
        if self.mixer is not None:
            self.mixer.Channel(channel_index).stop()

    def free_layer_channel(self):
        return next((c for c in LAYER_CHANNELS if c not in self.loops), None)

    def layer_count(self):
        return sum(1 for c in self.loops if c in LAYER_CHANNELS)

    def clear_layers(self, now):
        for c in LAYER_CHANNELS:
            self.stop_loop(c, now)

    # -- mute -----------------------------------------------------------------------------------
    def toggle(self):
        self.enabled = not self.enabled and self.mixer is not None
        if self.mixer is not None:
            for c in self.loops:
                (self.mixer.Channel(c).unpause if self.enabled else self.mixer.Channel(c).pause)()
            if not self.enabled:
                for i in range(self.mixer.get_num_channels()):
                    if i not in self.loops:
                        self.mixer.Channel(i).stop()
        return self.enabled

    # -- recording log ------------------------------------------------------------------------
    def start_log(self, now):
        """Start logging; loops that are already playing are logged with their real start time."""
        self.log = [("loop", start, stereo, c) for c, (stereo, start) in self.loops.items()]

    def stop_log(self):
        log, self.log = self.log, None
        return log or []


def mix_log(log, t0, t1):
    """Render logged events between t0 and t1 into a stereo float32 array (soft-limited)."""
    n = max(1, int(round((t1 - t0) * SR)))
    out = np.zeros((n, 2), np.float32)
    open_loops = {}
    events = sorted(log, key=lambda e: e[1])
    next_in_group = {}                     # note index -> start time of the next note in its group
    last = {}
    for i, event in enumerate(events):
        if event[0] == "note" and len(event) > 5 and event[5] is not None:
            if event[5] in last:
                next_in_group[last[event[5]]] = event[1]
            last[event[5]] = i
    fade = int(CHOKE_MS / 1000 * SR)
    for i, event in enumerate(events):
        kind, t = event[0], event[1]
        if kind == "note":
            mono, left, right = event[2], event[3], event[4]
            start = int(round((t - t0) * SR))
            if start >= n:
                continue
            length = len(mono)
            if i in next_in_group:                           # cut by the next note of its group
                length = min(length, int(round((next_in_group[i] - t) * SR)) + fade)
            seg = np.array(mono[:length], np.float32)
            if i in next_in_group and length < len(mono) and length > fade:
                seg[-fade:] *= np.linspace(1, 0, fade)
            a, b = max(start, 0), min(start + len(seg), n)
            if b > a:
                seg = seg[a - start:b - start]
                out[a:b, 0] += seg * left
                out[a:b, 1] += seg * right
        elif kind == "loop":
            _, _, stereo, channel = event
            _close_loop(out, open_loops.pop(channel, None), t, t0)
            open_loops[channel] = (stereo, t)
        elif kind == "stop":
            _close_loop(out, open_loops.pop(event[3], None), t, t0)
    for item in open_loops.values():
        _close_loop(out, item, t1, t0)
    peak = float(np.abs(out).max())
    if peak > 0.95:                          # gentle limiter instead of clipping
        out = np.tanh(out / peak * 1.4) / np.tanh(1.4) * 0.95
    return out


def _close_loop(out, item, end_time, t0):
    """Add a loop that played from item[1] until end_time (repeating, phase-correct)."""
    if item is None:
        return
    stereo, start_time = item
    n = len(out)
    a = max(0, int(round((start_time - t0) * SR)))
    b = min(n, int(round((end_time - t0) * SR)))
    if b <= a or len(stereo) == 0:
        return
    offset = int(round((t0 - start_time) * SR)) + a        # samples into the loop at position a
    idx = (offset + np.arange(b - a)) % len(stereo)
    out[a:b] += stereo[idx]
