"""Loop layers: press L, play something, press L again -> it repeats forever underneath you.

With a beat running, the loop length is rounded to whole bars so it stays in time with the drums.
The notes are mixed into one buffer (tails that run past the end wrap round to the start, so the
loop is seamless) and played on its own channel.
"""
import numpy as np

from .synth import SR


def render_layer(events, start, length):
    """events: (time, mono, left, right). -> stereo float32 loop of `length` seconds."""
    n = max(1, int(round(length * SR)))
    out = np.zeros((n, 2), np.float32)
    for t, mono, left, right in events:
        offset = int(round((t - start) * SR)) % n
        k = -(-len(mono) // n)                               # how many loop lengths the note spans
        padded = np.zeros(k * n, np.float32)
        padded[:len(mono)] = mono
        folded = np.roll(padded.reshape(k, n).sum(axis=0), offset)   # wrap the tail round
        out[:, 0] += folded * left
        out[:, 1] += folded * right
    peak = float(np.abs(out).max())
    if peak > 0.9:
        out *= 0.9 / peak
    return out


class LayerRecorder:
    def __init__(self, engine, min_length=0.6):
        self.engine = engine
        self.min_length = min_length
        self.start = None                     # recording since (None = not recording)
        self.events = []
        self.pending = None                   # (play_at, stereo) waiting for its first bar

    @property
    def recording(self):
        return self.start is not None

    def capture(self, now, mono, left, right):
        if self.start is not None:
            self.events.append((now, mono, left, right))

    def toggle(self, now, bar_length=None):
        """-> short message for the console."""
        if self.start is None:
            if self.engine.free_layer_channel() is None:
                return "All layer slots are full (X clears them)."
            self.start, self.events = now, []
            return "Layer recording... press L again to loop it."
        start, events = self.start, self.events
        self.start, self.events = None, []
        length = now - start
        if bar_length:
            length = max(1, round(length / bar_length)) * bar_length
        if length < self.min_length or not events:
            return "Layer too short or empty, nothing looped."
        self.pending = (start + length, render_layer(events, start, length))
        return f"Layer looped ({length:.1f} s)."

    def update(self, now):
        if self.pending is not None and now >= self.pending[0]:
            channel = self.engine.free_layer_channel()
            if channel is not None:
                self.engine.start_loop(channel, self.pending[1], self.pending[0])
            self.pending = None

    def clear(self, now):
        self.start, self.events, self.pending = None, [], None
        self.engine.clear_layers(now)
