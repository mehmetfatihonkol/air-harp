"""Drum loops (kick, snare, clap, hi-hat), synthesised and rendered as one seamless 2-bar loop."""
import numpy as np

from .synth import SR, _spectral

# (key, label, bpm, swing, {drum: 16-step pattern per bar}). "x" = hit, "o" = soft hit.
STYLES = [
    ("lofi", "LO-FI", 82, 0.12, {
        "kick": "x.....x...x.....",
        "snare": "....x.......x...",
        "hat": "x.o.x.o.x.o.x.oo",
    }),
    ("trap", "TRAP", 70, 0.0, {
        "kick": "x......x..x....x",
        "snare": "........x.......",
        "hat": "xoxoxoxoxoxoxxxx",
    }),
    ("house", "HOUSE", 120, 0.0, {
        "kick": "x...x...x...x...",
        "clap": "....x.......x...",
        "openhat": "..x...x...x...x.",
        "hat": "o.o.o.o.o.o.o.o.",
    }),
    ("davul", "DAVUL", 96, 0.0, {          # a 9/8-ish Anatolian feel squeezed into 16 steps
        "kick": "x..x..x.....x...",
        "snare": "......x.x.....x.",
        "hat": "x.oxo.x.o.xox.o.",
    }),
]


def _t(seconds):
    return np.arange(int(seconds * SR)) / SR


def kick():
    t = _t(0.45)
    freq = 45 + 85 * np.exp(-t / 0.045)
    phase = 2 * np.pi * np.cumsum(freq) / SR
    x = np.sin(phase) * np.exp(-t / 0.22)
    x[:40] += np.linspace(0.6, 0, 40)          # beater click
    return np.tanh(1.6 * x)


def snare():
    t = _t(0.3)
    rng = np.random.default_rng(21)
    noise = _spectral(rng.standard_normal(len(t)), lambda f: np.exp(-((f - 3500) / 2500) ** 2))
    noise /= np.abs(noise).max()
    tone = np.sin(2 * np.pi * 190 * t) * np.exp(-t / 0.05)
    return 0.8 * noise * np.exp(-t / 0.11) + 0.5 * tone


def clap():
    t = _t(0.3)
    rng = np.random.default_rng(22)
    noise = _spectral(rng.standard_normal(len(t)), lambda f: np.exp(-((f - 1600) / 900) ** 2))
    noise /= np.abs(noise).max()
    env = np.exp(-t / 0.09)
    for d in (0.0, 0.011, 0.022):              # three quick claps blur into one
        env += (t >= d) * np.exp(-np.maximum(t - d, 0) / 0.006)
    return noise * env / env.max()


def hat(open_=False):
    t = _t(0.35 if open_ else 0.08)
    rng = np.random.default_rng(23 if open_ else 24)
    noise = _spectral(rng.standard_normal(len(t)), lambda f: (f > 6500) * 1.0)
    noise /= np.abs(noise).max()
    return noise * np.exp(-t / (0.12 if open_ else 0.018))


DRUMS = {"kick": (kick, 1.0, 0.0), "snare": (snare, 0.65, 0.0), "clap": (clap, 0.6, 0.0),
         "hat": (lambda: hat(False), 0.3, 0.25), "openhat": (lambda: hat(True), 0.22, -0.2)}


def bar_seconds(bpm):
    return 4 * 60.0 / bpm


def render_loop(style_index, bars=2):
    """-> (stereo float32 (n, 2), loop length in seconds). Hits that run past the end wrap round."""
    _, _, bpm, swing, pattern = STYLES[style_index]
    length = bars * bar_seconds(bpm)
    n = int(round(length * SR))
    out = np.zeros((n, 2))
    step = 60.0 / bpm / 4
    for drum, steps in pattern.items():
        make, gain, pan = DRUMS[drum]
        sound = make()
        left, right = gain * np.cos((pan + 1) * np.pi / 4), gain * np.sin((pan + 1) * np.pi / 4)
        for bar in range(bars):
            for i, ch in enumerate(steps):
                if ch == ".":
                    continue
                vel = 1.0 if ch == "x" else 0.5
                at = bar * 16 * step + i * step + (swing * step if i % 2 else 0.0)
                start = int(round(at * SR))
                idx = (start + np.arange(len(sound))) % n
                out[idx, 0] += sound * left * vel
                out[idx, 1] += sound * right * vel
    out *= 0.5 / max(np.abs(out).max(), 1e-9)
    return out.astype(np.float32), n / SR
