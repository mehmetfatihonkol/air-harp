"""Instrument sounds, synthesised with numpy (no sample files needed).

Plucked strings (harp, guitar, bağlama) use the Karplus-Strong algorithm; the rest are built
from sine partials with their own decays (piano, marimba, kalimba, bell, bass, flute) or from
filtered saw/pulse waves (synth, pad, 8-bit). Every note is rendered once and cached.
"""
from dataclasses import dataclass
import threading

import numpy as np

from .music import midi_to_freq

SR = 44100


def _t(n, sr=SR):
    return np.arange(n, dtype=np.float64) / sr


def _fade(x, sr=SR, fade_in=0.002, fade_out=0.04):
    """Short fades at both ends so notes never click."""
    n_in, n_out = min(len(x), int(fade_in * sr)), min(len(x), int(fade_out * sr))
    if n_in:
        x[:n_in] *= np.linspace(0, 1, n_in)
    if n_out:
        x[-n_out:] *= np.linspace(1, 0, n_out)
    return x


def _normalise(x, peak=0.95):
    m = float(np.abs(x).max())
    return x * (peak / m) if m > 1e-9 else x


def _spectral(x, gain_fn, sr=SR):
    """Filter by multiplying the spectrum with gain_fn(freqs)."""
    spec = np.fft.rfft(x)
    spec *= gain_fn(np.fft.rfftfreq(len(x), 1 / sr))
    return np.fft.irfft(spec, len(x))


def karplus(freq, dur, t60=3.0, brightness=1.0, pick=0.2, seed=0, sr=SR):
    """Karplus-Strong plucked string, tuned exactly by resampling the result.

    t60: seconds for the fundamental to fall by 60 dB. brightness 0..1 softens the pluck.
    pick 0..0.5: where along the string it's plucked (near the end = brighter, thinner).
    """
    stretch = 0.5                                   # the two-point average adds half a sample of delay
    period = sr / freq
    n = max(2, int(period - stretch))
    actual = sr / (n + stretch)                     # >= freq, so we slow it down a little below
    ratio = freq / actual
    n_out = int(dur * sr)
    rng = np.random.default_rng(seed)
    burst = rng.uniform(-1, 1, n)
    if brightness < 1:
        k = 1 + int(round((1 - brightness) * 8))
        soft = np.convolve(np.concatenate([burst[-k:], burst, burst[:k]]), np.ones(k) / k, "same")[k:-k]
        burst = brightness * burst + (1 - brightness) * soft
    d = int(pick * n)
    if d > 0:
        burst = burst - np.roll(burst, d)
    burst -= burst.mean()
    rho = 0.001 ** (1 / (actual * t60))             # loss per trip round the string
    blocks = int(np.ceil((n_out * ratio + 2) / n)) + 1
    y = np.zeros(blocks * n + 1)
    y[1:n + 1] = burst
    for k in range(1, blocks):                      # each period only depends on the one before
        s = 1 + k * n
        y[s:s + n] = rho * ((1 - stretch) * y[s - n:s] + stretch * y[s - n - 1:s - 1])
    y = y[1:]
    return np.interp(np.arange(n_out) * ratio, np.arange(len(y)), y)


def partials(freq, dur, parts, sr=SR, phases=None):
    """Sum of decaying sines. parts: (ratio, amplitude, decay tau in s)."""
    t = _t(int(dur * sr), sr)
    out = np.zeros_like(t)
    for i, (ratio, amp, tau) in enumerate(parts):
        f = freq * ratio
        if f >= 0.45 * sr:
            continue
        phase = 0.0 if phases is None else phases[i]
        out += amp * np.sin(2 * np.pi * f * t + phase) * np.exp(-t / tau)
    return out


def _noise_click(n_total, ms, cutoff, seed=1, sr=SR):
    rng = np.random.default_rng(seed)
    n = int(ms / 1000 * sr)
    click = np.zeros(n_total)
    burst = rng.standard_normal(n) * np.exp(-np.arange(n) / (n / 4))
    click[:n] = _spectral(burst, lambda f: 1 / (1 + (f / cutoff) ** 2), sr)
    return click


# --- instruments -------------------------------------------------------------------------------

def air_harp(f):
    """The sound from the reel, rebuilt from its audio (first note, D4 at 5.26 s):
    a plucked string with an instant attack, plucked about a fifth of the way along (so the 2nd and
    3rd harmonics are louder than the 1st and the 5th is missing), rings with ~13 dB/s decay
    (T60 ~4.7 s) and a soft top end (8th harmonic ~-17 dB)."""
    x = karplus(f, 4.5, t60=4.7, brightness=0.85, pick=0.19, seed=3)
    return _spectral(x, lambda fr: 1 / (1 + (fr / (3.2 * f)) ** 2))


def harp(f):
    dur = float(np.clip(5.0 * (220 / f) ** 0.35, 2.0, 5.5))
    x = karplus(f, dur, t60=dur * 0.8, brightness=0.85, pick=0.28, seed=3)
    shimmer = karplus(f * 2, dur * 0.6, t60=dur * 0.35, brightness=0.6, pick=0.3, seed=4)
    x[:len(shimmer)] += 0.12 * shimmer             # a quiet octave on top: the "glassy" harp shine
    return x


def guitar(f):
    dur = float(np.clip(3.5 * (220 / f) ** 0.3, 1.6, 4.0))
    x = karplus(f, dur, t60=dur * 0.7, brightness=0.55, pick=0.13, seed=5)
    body = lambda fr: ((1 + 1.2 * np.exp(-((fr - 105) / 50) ** 2) + 0.6 * np.exp(-((fr - 230) / 90) ** 2))
                       / (1 + (fr / 4200) ** 2))
    return _spectral(x, body)


def baglama(f):
    dur = float(np.clip(2.6 * (220 / f) ** 0.3, 1.4, 3.2))
    a = karplus(f, dur, t60=dur * 0.6, brightness=1.0, pick=0.08, seed=6)
    b = karplus(f * 1.0035, dur, t60=dur * 0.55, brightness=1.0, pick=0.1, seed=7)   # double course
    c = karplus(f * 2.0, dur, t60=dur * 0.4, brightness=0.9, pick=0.1, seed=8)       # octave string
    x = a + 0.8 * b + 0.3 * c
    x = np.tanh(2.2 * _normalise(x)) / np.tanh(2.2)                                   # metallic buzz
    return _spectral(x, lambda fr: 1 + 0.6 * np.exp(-((fr - 2800) / 900) ** 2))


def piano(f):
    dur = float(np.clip(4.0 * (261.6 / f) ** 0.4, 1.8, 5.0))
    b = 0.00025 * (f / 261.6) ** 0.5
    parts = []
    for k in range(1, 15):
        ratio = k * np.sqrt(1 + b * k * k)
        amp = 1 / k ** 1.25 * (1.0 if k <= 6 else 0.55)
        tau = 1.6 * (261.6 / f) ** 0.45 / (1 + 0.3 * (k - 1))
        parts.append((ratio, amp, tau))
        parts.append((ratio * 1.0009, amp * 0.5, tau * 0.8))   # second string of the unison: slow beating
    t = _t(int(dur * SR))
    x = partials(f, dur, parts)
    x *= 0.55 + 0.45 * np.exp(-t / 0.25)            # fast first decay, slow second (like a real piano)
    x += 0.25 * _noise_click(len(x), 6, 3000, seed=2)
    return x


def marimba(f):
    k = (261.6 / f) ** 0.3
    dur = 1.6
    x = partials(f, dur, [(1, 1.0, 0.45 * k), (3.93, 0.3, 0.09 * k), (9.2, 0.08, 0.03 * k)])
    return x + 0.15 * _noise_click(len(x), 3, 2500, seed=9)


def kalimba(f):
    dur = 2.2
    x = partials(f, dur, [(1, 1.0, 1.2), (1.004, 0.3, 1.0), (5.4, 0.35, 0.07), (11.2, 0.1, 0.02)])
    return x + 0.1 * _noise_click(len(x), 2, 5000, seed=10)


def bell(f):
    dur = 3.0
    return partials(f, dur, [(1, 1.0, 2.0), (2.0, 0.4, 1.2), (2.76, 0.35, 0.8),
                             (5.4, 0.2, 0.4), (8.93, 0.08, 0.2), (0.5, 0.15, 1.6)])


def _saw(f, t, k_max, amp_fn):
    out = np.zeros_like(t)
    for k in range(1, k_max + 1):
        if k * f >= 0.45 * SR:
            break
        out += amp_fn(k) * np.sin(2 * np.pi * k * f * t)
    return out


def synth(f):
    dur = 1.6
    t = _t(int(dur * SR))
    cutoff = f * (1.5 + 14 * np.exp(-t / 0.16))      # filter sweeps down after the attack
    x = np.zeros_like(t)
    for k in range(1, 41):
        if k * f >= 0.45 * SR:
            break
        x += (1 / k) / np.sqrt(1 + (k * f / cutoff) ** 4) * np.sin(2 * np.pi * k * f * t)
    env = np.minimum(t / 0.004, 1) * (0.35 + 0.65 * np.exp(-t / 0.25)) * np.exp(-t / 1.2)
    return x * env


def pad(f):
    dur = 3.2
    t = _t(int(dur * SR))
    x = np.zeros_like(t)
    for cents in (-9, 0, 9):
        fd = f * 2 ** (cents / 1200)
        x += _saw(fd, t, 24, lambda k: (1 / k) / (1 + (k / 5) ** 2))
    env = np.minimum(t / 0.35, 1) * np.exp(-np.maximum(t - 0.5, 0) / 1.3)
    return x * env


def bass(f):
    f = f / 2                                        # one octave down
    dur = 1.6
    t = _t(int(dur * SR))
    x = (np.sin(2 * np.pi * f * t) + 0.45 * np.sin(4 * np.pi * f * t) + 0.18 * np.sin(6 * np.pi * f * t))
    env = np.minimum(t / 0.005, 1) * np.exp(-t / 0.7)
    x = np.tanh(1.8 * x * env)
    return x + 0.08 * _noise_click(len(x), 4, 1200, seed=11)


def chip8(f):
    dur = 0.9
    t = _t(int(dur * SR))
    duty = 0.25
    x = np.zeros_like(t)
    for k in range(1, 40):
        if k * f >= 0.45 * SR:
            break
        x += np.sin(np.pi * k * duty) / k * np.sin(2 * np.pi * k * f * t)
    env = np.where(t < 0.07, 1.0, 0.6 * np.exp(-(t - 0.07) / 0.3) + 0.0)
    return x * env


def flute(f):
    dur = 1.5
    t = _t(int(dur * SR))
    vib = 1 + 0.004 * np.sin(2 * np.pi * 5.2 * t) * np.clip((t - 0.2) / 0.3, 0, 1)
    phase = 2 * np.pi * np.cumsum(f * vib) / SR
    x = np.sin(phase) + 0.22 * np.sin(2 * phase) + 0.07 * np.sin(3 * phase)
    rng = np.random.default_rng(12)
    breath = _spectral(rng.standard_normal(len(t)), lambda fr: np.exp(-((fr - 2 * f) / (1.2 * f)) ** 2))
    breath = _normalise(breath, 0.12)
    env = np.minimum(t / 0.07, 1) * (0.8 + 0.2 * np.exp(-t / 0.15)) * np.clip((dur - t) / 0.5, 0, 1)
    return (x + breath * (0.5 + 0.5 * np.exp(-t / 0.1))) * env


@dataclass(frozen=True)
class Instrument:
    key: str
    label: str
    color: tuple          # BGR, used for its strings
    render: object
    gain: float = 1.0
    shift: int = 0        # semitones the sound is moved from the string's note (for labels)
    mono: bool = False    # one note at a time: a new note cuts the one still ringing (like the reel)


INSTRUMENTS = [
    Instrument("hava", "HAVA ARPI", (250, 245, 235), air_harp, 0.9, mono=True),
    Instrument("arp", "ARP", (90, 210, 255), harp, 0.9),
    Instrument("gitar", "GİTAR", (60, 150, 255), guitar, 0.9),
    Instrument("piyano", "PİYANO", (255, 235, 225), piano, 0.85),
    Instrument("marimba", "MARİMBA", (80, 120, 230), marimba, 0.9),
    Instrument("kalimba", "KALİMBA", (200, 255, 150), kalimba, 0.85),
    Instrument("can", "ÇAN", (255, 230, 120), bell, 0.7),
    Instrument("baglama", "BAĞLAMA", (70, 70, 255), baglama, 0.75),
    Instrument("synth", "SYNTH", (255, 80, 230), synth, 0.6),
    Instrument("pad", "PAD", (255, 120, 150), pad, 0.55),
    Instrument("bas", "BAS", (255, 150, 60), bass, 0.9, -12),
    Instrument("8bit", "8-BIT", (90, 255, 90), chip8, 0.45),
    Instrument("flut", "FLÜT", (220, 255, 240), flute, 0.7),
]
BY_KEY = {inst.key: inst for inst in INSTRUMENTS}


def render_note(key, midi):
    """-> float32 mono array, peak = the instrument's gain."""
    inst = BY_KEY[key]
    x = _fade(np.asarray(inst.render(midi_to_freq(midi)), dtype=np.float64))
    # match loudness (RMS of the first 0.3 s) rather than peaks, so spiky plucks aren't quieter
    head = x[int(0.005 * SR):int(0.3 * SR)]
    rms = float(np.sqrt(np.mean(head ** 2))) if len(head) else 0.0
    if rms > 1e-9:
        x *= 0.25 / rms
    peak = float(np.abs(x).max())
    if peak > 0.98:
        x *= 0.98 / peak
    return (x * inst.gain).astype(np.float32)


class Synth:
    """Thread-safe note cache. note() renders on demand; warm() fills the cache in the background."""

    def __init__(self):
        self._cache = {}
        self._lock = threading.Lock()

    def note(self, key, midi):
        k = (key, int(midi))
        with self._lock:
            hit = self._cache.get(k)
        if hit is None:
            hit = render_note(key, int(midi))
            with self._lock:
                self._cache[k] = hit
        return hit

    def warm(self, key, midis):
        todo = [m for m in midis if (key, m) not in self._cache]
        if not todo:
            return

        def work():
            for m in todo:
                try:
                    self.note(key, m)
                except Exception:
                    return
        threading.Thread(target=work, name=f"warm-{key}", daemon=True).start()
