"""Scales, note names and the "longer string = lower note" rule."""
import math

SOLFEGE = ["Do", "Do#", "Re", "Re#", "Mi", "Fa", "Fa#", "Sol", "Sol#", "La", "La#", "Si"]
LETTERS = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]

# (key, on-screen label, semitones above the root)
SCALES = [
    ("tizita", "TİZİTA", (0, 2, 3, 7, 8)),          # the reel's notes: C D Eb G Ab (Ethiopian tizita minor)
    ("pentatonik", "PENTATONİK", (0, 2, 4, 7, 9)),
    ("majör", "MAJÖR", (0, 2, 4, 5, 7, 9, 11)),
    ("minör", "MİNÖR", (0, 2, 3, 5, 7, 8, 10)),
    ("blues", "BLUES", (0, 3, 5, 6, 7, 10)),
    ("dorian", "DORİAN", (0, 2, 3, 5, 7, 9, 10)),
    ("hicaz", "HİCAZ", (0, 1, 4, 5, 7, 8, 10)),
    ("kromatik", "KROMATİK", tuple(range(12))),
]


def midi_to_freq(midi):
    return 440.0 * 2 ** ((midi - 69) / 12)


def note_name(midi, style="solfej"):
    names = SOLFEGE if style == "solfej" else LETTERS
    return f"{names[midi % 12]}{midi // 12 - 1}"


def root_name(root, style="solfej"):
    return (SOLFEGE if style == "solfej" else LETTERS)[root % 12]


def scale_notes(root, intervals, low, high):
    """All MIDI notes of the scale between low and high (inclusive), sorted."""
    return [m for m in range(low, high + 1) if (m - root) % 12 in intervals]


class Tuning:
    """Turns a string length into a note of the current scale.

    Like a real string, halving the length raises the pitch one octave. A string `min_len`
    frame widths long (or shorter) plays the top note; each doubling of the length goes one
    octave down, for `octaves` octaves. The result snaps to the nearest note of the scale.
    """

    def __init__(self, root=48, scale_index=0, octaves=3, min_len=0.09):
        self.root = root                     # MIDI of the lowest note (48 = Do3 / C3)
        self.scale_index = scale_index
        self.octaves = octaves
        self.min_len = min_len

    @property
    def scale(self):
        return SCALES[self.scale_index]

    @property
    def notes(self):
        return scale_notes(self.root, self.scale[2], self.root, self.root + 12 * self.octaves)

    def midi_for(self, length_frac):
        top = self.root + 12 * self.octaves
        raw = top - 12 * math.log2(max(length_frac, 1e-6) / self.min_len)
        raw = min(max(raw, self.root), top)
        return min(self.notes, key=lambda m: (abs(m - raw), m))

    def length_for(self, midi):
        """Inverse of midi_for (used for the preset harp)."""
        top = self.root + 12 * self.octaves
        return self.min_len * 2 ** ((top - midi) / 12)

    def next_scale(self):
        self.scale_index = (self.scale_index + 1) % len(SCALES)

    def shift_root(self, semitones):
        self.root = 48 + (self.root - 48 + semitones) % 12   # stays between Do3 and Si3
