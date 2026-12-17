import math
import wave

import numpy as np
import pytest

from music_maker.audio import mix_log, pan_gains
from music_maker.beat import STYLES, bar_seconds, render_loop
from music_maker.hands import INDEX_TIP, MIDDLE_TIP, THUMB_TIP, HandSet
from music_maker.hud import Palette
from music_maker.layers import LayerRecorder, render_layer
from music_maker.music import SCALES, Tuning, midi_to_freq, note_name, scale_notes
from music_maker.render import Renderer
from music_maker.strings import StringField, segment_cross
from music_maker.synth import INSTRUMENTS, SR, render_note

W, H = 1280, 720


# -- helpers ----------------------------------------------------------------------------------------

def fake_hand(center, pinch=False, index_tip=None, size=60.0):
    """21 points shaped roughly like an open hand; pinch puts the thumb on the index tip."""
    cx, cy = center
    pts = np.zeros((21, 2))
    pts[0] = (cx, cy + size)                       # wrist
    for i, dx in zip((5, 9, 13, 17), (-0.5, -0.15, 0.2, 0.5)):
        pts[i] = (cx + dx * size, cy)              # knuckles
        pts[i + 1] = (cx + dx * size, cy - 0.4 * size)
        pts[i + 2] = (cx + dx * size, cy - 0.7 * size)
        pts[i + 3] = (cx + dx * size, cy - 0.95 * size)
    tip = np.array(index_tip if index_tip is not None else pts[INDEX_TIP], float)
    pts[INDEX_TIP] = tip
    pts[MIDDLE_TIP] = tip + (0.35 * size, 0)
    pts[1:4] = [(cx - 0.8 * size, cy + 0.6 * size), (cx - 1.0 * size, cy + 0.3 * size),
                (cx - 1.1 * size, cy)]
    pts[THUMB_TIP] = tip + (2, 3) if pinch else tip + (-1.3 * size, 0.6 * size)
    return pts


def pitch_of(x, guess):
    seg = x[int(0.05 * SR):int(0.05 * SR) + SR // 2]
    seg = seg * np.hanning(len(seg))
    spec = np.abs(np.fft.rfft(seg, 8 * len(seg)))
    freqs = np.fft.rfftfreq(8 * len(seg), 1 / SR)
    band = (freqs > guess * 0.7) & (freqs < guess * 1.3)
    return freqs[band][np.argmax(spec[band])]


# -- music ------------------------------------------------------------------------------------------

def test_longer_string_is_lower_and_octaves_double():
    t = Tuning(root=48, scale_index=[s[0] for s in SCALES].index("kromatik"), octaves=3, min_len=0.09)
    lengths = np.linspace(0.05, 1.0, 40)
    notes = [t.midi_for(x) for x in lengths]
    assert all(a >= b for a, b in zip(notes, notes[1:]))
    assert t.midi_for(0.09) == 84 and t.midi_for(0.18) == 72 and t.midi_for(0.72) == 48
    assert t.midi_for(5.0) == 48                       # clamps at the bottom
    for m in (50, 61, 77):
        assert t.midi_for(t.length_for(m)) == m


def test_scale_snapping_and_names():
    assert scale_notes(48, (0, 2, 4, 7, 9), 48, 60) == [48, 50, 52, 55, 57, 60]
    t = Tuning(root=48, scale_index=0)                 # pentatonic
    assert all((m - 48) % 12 in (0, 2, 4, 7, 9) for m in (t.midi_for(x) for x in np.linspace(0.05, 1, 50)))
    assert note_name(60) == "Do4" and note_name(69) == "La4" and note_name(61, "harf") == "C#4"
    t.shift_root(11)
    assert t.root == 59
    t.shift_root(1)
    assert t.root == 48


# -- synth ------------------------------------------------------------------------------------------

@pytest.mark.parametrize("inst", INSTRUMENTS, ids=lambda i: i.key)
def test_instruments_are_in_tune_and_clean(inst):
    for midi in (50, 64, 79):
        x = render_note(inst.key, midi)
        assert x.dtype == np.float32 and np.isfinite(x).all()
        assert 0.1 < np.abs(x).max() <= 1.0
        assert abs(x[0]) < 0.05 and abs(x[-1]) < 1e-3             # no click at either end
        f = midi_to_freq(midi) * (0.5 if inst.key == "bas" else 1)
        cents = 1200 * math.log2(pitch_of(x, f) / f)
        assert abs(cents) < 15, f"{inst.key} {midi}: {cents:+.1f} cents"


# -- strings ----------------------------------------------------------------------------------------

def test_segment_cross():
    a, b = np.array([100.0, 300.0]), np.array([500.0, 300.0])
    assert segment_cross(np.array([300.0, 250.0]), np.array([310.0, 350.0]), a, b) == pytest.approx(0.5125, abs=1e-3)
    assert segment_cross(np.array([300.0, 250.0]), np.array([300.0, 290.0]), a, b) is None   # stops short
    assert segment_cross(np.array([101.0, 250.0]), np.array([101.0, 350.0]), a, b) is None   # at the very end


def run_frames(field, handset, frames, t0=0.0, dt=1 / 30):
    created, plucks, t = [], [], t0
    for dets in frames:
        hands = handset.update(dets, t)
        c, p = field.update(hands, t)
        if c is not None:
            created.append(c)
        plucks += p
        t += dt
    return created, plucks, t


def test_two_hand_stretch_makes_one_string():
    field, hs = StringField(Tuning(), (W, H)), HandSet()
    open_l, open_r = fake_hand((400, 400)), fake_hand((800, 400))
    frames = [[open_l, open_r]] * 2
    frames += [[fake_hand((400 - 10 * i, 400), pinch=True), fake_hand((800 + 10 * i, 400), pinch=True)]
               for i in range(8)]
    # right hand lets go, left keeps pinching: no second string from the left hand
    frames += [[fake_hand((330, 400), pinch=True), fake_hand((870, 400))]] * 5
    frames += [[fake_hand((200, 300), pinch=True), fake_hand((870, 400))]] * 5
    created, _, _ = run_frames(field, hs, frames)
    assert len(created) == 1 and len(field.strings) == 1
    s = field.strings[0]
    assert s.length > 400
    assert s.midi == field.tuning.midi_for(s.length / W)


def test_one_hand_drag_and_tiny_pinch():
    field, hs = StringField(Tuning(), (W, H)), HandSet()
    frames = [[fake_hand((300, 300))]] * 2
    frames += [[fake_hand((300 + 25 * i, 300 + 5 * i), pinch=True)] for i in range(10)]
    frames += [[fake_hand((560, 360))]] * 2
    frames += [[fake_hand((560, 360), pinch=True)]] * 3 + [[fake_hand((562, 360))]] * 2  # tiny: ignored
    created, _, _ = run_frames(field, hs, frames)
    assert len(created) == 1
    assert 200 < field.strings[0].length < 260


def test_pluck_once_per_crossing_and_cooldown():
    field, hs = StringField(Tuning(), (W, H)), HandSet()
    field.mouse_stretch((300, 400), (900, 400), 0.0)
    field.mouse_stretch((300, 400), (900, 400), 0.0, release=True)
    tip_y = [300, 340, 380, 420, 460, 500, 460, 420, 380]          # down across, then back up
    frames = [[fake_hand((620, y + 60), index_tip=(600, y))] for y in tip_y]
    _, plucks, _ = run_frames(field, hs, frames, t0=1.0, dt=0.1)
    assert len(plucks) == 2                                          # down and up
    assert 0.4 < plucks[0].string.pluck_pos < 0.6
    assert 0.35 <= plucks[0].strength <= 1.0


def test_pinching_hand_does_not_pluck():
    field, hs = StringField(Tuning(), (W, H)), HandSet()
    field.mouse_stretch((300, 400), (900, 400), 0.0, release=True)
    frames = [[fake_hand((620, y + 60), pinch=True)] for y in (300, 380, 460)]
    field.min_len = 10                                               # the drag itself makes no string
    _, plucks, _ = run_frames(field, hs, frames, t0=1.0, dt=0.1)
    assert plucks == []


def test_hand_ids_stay_and_pinch_has_hysteresis():
    hs = HandSet()
    a = hs.update([fake_hand((300, 300)), fake_hand((900, 300))], 0.0)
    ids = {round(h.points[0][0]): h.id for h in a}
    b = hs.update([fake_hand((910, 300)), fake_hand((310, 300))], 0.03)
    assert {round(h.points[0][0], -1): h.id for h in b}[310] == ids[300]
    hand = fake_hand((300, 300), pinch=True)
    hs.update([hand], 0.06)
    assert hs.update([hand], 0.09)[0].pinch
    half_open = hand.copy()
    half_open[THUMB_TIP] = hand[INDEX_TIP] + (0, 0.38 * 60)        # between on and off: stays pinched
    assert hs.update([half_open], 0.12)[0].pinch


def test_retune_and_preset():
    field = StringField(Tuning(), (W, H))
    field.add_preset(0.0)
    assert len(field.strings) == 8
    notes = [s.midi for s in field.strings]
    assert notes == sorted(notes, reverse=True)
    field.tuning.next_scale()
    field.retune()
    assert all((s.midi - 48) % 12 in field.tuning.scale[2] for s in field.strings)


# -- audio, loops, recording ------------------------------------------------------------------------

def test_pan_gains():
    assert pan_gains(0) == pytest.approx((1.0, 1.0))
    l, r = pan_gains(-1)
    assert l > 1.3 and r < 1e-6


def test_mix_log_places_notes_and_loops_in_phase():
    note = np.ones(100, np.float32) * 0.1
    loop = np.zeros((SR, 2), np.float32)
    loop[0] = 0.5                                                   # one click per loop (1 s)
    log = [("loop", -0.25, loop, 0), ("note", 0.5, note, 1.0, 0.0), ("stop", 1.9, None, 0)]
    out = mix_log(log, 0.0, 2.5)
    assert out.shape == (int(2.5 * SR), 2)
    clicks = np.nonzero(out[:, 1] > 0.4)[0]
    assert list(clicks) == [int(0.75 * SR), int(1.75 * SR)]        # loop started 0.25 s before t0
    assert out[int(0.5 * SR) + 10, 0] == pytest.approx(0.1) and out[int(0.5 * SR) + 10, 1] == 0


def test_layer_wraps_and_quantises_to_bars():
    long_note = np.ones(int(1.5 * SR), np.float32) * 0.1
    out = render_layer([(0.5, long_note, 1.0, 1.0)], 0.0, 1.0)
    assert out.shape == (SR, 2)
    assert out[int(0.25 * SR), 0] == pytest.approx(0.1)            # tail wrapped onto the start
    assert out[int(0.75 * SR), 0] == pytest.approx(0.2)            # where head and tail overlap

    class FakeEngine:
        def __init__(self):
            self.started = []

        def free_layer_channel(self):
            return 1

        def start_loop(self, channel, stereo, t):
            self.started.append((channel, len(stereo) / SR, t))

        def clear_layers(self, now):
            pass

    eng = FakeEngine()
    rec = LayerRecorder(eng)
    rec.toggle(10.0, bar_length=2.0)
    rec.capture(10.2, np.ones(1000, np.float32), 1.0, 1.0)
    rec.toggle(13.4, bar_length=2.0)                               # 3.4 s -> rounded to 2 bars = 4 s
    rec.update(13.5)
    assert eng.started == []                                       # waits for the bar line
    rec.update(14.0)
    assert eng.started == [(1, 4.0, 14.0)]


@pytest.mark.parametrize("index", range(len(STYLES)))
def test_beats_loop_exactly(index):
    stereo, length = render_loop(index)
    assert length == pytest.approx(2 * bar_seconds(STYLES[index][2]), abs=1 / SR)
    assert stereo.shape[1] == 2 and 0.3 < np.abs(stereo).max() <= 0.5 + 1e-6


def test_recorder_writes_mp4_with_sound(tmp_path):
    pytest.importorskip("imageio_ffmpeg")
    from music_maker.recorder import Recorder

    class LogEngine:
        def __init__(self):
            self.log = None

        def start_log(self, now):
            self.log = []

        def stop_log(self):
            log, self.log = self.log, None
            return log

    eng = LogEngine()
    rec = Recorder(eng, folder=tmp_path)
    frame = np.zeros((360, 640, 3), np.uint8)
    rec.start(frame, 0.0)
    eng.log.append(("note", 0.2, render_note("arp", 60), 1.0, 1.0))
    for i in range(30):
        frame[:] = i * 8
        rec.write(frame, i / 15)                                   # app at 15 FPS -> frames doubled
    rec.close(2.0)
    mp4 = list(tmp_path.glob("*.mp4"))
    wav = list(tmp_path.glob("*_ses.wav"))
    assert len(mp4) == 1 and len(wav) == 1 and not list(tmp_path.glob("*.avi"))
    with wave.open(str(wav[0])) as w:
        assert w.getnchannels() == 2 and abs(w.getnframes() / SR - 59 / 30) < 0.05


# -- drawing ----------------------------------------------------------------------------------------

def test_renderer_draws_glowing_vibrating_strings():
    field = StringField(Tuning(), (W, H))
    field.mouse_stretch((300, 400), (900, 400), 0.0, release=True)
    s = field.strings[0]
    r = Renderer((W, H))
    frame = np.full((H, W, 3), 30, np.uint8)
    r.draw(frame, field, [], 1.0, 1 / 30)
    assert frame[400, 600].max() > 200 and frame[380, 600].max() < 120
    s.excite(2.0, 1.0, 0.5)
    pts, env = r.string_points(s, 2.03)
    assert env > 0.5 and np.abs(pts[:, 1] - 400).max() > 5
    r.burst(s, np.array([600.0, 400.0]), 1.0, 2.0)
    frame2 = np.full((H, W, 3), 30, np.uint8)
    r.draw(frame2, field, [], 2.05, 1 / 30)
    assert len(r.sparks) > 10


def test_palette_dwell_picks_once():
    pal = Palette((W, H))
    x, y, w, h = pal.rects[3]

    class Fake:
        pinch = False
        points = np.zeros((21, 2))

    hand = Fake()
    hand.points[INDEX_TIP] = (x + w / 2, y + h / 2)
    picks = [pal.update([hand], t) for t in np.arange(0, 1.5, 0.05)]
    assert [p for p in picks if p is not None] == [3]
