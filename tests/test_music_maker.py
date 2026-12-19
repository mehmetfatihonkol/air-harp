import math
import wave

import numpy as np
import pytest

from music_maker.audio import mix_log, pan_gains
from music_maker.beat import STYLES, bar_seconds, render_loop
from music_maker.hands import INDEX_TIP, MIDDLE_TIP, THUMB_TIP, HandSet
from music_maker.wheel import InstrumentWheel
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
    t = Tuning(root=48, scale_index=[s[0] for s in SCALES].index("pentatonik"))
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
    assert segment_cross(np.array([101.0, 250.0]), np.array([101.0, 350.0]), a, b) == pytest.approx(0.02)  # end plays
    assert segment_cross(np.array([92.0, 250.0]), np.array([92.0, 350.0]), a, b, extend=15) is not None  # just past
    assert segment_cross(np.array([70.0, 250.0]), np.array([70.0, 350.0]), a, b, extend=15) is None


def run_frames(field, handset, frames, t0=0.0, dt=1 / 30):
    created, plucks, t = [], [], t0
    for dets in frames:
        hands = handset.update(dets, t)
        ch = field.update(hands, t)
        if ch.created is not None:
            created.append(ch.created)
        plucks += ch.plucks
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
    frames += [[fake_hand((560, 360))]] * 8                                  # let go (and keep it open)
    frames += [[fake_hand((560, 360), pinch=True)]] * 3 + [[fake_hand((562, 360))]] * 8  # tiny: ignored
    created, _, _ = run_frames(field, hs, frames)
    assert len(created) == 1
    assert 200 < field.strings[0].length < 260


def test_pluck_once_per_crossing_and_cooldown():
    field, hs = StringField(Tuning(), (W, H)), HandSet()
    field.mouse_stretch((300, 400), (900, 400), 0.0)
    field.mouse_stretch((300, 400), (900, 400), 0.0, release=True)
    tip_y = [300, 340, 380, 420, 460, 500, 460, 420, 380]          # down across, then back up (flicks)
    frames = [[fake_hand((620, y + 60), index_tip=(600, y))] for y in tip_y]
    _, plucks, _ = run_frames(field, hs, frames, t0=1.0, dt=1 / 30)
    assert len(plucks) == 2                                          # down and up
    assert 0.4 < plucks[0].string.pluck_pos < 0.6
    assert 0.45 <= plucks[0].strength <= 1.0


def test_slow_moves_and_fresh_releases_do_not_pluck():
    field = StringField(Tuning(), (W, H))
    field.mouse_stretch((300, 400), (900, 400), 0.0, release=True)
    slow = [[fake_hand((620, y + 60), index_tip=(600, y))] for y in range(340, 470, 10)]   # 300 px/s
    _, plucks, _ = run_frames(field, HandSet(), slow, t0=1.0, dt=1 / 30)
    assert plucks == []
    # a hand that just let go of a pinch flicks across right away: ignored
    frames = [[fake_hand((620, 400), pinch=True, index_tip=(600, 340))]] * 10      # a real, held pinch
    frames += [[fake_hand((620, y + 60), index_tip=(600, y))] for y in (340, 380, 420, 460)]
    _, plucks, _ = run_frames(field, HandSet(), frames, t0=5.0, dt=1 / 30)
    assert plucks == []


def test_pinching_hand_does_not_pluck():
    field, hs = StringField(Tuning(), (W, H)), HandSet()
    field.mouse_stretch((300, 400), (900, 400), 0.0, release=True)
    frames = [[fake_hand((620, 360), pinch=True)]] * 8                # a held pinch ...
    frames += [[fake_hand((620, y + 60), pinch=True)] for y in (300, 380, 460)]   # ... swept across
    field.min_len = 10                                               # the drag itself makes no string
    _, plucks, _ = run_frames(field, hs, frames, t0=1.0, dt=1 / 30)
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
    s.excite(2.0, 1.0, 0.3, direction=1.0)
    lines, env = r.strands(s, 2.0)                                 # the hit: bent towards the finger's way
    n = np.array([0.0, 1.0])                                       # string normal (a -> b is +x)
    bend = (lines[0] - lines[0][0]) @ n
    assert env > 0.9 and bend.max() > 30 and abs(bend[0]) < 1e-6 and abs(bend[-1]) < 1e-6
    side = []
    for i in range(1, 12):                                         # springs back through and rings
        lines, _ = r.strands(s, 2.0 + i / 30, 1 / 30)
        side.append(((lines[0] - lines[0][0]) @ n)[12])
    assert min(side) < -5 and max(side) > 5 and len(lines) == 3    # current shape + 2 trails
    assert r.strands(s, 4.5, 1 / 30)[1] == 0.0 and s.wave is None  # settles down
    r.burst(s, np.array([600.0, 400.0]), 1.0, 2.0)
    frame2 = np.full((H, W, 3), 30, np.uint8)
    r.draw(frame2, field, [], 2.05, 1 / 30)
    assert len(r.sparks) > 10


def test_wheel_opens_from_pill_hovers_and_picks():
    wheel = InstrumentWheel((W, H))

    class Fake:
        def __init__(self, tip, pinch=False):
            self.id, self.pinch = 1, pinch
            self.points = np.zeros((21, 2))
            self.points[INDEX_TIP] = tip
            self.pinch_point = np.array(tip, float)

    x, y, w, h = wheel.pill
    actions = [wheel.update([Fake((x + w / 2, y + h / 2))], 0, t)[0] for t in np.arange(0, 1.0, 0.05)]
    assert "open" in actions and wheel.open
    cx, cy = wheel.center
    right = (cx + wheel.r_out * 0.8, cy)                     # 90 degrees clockwise from the top
    target = round(len(INSTRUMENTS) / 4)
    # sweeping across other slices on the way makes no sound
    sweep = [(cx + wheel.r_out * 0.8 * math.cos(a), cy + wheel.r_out * 0.8 * math.sin(a))
             for a in np.linspace(-2.5, -0.1, 8)]
    assert all(wheel.update([Fake(p)], 0, 1.0 + i * 0.03)[0] is None for i, p in enumerate(sweep))
    assert wheel.update([Fake(right)], 0, 1.3) == (None, None)            # highlighted, not settled yet
    assert wheel.hover == target
    assert wheel.update([Fake(right)], 0, 1.5) == ("hover", target)       # settled: play it once
    assert wheel.update([Fake(right)], 0, 1.9) == (None, None) and wheel.open   # ring filling up
    assert wheel.update([], 0, 2.0) == (None, None)                       # tracking drops a frame: no reset
    action, index = wheel.update([Fake(right)], 0, 2.32)                  # 1 s on the slice: chosen
    assert action == "pick" and index == target and not wheel.open
    assert wheel.segment_at((cx, cy - wheel.r_out * 0.8)) == 0
    assert wheel.segment_at((cx + 1, cy)) is None             # the centre picks nothing
    assert wheel.segment_at((cx + wheel.r_out * 1.3, cy)) is None   # outside the ring neither


def test_wheel_drag_knob_and_drop():
    wheel = InstrumentWheel((W, H))
    wheel.show(0, 0.0)
    cx, cy = wheel.center

    class Hand:
        def __init__(self, pinch_pt, pinch, hid=7):
            self.id, self.pinch = hid, pinch
            self.points = np.zeros((21, 2))
            self.points[INDEX_TIP] = pinch_pt
            self.pinch_point = np.array(pinch_pt, float)

    top = (cx, cy - wheel.r_in - 16)                          # the knob on the current slice (0)
    wheel.update([Hand(top, True)], 0, 0.5)
    path = [(cx + wheel.r_out * 0.75 * math.sin(a), cy - wheel.r_out * 0.75 * math.cos(a))
            for a in np.linspace(0, math.pi / 2, 10)]
    for i, p in enumerate(path):                              # carry it round to 3 o'clock
        assert wheel.update([Hand(p, True)], 0, 0.55 + i * 0.03)[0] in (None, "hover")
        assert wheel.drag_point is not None
    assert wheel.open                                        # passing over slices chose nothing
    wheel.update([Hand(path[-1], False)], 0, 1.0)            # letting go alone doesn't choose either
    assert wheel.open
    action, index = wheel.update([Hand(path[-1], True)], 0, 1.0 + wheel.pick_dwell + 0.05)
    assert action == "pick" and index == round(len(INSTRUMENTS) / 4)


def test_wheel_pinch_does_not_start_a_string():
    field = StringField(Tuning(), (W, H))
    hs = HandSet()
    hands = hs.update([pinch_at((640, 360))], 0.0)
    hands = hs.update([pinch_at((640, 360))], 0.03)
    field.suspend(hands)                                       # what the app does after a wheel pick
    for i in range(8):
        hands = hs.update([pinch_at((640 + 30 * i, 360))], 0.06 + i * 0.03)
        field.update(hands, 0.06 + i * 0.03)
    hands = hs.update([pinch_at((900, 360), pinch=False)], 0.4)
    ch = field.update(hands, 0.4)
    assert ch.created is None and field.strings == []


# -- grabbing ---------------------------------------------------------------------------------------

def pinch_at(point, pinch=True):
    """A hand whose pinch point (between thumb and index tips) is at `point`."""
    tip = np.array(point, float) - (1, 1.5)
    return fake_hand((tip[0] + 20, tip[1] + 60), pinch=pinch, index_tip=tip)


def grab_frames(field, frames, t0=1.0, dt=1 / 30):
    hs, t, log = HandSet(), t0, []
    for dets in frames:
        log.append(field.update(hs.update(dets, t), t))
        t += dt
    return log


def test_grab_an_end_and_stretch_it_lower():
    field = StringField(Tuning(), (W, H))
    s = field.mouse_stretch((400, 400), (600, 400), 0.0, release=True)
    note = s.midi
    frames = [[pinch_at((600, 400), pinch=False)]] * 2
    frames += [[pinch_at((600, 400))]] * 8                                   # pinch on the end, hold ...
    frames += [[pinch_at((600 + 25 * i, 400))] for i in range(16)]          # ... and pull right
    frames += [[pinch_at((1000, 400), pinch=False)]] * 8
    log = grab_frames(field, frames)
    assert len(field.strings) == 1 and field.strings[0] is s          # no new string was made
    assert s.b[0] > 950 and s.a[0] == pytest.approx(400)
    assert s.midi < note and s.midi == field.tuning.midi_for(s.length / W)
    assert sum(len(c.retuned) for c in log) >= 2
    assert sum(len(c.released) for c in log) == 1 and not field.grabs


def test_squash_deletes_and_middle_moves():
    field = StringField(Tuning(), (W, H))
    a = field.mouse_stretch((300, 300), (700, 300), 0.0, release=True)
    b = field.mouse_stretch((300, 550), (700, 550), 0.0, release=True)
    note_b = b.midi
    frames = [[pinch_at((700, 300), pinch=False)]] * 2 + [[pinch_at((700, 300))]] * 8
    frames += [[pinch_at((700 - 26 * i, 300))] for i in range(16)]           # end pushed onto the other end
    frames += [[pinch_at((290, 300), pinch=False)]] * 8
    frames += [[pinch_at((500, 550), pinch=False)]] * 2 + [[pinch_at((500, 550))]] * 8
    frames += [[pinch_at((500, 550 - 10 * i))] for i in range(10)]           # middle: move up 90 px
    frames += [[pinch_at((500, 460), pinch=False)]] * 8
    log = grab_frames(field, frames)
    assert a not in field.strings and sum(len(c.removed) for c in log) == 1
    assert field.strings == [b] and b.midi == note_b
    assert b.a[1] == pytest.approx(460, abs=15) and b.b[1] == pytest.approx(b.a[1])   # hand smoothing lags a bit


def test_two_hands_grab_both_ends():
    field = StringField(Tuning(), (W, H))
    s = field.mouse_stretch((500, 400), (780, 400), 0.0, release=True)
    frames = [[pinch_at((500, 400), pinch=False), pinch_at((780, 400), pinch=False)]] * 2
    frames += [[pinch_at((500, 400)), pinch_at((780, 400))]] * 8
    frames += [[pinch_at((500 - 15 * i, 400)), pinch_at((780 + 15 * i, 400))] for i in range(12)]
    frames += [[pinch_at((335, 400), pinch=False), pinch_at((945, 400), pinch=False)]] * 8
    grab_frames(field, frames)
    assert len(field.strings) == 1
    assert s.a[0] < 360 and s.b[0] > 920


def test_pinch_away_from_strings_still_makes_a_string():
    field = StringField(Tuning(), (W, H))
    field.mouse_stretch((300, 600), (700, 600), 0.0, release=True)
    frames = [[pinch_at((300, 200), pinch=False)]] * 2
    frames += [[pinch_at((300 + 30 * i, 200))] for i in range(10)]
    frames += [[pinch_at((570, 200), pinch=False)]] * 8
    log = grab_frames(field, frames)
    assert len(field.strings) == 2 and sum(c.created is not None for c in log) == 1


def test_mouse_grab():
    field = StringField(Tuning(), (W, H))
    s = field.mouse_stretch((300, 300), (500, 300), 0.0, release=True)
    assert field.mouse_grab((503, 302))
    field.mouse_drag((900, 300), 0.1)
    ch = field.mouse_drag((900, 300), 0.2, release=True)
    assert ch.released == [s] and s.b[0] == pytest.approx(897)
    assert not field.mouse_grab((100, 100))


def test_touching_the_string_near_its_end_plays_once():
    field = StringField(Tuning(), (W, H))
    field.mouse_stretch((300, 400), (900, 400), 0.0, release=True)
    # fingertip comes up quickly to the right end of the string and stays there (like the screenshot)
    ys = [520, 480, 440, 402, 400, 399, 401, 400]
    frames = [[fake_hand((905, y + 60), index_tip=(890, y))] for y in ys]
    _, plucks, _ = run_frames(field, HandSet(), frames, t0=1.0, dt=1 / 30)
    assert len(plucks) == 1 and plucks[0].string.pluck_pos > 0.9
    # sliding along the string and leaving it don't play again
    frames = [[fake_hand((x + 15, 460), index_tip=(x, 400))] for x in range(890, 500, -60)]
    frames += [[fake_hand((515, y + 60), index_tip=(500, y))] for y in (440, 480, 520)]
    _, plucks, _ = run_frames(field, HandSet(), frames, t0=3.0, dt=1 / 30)
    assert plucks == []


def test_string_hit_geometry():
    from music_maker.strings import string_hit
    a, b = np.array([100.0, 300.0]), np.array([500.0, 300.0])
    assert string_hit(np.array([480.0, 330.0]), np.array([480.0, 305.0]), a, b, band=10) == pytest.approx(0.95)
    assert string_hit(np.array([480.0, 305.0]), np.array([480.0, 280.0]), a, b, band=10) is None   # started on it
    assert string_hit(np.array([300.0, 330.0]), np.array([300.0, 270.0]), a, b, band=10) == pytest.approx(0.5)
    assert string_hit(np.array([515.0, 330.0]), np.array([515.0, 270.0]), a, b, band=10, extend=20) is not None


def test_flick_that_brushes_thumb_on_index_near_an_end_still_plays_and_grabs_nothing():
    field = StringField(Tuning(), (W, H))
    s = field.mouse_stretch((300, 400), (900, 400), 0.0, release=True)
    frames = [[fake_hand((905, 520), index_tip=(885, 460))]] * 3
    frames += [[fake_hand((905, 500), pinch=True, index_tip=(885, 440))]] * 2       # thumb touches for 2 frames
    frames += [[fake_hand((905, y + 60), index_tip=(885, y))] for y in (420, 401, 400, 400)]
    log = grab_frames(field, frames)
    assert not field.grabs and s.b[0] == 900 and s.a[0] == 300                       # nothing dragged
    assert sum(len(c.plucks) for c in log) == 1                                      # and the touch played


def test_touching_an_end_point_from_beyond_plays():
    from music_maker.strings import string_hit
    a, b = np.array([100.0, 300.0]), np.array([500.0, 300.0])
    assert string_hit(np.array([560.0, 300.0]), np.array([505.0, 301.0]), a, b, band=10, extend=30) == 0.98


def test_grab_survives_a_pinch_flicker_and_lost_frames():
    field = StringField(Tuning(), (W, H))
    s = field.mouse_stretch((400, 400), (600, 400), 0.0, release=True)
    frames = [[pinch_at((600, 400), pinch=False)]] * 2 + [[pinch_at((600, 400))]] * 8
    frames += [[pinch_at((600 + 20 * i, 400))] for i in range(6)]
    frames += [[pinch_at((720, 400), pinch=False)]] * 2                      # tracking says "open" for 2 frames
    frames += [[]] * 2                                                       # then loses the hand for 2 frames
    frames += [[pinch_at((720 + 20 * i, 400))] for i in range(6)]            # pinch is back: keep dragging
    frames += [[pinch_at((820, 400), pinch=False)]] * 8                      # real let-go
    log = grab_frames(field, frames)
    assert field.strings == [s] and s.b[0] > 760                             # still the same string, dragged on
    assert sum(len(c.released) for c in log) == 1 and not field.grabs
    assert all(c.created is None for c in log)


def test_wheel_draws_with_progress():
    wheel = InstrumentWheel((W, H))
    wheel.show(0, 0.0)
    wheel.hover, wheel.pick_progress, wheel.drag_point = 3, 0.6, np.array([900.0, 300.0])
    frame = np.full((H, W, 3), 90, np.uint8)
    wheel.draw(frame, 0, 0.5)
    wheel.draw_pill(frame, 0)


def test_mono_notes_cut_each_other_in_the_recording():
    note = np.ones(SR, np.float32) * 0.1                           # 1 s notes
    log = [("note", 0.0, note, 1.0, 1.0, "hava"), ("note", 0.3, note, 1.0, 1.0, "hava"),
           ("note", 0.3, note, 1.0, 1.0, None)]                    # another instrument: not cut
    out = mix_log(log, 0.0, 2.0)
    assert out[int(0.2 * SR), 0] == pytest.approx(0.1)
    assert out[int(0.5 * SR), 0] == pytest.approx(0.2)              # first one is gone, 2 left
    assert out[int(1.2 * SR), 0] == pytest.approx(0.2)


def test_reel_sound_profile():
    x = render_note("hava", 62)                                     # D4, the reel's first note
    f = midi_to_freq(62)
    i, n = int(0.05 * SR), 8192
    m = np.abs(np.fft.rfft(x[i:i + n] * np.hanning(n)))
    fr = np.fft.rfftfreq(n, 1 / SR)
    h = [m[(fr > f * k * 0.97) & (fr < f * k * 1.03)].max() for k in range(1, 9)]
    db = 20 * np.log10(np.array(h) / max(h))
    assert db[1] > db[0] and db[4] < -15 and db[7] < -12          # 2nd > 1st, 5th missing, soft top
    # rings ~13 dB/s
    e = lambda t: np.sqrt(np.mean(x[int(t * SR):int(t * SR) + 2048] ** 2))
    assert -20 < 20 * np.log10(e(1.1) / e(0.1)) < -8


def test_layouts_have_exactly_their_notes():
    from music_maker.app import PRESETS
    for name, scale, notes in PRESETS:
        if notes is None:
            continue
        t = Tuning(root=48, scale_index=[s[0] for s in SCALES].index(scale))
        field = StringField(t, (W, H))
        field.add_layout(notes, 0.0)
        got = [s.midi for s in field.strings]
        assert sorted(got) == sorted(notes), name
        assert got == sorted(got, reverse=True)                     # high on top, low at the bottom
        assert all(0 < s.a[0] < W and 0 < s.b[0] < W for s in field.strings)


def test_fast_drag_swings_and_rings_slow_drag_is_silent():
    def drag(step, sound=True):
        field = StringField(Tuning(), (W, H), drag_sound=sound)
        s = field.mouse_stretch((400, 400), (600, 400), 0.0, release=True)
        frames = [[pinch_at((600, 400), pinch=False)]] * 2 + [[pinch_at((600, 400))]] * 8
        frames += [[pinch_at((600, 400 + step * (i % 6) * (1 if i % 12 < 6 else -1)))] for i in range(24)]
        frames += [[pinch_at((600, 400), pinch=False)]] * 8
        log = grab_frames(field, frames)
        return s, [p for c in log for p in c.plucks]
    s, plucks = drag(30)                                            # 900 px/s up and down
    assert 2 <= len(plucks) <= 6 and all(p.string is s for p in plucks)
    assert s.plucked_at > 1.0                                       # it was set swinging
    assert drag(30, sound=False)[1] == []                           # G off: sways, no sound
    assert drag(4)[1] == []                                         # slow resize: silent
