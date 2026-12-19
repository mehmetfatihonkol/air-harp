"""Main loop: camera -> hands -> strings (stretch / pluck) -> sound + drawing -> window."""
import argparse
import sys
import time

import cv2
import numpy as np

from .audio import BEAT_CHANNEL, AudioEngine
from .beat import STYLES, bar_seconds, render_loop
from .camera import FrameGrabber, RateMeter, Worker, open_camera, open_settings_dialog
from .hands import HandSet, HandTracker
from .hud import HUD_MODES, Toast, draw_status
from .layers import LayerRecorder
from .music import LETTERS, SCALES, Tuning, note_name, root_name
from .recorder import Recorder
from .render import Renderer
from .strings import StringField
from .synth import BY_KEY, INSTRUMENTS, Synth
from .wheel import InstrumentWheel

WINDOW = "Music Maker With Hand"
NUMBER_KEYS = {ord(str(d)): (d - 1) % 10 for d in range(10)}       # 1..9 -> 0..8, 0 -> 9


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="Havaya ışıktan teller ger, parmaklarınla çal.")
    p.add_argument("--camera", type=int, default=0, help="camera index (try 1 for a second camera)")
    p.add_argument("--instrument", choices=[i.key for i in INSTRUMENTS], default="hava",
                   help="instrument for new strings (hava = the sound from the reel)")
    p.add_argument("--scale", choices=[s[0] for s in SCALES], default="tizita",
                   help="notes the strings snap to (tizita = the reel's notes)")
    p.add_argument("--root", choices=LETTERS, default="C", help="key / lowest note (C = Do)")
    p.add_argument("--octaves", type=int, default=3, help="pitch range from the longest to the shortest string")
    p.add_argument("--notes", choices=("solfej", "harf"), default="solfej", help="Do Re Mi or C D E labels")
    p.add_argument("--pinch", type=float, default=0.30,
                   help="how close thumb and index must be to count as a pinch, in palm sizes (higher = easier)")
    p.add_argument("--pluck-speed", type=float, default=0.4,
                   help="how fast a flick must be to play a string, in frame widths/s (higher = fewer accidents)")
    p.add_argument("--no-drag-sound", action="store_true",
                   help="dragging a held string fast doesn't make it ring (G toggles)")
    p.add_argument("--debug-plucks", action="store_true",
                   help="print in the terminal why a string you touched didn't play")
    p.add_argument("--dim", type=float, default=0.85, help="darken the camera picture a little so the light pops")
    p.add_argument("--labels", action="store_true", help="show note names on the strings (N toggles)")
    p.add_argument("--max-strings", type=int, default=18, help="oldest string goes when there are more")
    p.add_argument("--hud", choices=HUD_MODES, default="sade",
                   help="tam = full panel, sade = only the instrument pill (like the reel), temiz = nothing")
    p.add_argument("--exposure", type=float, default=None,
                   help="manual camera exposure, e.g. -5 (fixes low FPS in dim light)")
    p.add_argument("--probe-camera", action="store_true", help="re-test camera modes for the fastest one")
    p.add_argument("--no-mirror", action="store_true", help="don't mirror the picture")
    p.add_argument("--mute", action="store_true", help="start without sound")
    p.add_argument("--no-threads", action="store_true", help=argparse.SUPPRESS)
    return p.parse_args(argv)


# P cycles through these. (name, scale, notes): strings numbered from the bottom (1 = lowest).
PRESETS = [
    ("REEL ARPI", "tizita", [48, 51, 55, 56, 60, 62, 63, 67]),        # Do3 Mib3 Sol3 Lab3 Do4 Re4 Mib4 Sol4
    ("AMAZING GRACE", "pentatonik", [55, 57, 60, 62, 64, 67]),       # Sol3 La3 Do4 Re4 Mi4 Sol4
    ("8 TELLİ ARP", None, None),                                     # the scale you're in, 3 octaves
]


class Mouse:
    """Left drag = stretch a string (or move a string end you clicked on), right drag = pluck."""

    def __init__(self):
        self.events = []
        self.pos = None

    def callback(self, event, x, y, flags, _param):
        self.pos = (x, y)
        if event in (cv2.EVENT_LBUTTONDOWN, cv2.EVENT_LBUTTONUP, cv2.EVENT_RBUTTONDOWN, cv2.EVENT_RBUTTONUP):
            self.events.append((event, (x, y)))
        elif event == cv2.EVENT_MOUSEMOVE and flags & (cv2.EVENT_FLAG_LBUTTON | cv2.EVENT_FLAG_RBUTTON):
            self.events.append((event, (x, y), flags))


class App:
    def __init__(self, args, frame_size):
        self.args = args
        self.w, self.h = frame_size
        self.tuning = Tuning(root=48 + LETTERS.index(args.root), octaves=args.octaves,
                             scale_index=[s[0] for s in SCALES].index(args.scale))
        self.field = StringField(self.tuning, frame_size, max_strings=args.max_strings, pluck_speed=args.pluck_speed,
                                 debug=args.debug_plucks, drag_sound=not args.no_drag_sound)
        self.field.instrument = args.instrument
        self.synth = Synth()
        self.engine = AudioEngine(enabled=not args.mute)
        self.layers = LayerRecorder(self.engine)
        self.recorder = Recorder(self.engine)
        self.renderer = Renderer(frame_size, "solfej" if args.notes == "solfej" else "harf", dim=args.dim)
        self.renderer.labels = args.labels
        self.wheel = InstrumentWheel(frame_size)
        self._pinching = set()
        self._last_hover_sound = 0.0
        self.toast = Toast()
        self.hud_mode = HUD_MODES.index(args.hud)
        self.show_skeleton = True
        self.debug = False
        self.beat_index = -1                      # -1 = no beat
        self.preset_index = -1
        self.beats = {}
        self.mouse_drag = None                    # (button, start, last point, last time)
        self.synth.warm(self.field.instrument, self.tuning.notes)

    # -- sound ----------------------------------------------------------------------------------
    def play(self, instrument, midi, volume, x, now):
        mono = self.synth.note(instrument, midi)
        pan = float(np.clip((x / self.w) * 2 - 1, -1, 1)) * 0.8
        group = instrument if BY_KEY[instrument].mono else None
        left, right = self.engine.play(mono, volume, pan, now, group)
        self.layers.capture(now, mono, left, right)

    def on_plucks(self, plucks, now):
        for p in plucks:
            self.play(p.string.instrument, p.string.midi, 0.85 * p.strength, p.point[0], now)
            self.renderer.burst(p.string, p.point, p.strength, now)

    def on_changes(self, changes, now):
        """Everything one StringField update did: new string, plucks, grabbed strings re-tuned / let go."""
        # like the reel, only a fingertip touching a string makes sound: making, resizing or
        # letting go of a string is silent
        self.on_plucks(changes.plucks, now)
        for s in changes.removed:
            self.renderer.burst(s, s.mid, 0.6, now)

    # -- instrument wheel -----------------------------------------------------------------------
    @property
    def current(self):
        return [i.key for i in INSTRUMENTS].index(self.field.instrument)

    def hover_sound(self, index, now):
        if now - self._last_hover_sound > 0.09:
            self._last_hover_sound = now
            self.play(INSTRUMENTS[index].key, self.tuning.root + 12, 0.35, self.w / 2, now)

    def wheel_action(self, action, index, hands, now):
        if action == "hover":
            self.hover_sound(index, now)
        elif action == "pick":
            self.set_instrument(index, now)
        if action in ("pick", "close"):
            self.field.suspend(hands)                    # the pinch that picked doesn't start a string

    def on_hands(self, hands, now, t):
        """One new hand result: the wheel gets it while open, otherwise the strings do."""
        new_pinch = any(h.pinch and h.id not in self._pinching for h in hands)
        self._pinching = {h.id for h in hands if h.pinch}
        if self.wheel.open or self.hud_mode < 2:
            action, index = self.wheel.update(hands, self.current, now, new_pinch)
            if action is not None:
                self.wheel_action(action, index, hands, now)
            if action == "open":
                self.field.stretch = None
        if not self.wheel.open:
            self.on_changes(self.field.update(hands, t), now)

    # -- settings -------------------------------------------------------------------------------
    def set_instrument(self, index, now):
        inst = INSTRUMENTS[index % len(INSTRUMENTS)]
        self.field.instrument = inst.key
        self.synth.warm(inst.key, self.tuning.notes)
        self.toast.show(inst.label, inst.color, now)
        self.play(inst.key, self.tuning.root + 12, 0.5, self.w / 2, now)
        print(f"Instrument: {inst.label}")

    def change_scale(self, now, root_step=0):
        if root_step:
            self.tuning.shift_root(root_step)
        else:
            self.tuning.next_scale()
        self.field.retune()
        self.synth.warm(self.field.instrument, self.tuning.notes)
        label = f"{root_name(self.tuning.root, self.args.notes)} {self.tuning.scale[1]}"
        self.toast.show(label, (255, 200, 90), now)
        print(f"Scale: {label}")

    def next_beat(self, now):
        self.beat_index += 1
        if self.beat_index >= len(STYLES):
            self.beat_index = -1
            self.engine.stop_loop(BEAT_CHANNEL, now)
            self.toast.show("RİTİM KAPALI", (200, 200, 200), now)
            return
        if self.beat_index not in self.beats:
            self.beats[self.beat_index] = render_loop(self.beat_index)
        self.engine.start_loop(BEAT_CHANNEL, self.beats[self.beat_index][0], now)
        _, label, bpm, _, _ = STYLES[self.beat_index]
        self.toast.show(f"RİTİM: {label} {bpm} BPM", (90, 200, 255), now)

    def next_preset(self, now):
        """Replace the strings with the next ready-made layout (and its scale)."""
        self.preset_index = (self.preset_index + 1) % len(PRESETS)
        name, scale, notes = PRESETS[self.preset_index]
        self.field.clear()
        if notes is None:
            self.field.add_preset(now)
        else:
            self.tuning.root = 48
            self.tuning.scale_index = [s[0] for s in SCALES].index(scale)
            self.field.add_layout(notes, now)
        self.synth.warm(self.field.instrument, self.tuning.notes)
        self.toast.show(name, (255, 255, 255), now)
        print(f"Layout: {name}")

    def bar_length(self):
        return bar_seconds(STYLES[self.beat_index][2]) if self.beat_index >= 0 else None

    def beat_label(self):
        if self.beat_index < 0:
            return "KAPALI"
        _, label, bpm, _, _ = STYLES[self.beat_index]
        return f"{label} {bpm} BPM"

    # -- mouse ----------------------------------------------------------------------------------
    def handle_mouse(self, mouse, now):
        for event in mouse.events:
            kind, point = event[0], np.array(event[1], float)
            if kind == cv2.EVENT_LBUTTONDOWN and (self.wheel.open or (self.hud_mode < 2 and self.wheel.on_pill(point))):
                action, index = self.wheel.mouse_click(point, self.current, now)
                if action is not None:
                    self.wheel_action(action, index, [], now)
                continue
            if self.wheel.open:
                continue
            if kind == cv2.EVENT_LBUTTONDOWN:
                button = "G" if self.field.mouse_grab(point) else "L"
                self.mouse_drag = (button, point, point, now)
            elif kind == cv2.EVENT_RBUTTONDOWN:
                self.mouse_drag = ("R", point, point, now)
            elif kind == cv2.EVENT_MOUSEMOVE and self.mouse_drag is not None:
                button, start, last, last_t = self.mouse_drag
                if button == "L":
                    self.field.mouse_stretch(start, point, now)
                elif button == "G":
                    self.on_changes(self.field.mouse_drag(point, now), now)
                else:
                    self.on_plucks(self.field.mouse_pluck(last, point, now - last_t, now), now)
                self.mouse_drag = (button, start, point, now)
            elif kind in (cv2.EVENT_LBUTTONUP, cv2.EVENT_RBUTTONUP) and self.mouse_drag is not None:
                button, start, _, _ = self.mouse_drag
                if button == "L":
                    self.field.mouse_stretch(start, point, now, release=True)
                elif button == "G":
                    self.on_changes(self.field.mouse_drag(point, now, release=True), now)
                self.mouse_drag = None
        mouse.events.clear()
        if self.wheel.open and mouse.pos is not None:
            hover = self.wheel.mouse_move(mouse.pos, now)
            if hover is not None:
                self.hover_sound(hover, now)

    # -- keys -----------------------------------------------------------------------------------
    def handle_key(self, key, frame, now, camera):
        """-> False to quit."""
        if key == 27 and self.wheel.open:
            self.wheel.close()
            return True
        if key in (ord("q"), ord("Q"), 27):
            return False
        if key in NUMBER_KEYS and NUMBER_KEYS[key] < len(INSTRUMENTS):
            self.set_instrument(NUMBER_KEYS[key], now)
        elif key == 9:                                                       # Tab: GTA wheel
            if self.wheel.open:
                pick = self.wheel.choice(now)
                self.wheel.close()
                if pick is not None:
                    self.set_instrument(pick, now)
            else:
                self.wheel.show(self.current, now)
                self.field.stretch = None
        elif key in (ord("s"), ord("S")):
            self.change_scale(now)
        elif key in (ord("t"), ord("T")):
            self.change_scale(now, root_step=1)
        elif key in (ord("b"), ord("B")):
            self.next_beat(now)
        elif key in (ord("l"), ord("L")):
            print(self.layers.toggle(now, self.bar_length()))
        elif key in (ord("x"), ord("X")):
            self.layers.clear(now)
            self.toast.show("KATMANLAR SİLİNDİ", (200, 120, 255), now)
        elif key in (ord("z"), ord("Z")):
            self.field.undo()
        elif key in (ord("c"), ord("C")):
            self.field.clear()
        elif key in (ord("a"), ord("A")):
            self.field.set_all_instruments(self.field.instrument)
            self.toast.show(f"TÜM TELLER: {BY_KEY[self.field.instrument].label}",
                            BY_KEY[self.field.instrument].color, now)
        elif key in (ord("p"), ord("P")):
            self.next_preset(now)
        elif key in (ord("n"), ord("N")):
            self.renderer.labels = not self.renderer.labels
        elif key in (ord("g"), ord("G")):
            self.field.drag_sound = not self.field.drag_sound
            self.toast.show("SÜRÜKLEYİNCE ÇAL: " + ("AÇIK" if self.field.drag_sound else "KAPALI"),
                            (255, 255, 255), now)
        elif key in (ord("e"), ord("E")):
            self.show_skeleton = not self.show_skeleton
        elif key in (ord("h"), ord("H")):
            self.hud_mode = (self.hud_mode + 1) % len(HUD_MODES)
        elif key in (ord("m"), ord("M")):
            self.engine.toggle()
        elif key in (ord("r"), ord("R")):
            if self.recorder.on:
                self.recorder.stop(now)
            else:
                self.recorder.start(frame, now)
        elif key in (ord("d"), ord("D")):
            self.debug = not self.debug
        elif key in (ord("k"), ord("K")):
            if not open_settings_dialog(camera.camera):
                print("This camera driver has no settings window. Try --exposure -5.")
        return True

    def status(self, hands):
        if self.field.grabs:
            g = next(iter(self.field.grabs.values()))
            if self.field.too_short(g.string):
                return "BIRAKIRSAN TEL SİLİNİR"
            if g.end == "move":
                return "TELİ TAŞIYORSUN"
            midi = g.string.midi + BY_KEY[g.string.instrument].shift
            return f"AKORT: {note_name(midi, self.args.notes)}   (uzat = kalın, kısalt = ince)"
        if self.field.stretch is not None and self.field.stretch.a is not None:
            midi = self.field.preview_midi() + BY_KEY[self.field.instrument].shift
            return f"GERİYORSUN: {note_name(midi, self.args.notes)}   (bırakınca tel havada kalır)"
        if not hands:
            return "ELLERİNİ KAMERAYA GÖSTER"
        if not self.field.strings:
            return "BAŞ + İŞARET PARMAĞINI BİRLEŞTİR, ÇEK, BIRAK"
        return "İŞARET PARMAĞINI TELİN ÜZERİNDEN HIZLICA GEÇİR"


def run(argv=None):
    args = parse_args(argv)
    camera = worker = app = None
    try:
        threaded = not args.no_threads
        worker = Worker(HandTracker(), threaded)
        camera = FrameGrabber(open_camera(args.camera, args.exposure, args.probe_camera), threaded)
        ok, first, _ = camera.read()
        if not ok:
            raise RuntimeError("The camera gives no picture.")
        h, w = first.shape[:2]
        app = App(args, (w, h))
        handset = HandSet(pinch_on=args.pinch, pinch_off=args.pinch + 0.2)
        mouse = Mouse()
        display = RateMeter()
        hands = []
        cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(WINDOW, 1280, 720)
        cv2.setMouseCallback(WINDOW, mouse.callback)
        last = time.perf_counter()
        print("Ready! Pinch thumb + index on both hands, pull apart, open = a string. Flick your index "
              "fingertip across it to play. Tab (or the pill at the top) = instrument wheel. Q quits.")

        while True:
            ok, raw, shot = camera.read()
            if not ok:
                raise RuntimeError("Lost the camera.")
            worker.submit(raw, shot)
            fresh, (found, found_time) = worker.take()
            frame = raw.copy() if args.no_mirror else cv2.flip(raw, 1)
            now = time.perf_counter()
            dt, last = min(now - last, 0.1), now

            if fresh:
                detections = [d.copy() for d in (found or [])]
                if not args.no_mirror:
                    for d in detections:
                        d[:, 0] = (w - 1) - d[:, 0]
                hands = handset.update(detections, found_time)
                app.on_hands(hands, now, found_time)
            app.handle_mouse(mouse, now)
            app.layers.update(now)

            app.renderer.draw(frame, app.field, hands, now, dt, show_hands=app.show_skeleton)
            display.tick(now)
            if app.wheel.open:
                app.wheel.draw(frame, app.current, now)
                app.renderer.draw_hands(frame, hands)
            elif app.hud_mode < 2:
                app.wheel.draw_pill(frame, app.current)
            if app.hud_mode == 0 and not app.wheel.open:
                info = {
                    "root": root_name(app.tuning.root, args.notes), "scale": app.tuning.scale[1],
                    "beat": app.beat_label(), "layers": app.engine.layer_count(),
                    "layer_rec": app.layers.recording, "status": app.status(hands),
                    "sound": app.engine.enabled,
                    "perf": (f"{display.rate:4.1f} FPS  KAMERA {camera.meter.rate:4.1f}  "
                             f"EL {worker.meter.rate:4.1f}/sn {worker.ms:3.0f}ms"),
                }
                draw_status(frame, info, display.rate, app.recorder.on, app.debug)
            elif app.recorder.on and app.hud_mode == 1:
                cv2.circle(frame, (w - 24, 70), 8, (40, 40, 255), -1, cv2.LINE_AA)
            app.toast.draw(frame, now)

            app.recorder.write(frame, now)
            cv2.imshow(WINDOW, frame)
            key = cv2.waitKey(1) & 0xFF
            if key != 255 and not app.handle_key(key, frame, now, camera):
                return 0
            if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                return 0
    except KeyboardInterrupt:
        return 0
    except Exception as error:
        print(f"Music Maker error: {error}", file=sys.stderr)
        return 1
    finally:
        if app is not None:
            app.recorder.close(time.perf_counter())
        if camera is not None:
            camera.release()
        if worker is not None:
            worker.close()
        cv2.destroyAllWindows()
