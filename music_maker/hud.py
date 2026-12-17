"""On-screen panel: instrument palette (touch it with a fingertip), status chips and key help."""
import cv2
import numpy as np

from . import text
from .hands import INDEX_TIP
from .synth import INSTRUMENTS

WHITE = (250, 250, 250)
DIM = (175, 175, 175)
PANEL = (22, 18, 16)
GREEN = (90, 230, 140)
RED = (40, 40, 255)
HUD_MODES = ("tam", "sade", "temiz")       # full / palette only / nothing (for filming)


def chip(frame, label, x, y, accent, px=20, align="left"):
    """Dark rounded label with a coloured dot. Returns (w, h)."""
    tw, th = text.size(label, px)
    w, h = tw + 36, th + 16
    if align == "right":
        x -= w
    x = int(np.clip(x, 0, frame.shape[1] - w))
    y = int(np.clip(y, 0, frame.shape[0] - h))
    roi = frame[y:y + h, x:x + w]
    roi[:] = (roi * 0.25 + np.array(PANEL) * 0.75).astype(np.uint8)
    cv2.circle(frame, (x + 14, y + h // 2), 5, accent, -1, cv2.LINE_AA)
    text.put(frame, label, x + 26, y + 8, px, WHITE)
    return w, h


class Palette:
    """Row of instrument buttons along the top. Hold a fingertip on one for `dwell` s to pick it."""

    def __init__(self, frame_size, dwell=0.45):
        self.w, self.h = frame_size
        self.dwell = dwell
        self.hover = None                   # (index, since)
        self.progress = 0.0
        scale = max(1.0, self.h / 720)
        self.px = int(15 * scale)
        margin, gap = int(14 * scale), int(6 * scale)
        cell = (self.w - 2 * margin - gap * (len(INSTRUMENTS) - 1)) / len(INSTRUMENTS)
        top, height = int(10 * scale), int(36 * scale)
        self.rects = [(int(margin + i * (cell + gap)), top, int(cell), height) for i in range(len(INSTRUMENTS))]

    def hit(self, point):
        x, y = point
        for i, (rx, ry, rw, rh) in enumerate(self.rects):
            if rx <= x <= rx + rw and ry - 6 <= y <= ry + rh + 10:
                return i
        return None

    def update(self, hands, now, mouse=None):
        """-> index of a newly picked instrument, or None."""
        points = [h.points[INDEX_TIP] for h in hands if not h.pinch]
        if mouse is not None:
            points.append(mouse)
        over = next((i for i in (self.hit(p) for p in points) if i is not None), None)
        if over is None:
            self.hover, self.progress = None, 0.0
            return None
        if self.hover is None or self.hover[0] != over:
            self.hover = (over, now)
        self.progress = min(1.0, (now - self.hover[1]) / self.dwell)
        if self.progress >= 1.0:
            self.hover = (over, now + 3600)          # picked: don't repeat until the finger leaves
            self.progress = 0.0
            return over
        return None

    def draw(self, frame, selected):
        for i, ((x, y, w, h), inst) in enumerate(zip(self.rects, INSTRUMENTS)):
            roi = frame[y:y + h, x:x + w]
            on = i == selected
            fill = np.array(inst.color if on else PANEL, float)
            roi[:] = (roi * (0.15 if on else 0.3) + fill * (0.85 if on else 0.7)).astype(np.uint8)
            cv2.rectangle(frame, (x, y), (x + w, y + h), inst.color, 2 if on else 1, cv2.LINE_AA)
            if self.hover is not None and self.hover[0] == i and self.progress > 0:
                cv2.rectangle(frame, (x, y + h - 5), (x + int(w * self.progress), y + h), WHITE, -1)
            label = inst.label
            tw, th = text.size(label, self.px)
            color = (20, 20, 20) if on else WHITE
            text.put(frame, label, x + (w - tw) / 2, y + (h - th) / 2, self.px, color)


def draw_status(frame, info, fps, recording, debug):
    """info: dict with scale, root, instrument, beat, layers, layer_rec, strings, sound."""
    h, w = frame.shape[:2]
    s = max(1.0, h / 720)
    y0 = int(60 * s)
    chip(frame, f"{fps:2.0f} FPS" if not debug else info.get("perf", f"{fps:2.0f} FPS"), w - 14, y0,
         GREEN if fps >= 24 else (60, 160, 255), int(16 * s), align="right")
    if recording:
        chip(frame, "KAYIT", w - 14, y0 + int(40 * s), RED, int(18 * s), align="right")
    lines = [
        (f"ÖLÇEK  {info['root']} {info['scale']}", (255, 200, 90)),
        (f"RİTİM  {info['beat']}", (90, 200, 255)),
        (f"KATMAN  {info['layers']}" + ("   KAYDEDİYOR..." if info["layer_rec"] else ""),
         RED if info["layer_rec"] else (200, 120, 255)),
    ]
    y = y0
    for label, color in lines:
        _, ch = chip(frame, label, 14, y, color, int(16 * s))
        y += ch + int(6 * s)
    chip(frame, info["status"], 14, h - int(92 * s), GREEN, int(18 * s))
    if not info["sound"]:
        chip(frame, "SESSİZ (M)", 14, h - int(132 * s), RED, int(16 * s))
    chip(frame, "Q çıkış  R kayıt  M ses  1-0 enstrüman  S ölçek  T ton  B ritim  L katman  X katman sil",
         w - 14, h - int(84 * s), DIM, int(14 * s), align="right")
    chip(frame, "Z geri al  C temizle  A hepsi bu enstrüman  P hazır arp  N nota  H panel  D detay",
         w - 14, h - int(48 * s), DIM, int(14 * s), align="right")


class Toast:
    """Big centred message that fades out (instrument / scale / beat changes)."""

    def __init__(self, life=1.1):
        self.life = life
        self.text, self.color, self.born = None, WHITE, -1e9

    def show(self, message, color, now):
        self.text, self.color, self.born = message, tuple(int(c) for c in color), now

    def draw(self, frame, now):
        age = now - self.born
        if self.text is None or age > self.life:
            return
        h, w = frame.shape[:2]
        px = int(46 * max(1.0, h / 720))
        bgr, alpha = text.render(self.text, px, self.color, stroke=4, stroke_color=(0, 0, 0))
        fade = 1.0 if age < self.life * 0.6 else 1 - (age - self.life * 0.6) / (self.life * 0.4)
        text.blend(frame, bgr, alpha, (w - bgr.shape[1]) / 2, h * 0.2, opacity=max(0.0, fade))
