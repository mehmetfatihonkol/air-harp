"""On-screen panel: instrument palette (touch it with a fingertip), status chips and key help."""
import cv2
import numpy as np

from . import text

WHITE = (250, 250, 250)
DIM = (175, 175, 175)
PANEL = (22, 18, 16)
GREEN = (90, 230, 140)
RED = (40, 40, 255)
HUD_MODES = ("tam", "sade", "temiz")       # full panel / instrument pill only / nothing (for filming)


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
    chip(frame, "Q çıkış  R kayıt  M ses  Tab enstrüman çarkı  1-0 enstrüman  S ölçek  T ton  B ritim  L katman",
         w - 14, h - int(84 * s), DIM, int(14 * s), align="right")
    chip(frame, "X katman sil  Z geri al  C temizle  A hepsi bu enstrüman  P hazır arp  N nota  H panel",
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
