"""Small line-drawn instrument icons for the wheel (no image files). draw(frame, key, cx, cy, size, color)."""
import math

import cv2
import numpy as np


def _p(cx, cy, s, x, y):
    """Unit-box point (-1..1) -> pixel."""
    return int(round(cx + x * s)), int(round(cy + y * s))


def _poly(frame, pts, color, th, closed=False):
    cv2.polylines(frame, [np.array(pts, np.int32)], closed, color, th, cv2.LINE_AA)


def draw(frame, key, cx, cy, size, color):
    s = size / 2
    th = max(1, int(round(size / 14)))
    P = lambda x, y: _p(cx, cy, s, x, y)
    line = lambda a, b: cv2.line(frame, P(*a), P(*b), color, th, cv2.LINE_AA)

    if key == "hava":                              # strings of light with end dots + a spark
        for (x0, y0, x1, y1) in ((-0.9, -0.5, 0.7, -0.75), (-0.8, 0.05, 0.9, -0.1), (-0.9, 0.65, 0.6, 0.5)):
            line((x0, y0), (x1, y1))
            for x, y in ((x0, y0), (x1, y1)):
                cv2.circle(frame, P(x, y), max(1, th + 1), color, -1, cv2.LINE_AA)
        for a in range(4):
            ang = a * math.pi / 4
            line((0.35 + 0.22 * math.cos(ang), 0.3 + 0.22 * math.sin(ang)),
                 (0.35 - 0.22 * math.cos(ang), 0.3 - 0.22 * math.sin(ang)))
    elif key == "arp":                             # harp: pillar, curved neck, soundboard, strings
        line((-0.7, -0.8), (-0.7, 0.9))
        _poly(frame, [P(-0.7, -0.8), P(-0.2, -0.95), P(0.3, -0.6), P(0.8, -0.75)], color, th)
        line((0.8, -0.75), (-0.5, 0.9))
        line((-0.75, 0.9), (-0.3, 0.9))
        for x in (-0.45, -0.2, 0.05, 0.3):
            top = -0.85 + 0.2 * (x + 0.45)
            bottom = 0.9 - (x + 0.5) * 1.3
            line((x, top + 0.1), (x, max(bottom, top + 0.3)))
    elif key == "gitar":                           # guitar: two body circles, hole, neck, head
        cv2.circle(frame, P(-0.15, 0.45), int(0.48 * s), color, th, cv2.LINE_AA)
        cv2.circle(frame, P(0.15, 0.0), int(0.35 * s), color, th, cv2.LINE_AA)
        cv2.circle(frame, P(-0.05, 0.25), int(0.12 * s), color, -1, cv2.LINE_AA)
        line((0.2, 0.05), (0.85, -0.75))
        _poly(frame, [P(0.78, -0.8), P(0.98, -0.98), P(1.0, -0.72), P(0.86, -0.62)], color, th, closed=True)
    elif key == "piyano":                          # keyboard
        cv2.rectangle(frame, P(-0.95, -0.6), P(0.95, 0.7), color, th, cv2.LINE_AA)
        for i in range(1, 7):
            x = -0.95 + i * 1.9 / 7
            line((x, -0.6), (x, 0.7))
        for i in (1, 2, 4, 5, 6):
            x = -0.95 + i * 1.9 / 7
            cv2.rectangle(frame, P(x - 0.1, -0.6), P(x + 0.1, 0.12), color, -1, cv2.LINE_AA)
    elif key == "marimba":                         # bars getting shorter + a mallet
        for i in range(5):
            x = -0.85 + i * 0.36
            h = 0.85 - i * 0.12
            cv2.rectangle(frame, P(x, -h + 0.25), P(x + 0.24, h * 0.6 + 0.25), color, th, cv2.LINE_AA)
        line((0.3, -0.95), (0.85, -0.45))
        cv2.circle(frame, P(0.3, -0.95), max(2, int(0.13 * s)), color, -1, cv2.LINE_AA)
    elif key == "kalimba":                         # board with a fan of tines
        cv2.rectangle(frame, P(-0.8, -0.3), P(0.8, 0.95), color, th, cv2.LINE_AA)
        cv2.circle(frame, P(0, 0.55), int(0.15 * s), color, th, cv2.LINE_AA)
        for i, x in enumerate((-0.6, -0.36, -0.12, 0.12, 0.36, 0.6)):
            top = -0.95 + 0.12 * abs(i - 2.5)
            line((x, top), (x, 0.1))
    elif key == "can":                             # bell
        pts = [P(-0.15, -0.85), P(0.15, -0.85), P(0.35, -0.55), P(0.45, 0.25), P(0.75, 0.55), P(-0.75, 0.55),
               P(-0.45, 0.25), P(-0.35, -0.55)]
        _poly(frame, pts, color, th, closed=True)
        cv2.circle(frame, P(0, 0.75), max(2, int(0.15 * s)), color, -1, cv2.LINE_AA)
        line((0, -0.85), (0, -1.0))
    elif key == "baglama":                         # long-neck lute: pear body, neck, pegs
        cv2.ellipse(frame, P(-0.35, 0.5), (int(0.45 * s), int(0.38 * s)), -40, 0, 360, color, th, cv2.LINE_AA)
        line((-0.1, 0.25), (0.85, -0.85))
        for t in (0.0, 0.25):
            line((0.85 - t * 0.3, -0.85 + t * 0.35), (0.95 - t * 0.3, -0.7 + t * 0.35))
        cv2.circle(frame, P(-0.35, 0.5), max(2, int(0.1 * s)), color, -1, cv2.LINE_AA)
    elif key == "synth":                           # saw wave
        _poly(frame, [P(-0.95, 0.5), P(-0.35, -0.5), P(-0.35, 0.5), P(0.25, -0.5), P(0.25, 0.5), P(0.85, -0.5),
                      P(0.85, 0.5)], color, th)
    elif key == "pad":                             # two soft overlapping waves
        for k, off in ((1.0, -0.25), (0.6, 0.3)):
            pts = [P(x, off + 0.35 * k * math.sin(x * math.pi * 1.2)) for x in np.linspace(-0.95, 0.95, 20)]
            _poly(frame, pts, color, th)
    elif key == "bas":                             # speaker / woofer
        cv2.rectangle(frame, P(-0.7, -0.95), P(0.7, 0.95), color, th, cv2.LINE_AA)
        cv2.circle(frame, P(0, 0.25), int(0.5 * s), color, th, cv2.LINE_AA)
        cv2.circle(frame, P(0, 0.25), max(2, int(0.18 * s)), color, -1, cv2.LINE_AA)
        cv2.circle(frame, P(0, -0.6), max(2, int(0.15 * s)), color, th, cv2.LINE_AA)
    elif key == "8bit":                            # pixel invader
        rows = ["0010000100", "0001001000", "0011111100", "0110110110", "1111111111", "1011111101",
                "1010000101", "0001101100"]
        cell = 1.9 / 10
        for r, row in enumerate(rows):
            for c, ch in enumerate(row):
                if ch == "1":
                    x, y = -0.95 + c * cell, -0.78 + r * cell
                    cv2.rectangle(frame, P(x, y), P(x + cell * 0.9, y + cell * 0.9), color, -1)
    elif key == "flut":                            # flute: long tube with holes
        a, b = np.array([-0.95, 0.6]), np.array([0.95, -0.6])
        n = np.array([0.6, 0.95]) / np.hypot(0.6, 0.95) * 0.14
        _poly(frame, [P(*(a + n)), P(*(b + n)), P(*(b - n)), P(*(a - n))], color, th, closed=True)
        for t in (0.35, 0.5, 0.65, 0.8):
            q = a + (b - a) * t
            cv2.circle(frame, P(*q), max(1, int(0.06 * s)), color, -1, cv2.LINE_AA)
    else:
        cv2.circle(frame, (int(cx), int(cy)), int(0.5 * s), color, th, cv2.LINE_AA)
