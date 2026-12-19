"""Hand tracking (MediaPipe, 21 points per hand), stable hand ids and the pinch gesture."""
from dataclasses import dataclass, field
import itertools

import cv2
import numpy as np

from .camera import fetch_model

HAND_URL = ("https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
            "hand_landmarker/float16/latest/hand_landmarker.task")

WRIST, THUMB_TIP, INDEX_MCP, INDEX_TIP, MIDDLE_MCP, MIDDLE_TIP, PINKY_MCP = 0, 4, 5, 8, 9, 12, 17
HAND_LINKS = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (5, 9), (9, 10), (10, 11),
              (11, 12), (9, 13), (13, 14), (14, 15), (15, 16), (13, 17), (17, 18), (18, 19), (19, 20), (0, 17)]
PLUCK_TIPS = (INDEX_TIP,)                     # only the index fingertip plucks (fewer accidents)


class HandTracker:
    """detect(frame_bgr, seconds) -> list of 21x2 pixel arrays (0, 1 or 2 hands)."""

    def __init__(self):
        import mediapipe as mp
        self.mp = mp
        vision = mp.tasks.vision
        options = vision.HandLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(
                model_asset_buffer=fetch_model("hand_landmarker.task", HAND_URL, "hand")),
            running_mode=vision.RunningMode.VIDEO,
            num_hands=2,
            min_hand_detection_confidence=0.5,
            min_hand_presence_confidence=0.5,
            min_tracking_confidence=0.5)
        self.landmarker = vision.HandLandmarker.create_from_options(options)
        self.last_ms = -1

    def detect(self, frame_bgr, seconds, max_width=800):
        h, w = frame_bgr.shape[:2]
        small = frame_bgr
        if w > max_width:
            small = cv2.resize(frame_bgr, (max_width, int(round(h * max_width / w))), interpolation=cv2.INTER_AREA)
        rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
        ms = max(self.last_ms + 1, int(seconds * 1000))     # timestamps must keep increasing
        self.last_ms = ms
        result = self.landmarker.detect_for_video(
            self.mp.Image(image_format=self.mp.ImageFormat.SRGB, data=rgb), ms)
        return [np.array([(m.x * (w - 1), m.y * (h - 1)) for m in marks]) for marks in result.hand_landmarks]

    def close(self):
        self.landmarker.close()


def palm_size(points):
    """Rough hand scale in pixels: wrist to middle knuckle, and across the knuckles."""
    return max(float(np.linalg.norm(points[MIDDLE_MCP] - points[WRIST])),
               float(np.linalg.norm(points[INDEX_MCP] - points[PINKY_MCP])), 1.0)


def palm_center(points):
    return points[[WRIST, INDEX_MCP, MIDDLE_MCP, PINKY_MCP]].mean(axis=0)


@dataclass
class Hand:
    """One tracked hand. `prev` holds the fingertips of the previous update (for plucking)."""
    id: int
    points: np.ndarray
    time: float
    pinch: bool = False
    ratio: float = 1.0                     # thumb-index gap / palm size
    prev: dict = field(default_factory=dict)
    prev_time: float = None
    seen_frames: int = 1
    pinch_since: float = None              # when the current pinch started
    pinch_origin: np.ndarray = None        # where it started

    @property
    def palm(self):
        return palm_size(self.points)

    @property
    def pinch_point(self):
        return (self.points[THUMB_TIP] + self.points[INDEX_TIP]) / 2

    def tip(self, index):
        return self.points[index]


class HandSet:
    """Keeps the same id for the same hand between frames (nearest palm) and works out pinches.

    Pinch uses hysteresis so a held pinch doesn't flicker: it starts when the thumb-index gap is
    below `pinch_on` palm sizes and ends when it goes above `pinch_off`.
    """

    def __init__(self, pinch_on=0.30, pinch_off=0.45, smoothing=0.3, lost_after=0.25):
        self.pinch_on, self.pinch_off = pinch_on, pinch_off
        self.smoothing = smoothing
        self.lost_after = lost_after
        self.tracks = {}                   # id -> Hand (also recently lost ones)
        self._ids = itertools.count()

    def update(self, detections, now):
        """detections: list of 21x2 arrays (screen pixels). Returns the hands visible now."""
        detections = [np.asarray(d, float) for d in detections]
        live = {i: h for i, h in self.tracks.items() if now - h.time <= self.lost_after}
        pairs = []
        for d_index, det in enumerate(detections):
            c = palm_center(det)
            for h_id, hand in live.items():
                dist = float(np.linalg.norm(palm_center(hand.points) - c))
                if dist <= 3.0 * max(hand.palm, palm_size(det)):
                    pairs.append((dist, d_index, h_id))
        pairs.sort()
        used_d, used_h, matched = set(), set(), {}
        for _, d_index, h_id in pairs:
            if d_index in used_d or h_id in used_h:
                continue
            used_d.add(d_index)
            used_h.add(h_id)
            matched[d_index] = h_id

        visible = []
        for d_index, det in enumerate(detections):
            h_id = matched.get(d_index)
            if h_id is None:
                hand = Hand(next(self._ids), det.copy(), now)
                self.tracks[hand.id] = hand
            else:
                hand = self.tracks[h_id]
                fresh_track = now - hand.time > 0.15        # was gone for a moment: don't pluck across the gap
                hand.prev = {} if fresh_track else {k: hand.points[k].copy() for k in PLUCK_TIPS}
                hand.prev_time = None if fresh_track else hand.time
                a = self.smoothing
                hand.points = a * hand.points + (1 - a) * det
                hand.time = now
                hand.seen_frames += 1
            gap = float(np.linalg.norm(hand.points[THUMB_TIP] - hand.points[INDEX_TIP]))
            hand.ratio = gap / hand.palm
            if hand.pinch and hand.ratio > self.pinch_off:
                hand.pinch = False
                hand.pinch_since = hand.pinch_origin = None
            elif not hand.pinch and hand.ratio < self.pinch_on and hand.seen_frames >= 2:
                hand.pinch = True
                hand.pinch_since, hand.pinch_origin = now, hand.pinch_point.copy()
            visible.append(hand)
        for h_id in [i for i, h in self.tracks.items() if now - h.time > self.lost_after]:
            del self.tracks[h_id]
        return visible


def tip_speed(hand, index, frame_width):
    """Fingertip speed in frame widths per second since the previous update (0 if unknown)."""
    if index not in hand.prev or hand.prev_time is None or hand.time <= hand.prev_time:
        return 0.0
    dist = float(np.linalg.norm(hand.points[index] - hand.prev[index]))
    return dist / (hand.time - hand.prev_time) / max(frame_width, 1)

