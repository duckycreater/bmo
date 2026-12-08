"""Cheap motion fallback for objects the local YOLO model does not know."""
from __future__ import annotations

import cv2
import numpy as np

from utils import WastePick


class MotionFallback:
    """Return the largest plausible moving object as an unclassified waste.

    Frames are reduced before background subtraction, keeping the fallback
    inexpensive on a Raspberry Pi. Very large changes are ignored because they
    normally mean camera movement, exposure changes, or a person blocking the
    entire view rather than a piece of waste entering a bin.
    """

    def __init__(
        self,
        min_area_ratio: float = 0.008,
        max_area_ratio: float = 0.72,
        warmup_frames: int = 20,
        process_every: int = 1,
    ) -> None:
        self._min_area_ratio = min_area_ratio
        self._max_area_ratio = max_area_ratio
        self._warmup_frames = max(1, warmup_frames)
        self._process_every = max(1, process_every)
        self._seen = 0
        self._counter = 0
        self._last: WastePick | None = None
        self._background = cv2.createBackgroundSubtractorMOG2(
            history=120,
            varThreshold=36,
            detectShadows=False,
        )
        self._kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))

    def detect(self, frame: np.ndarray) -> WastePick | None:
        if frame is None or frame.size == 0:
            return None
        self._counter += 1
        if self._counter % self._process_every:
            return self._last

        height, width = frame.shape[:2]
        # 224px is enough for coarse motion localization and materially cheaper
        # than processing the full 640px preview on a Pi 4.
        scale = min(1.0, 224.0 / max(1, width))
        small_w = max(1, int(round(width * scale)))
        small_h = max(1, int(round(height * scale)))
        small = cv2.resize(frame, (small_w, small_h), interpolation=cv2.INTER_AREA)
        mask = self._background.apply(small)
        self._seen += 1
        if self._seen <= self._warmup_frames:
            self._last = None
            return None

        _, mask = cv2.threshold(mask, 200, 255, cv2.THRESH_BINARY)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, self._kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, self._kernel, iterations=2)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            self._last = None
            return None

        contour = max(contours, key=cv2.contourArea)
        area_ratio = cv2.contourArea(contour) / float(small_w * small_h)
        if not self._min_area_ratio <= area_ratio <= self._max_area_ratio:
            self._last = None
            return None

        x, y, w, h = cv2.boundingRect(contour)
        # A moving/hand-held camera produces a foreground sheet covering most
        # of the image. That is camera motion, not an object. Reject boxes that
        # span too much of the frame or connect to multiple image borders.
        bbox_area_ratio = (w * h) / float(small_w * small_h)
        border_margin = max(2, int(round(min(small_w, small_h) * 0.02)))
        touched_edges = sum((
            x <= border_margin,
            y <= border_margin,
            x + w >= small_w - border_margin,
            y + h >= small_h - border_margin,
        ))
        # A real item held close to Camera Module 3 can occupy more than half
        # the view. Camera shake/exposure changes normally touch several frame
        # borders, so edge connectivity is the safer rejection signal.
        if bbox_area_ratio > 0.78 or touched_edges >= 2:
            self._last = None
            return None
        inv = 1.0 / scale
        bbox = (x * inv, y * inv, (x + w) * inv, (y + h) * inv)
        confidence = min(0.75, 0.35 + area_ratio * 2.0)
        self._last = WastePick("unclassified_object", confidence, bbox)
        return self._last
