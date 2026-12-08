"""Fast, local detection of two open bin mouths.

The normal COCO YOLO vocabulary has no reliable ``trash-bin mouth`` class and
the temporary bins used by the demo are plain cardboard boxes.  This locator
therefore uses the visual property that is actually stable in this setup: an
open mouth is a large, dark, roughly rectangular region.  A candidate must be
seen in several consecutive frames before it is allowed to calibrate scoring.

The detector is deliberately local (OpenCV only).  It runs while the kiosk is
uncalibrated and stops as soon as the two mouths have been locked.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import cv2
import numpy as np


@dataclass
class _Candidate:
    polygon: np.ndarray
    centre: np.ndarray
    area: float
    score: float


class AutoBinLocator:
    """Locate and temporally verify two horizontally separated bin mouths."""

    def __init__(self, stable_frames: int = 4, max_jitter: float = 0.12) -> None:
        self.stable_frames = max(2, stable_frames)
        self.max_jitter = max(0.03, max_jitter)
        self._last_pair: Optional[tuple[np.ndarray, np.ndarray]] = None
        self._history: list[tuple[np.ndarray, np.ndarray]] = []

    def reset(self) -> None:
        self._last_pair = None
        self._history.clear()

    def observe(self, frame: np.ndarray) -> Optional[dict[str, list[tuple[float, float]]]]:
        """Return normalized image-left/right polygons after stable verification."""
        pair = self.locate(frame)
        if pair is None:
            self.reset()
            return None

        height, width = frame.shape[:2]
        diagonal = max(1.0, float(np.hypot(width, height)))
        if self._last_pair is not None:
            movement = max(
                float(np.linalg.norm(_centre(pair[index]) - _centre(self._last_pair[index])))
                for index in (0, 1)
            ) / diagonal
            if movement > self.max_jitter:
                self._history.clear()

        self._last_pair = pair
        self._history.append(pair)
        if len(self._history) > self.stable_frames:
            self._history.pop(0)
        if len(self._history) < self.stable_frames:
            return None

        left = np.mean([item[0] for item in self._history], axis=0)
        right = np.mean([item[1] for item in self._history], axis=0)
        return {
            "image_left": _normalize_polygon(left, width, height),
            "image_right": _normalize_polygon(right, width, height),
        }

    def locate(self, frame: np.ndarray) -> Optional[tuple[np.ndarray, np.ndarray]]:
        """Find the best unverified left/right pair in one frame."""
        if frame is None or frame.size == 0:
            return None
        height, width = frame.shape[:2]
        if width < 160 or height < 120:
            return None

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        # Blank/dark frames and a camera covered by a hand must never calibrate.
        if float(gray.mean()) < 35.0 or float(gray.std()) < 18.0:
            return None

        # The final demo bins are strongly coloured yellow/cyan pedal bins.
        # Their open mouths are bright ellipses rather than dark rectangles,
        # so locate the two coloured bodies first and infer each top opening.
        coloured = _locate_coloured_bin_mouths(frame)
        if coloured is not None:
            return coloured

        blur = cv2.GaussianBlur(gray, (9, 9), 0)
        threshold = int(np.clip(np.percentile(blur, 38), 38, 145))
        dark = cv2.threshold(blur, threshold, 255, cv2.THRESH_BINARY_INV)[1]
        adaptive = cv2.adaptiveThreshold(
            blur, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY_INV, 61, 7,
        )
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (9, 9))
        dark = cv2.morphologyEx(dark, cv2.MORPH_CLOSE, kernel, iterations=2)
        adaptive = cv2.morphologyEx(adaptive, cv2.MORPH_CLOSE, kernel, iterations=2)

        edges = cv2.Canny(blur, 35, 110)
        edges = cv2.dilate(edges, np.ones((5, 5), np.uint8), iterations=2)
        edges = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel, iterations=2)

        candidates: list[_Candidate] = []
        for mask, source_weight in ((dark, 1.0), (adaptive, 0.75), (edges, 0.55)):
            contours, _ = cv2.findContours(mask, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
            for contour in contours:
                candidate = self._candidate(contour, gray, source_weight)
                if candidate is not None:
                    candidates.append(candidate)

        candidates = _deduplicate(candidates, width, height)
        best: Optional[tuple[_Candidate, _Candidate]] = None
        best_score = float("-inf")
        frame_area = float(width * height)
        for first_index, first in enumerate(candidates):
            for second in candidates[first_index + 1:]:
                left, right = sorted((first, second), key=lambda item: item.centre[0])
                separation = float(right.centre[0] - left.centre[0]) / width
                alignment = abs(float(right.centre[1] - left.centre[1])) / height
                area_ratio = max(left.area, right.area) / max(1.0, min(left.area, right.area))
                if separation < 0.22 or alignment > 0.28 or area_ratio > 3.2:
                    continue
                if _polygon_iou(left.polygon, right.polygon) > 0.08:
                    continue
                pair_score = (
                    left.score + right.score
                    + separation * 1.2
                    - alignment * 0.8
                    + min(left.area + right.area, frame_area * 0.55) / frame_area
                )
                if pair_score > best_score:
                    best, best_score = (left, right), pair_score

        if best is None:
            return None
        return _ordered_polygon(best[0].polygon), _ordered_polygon(best[1].polygon)

    @staticmethod
    def _candidate(contour: np.ndarray, gray: np.ndarray, source_weight: float) -> Optional[_Candidate]:
        height, width = gray.shape[:2]
        frame_area = float(width * height)
        contour_area = float(cv2.contourArea(contour))
        if contour_area < frame_area * 0.018:
            return None

        rect = cv2.minAreaRect(contour)
        (cx, cy), (rw, rh), _ = rect
        short, long = sorted((float(rw), float(rh)))
        rect_area = short * long
        if short < min(width, height) * 0.10 or rect_area <= 0:
            return None
        area_ratio = rect_area / frame_area
        aspect = long / max(1.0, short)
        if not 0.025 <= area_ratio <= 0.42 or aspect > 4.8:
            return None
        if not width * 0.06 <= cx <= width * 0.94:
            return None
        # The camera is aimed down at the two mouths; both must occupy the
        # lower two-thirds.  This rejects common false pairs such as phone
        # lenses, glasses, eyes and ceiling/furniture edges near the top.
        if not height * 0.34 <= cy <= height * 0.94:
            return None

        fill = contour_area / rect_area
        if fill < 0.28:
            return None

        approx = cv2.approxPolyDP(contour, 0.035 * cv2.arcLength(contour, True), True)
        if len(approx) == 4 and cv2.isContourConvex(approx):
            polygon = approx.reshape(4, 2).astype(np.float32)
        else:
            polygon = cv2.boxPoints(rect).astype(np.float32)

        polygon[:, 0] = np.clip(polygon[:, 0], 0, width - 1)
        polygon[:, 1] = np.clip(polygon[:, 1], 0, height - 1)
        if float(polygon[:, 1].max()) < height * 0.46:
            return None
        mask = np.zeros_like(gray)
        cv2.fillPoly(mask, [polygon.astype(np.int32)], 255)
        inside = gray[mask > 0]
        if inside.size == 0:
            return None
        darkness = 1.0 - float(inside.mean()) / 255.0
        # Open cardboard/plastic bins have a visibly darker interior.  Edge
        # candidates get a little more tolerance because their mask is a rim.
        if darkness < (0.28 if source_weight < 0.7 else 0.34):
            return None

        # Pull the zone slightly inside the rim: scoring should occur only
        # after an object crosses the mouth, not while it touches an outer flap.
        centre = polygon.mean(axis=0)
        polygon = centre + (polygon - centre) * 0.84
        score = source_weight + darkness * 1.2 + min(area_ratio, 0.22) * 2.0 + fill * 0.25
        return _Candidate(polygon, centre, rect_area, score)


def _centre(polygon: np.ndarray) -> np.ndarray:
    return np.asarray(polygon, dtype=np.float32).mean(axis=0)


def _ordered_polygon(polygon: np.ndarray) -> np.ndarray:
    poly = np.asarray(polygon, dtype=np.float32)
    centre = poly.mean(axis=0)
    angles = np.arctan2(poly[:, 1] - centre[1], poly[:, 0] - centre[0])
    return poly[np.argsort(angles)]


def _normalize_polygon(polygon: np.ndarray, width: int, height: int) -> list[tuple[float, float]]:
    ordered = _ordered_polygon(polygon)
    return [
        (
            float(np.clip(point[0] / max(1, width), 0.0, 1.0)),
            float(np.clip(point[1] / max(1, height), 0.0, 1.0)),
        )
        for point in ordered
    ]


def _deduplicate(candidates: list[_Candidate], width: int, height: int) -> list[_Candidate]:
    kept: list[_Candidate] = []
    diagonal = max(1.0, float(np.hypot(width, height)))
    for item in sorted(candidates, key=lambda candidate: candidate.score, reverse=True):
        if any(
            float(np.linalg.norm(item.centre - other.centre)) / diagonal < 0.08
            and max(item.area, other.area) / max(1.0, min(item.area, other.area)) < 2.0
            for other in kept
        ):
            continue
        kept.append(item)
    return kept[:16]


def _polygon_iou(first: np.ndarray, second: np.ndarray) -> float:
    first = cv2.convexHull(first.astype(np.float32))
    second = cv2.convexHull(second.astype(np.float32))
    area_first = abs(float(cv2.contourArea(first)))
    area_second = abs(float(cv2.contourArea(second)))
    if area_first <= 0 or area_second <= 0:
        return 0.0
    try:
        intersection, _ = cv2.intersectConvexConvex(first, second)
    except cv2.error:
        return 0.0
    return float(intersection) / max(1.0, area_first + area_second - float(intersection))


def _locate_coloured_bin_mouths(
    frame: np.ndarray,
) -> Optional[tuple[np.ndarray, np.ndarray]]:
    """Find two large saturated bin bodies and return their mouth ellipses."""
    height, width = frame.shape[:2]
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
    # Separate hue bands prevent the blue-grey curtain from merging into the
    # cyan bin. Thresholds are intentionally broad enough for indoor exposure.
    raw_masks = [
        cv2.inRange(hsv, np.array((20, 65, 40)), np.array((70, 255, 255))),
        cv2.inRange(hsv, np.array((80, 120, 50)), np.array((120, 255, 255))),
    ]
    bodies: list[tuple[float, np.ndarray]] = []
    frame_area = float(width * height)
    for mask in raw_masks:
        mask[: int(height * 0.16), :] = 0
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=3)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for contour in contours:
            area = float(cv2.contourArea(contour))
            if area < frame_area * 0.025:
                continue
            x, y, w, h = cv2.boundingRect(contour)
            if w < width * 0.16 or h < height * 0.20:
                continue
            if w > width * 0.58 or h > height * 0.82:
                continue
            if y + h < height * 0.55:
                continue

            component = np.zeros((h, w), dtype=np.uint8)
            shifted = contour - np.array([[[x, y]]], dtype=contour.dtype)
            cv2.drawContours(component, [shifted], -1, 255, -1)
            row_widths = np.count_nonzero(component, axis=1)
            strong_rows = np.flatnonzero(row_widths >= max(8, int(w * 0.30)))
            if len(strong_rows) < max(12, int(h * 0.20)):
                continue
            body_top = y + int(strong_rows[0])
            body_bottom = y + int(strong_rows[-1])
            body_height = max(20.0, float(body_bottom - body_top))

            # Use the strong-colour contour's horizontal extent. The mouth is
            # the upper ~45% of the body and is represented by a 12-point ellipse.
            centre_x = x + w * 0.5
            centre_y = body_top + body_height * 0.22
            radius_x = w * 0.48
            radius_y = body_height * 0.24
            angles = np.linspace(0.0, 2.0 * np.pi, 12, endpoint=False)
            polygon = np.column_stack(
                (centre_x + radius_x * np.cos(angles),
                 centre_y + radius_y * np.sin(angles))
            ).astype(np.float32)
            polygon[:, 0] = np.clip(polygon[:, 0], 0, width - 1)
            polygon[:, 1] = np.clip(polygon[:, 1], 0, height - 1)
            # Area dominates; lower/stronger components are preferred over small
            # saturated objects a student may hold.
            score = area / frame_area + body_bottom / height * 0.08
            bodies.append((score, polygon))

    if len(bodies) < 2:
        return None
    candidates = sorted(bodies, key=lambda item: item[0], reverse=True)[:8]
    best = None
    best_score = float("-inf")
    for index, first in enumerate(candidates):
        for second in candidates[index + 1:]:
            left, right = sorted((first, second), key=lambda item: _centre(item[1])[0])
            left_centre, right_centre = _centre(left[1]), _centre(right[1])
            separation = float(right_centre[0] - left_centre[0]) / width
            alignment = abs(float(right_centre[1] - left_centre[1])) / height
            if separation < 0.22 or alignment > 0.24:
                continue
            pair_score = left[0] + right[0] + separation * 0.15 - alignment * 0.12
            if pair_score > best_score:
                best = (left[1], right[1])
                best_score = pair_score
    if best is None:
        return None
    return _ordered_polygon(best[0]), _ordered_polygon(best[1])
