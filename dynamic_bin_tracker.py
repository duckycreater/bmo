"""Automatic two-bin tracking for a moving hand-held camera.

Fresh geometric detections correct drift whenever both open mouths are clear.
Between detections, a RANSAC camera-motion transform moves the polygons with
the scene.  No saved coordinates or touch calibration are used.
"""
from __future__ import annotations

from typing import Optional

import cv2
import numpy as np

from auto_bin_locator import AutoBinLocator


class DynamicBinTracker:
    def __init__(
        self, confirm_frames: int = 2, max_lost_frames: int = 8,
        locate_every_frames: int = 3,
    ) -> None:
        self.locator = AutoBinLocator(stable_frames=2)
        self.confirm_frames = max(2, confirm_frames)
        self.max_lost_frames = max(2, max_lost_frames)
        self.locate_every_frames = max(1, locate_every_frames)
        self._polygons: Optional[tuple[np.ndarray, np.ndarray]] = None
        self._previous_gray: Optional[np.ndarray] = None
        self._hits = 0
        self._lost = 0
        self._frame_index = 0

    @property
    def ready(self) -> bool:
        return (
            self._polygons is not None
            and self._hits >= self.confirm_frames
            and self._lost <= self.max_lost_frames
        )

    @property
    def state(self) -> str:
        if self.ready and self._lost == 0:
            return "locked"
        if self.ready:
            return "flow"
        return "searching"

    def reset(self) -> None:
        self._polygons = None
        self._previous_gray = None
        self._hits = 0
        self._lost = 0
        self._frame_index = 0

    def seed(self, located: dict, frame: np.ndarray) -> bool:
        """Seed local tracking from cloud-verified normalized polygons."""
        if frame is None or frame.size == 0:
            return False
        height, width = frame.shape[:2]
        polygons = []
        for key in ("image_left", "image_right"):
            points = located.get(key)
            if not isinstance(points, list) or len(points) < 4:
                return False
            try:
                polygon = np.array(
                    [[float(x) * width, float(y) * height] for x, y in points],
                    dtype=np.float32,
                )
            except (TypeError, ValueError):
                return False
            if not np.isfinite(polygon).all() or abs(cv2.contourArea(polygon)) < width * height * 0.002:
                return False
            polygons.append(polygon)
        if float(polygons[0][:, 0].mean()) >= float(polygons[1][:, 0].mean()):
            return False
        self._polygons = (polygons[0], polygons[1])
        self._previous_gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        self._hits = self.confirm_frames
        self._lost = 0
        self._frame_index = 0
        return True

    def update(self, frame: np.ndarray) -> Optional[dict[str, list[tuple[float, float]]]]:
        if frame is None or frame.size == 0:
            self.reset()
            return None
        height, width = frame.shape[:2]
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        predicted = self._predict_with_camera_motion(gray, width, height)
        self._frame_index += 1
        should_locate = (
            self._polygons is None
            or not self.ready
            or self._frame_index % self.locate_every_frames == 0
        )
        detected = self.locator.locate(frame) if should_locate else None

        if detected is not None:
            detected = tuple(poly.astype(np.float32) for poly in detected)
            reference = predicted if predicted is not None else self._polygons
            if reference is None:
                self._polygons = detected
                self._hits = 1
            elif _pairs_agree(reference, detected, width, height):
                # Detection is the authority; optical flow only removes
                # between-frame jitter and bridges short occlusions.
                self._polygons = tuple(
                    old * 0.25 + fresh * 0.75
                    for old, fresh in zip(reference, detected)
                )
                self._hits = min(self.confirm_frames + 3, self._hits + 1)
            else:
                # An abrupt camera move or a different pair must be confirmed
                # twice before it is permitted to score.
                self._polygons = detected
                self._hits = 1
            self._lost = 0
        elif predicted is not None and self._polygons is not None:
            self._polygons = predicted
            # Optical flow between scheduled geometric refreshes is expected,
            # not a lost observation. Only count it as lost on a frame where a
            # fresh locator attempt also failed.
            if should_locate:
                self._lost += 1
        else:
            self._lost += 1

        self._previous_gray = gray
        if self._lost > self.max_lost_frames:
            self._polygons = None
            self._hits = 0
            return None
        if not self.ready or self._polygons is None:
            return None
        return {
            "image_left": _normalize(self._polygons[0], width, height),
            "image_right": _normalize(self._polygons[1], width, height),
        }

    def _predict_with_camera_motion(
        self, gray: np.ndarray, width: int, height: int
    ) -> Optional[tuple[np.ndarray, np.ndarray]]:
        if self._previous_gray is None or self._polygons is None:
            return None
        if self._previous_gray.shape != gray.shape:
            old_height, old_width = self._previous_gray.shape[:2]
            scale_x = width / max(1.0, float(old_width))
            scale_y = height / max(1.0, float(old_height))
            self._polygons = tuple(
                polygon * np.array([scale_x, scale_y], dtype=np.float32)
                for polygon in self._polygons
            )
            self._previous_gray = cv2.resize(
                self._previous_gray, (width, height), interpolation=cv2.INTER_AREA
            )
        points = cv2.goodFeaturesToTrack(
            self._previous_gray,
            maxCorners=160,
            qualityLevel=0.012,
            minDistance=7,
            blockSize=7,
        )
        if points is None or len(points) < 10:
            return None
        moved, status, _ = cv2.calcOpticalFlowPyrLK(
            self._previous_gray,
            gray,
            points,
            None,
            winSize=(21, 21),
            maxLevel=3,
            criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 24, 0.01),
        )
        if moved is None or status is None:
            return None
        valid = status.reshape(-1).astype(bool)
        old = points.reshape(-1, 2)[valid]
        new = moved.reshape(-1, 2)[valid]
        if len(old) < 10:
            return None
        matrix, inliers = cv2.estimateAffinePartial2D(
            old, new, method=cv2.RANSAC, ransacReprojThreshold=3.5
        )
        if matrix is None or inliers is None or int(inliers.sum()) < 7:
            return None
        scale = float(np.hypot(matrix[0, 0], matrix[0, 1]))
        translation = float(np.hypot(matrix[0, 2], matrix[1, 2]))
        if not 0.72 <= scale <= 1.38:
            return None
        if translation > float(np.hypot(width, height)) * 0.42:
            return None

        transformed: list[np.ndarray] = []
        for polygon in self._polygons:
            homogeneous = np.hstack(
                (polygon.astype(np.float32), np.ones((len(polygon), 1), np.float32))
            )
            result = homogeneous @ matrix.T
            if (
                result[:, 0].max() < 0
                or result[:, 1].max() < 0
                or result[:, 0].min() >= width
                or result[:, 1].min() >= height
            ):
                return None
            result[:, 0] = np.clip(result[:, 0], 0, width - 1)
            result[:, 1] = np.clip(result[:, 1], 0, height - 1)
            transformed.append(result.astype(np.float32))
        return transformed[0], transformed[1]


def _pairs_agree(first, second, width: int, height: int) -> bool:
    diagonal = max(1.0, float(np.hypot(width, height)))
    for old, new in zip(first, second):
        if np.asarray(old).shape != np.asarray(new).shape:
            return False
        old_centre = np.asarray(old).mean(axis=0)
        new_centre = np.asarray(new).mean(axis=0)
        if float(np.linalg.norm(old_centre - new_centre)) / diagonal > 0.24:
            return False
        old_area = abs(float(cv2.contourArea(np.asarray(old, np.float32))))
        new_area = abs(float(cv2.contourArea(np.asarray(new, np.float32))))
        if max(old_area, new_area) / max(1.0, min(old_area, new_area)) > 3.2:
            return False
    return True


def _normalize(polygon: np.ndarray, width: int, height: int):
    centre = polygon.mean(axis=0)
    angles = np.arctan2(polygon[:, 1] - centre[1], polygon[:, 0] - centre[0])
    ordered = polygon[np.argsort(angles)]
    return [
        (
            float(np.clip(point[0] / max(1, width), 0.0, 1.0)),
            float(np.clip(point[1] / max(1, height), 0.0, 1.0)),
        )
        for point in ordered
    ]
