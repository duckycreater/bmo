"""Local temporal proof linking the recognized object to one calibrated bin.

The verifier deliberately produces no semantic label. It starts from the box
already approved on the still image, stabilizes camera motion with affine
RANSAC, tracks local Shi-Tomasi points with LK, and gates measurements through
a constant-velocity Kalman filter. A disappearance is accepted only after a
tracked crossing into exactly one mouth and a return-observation window.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

import cv2
import numpy as np


@dataclass(frozen=True)
class DisposalDecision:
    status: str
    state: str
    image_side: Optional[str]
    confidence: float
    quality: float
    reason: str
    elapsed_seconds: float
    trajectory: tuple[tuple[float, float, float], ...]


class DisposalVerifier:
    TERMINAL = {"CONFIRMED", "WITHDRAWN", "UNCERTAIN", "TIMEOUT"}

    def __init__(self, timeout_seconds: float = 45.0, return_window: float = 0.85):
        self.timeout_seconds = max(5.0, float(timeout_seconds))
        self.return_window = max(0.4, float(return_window))
        self.reset()

    def reset(self) -> None:
        self.state = "IDLE"
        self.started_at = 0.0
        self.last_at = 0.0
        self.prev_gray: Optional[np.ndarray] = None
        self.points: Optional[np.ndarray] = None
        self.background_points: Optional[np.ndarray] = None
        self.bbox = np.zeros(4, np.float32)
        self.polygons: dict[str, np.ndarray] = {}
        self.trajectory: list[tuple[float, float, float]] = []
        self.crossed_side: Optional[str] = None
        self.crossed_at = 0.0
        self.inside_frames = 0
        self.lost_frames = 0
        self.good_frames = 0
        self.bad_frames = 0
        self.initial_distance = 1.0
        self.best_distance = 1.0
        self._kalman = self._new_kalman()

    def start(
        self,
        frame: np.ndarray,
        bbox_normalized: tuple[float, float, float, float],
        image_polygons: dict[str, list[tuple[float, float]]],
        now: float,
    ) -> bool:
        self.reset()
        height, width = frame.shape[:2]
        x1, y1, x2, y2 = bbox_normalized
        self.bbox = np.array([x1 * width, y1 * height, x2 * width, y2 * height], np.float32)
        self.bbox = self._clip_bbox(self.bbox, width, height)
        if (self.bbox[2] - self.bbox[0]) < 12 or (self.bbox[3] - self.bbox[1]) < 12:
            return False
        self.polygons = {
            side: np.asarray([(x * width, y * height) for x, y in polygon], np.float32)
            for side, polygon in image_polygons.items()
        }
        if len(self.polygons) != 2:
            return False
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        self.points = self._features(gray, self.bbox)
        if self.points is None or len(self.points) < 6:
            return False
        self.background_points = self._background_features(gray, self.bbox)
        center = self._center(self.bbox)
        self._kalman.statePost = np.array([[center[0]], [center[1]], [0.0], [0.0]], np.float32)
        self.prev_gray = gray
        self.started_at = self.last_at = float(now)
        self.initial_distance = self.best_distance = self._mouth_distance(center, width, height)
        self.trajectory.append((float(now), center[0] / width, center[1] / height))
        self.state = "HELD"
        return True

    def observe(self, frame: np.ndarray, now: float) -> DisposalDecision:
        if self.state == "IDLE":
            return self._decision("UNCERTAIN", None, "Tracker chưa được khởi tạo", now)
        if self.state in self.TERMINAL:
            return self._decision(self.state, self.crossed_side, "Phiên đã kết thúc", now)
        elapsed = float(now) - self.started_at
        if elapsed > self.timeout_seconds:
            self.state = "TIMEOUT"
            return self._decision("TIMEOUT", self.crossed_side, "Quá 45 giây chưa xác nhận", now)

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        height, width = gray.shape
        dt = max(1 / 120.0, min(0.25, float(now) - self.last_at))
        self.last_at = float(now)
        self._kalman.transitionMatrix = np.array(
            [[1, 0, dt, 0], [0, 1, 0, dt], [0, 0, 1, 0], [0, 0, 0, 1]], np.float32
        )
        camera_matrix, camera_quality = self._background_motion(gray)
        if camera_matrix is not None:
            self.polygons = {
                side: cv2.transform(polygon.reshape(1, -1, 2), camera_matrix).reshape(-1, 2)
                for side, polygon in self.polygons.items()
            }
            old_center = self._center(self.bbox)
            moved_center = cv2.transform(old_center.reshape(1, 1, 2), camera_matrix).reshape(2)
            camera_delta = moved_center - old_center
            self.bbox[[0, 2]] += camera_delta[0]
            self.bbox[[1, 3]] += camera_delta[1]
            self._kalman.statePost[0, 0] += camera_delta[0]
            self._kalman.statePost[1, 0] += camera_delta[1]
        elif self.background_points is not None and len(self.background_points) >= 10:
            self.bad_frames += 1
        predicted = self._kalman.predict().reshape(-1)
        measurement = self._track_measurement(gray, width, height)

        if measurement is None:
            self.lost_frames += 1
            self.bad_frames += 1
            if self.state == "CROSSING":
                self.state = "WAIT_RETURN"
                self.crossed_at = float(now)
            elif self.state == "WAIT_RETURN" and float(now) - self.crossed_at >= self.return_window:
                self.state = "CONFIRMED"
                return self._decision("CONFIRMED", self.crossed_side, "Vật đã qua miệng thùng và không đi ngược ra", now)
            elif self.crossed_side is None and self.lost_frames > 8:
                self.state = "UNCERTAIN"
                return self._decision("UNCERTAIN", None, "Mất vật trước khi cắt miệng thùng", now)
            self.prev_gray = gray
            return self._decision("TRACKING", self.crossed_side, "Đang xử lý che khuất", now)

        measured_center, flow_quality = measurement
        innovation = measured_center - predicted[:2]
        covariance = self._kalman.errorCovPre[:2, :2] + self._kalman.measurementNoiseCov
        try:
            mahalanobis = float(innovation.T @ np.linalg.pinv(covariance) @ innovation)
        except np.linalg.LinAlgError:
            mahalanobis = float("inf")
        max_jump = max(width, height) * 0.24
        if mahalanobis > 25.0 or float(np.linalg.norm(innovation)) > max_jump:
            self.bad_frames += 1
            self.prev_gray = gray
            return self._decision("TRACKING", self.crossed_side, "Đã loại bước nhảy sang vật khác", now)

        corrected = self._kalman.correct(measured_center.reshape(2, 1).astype(np.float32)).reshape(-1)
        old_center = self._center(self.bbox)
        delta = corrected[:2] - old_center
        self.bbox[[0, 2]] += delta[0]
        self.bbox[[1, 3]] += delta[1]
        self.bbox = self._clip_bbox(self.bbox, width, height)
        center = self._center(self.bbox)
        self.trajectory.append((float(now), center[0] / width, center[1] / height))
        self.trajectory = self.trajectory[-240:]
        self.good_frames += 1
        self.lost_frames = 0
        distance = self._mouth_distance(center, width, height)
        self.best_distance = min(self.best_distance, distance)
        sides = self._inside_sides(self._entry_point(), width, height)

        if len(sides) > 1:
            self.state = "UNCERTAIN"
            self.prev_gray = gray
            return self._decision("UNCERTAIN", None, "Hai vùng thùng cùng nhận một quỹ đạo", now)
        if not sides:
            if self.crossed_side is not None:
                self.state = "WITHDRAWN"
                self.prev_gray = gray
                return self._decision("WITHDRAWN", self.crossed_side, "Vật đã đi ngược ra khỏi miệng thùng", now)
            progress = self.initial_distance - distance
            velocity = corrected[3]
            if progress > 0.025 or velocity > height * 0.015:
                self.state = "APPROACH"
            self.inside_frames = 0
        else:
            side = sides[0]
            if self.crossed_side is None:
                if self.state not in {"APPROACH", "HELD"} or self.good_frames < 3:
                    self.state = "UNCERTAIN"
                    self.prev_gray = gray
                    return self._decision("UNCERTAIN", side, "Vật xuất hiện trong thùng nhưng thiếu quỹ đạo đi vào", now)
                self.crossed_side = side
                self.crossed_at = float(now)
                self.inside_frames = 1
                self.state = "CROSSING"
            elif side == self.crossed_side:
                self.inside_frames += 1
                self.state = "CROSSING" if self.inside_frames < 3 else "WAIT_RETURN"
                if self.state == "WAIT_RETURN" and float(now) - self.crossed_at >= self.return_window:
                    self.state = "CONFIRMED"
                    self.prev_gray = gray
                    return self._decision("CONFIRMED", side, "Đã theo dõi vật đi vào và ở lại", now)
            else:
                self.state = "UNCERTAIN"
                self.prev_gray = gray
                return self._decision("UNCERTAIN", None, "Quỹ đạo nhảy giữa hai thùng", now)

        if self.state == "WAIT_RETURN" and float(now) - self.crossed_at >= self.return_window:
            self.state = "CONFIRMED"
            self.prev_gray = gray
            return self._decision("CONFIRMED", self.crossed_side, "Đã qua cửa sổ kiểm tra vật bật ngược", now)
        self.prev_gray = gray
        return self._decision(
            "TRACKING", self.crossed_side,
            f"{self.state} • LK {flow_quality:.0%} • RANSAC {camera_quality:.0%}", now,
        )

    def _track_measurement(self, gray: np.ndarray, width: int, height: int):
        if self.prev_gray is None or self.points is None or len(self.points) < 4:
            return None
        next_points, status, error = cv2.calcOpticalFlowPyrLK(
            self.prev_gray, gray, self.points, None,
            winSize=(25, 25), maxLevel=3,
            criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 24, 0.01),
        )
        if next_points is None or status is None:
            self.points = None
            return None
        good_old = self.points[status.ravel() == 1].reshape(-1, 2)
        good_new = next_points[status.ravel() == 1].reshape(-1, 2)
        if len(good_new) < 4:
            self.points = None
            return None
        finite = np.isfinite(good_new).all(axis=1)
        if error is not None:
            finite &= error.ravel()[status.ravel() == 1] < 35.0
        good_old, good_new = good_old[finite], good_new[finite]
        if len(good_new) < 4:
            self.points = None
            return None
        flows = good_new - good_old
        median = np.median(flows, axis=0)
        residual = np.linalg.norm(flows - median, axis=1)
        mad = np.median(np.abs(residual - np.median(residual))) + 1e-3
        keep = residual <= np.median(residual) + 3.5 * mad
        good_new = good_new[keep]
        if len(good_new) < 4:
            self.points = None
            return None
        self.points = good_new.reshape(-1, 1, 2).astype(np.float32)
        quality = min(1.0, len(good_new) / 18.0)
        return np.median(good_new, axis=0).astype(np.float32), quality

    def _features(self, gray: np.ndarray, bbox: np.ndarray):
        mask = np.zeros_like(gray)
        x1, y1, x2, y2 = bbox.astype(int)
        cv2.rectangle(mask, (x1, y1), (x2, y2), 255, -1)
        return cv2.goodFeaturesToTrack(gray, mask=mask, maxCorners=60, qualityLevel=0.015, minDistance=5, blockSize=5)

    def _background_features(self, gray: np.ndarray, bbox: np.ndarray):
        mask = np.full_like(gray, 255)
        x1, y1, x2, y2 = bbox.astype(int)
        pad = 12
        cv2.rectangle(mask, (max(0, x1 - pad), max(0, y1 - pad)), (x2 + pad, y2 + pad), 0, -1)
        for polygon in self.polygons.values():
            cv2.fillConvexPoly(mask, polygon.astype(np.int32), 0)
        return cv2.goodFeaturesToTrack(gray, mask=mask, maxCorners=180, qualityLevel=0.012, minDistance=9, blockSize=5)

    def _background_motion(self, gray: np.ndarray):
        if self.prev_gray is None or self.background_points is None or len(self.background_points) < 10:
            return None, 0.0
        new, status, _error = cv2.calcOpticalFlowPyrLK(
            self.prev_gray, gray, self.background_points, None,
            winSize=(23, 23), maxLevel=3,
            criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 24, 0.01),
        )
        if new is None or status is None:
            self.background_points = None
            return None, 0.0
        old_good = self.background_points[status.ravel() == 1].reshape(-1, 2)
        new_good = new[status.ravel() == 1].reshape(-1, 2)
        if len(new_good) < 10:
            self.background_points = None
            return None, 0.0
        matrix, inliers = cv2.estimateAffinePartial2D(
            old_good, new_good, method=cv2.RANSAC, ransacReprojThreshold=2.5,
            maxIters=1500, confidence=0.995, refineIters=10,
        )
        self.background_points = new_good.reshape(-1, 1, 2).astype(np.float32)
        if matrix is None or inliers is None:
            return None, 0.0
        ratio = float(inliers.ravel().mean())
        a, b = float(matrix[0, 0]), float(matrix[0, 1])
        scale = math.sqrt(a * a + b * b)
        angle = abs(math.degrees(math.atan2(b, a)))
        if ratio < 0.45 or not 0.94 <= scale <= 1.06 or angle > 5.0:
            return None, ratio
        return matrix.astype(np.float32), ratio

    def _inside_sides(self, point: tuple[float, float], width: int, height: int) -> list[str]:
        return [
            side for side, polygon in self.polygons.items()
            if cv2.pointPolygonTest(polygon, point, False) >= 0
        ]

    def _mouth_distance(self, center: np.ndarray, width: int, height: int) -> float:
        return min(
            float(np.linalg.norm(center - polygon.mean(axis=0))) / max(width, height)
            for polygon in self.polygons.values()
        )

    def _entry_point(self) -> tuple[float, float]:
        return (float((self.bbox[0] + self.bbox[2]) / 2), float(0.2 * self.bbox[1] + 0.8 * self.bbox[3]))

    def _decision(self, status: str, side: Optional[str], reason: str, now: float) -> DisposalDecision:
        total = self.good_frames + self.bad_frames
        quality = self.good_frames / max(1, total)
        confidence = float(np.clip(0.45 * quality + 0.35 * min(1.0, self.good_frames / 12) + 0.20 * (side is not None), 0, 1))
        return DisposalDecision(
            status=status,
            state=self.state,
            image_side=side,
            confidence=confidence,
            quality=quality,
            reason=reason,
            elapsed_seconds=max(0.0, float(now) - self.started_at),
            trajectory=tuple(self.trajectory),
        )

    @staticmethod
    def _center(bbox: np.ndarray) -> np.ndarray:
        return np.array([(bbox[0] + bbox[2]) / 2, (bbox[1] + bbox[3]) / 2], np.float32)

    @staticmethod
    def _clip_bbox(bbox: np.ndarray, width: int, height: int) -> np.ndarray:
        result = bbox.astype(np.float32).copy()
        result[[0, 2]] = np.clip(result[[0, 2]], 0, max(1, width - 1))
        result[[1, 3]] = np.clip(result[[1, 3]], 0, max(1, height - 1))
        return result

    @staticmethod
    def _new_kalman():
        kalman = cv2.KalmanFilter(4, 2)
        kalman.measurementMatrix = np.array([[1, 0, 0, 0], [0, 1, 0, 0]], np.float32)
        kalman.processNoiseCov = np.diag([1.0, 1.0, 18.0, 18.0]).astype(np.float32)
        kalman.measurementNoiseCov = np.eye(2, dtype=np.float32) * 9.0
        kalman.errorCovPost = np.eye(4, dtype=np.float32) * 25.0
        return kalman
