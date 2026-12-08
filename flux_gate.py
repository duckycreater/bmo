"""Retention-aware visual flux through two automatically tracked bin mouths."""
from __future__ import annotations

import time
from dataclasses import asdict, dataclass
from typing import Mapping, Optional

import cv2
import numpy as np

from bin_zones import BinZones, STUDENT_LEFT, STUDENT_RIGHT
from camera import FramePacket
from utils import order_points
from vision_calibration import VisionCalibration


@dataclass(frozen=True)
class FluxMetrics:
    inflow: float = 0.0
    outflow: float = 0.0
    net_flux: float = 0.0
    downstream: float = 0.0
    motion_density: float = 0.0


@dataclass(frozen=True)
class FluxDecision:
    status: str
    side: Optional[str]
    confidence: float
    quality: float
    peak_timestamp: Optional[int]
    inflow: float
    outflow: float
    net_flux: float
    reason: str = ""

    def as_dict(self) -> dict:
        return asdict(self)


class VisualFluxGate:
    """Measure signed motion flux and prove that an item remains in a bin.

    Full-frame camera motion is estimated only from the background outside the
    two bin polygons. Previous luminance is warped into the current coordinate
    system, so hand-held camera translation does not become a disposal event.
    Each mouth is then rectified to 256x128 before DIS optical flow and a
    signed boundary integral are evaluated.
    """

    RECTIFIED_SIZE = (256, 128)
    TERMINAL = {"RETAINED", "REJECTED", "UNCERTAIN"}

    def __init__(self, calibration: VisionCalibration) -> None:
        self.calibration = calibration
        self.t = calibration.flux
        self._previous_gray: Optional[np.ndarray] = None
        self._state = "IDLE"
        self._side: Optional[str] = None
        self._started = 0.0
        self._peak_timestamp: Optional[int] = None
        self._peak_inflow = 0.0
        self._inflow = 0.0
        self._outflow = 0.0
        self._max_downstream = 0.0
        self._quiet = 0
        self._bad_quality = 0
        self._cooldown_until = 0.0
        self._dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_ULTRAFAST)
        self._dis.setFinestScale(2)
        self._dis.setGradientDescentIterations(8)

    @property
    def state(self) -> str:
        return self._state

    @property
    def active(self) -> bool:
        return self._state in {"INFLOW", "WAIT_RETURN"}

    def reset(self, keep_previous: bool = False) -> None:
        if not keep_previous:
            self._previous_gray = None
        self._state = "IDLE"
        self._side = None
        self._started = 0.0
        self._peak_timestamp = None
        self._peak_inflow = 0.0
        self._inflow = 0.0
        self._outflow = 0.0
        self._max_downstream = 0.0
        self._quiet = 0
        self._bad_quality = 0

    def observe(self, packet: FramePacket, zones: BinZones) -> FluxDecision:
        frame = packet.frame
        timestamp = packet.sensor_timestamp_ns
        if frame is None or frame.size == 0 or not zones.calibrated:
            self.reset()
            return self._decision("IDLE", 0.0, "bins_not_stable")
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        if self._previous_gray is None or self._previous_gray.shape != gray.shape:
            self._previous_gray = gray
            return self._decision("IDLE", 0.0, "warming_up")

        matrix, quality = self._estimate_camera_motion(
            self._previous_gray, gray, zones
        )
        if matrix is None:
            self._previous_gray = gray
            return self.observe_metrics(
                {}, quality, timestamp, packet.monotonic_time, reason="camera_motion_unreliable"
            )
        previous_aligned = cv2.warpAffine(
            self._previous_gray,
            matrix,
            (gray.shape[1], gray.shape[0]),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REFLECT101,
        )
        metrics: dict[str, FluxMetrics] = {}
        for side in (STUDENT_LEFT, STUDENT_RIGHT):
            polygon = zones.polygon(side, gray.shape[1], gray.shape[0])
            metrics[side] = self._measure_roi(previous_aligned, gray, polygon)
        self._previous_gray = gray
        return self.observe_metrics(metrics, quality, timestamp, packet.monotonic_time)

    def observe_metrics(
        self,
        metrics: Mapping[str, FluxMetrics],
        quality: float,
        timestamp_ns: Optional[int] = None,
        now: Optional[float] = None,
        reason: str = "",
    ) -> FluxDecision:
        """Advance the state machine using precomputed metrics.

        This seam is intentional: playback/ablation can evaluate identical
        state logic without depending on optical-flow implementation details.
        """
        now = time.monotonic() if now is None else now
        timestamp_ns = time.monotonic_ns() if timestamp_ns is None else timestamp_ns
        if now < self._cooldown_until:
            return self._decision("IDLE", quality, "cooldown")

        min_quality = float(self.t["min_camera_quality"])
        if quality < min_quality:
            if self.active:
                self._bad_quality += 1
                if self._bad_quality > int(self.t["max_bad_quality_frames"]):
                    return self._finish("UNCERTAIN", quality, "camera_motion_unreliable", now)
            return self._decision(self._state, quality, reason or "low_quality")
        self._bad_quality = 0

        if self._state == "IDLE":
            eligible = [
                (side, value) for side, value in metrics.items()
                if value.inflow >= float(self.t["min_inflow"])
                and value.motion_density >= float(self.t["min_motion_density"])
            ]
            if not eligible:
                return self._decision("IDLE", quality, reason or "no_inflow")
            self._side, first = max(eligible, key=lambda pair: pair[1].inflow)
            self._state = "INFLOW"
            self._started = now
            self._peak_timestamp = timestamp_ns
            self._peak_inflow = first.inflow
            self._inflow = first.inflow
            self._outflow = first.outflow
            self._max_downstream = first.downstream
            self._quiet = 0
            return self._decision("INFLOW", quality, "signed_inflow_detected")

        current = metrics.get(self._side or "", FluxMetrics())
        self._inflow += current.inflow
        self._outflow += current.outflow
        self._max_downstream = max(self._max_downstream, current.downstream)
        if current.inflow > self._peak_inflow:
            self._peak_inflow = current.inflow
            self._peak_timestamp = timestamp_ns
        elapsed = now - self._started

        if self._state == "INFLOW":
            if (
                current.outflow >= float(self.t["min_outflow"])
                or elapsed >= float(self.t["max_inflow_seconds"])
                or (elapsed >= 0.12 and current.inflow < float(self.t["quiet_flux"]))
            ):
                self._state = "WAIT_RETURN"
            return self._decision(self._state, quality, "waiting_for_hand_return")

        flux_activity = current.inflow + current.outflow
        if flux_activity < float(self.t["quiet_flux"]):
            self._quiet += 1
        else:
            self._quiet = 0
        if (
            self._quiet >= int(self.t["quiet_frames"])
            or elapsed >= float(self.t["max_event_seconds"])
        ):
            net = self._inflow - self._outflow
            if (
                net >= float(self.t["retained_net_flux"])
                and self._max_downstream >= float(self.t["min_downstream"])
            ):
                return self._finish("RETAINED", quality, "positive_retained_flux", now)
            if self._outflow >= self._inflow * float(self.t["reject_outflow_ratio"]):
                return self._finish("REJECTED", quality, "inflow_cancelled_by_outflow", now)
            return self._finish("UNCERTAIN", quality, "residual_below_calibrated_threshold", now)
        return self._decision("WAIT_RETURN", quality, "integrating_return_flux")

    def _finish(self, status: str, quality: float, reason: str, now: float) -> FluxDecision:
        decision = self._decision(status, quality, reason)
        self.reset(keep_previous=True)
        self._cooldown_until = now + 0.35
        return decision

    def _decision(self, status: str, quality: float, reason: str) -> FluxDecision:
        net = self._inflow - self._outflow
        required = max(1e-6, float(self.t["retained_net_flux"]))
        confidence = float(np.clip((net / required) * max(0.0, quality), 0.0, 1.0))
        if status == "REJECTED":
            confidence = float(np.clip(self._outflow / max(1e-6, self._inflow), 0.0, 1.0))
        return FluxDecision(
            status=status,
            side=self._side,
            confidence=confidence,
            quality=float(np.clip(quality, 0.0, 1.0)),
            peak_timestamp=self._peak_timestamp,
            inflow=float(self._inflow),
            outflow=float(self._outflow),
            net_flux=float(net),
            reason=reason,
        )

    def _estimate_camera_motion(
        self, previous: np.ndarray, current: np.ndarray, zones: BinZones
    ) -> tuple[Optional[np.ndarray], float]:
        height, width = current.shape
        mask = np.full((height, width), 255, dtype=np.uint8)
        for side in (STUDENT_LEFT, STUDENT_RIGHT):
            polygon = zones.polygon(side, width, height)
            cv2.fillPoly(mask, [polygon.astype(np.int32)], 0)
            x, y, w, h = cv2.boundingRect(polygon.astype(np.int32))
            pad_x, pad_y = int(w * .25), int(h * .35)
            cv2.rectangle(
                mask,
                (max(0, x - pad_x), max(0, y - pad_y)),
                (min(width - 1, x + w + pad_x), min(height - 1, y + h + pad_y)),
                0,
                -1,
            )
        points = cv2.goodFeaturesToTrack(
            previous, 220, .01, 7, mask=mask, blockSize=7
        )
        if points is None or len(points) < 12:
            return None, 0.0
        moved, status, errors = cv2.calcOpticalFlowPyrLK(
            previous,
            current,
            points,
            None,
            winSize=(21, 21),
            maxLevel=3,
            criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 24, .01),
        )
        if moved is None or status is None:
            return None, 0.0
        valid = status.reshape(-1).astype(bool)
        old = points.reshape(-1, 2)[valid]
        new = moved.reshape(-1, 2)[valid]
        if len(old) < 10:
            return None, 0.0
        matrix, inliers = cv2.estimateAffinePartial2D(
            old, new, method=cv2.RANSAC, ransacReprojThreshold=2.8
        )
        if matrix is None or inliers is None:
            return None, 0.0
        inlier_mask = inliers.reshape(-1).astype(bool)
        inlier_count = int(inlier_mask.sum())
        if inlier_count < 8:
            return None, inlier_count / max(1.0, len(old))
        predicted = cv2.transform(old.reshape(1, -1, 2), matrix).reshape(-1, 2)
        reprojection = np.linalg.norm(predicted[inlier_mask] - new[inlier_mask], axis=1)
        error = float(np.median(reprojection)) if len(reprojection) else 99.0
        scale = float(np.hypot(matrix[0, 0], matrix[0, 1]))
        translation = float(np.hypot(matrix[0, 2], matrix[1, 2]))
        if not .78 <= scale <= 1.28 or translation > np.hypot(width, height) * .30:
            return None, 0.0
        ratio = inlier_count / max(1.0, len(old))
        quality = ratio * np.exp(-error / 4.0) * min(1.0, inlier_count / 35.0)
        return matrix.astype(np.float32), float(np.clip(quality, 0.0, 1.0))

    def _measure_roi(
        self, previous_aligned: np.ndarray, current: np.ndarray, polygon: np.ndarray
    ) -> FluxMetrics:
        rect = order_points(polygon.astype(np.float32))
        target_w, target_h = self.RECTIFIED_SIZE
        destination = np.asarray(
            [[0, 0], [target_w - 1, 0], [target_w - 1, target_h - 1], [0, target_h - 1]],
            dtype=np.float32,
        )
        transform = cv2.getPerspectiveTransform(rect, destination)
        old_roi = cv2.warpPerspective(previous_aligned, transform, (target_w, target_h))
        new_roi = cv2.warpPerspective(current, transform, (target_w, target_h))
        old_log = np.log1p(old_roi.astype(np.float32))
        new_log = np.log1p(new_roi.astype(np.float32))
        difference = np.abs(new_log - old_log)
        median = float(np.median(difference))
        mad = float(np.median(np.abs(difference - median)))
        threshold = median + max(.035, 3.5 * mad)
        density = (difference > threshold).astype(np.float32)
        density = cv2.morphologyEx(density, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        flow = self._dis.calc(old_roi, new_roi, None)

        band = 10
        signed_values: list[np.ndarray] = []
        weights = (1.0, .35, .55, .55)
        signed_values.append(density[:band] * flow[:band, :, 1] * weights[0])
        signed_values.append(density[-band:] * -flow[-band:, :, 1] * weights[1])
        signed_values.append(density[:, :band] * flow[:, :band, 0] * weights[2])
        signed_values.append(density[:, -band:] * -flow[:, -band:, 0] * weights[3])
        samples = np.concatenate([value.reshape(-1) for value in signed_values])
        inflow = float(np.maximum(samples, 0).mean())
        outflow = float(np.maximum(-samples, 0).mean())
        lower = density[target_h // 2:] * np.maximum(flow[target_h // 2:, :, 1], 0)
        downstream = float(lower.mean())
        return FluxMetrics(
            inflow=inflow,
            outflow=outflow,
            net_flux=inflow - outflow,
            downstream=downstream,
            motion_density=float(density.mean()),
        )
