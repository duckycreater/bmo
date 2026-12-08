"""Opportunistic display-coded reflectance scanner.

The touchscreen is used as a programmable light source. The scanner never
blocks a disposal and does not independently choose organic/inorganic: it
only produces a quality-gated material hint for semantic classification.
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

from bin_zones import BinZones, STUDENT_LEFT, STUDENT_RIGHT
from camera import FramePacket
from utils import WastePick, safe_crop
from vision_calibration import VisionCalibration, checksum_for


PATTERNS = (
    "black_start", "left", "right", "top", "bottom",
    "red", "green", "blue", "black_end",
)


@dataclass(frozen=True)
class ReflectanceResult:
    valid: bool
    quality: float
    profile: str
    descriptor: dict[str, object]
    selected_crop: Optional[np.ndarray]
    reason: str
    calibrated: bool = False
    completed_at: float = 0.0
    burst_crops: tuple[np.ndarray, ...] = ()

    def serializable(self) -> dict:
        return {
            "valid": self.valid,
            "quality": self.quality,
            "profile": self.profile,
            "descriptor": self.descriptor,
            "reason": self.reason,
            "calibrated": self.calibrated,
            "completed_at": self.completed_at,
        }


class ActiveReflectanceScanner:
    def __init__(
        self,
        calibration: VisionCalibration,
        white_calibration_path: str = "data/reflectance_white.json",
        cooldown_seconds: float = 2.0,
    ) -> None:
        self.thresholds = calibration.reflectance
        self.white_calibration_path = Path(white_calibration_path)
        self.cooldown_seconds = cooldown_seconds
        self._white = self._load_white_calibration()
        self._packets: list[FramePacket] = []
        self._bbox: Optional[tuple[float, float, float, float]] = None
        self._pattern_index = -1
        self._started_at = 0.0
        self._last_finished = float("-inf")
        self._controls_locked = False
        self._pattern_displayed = False

    @property
    def active(self) -> bool:
        return self._pattern_index >= 0

    @property
    def current_pattern(self) -> Optional[str]:
        if not self.active or self._pattern_index >= len(PATTERNS):
            return None
        return PATTERNS[self._pattern_index]

    @property
    def calibrated(self) -> bool:
        return self._white is not None

    @property
    def state(self) -> str:
        return "SCANNING" if self.active else ("READY" if self.calibrated else "SHADOW")

    def should_trigger(
        self, candidate: WastePick, zones: BinZones, frame_width: int, frame_height: int,
        now: Optional[float] = None,
    ) -> bool:
        if self.active or (now or time.monotonic()) - self._last_finished < self.cooldown_seconds:
            return False
        cx = (candidate.bbox[0] + candidate.bbox[2]) * .5
        bottom = candidate.bbox[1] * .2 + candidate.bbox[3] * .8
        for side in (STUDENT_LEFT, STUDENT_RIGHT):
            polygon = zones.polygon(side, frame_width, frame_height)
            x1, y1 = polygon.min(axis=0)
            x2, _ = polygon.max(axis=0)
            mouth_height = max(20.0, float(np.ptp(polygon[:, 1])))
            if x1 - .25 * (x2 - x1) <= cx <= x2 + .25 * (x2 - x1):
                if y1 - 2.2 * mouth_height <= bottom <= y1 + .15 * mouth_height:
                    return True
        return False

    def start(self, candidate: WastePick, controls_locked: bool = False) -> bool:
        if self.active:
            return False
        self._packets = []
        self._bbox = tuple(candidate.bbox)
        self._pattern_index = 0
        self._started_at = time.monotonic()
        self._controls_locked = controls_locked
        self._pattern_displayed = False
        return True

    def mark_pattern_displayed(self) -> None:
        if self.active:
            self._pattern_displayed = True

    def ingest(self, packet: FramePacket) -> Optional[ReflectanceResult]:
        """Attach one sensor frame to the pattern visible during its exposure."""
        if not self.active:
            return None
        if not self._pattern_displayed:
            return None
        self._packets.append(packet)
        self._pattern_index += 1
        self._pattern_displayed = False
        if self._pattern_index < len(PATTERNS):
            return None
        result = analyze_reflectance_burst(
            self._packets,
            self._bbox,
            self.thresholds,
            calibrated=self.calibrated,
            white_reference=self._white,
        )
        self._pattern_index = -1
        self._last_finished = time.monotonic()
        self._packets = []
        self._bbox = None
        self._pattern_displayed = False
        return result

    def abort(self, reason: str = "aborted") -> ReflectanceResult:
        self._pattern_index = -1
        self._packets = []
        self._bbox = None
        self._pattern_displayed = False
        self._last_finished = time.monotonic()
        return ReflectanceResult(
            False, 0.0, "unknown", {}, None, reason, self.calibrated, time.monotonic()
        )

    def save_white_calibration(self, result: ReflectanceResult) -> None:
        """Authorize scanner influence after a deliberate A4-white capture."""
        if not result.valid:
            raise ValueError("White calibration burst is not valid")
        payload = {
            "version": 1,
            "created_at": time.time(),
            "profile": result.profile,
            "descriptor": result.descriptor,
        }
        payload["checksum"] = checksum_for(payload)
        self.white_calibration_path.parent.mkdir(parents=True, exist_ok=True)
        self.white_calibration_path.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        self._white = payload

    def _load_white_calibration(self) -> Optional[dict]:
        try:
            payload = json.loads(self.white_calibration_path.read_text(encoding="utf-8"))
            if payload.get("checksum") != checksum_for(payload):
                return None
            if int(payload.get("version", 0)) != 1:
                return None
            return payload
        except Exception:
            return None


def render_pattern(pattern: str, width: int = 800, height: int = 480) -> np.ndarray:
    """Return a BGR fullscreen illumination pattern."""
    image = np.zeros((height, width, 3), dtype=np.uint8)
    white = (245, 245, 245)
    if pattern == "left":
        image[:, : width // 2] = white
    elif pattern == "right":
        image[:, width // 2:] = white
    elif pattern == "top":
        image[: height // 2] = white
    elif pattern == "bottom":
        image[height // 2:] = white
    elif pattern == "red":
        image[:] = (0, 0, 245)
    elif pattern == "green":
        image[:] = (0, 245, 0)
    elif pattern == "blue":
        image[:] = (245, 0, 0)
    # A tiny neutral marker provides operator feedback without affecting most
    # of the illumination field.
    cv2.circle(image, (width - 14, height - 14), 4, (120, 120, 120), -1)
    return image


def analyze_reflectance_burst(
    packets: list[FramePacket],
    bbox: Optional[tuple[float, float, float, float]],
    thresholds: dict[str, float],
    calibrated: bool,
    white_reference: Optional[dict] = None,
) -> ReflectanceResult:
    if len(packets) != len(PATTERNS) or bbox is None:
        return ReflectanceResult(
            False, 0.0, "unknown", {}, None, "incomplete_burst", calibrated, time.monotonic()
        )
    frames = [packet.frame for packet in packets]
    if any(frame is None or frame.size == 0 for frame in frames):
        return ReflectanceResult(
            False, 0.0, "unknown", {}, None, "empty_frame", calibrated, time.monotonic()
        )

    reference = frames[0]
    aligned = [reference]
    errors = [0.0]
    inlier_qualities = [1.0]
    for frame in frames[1:]:
        warped, error, quality = _align_to_reference(frame, reference, bbox)
        if warped is None:
            return ReflectanceResult(
                False, 0.0, "unknown", {}, None, "burst_misaligned",
                calibrated, time.monotonic(),
            )
        aligned.append(warped)
        errors.append(error)
        inlier_qualities.append(quality)
    max_alignment = float(max(errors))
    if max_alignment > float(thresholds["maximum_alignment_error"]):
        return ReflectanceResult(
            False, 0.0, "unknown", {}, None, "alignment_error",
            calibrated, time.monotonic(),
        )

    crops = [safe_crop(frame, bbox, padding=.12).astype(np.float32) / 255.0 for frame in aligned]
    shape = crops[0].shape[:2]
    crops = [cv2.resize(crop, (shape[1], shape[0])) for crop in crops]
    reference_structure = _normalized_gray(crops[0])
    local_shifts = []
    local_responses = []
    for crop in crops[1:]:
        shift, response_value = cv2.phaseCorrelate(
            reference_structure, _normalized_gray(crop)
        )
        local_shifts.append(float(np.hypot(*shift)))
        local_responses.append(float(response_value))
    maximum_local_shift = max(local_shifts, default=0.0)
    minimum_local_response = min(local_responses, default=1.0)
    if (
        maximum_local_shift > max(4.0, np.hypot(*shape) * .10)
        or minimum_local_response < .35
    ):
        return ReflectanceResult(
            False, 0.0, "unknown",
            {
                "local_shift": maximum_local_shift,
                "local_alignment_response": minimum_local_response,
            }, None,
            "object_moved_during_burst", calibrated, time.monotonic(),
        )
    black = (crops[0] + crops[-1]) * .5
    black_noise = float(np.std(crops[-1] - crops[0])) + 1e-4
    response = [np.maximum(crop - black, 0.0) for crop in crops]
    directional = response[1:5]
    color = response[5:8]
    directional_means = np.asarray([float(item.mean()) for item in directional])
    diffuse = float(np.mean(directional_means))
    signal = np.mean(np.stack(directional), axis=0)
    snr = diffuse / black_noise
    angular = float(np.std(directional_means) / max(1e-5, diffuse))
    lambertian = float(np.mean(np.abs(np.stack(directional) - signal))) / max(1e-5, diffuse)
    gray_signal = cv2.cvtColor(np.clip(signal * 255, 0, 255).astype(np.uint8), cv2.COLOR_BGR2GRAY)
    threshold = float(np.percentile(gray_signal, 92)) if gray_signal.size else 255.0
    highlight_mask = gray_signal >= max(1.0, threshold)
    compactness = float(highlight_mask.mean())
    left_centre = _weighted_centroid(cv2.cvtColor(directional[0], cv2.COLOR_BGR2GRAY))
    right_centre = _weighted_centroid(cv2.cvtColor(directional[1], cv2.COLOR_BGR2GRAY))
    displacement = float(np.linalg.norm(np.asarray(left_centre) - np.asarray(right_centre))) / max(1.0, np.hypot(*shape))
    color_response = {
        "red": float(color[0][..., 2].mean()),
        "green": float(color[1][..., 1].mean()),
        "blue": float(color[2][..., 0].mean()),
    }
    roughness = float(cv2.Laplacian(gray_signal, cv2.CV_32F).var()) / (255.0 ** 2)
    alignment_quality = float(min(inlier_qualities))
    snr_quality = float(np.clip(snr / max(1e-6, float(thresholds["minimum_snr"]) * 2), 0, 1))
    quality = float(np.clip(.55 * alignment_quality + .45 * snr_quality, 0, 1))

    if angular > .30 and compactness < .12:
        profile = "specular_smooth"
    elif roughness > .010 or lambertian < .35:
        profile = "diffuse_rough"
    else:
        profile = "mixed_surface"
    descriptor: dict[str, object] = {
        "diffuse_response": diffuse,
        "angular_response": angular,
        "lambertian_residual": lambertian,
        "highlight_compactness": compactness,
        "highlight_displacement": displacement,
        "rgb_response": color_response,
        "roughness": roughness,
        "snr": snr,
        "alignment_error": max_alignment,
        "local_shift": maximum_local_shift,
        "local_alignment_response": minimum_local_response,
        "exposures_us": [packet.exposure_us for packet in packets],
        "gains": [packet.gain for packet in packets],
        "lens_positions": [packet.lens_position for packet in packets],
        "white_reference_checksum": (white_reference or {}).get("checksum"),
    }
    selected = np.clip(signal * 510.0, 0, 255).astype(np.uint8)
    valid = quality >= float(thresholds["minimum_quality"]) and snr >= float(thresholds["minimum_snr"])
    reason = "ok" if valid else ("low_snr" if snr < float(thresholds["minimum_snr"]) else "low_quality")
    return ReflectanceResult(
        valid, quality, profile, descriptor, selected, reason, calibrated,
        time.monotonic(),
        tuple(np.clip(crop * 255.0, 0, 255).astype(np.uint8) for crop in crops),
    )


def _align_to_reference(frame, reference, bbox):
    frame_gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    reference_gray = cv2.cvtColor(reference, cv2.COLOR_BGR2GRAY)
    # Normalize away the illumination pattern before geometric tracking.
    frame_gray = cv2.equalizeHist(frame_gray)
    reference_gray = cv2.equalizeHist(reference_gray)
    mask = np.full(reference_gray.shape, 255, np.uint8)
    x1, y1, x2, y2 = (int(value) for value in bbox)
    cv2.rectangle(mask, (max(0, x1), max(0, y1)), (min(mask.shape[1]-1, x2), min(mask.shape[0]-1, y2)), 0, -1)
    points = cv2.goodFeaturesToTrack(reference_gray, 160, .01, 7, mask=mask)
    if points is None or len(points) < 10:
        return None, 99.0, 0.0
    moved, status, _ = cv2.calcOpticalFlowPyrLK(reference_gray, frame_gray, points, None)
    if moved is None or status is None:
        return None, 99.0, 0.0
    valid = status.reshape(-1).astype(bool)
    reference_points = points.reshape(-1, 2)[valid]
    frame_points = moved.reshape(-1, 2)[valid]
    if len(reference_points) < 8:
        return None, 99.0, 0.0
    # Current -> reference because the output burst shares reference geometry.
    matrix, inliers = cv2.estimateAffinePartial2D(frame_points, reference_points, method=cv2.RANSAC, ransacReprojThreshold=2.8)
    if matrix is None or inliers is None or int(inliers.sum()) < 7:
        return None, 99.0, 0.0
    predicted = cv2.transform(frame_points.reshape(1, -1, 2), matrix).reshape(-1, 2)
    inlier_mask = inliers.reshape(-1).astype(bool)
    error = float(np.median(np.linalg.norm(predicted[inlier_mask] - reference_points[inlier_mask], axis=1)))
    quality = float(inlier_mask.mean() * np.exp(-error / 4.0))
    warped = cv2.warpAffine(frame, matrix, (reference.shape[1], reference.shape[0]), borderMode=cv2.BORDER_REFLECT101)
    return warped, error, quality


def _weighted_centroid(image: np.ndarray) -> tuple[float, float]:
    weights = np.maximum(image.astype(np.float32), 0)
    total = float(weights.sum())
    if total <= 1e-6:
        return image.shape[1] * .5, image.shape[0] * .5
    ys, xs = np.indices(image.shape)
    return float((xs * weights).sum() / total), float((ys * weights).sum() / total)


def _normalized_gray(image: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(image.astype(np.float32), cv2.COLOR_BGR2GRAY)
    gray -= float(gray.mean())
    deviation = float(gray.std())
    if deviation > 1e-6:
        gray /= deviation
    return gray.astype(np.float32)
