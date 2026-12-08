"""Physics-aware robust fusion for high-resolution Camera Module 3 bursts.

The cloud model should not have to solve camera shake, a half-focused frame or
one clipped exposure.  This module estimates a camera-motion model on a small
proxy, rejects geometrically implausible registrations with affine RANSAC and
forms a robust temporal median from the best aligned observations.

No semantic label is produced here.  The output is an auditable measurement:
which frames were accepted, their sensor metadata, registration inlier ratio,
photometric quality and the residual temporal uncertainty.
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Sequence

import cv2
import numpy as np

from camera import FramePacket


@dataclass(frozen=True)
class BurstFrameMetric:
    index: int
    sharpness: float
    entropy: float
    clipping: float
    photometric_quality: float
    registration_quality: float
    inlier_ratio: float
    accepted: bool
    reason: str = ""

    def as_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class BurstFusionResult:
    packet: FramePacket
    source_packets: tuple[FramePacket, ...]
    aligned_frames: tuple[np.ndarray, ...]
    aligned_indices: tuple[int, ...]
    view_weights: tuple[float, ...]
    metrics: tuple[BurstFrameMetric, ...]
    quality: float
    temporal_uncertainty: float
    accepted: bool
    fusion_applied: bool
    reason: str

    def diagnostics(self) -> dict:
        return {
            "algorithm": "affine-ransac-robust-temporal-median-v1",
            "frame_count": len(self.source_packets),
            "aligned_count": len(self.aligned_frames),
            "aligned_indices": list(self.aligned_indices),
            "view_weights": list(self.view_weights),
            "quality": self.quality,
            "temporal_uncertainty": self.temporal_uncertainty,
            "accepted": self.accepted,
            "fusion_applied": self.fusion_applied,
            "reason": self.reason,
            "frames": [metric.as_dict() for metric in self.metrics],
        }


def fuse_burst(
    packets: Sequence[FramePacket],
    *,
    min_frames: int = 3,
    max_fused_frames: int = 5,
    min_quality: float = 0.38,
) -> BurstFusionResult:
    """Register and robustly fuse a burst without inventing image content.

    Registration is estimated at <=720 px and lifted back to full resolution.
    The temporal median has a 50% breakdown point, so a transiently blurred or
    occluded frame cannot dominate the output.  If temporal disagreement is
    excessive we preserve the sharpest real exposure rather than creating a
    ghosted synthetic image.
    """
    if not packets:
        raise ValueError("burst is empty")
    frames = [packet.frame for packet in packets]
    shape = frames[0].shape
    if any(frame is None or frame.size == 0 or frame.shape != shape for frame in frames):
        raise ValueError("all burst frames must be non-empty and share one shape")

    photo = [_photometric_metrics(frame) for frame in frames]
    reference_index = max(range(len(frames)), key=lambda i: photo[i][3])
    reference = frames[reference_index]
    aligned: list[tuple[int, np.ndarray, float, float]] = []
    raw_metrics: dict[int, BurstFrameMetric] = {}

    for index, frame in enumerate(frames):
        sharpness, entropy, clipping, pquality = photo[index]
        if index == reference_index:
            aligned.append((index, frame.copy(), pquality, 1.0))
            raw_metrics[index] = BurstFrameMetric(
                index, sharpness, entropy, clipping, pquality, 1.0, 1.0, True,
                "reference",
            )
            continue
        matrix, registration_quality, inlier_ratio, reason = _estimate_affine(
            frame, reference
        )
        accepted = matrix is not None and registration_quality >= 0.28
        if accepted:
            warped = cv2.warpAffine(
                frame, matrix, (shape[1], shape[0]),
                flags=cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_REFLECT_101,
            )
            combined = pquality * (0.45 + 0.55 * registration_quality)
            aligned.append((index, warped, combined, registration_quality))
        raw_metrics[index] = BurstFrameMetric(
            index, sharpness, entropy, clipping, pquality,
            registration_quality, inlier_ratio, accepted, reason,
        )

    # Keep the geometrically/photometrically strongest views.  This bounds RAM
    # on a 4 GB Pi while retaining median robustness.
    aligned.sort(key=lambda item: item[2], reverse=True)
    selected = aligned[: max(1, max_fused_frames)]
    aligned_indices = tuple(item[0] for item in selected)
    aligned_frames = tuple(item[1] for item in selected)
    weights_raw = np.asarray([max(1e-6, item[2]) for item in selected], np.float64)
    weights = tuple((weights_raw / weights_raw.sum()).tolist())

    uncertainty = _temporal_uncertainty(aligned_frames)
    enough = len(selected) >= min(min_frames, len(frames))
    mean_quality = float(np.average(
        [raw_metrics[i].photometric_quality * raw_metrics[i].registration_quality
         for i in aligned_indices],
        weights=np.asarray(weights),
    ))
    # Motion of the held object relative to the background produces a high MAD.
    # In that case using one authentic sharp exposure is safer than ghosting.
    fusion_applied = len(selected) >= 3 and uncertainty <= 0.115
    if fusion_applied:
        stack = np.stack(aligned_frames, axis=0)
        fused = np.median(stack, axis=0).astype(np.uint8)
    else:
        fused = aligned_frames[0].copy()

    quality = float(np.clip(
        0.62 * mean_quality + 0.25 * min(1.0, len(selected) / max(1, min_frames))
        + 0.13 * max(0.0, 1.0 - uncertainty / 0.18),
        0.0, 1.0,
    ))
    accepted = enough and quality >= min_quality
    if not enough:
        reason = "Không đủ khung đăng ký hình học ổn định"
    elif quality < min_quality:
        reason = "Burst mờ, cháy sáng hoặc rung quá mạnh"
    elif not fusion_applied:
        reason = "Vật di chuyển giữa burst; dùng khung thật tốt nhất"
    else:
        reason = "Đã bù rung và hợp nhất median bền vững"

    reference_packet = packets[aligned_indices[0]]
    packet = FramePacket(
        frame=fused,
        sensor_timestamp_ns=reference_packet.sensor_timestamp_ns,
        exposure_us=reference_packet.exposure_us,
        gain=reference_packet.gain,
        lens_position=reference_packet.lens_position,
        monotonic_time=reference_packet.monotonic_time,
    )
    metrics = tuple(raw_metrics[i] for i in range(len(frames)))
    return BurstFusionResult(
        packet=packet,
        source_packets=tuple(packets),
        aligned_frames=aligned_frames,
        aligned_indices=aligned_indices,
        view_weights=weights,
        metrics=metrics,
        quality=quality,
        temporal_uncertainty=uncertainty,
        accepted=accepted,
        fusion_applied=fusion_applied,
        reason=reason,
    )


def _photometric_metrics(frame: np.ndarray) -> tuple[float, float, float, float]:
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    proxy = _resize_proxy(gray, 720)
    lap_var = float(cv2.Laplacian(proxy, cv2.CV_32F).var())
    sharpness = float(np.clip(math.log1p(lap_var) / math.log(1501.0), 0.0, 1.0))
    hist = cv2.calcHist([proxy], [0], None, [256], [0, 256]).ravel()
    probabilities = hist / max(1.0, float(hist.sum()))
    nz = probabilities[probabilities > 0]
    entropy = float(np.clip(-(nz * np.log2(nz)).sum() / 8.0, 0.0, 1.0))
    clipping = float(np.mean((proxy <= 5) | (proxy >= 250)))
    exposure = float(np.clip(1.0 - 2.8 * clipping, 0.0, 1.0))
    quality = float(np.clip(0.55 * sharpness + 0.25 * entropy + 0.20 * exposure, 0, 1))
    return sharpness, entropy, clipping, quality


def _estimate_affine(
    source: np.ndarray, reference: np.ndarray
) -> tuple[np.ndarray | None, float, float, str]:
    src_gray = cv2.cvtColor(source, cv2.COLOR_BGR2GRAY)
    ref_gray = cv2.cvtColor(reference, cv2.COLOR_BGR2GRAY)
    src_small = _resize_proxy(src_gray, 720)
    ref_small = cv2.resize(ref_gray, (src_small.shape[1], src_small.shape[0]))
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    src_small = clahe.apply(src_small)
    ref_small = clahe.apply(ref_small)
    orb = cv2.ORB_create(nfeatures=1200, fastThreshold=12)
    kp_src, des_src = orb.detectAndCompute(src_small, None)
    kp_ref, des_ref = orb.detectAndCompute(ref_small, None)
    if des_src is None or des_ref is None or len(kp_src) < 12 or len(kp_ref) < 12:
        return None, 0.0, 0.0, "too_few_features"
    matcher = cv2.BFMatcher(cv2.NORM_HAMMING)
    pairs = matcher.knnMatch(des_src, des_ref, k=2)
    good = [a for a, b in pairs if a.distance < 0.76 * b.distance]
    if len(good) < 10:
        return None, 0.0, 0.0, "too_few_ratio_matches"
    src_pts = np.float32([kp_src[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
    ref_pts = np.float32([kp_ref[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)
    matrix, mask = cv2.estimateAffinePartial2D(
        src_pts, ref_pts, method=cv2.RANSAC, ransacReprojThreshold=3.0,
        maxIters=2500, confidence=0.995, refineIters=15,
    )
    if matrix is None or mask is None:
        return None, 0.0, 0.0, "ransac_failed"
    inlier_ratio = float(mask.ravel().mean())
    a, b = float(matrix[0, 0]), float(matrix[0, 1])
    scale = math.sqrt(a * a + b * b)
    angle = abs(math.degrees(math.atan2(b, a)))
    tx = abs(float(matrix[0, 2])) / src_small.shape[1]
    ty = abs(float(matrix[1, 2])) / src_small.shape[0]
    if not (0.82 <= scale <= 1.18 and angle <= 12.0 and tx <= 0.22 and ty <= 0.22):
        return None, 0.0, inlier_ratio, "implausible_camera_motion"
    # Lift the proxy transform to the original pixel coordinate system.
    sx = source.shape[1] / src_small.shape[1]
    sy = source.shape[0] / src_small.shape[0]
    full = matrix.astype(np.float64)
    full[0, 2] *= sx
    full[1, 2] *= sy
    geometry = float(np.clip((inlier_ratio - 0.18) / 0.62, 0.0, 1.0))
    match_support = float(np.clip(len(good) / 80.0, 0.0, 1.0))
    quality = 0.72 * geometry + 0.28 * match_support
    return full, quality, inlier_ratio, "ok"


def _resize_proxy(gray: np.ndarray, max_side: int) -> np.ndarray:
    scale = min(1.0, max_side / max(gray.shape[:2]))
    if scale >= 0.999:
        return gray
    return cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)


def _temporal_uncertainty(frames: Sequence[np.ndarray]) -> float:
    if len(frames) < 2:
        return 1.0
    proxies = []
    for frame in frames:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        proxies.append(_resize_proxy(gray, 384).astype(np.float32) / 255.0)
    stack = np.stack(proxies, axis=0)
    # Median absolute deviation deliberately ignores a transient present in
    # fewer than half the frames.  That is desirable for denoising but unsafe
    # here: it could erase a fast-moving object.  A robust spatial quantile of
    # the temporal range detects such support-changing motion while ignoring
    # the noisiest ten percent of pixels and reflected warp borders.
    temporal_range = np.max(stack, axis=0) - np.min(stack, axis=0)
    return float(np.quantile(temporal_range, 0.90))
