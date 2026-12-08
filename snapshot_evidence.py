"""Bounded local evidence storage for snapshot recognition sessions."""
from __future__ import annotations

import json
import shutil
import time
from pathlib import Path
from typing import Any, Optional

import cv2
import numpy as np

from camera import FramePacket
from snapshot_recognition import SnapshotResult, crop_normalized


class SnapshotEvidenceStore:
    def __init__(self, root: str, max_gb: float = 10.0) -> None:
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.max_bytes = max(64 * 1024 * 1024, int(max_gb * 1024 ** 3))

    def save(
        self,
        packet: FramePacket,
        result: SnapshotResult,
        identity: Optional[dict] = None,
        *,
        burst: Optional[Any] = None,
    ) -> Path:
        session = self.root / _safe_id(result.snapshot_id)
        session.mkdir(parents=True, exist_ok=True)
        original_path = session / "original.jpg"
        _write_jpeg(original_path, packet.frame, quality=94)
        crop_path: Optional[Path] = None
        if result.bbox:
            crop = crop_normalized(packet.frame, result.bbox, padding=0.08)
            if crop.size:
                crop_path = session / "crop.jpg"
                _write_jpeg(crop_path, crop, quality=94)
        burst_files: list[str] = []
        if burst is not None:
            burst_dir = session / "burst"
            burst_dir.mkdir(exist_ok=True)
            for index, source_packet in enumerate(burst.source_packets):
                name = f"frame_{index:02d}.jpg"
                _write_jpeg(burst_dir / name, source_packet.frame, quality=88)
                burst_files.append(f"burst/{name}")
        manifest = {
            "version": 1,
            "saved_at": time.time(),
            "snapshot": result.as_dict(),
            "identity_at_capture": identity or {},
            "camera": {
                "width": int(packet.frame.shape[1]),
                "height": int(packet.frame.shape[0]),
                "sensor_timestamp_ns": int(packet.sensor_timestamp_ns),
                "exposure_us": float(packet.exposure_us),
                "gain": float(packet.gain),
                "lens_position": packet.lens_position,
                "monotonic_time": float(packet.monotonic_time),
            },
            "files": {
                "original": original_path.name,
                "crop": crop_path.name if crop_path else None,
                "burst": burst_files,
            },
            "burst": burst.diagnostics() if burst is not None else None,
            "business_event_created": False,
            "score_delta": 0,
        }
        tmp = session / "result.json.tmp"
        tmp.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
        tmp.replace(session / "result.json")
        self.prune()
        return session

    def prune(self) -> None:
        sessions = [path for path in self.root.iterdir() if path.is_dir()]
        sized = [(path, _dir_size(path), path.stat().st_mtime) for path in sessions]
        total = sum(item[1] for item in sized)
        for path, size, _ in sorted(sized, key=lambda item: item[2]):
            if total <= self.max_bytes:
                break
            if (path / ".keep").exists():
                continue
            shutil.rmtree(path, ignore_errors=True)
            total -= size


def _write_jpeg(path: Path, image: np.ndarray, quality: int) -> None:
    ok, encoded = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise RuntimeError(f"Could not encode {path.name}")
    path.write_bytes(encoded.tobytes())


def _safe_id(value: str) -> str:
    cleaned = "".join(ch for ch in value if ch.isalnum() or ch in "-_" )
    return cleaned[:80] or f"snapshot-{int(time.time())}"


def _dir_size(path: Path) -> int:
    return sum(item.stat().st_size for item in path.rglob("*") if item.is_file())
