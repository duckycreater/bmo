"""Bounded local evidence sessions; no continuous video is recorded."""
from __future__ import annotations

import json
import shutil
import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

from camera import FramePacket
from flux_gate import FluxDecision
from reflectance_scanner import ReflectanceResult
from utils import WastePick, safe_crop


@dataclass
class EvidenceSession:
    root: Path
    session_id: str = field(default_factory=lambda: uuid.uuid4().hex)
    started_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    crops: list[np.ndarray] = field(default_factory=list)
    frame_metadata: list[dict] = field(default_factory=list)
    flux: list[dict] = field(default_factory=list)
    candidate: Optional[WastePick] = None
    protected: bool = False

    @property
    def path(self) -> Path:
        return self.root / self.session_id

    def add_frame(self, packet: FramePacket, candidate: Optional[WastePick]) -> None:
        if len(self.crops) >= 12:
            return
        self.candidate = candidate or self.candidate
        if candidate is None:
            crop = packet.frame.copy()
        else:
            crop = safe_crop(packet.frame, candidate.bbox, padding=.30)
        self.crops.append(crop)
        self.frame_metadata.append({
            "sensor_timestamp_ns": packet.sensor_timestamp_ns,
            "exposure_us": packet.exposure_us,
            "gain": packet.gain,
            "lens_position": packet.lens_position,
        })

    def add_flux(self, decision: FluxDecision) -> None:
        self.flux.append(decision.as_dict())

    def finalize(
        self,
        decision: FluxDecision,
        reflectance: Optional[ReflectanceResult] = None,
        final_status: Optional[str] = None,
        reason: Optional[str] = None,
    ) -> tuple[str, dict]:
        self.path.mkdir(parents=True, exist_ok=True)
        for index, crop in enumerate(self.crops):
            cv2.imwrite(
                str(self.path / f"crop_{index:02d}.jpg"), crop,
                [cv2.IMWRITE_JPEG_QUALITY, 86],
            )
        selected_path = None
        reflectance_payload = None
        if reflectance is not None:
            reflectance_payload = reflectance.serializable()
            for index, crop in enumerate(reflectance.burst_crops[:12]):
                cv2.imwrite(
                    str(self.path / f"scan_{index:02d}.jpg"), crop,
                    [cv2.IMWRITE_JPEG_QUALITY, 88],
                )
            if reflectance.selected_crop is not None:
                selected = self.path / "reflectance_selected.png"
                cv2.imwrite(str(selected), reflectance.selected_crop)
                selected_path = selected.name
        graph_path = self.path / "flux_graph.png"
        _draw_flux_graph(self.flux, graph_path)
        manifest = {
            "version": 1,
            "session_id": self.session_id,
            "started_at": self.started_at,
            "completed_at": datetime.now(timezone.utc).isoformat(),
            "status": final_status or decision.status,
            "reason": reason or decision.reason,
            "side": decision.side,
            "protected": self.protected,
            "candidate": None if self.candidate is None else {
                "class_name": self.candidate.class_name,
                "confidence": self.candidate.confidence,
                "bbox": list(self.candidate.bbox),
            },
            "frames": self.frame_metadata,
            "flux_trace": self.flux,
            "flux_decision": decision.as_dict(),
            "reflectance": reflectance_payload,
            "selected_crop": selected_path,
            "scan_crops": [
                f"scan_{index:02d}.jpg"
                for index in range(min(12, len(reflectance.burst_crops)))
            ] if reflectance is not None else [],
            "graph": graph_path.name,
        }
        (self.path / "manifest.json").write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        return str(self.path), manifest


class EvidenceArchive:
    def __init__(self, root: str = "data/evidence", max_gb: float = 20.0) -> None:
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.max_bytes = int(max(0.25, max_gb) * 1024 ** 3)

    def start(self, candidate: Optional[WastePick] = None) -> EvidenceSession:
        session = EvidenceSession(self.root.resolve())
        session.candidate = candidate
        return session

    def prune(self) -> int:
        """Delete oldest unprotected completed sessions until under the cap."""
        root = self.root.resolve()
        sessions: list[tuple[float, int, Path, bool]] = []
        total = 0
        for child in root.iterdir():
            if not child.is_dir() or child.parent.resolve() != root:
                continue
            size = sum(item.stat().st_size for item in child.rglob("*") if item.is_file())
            total += size
            protected = False
            manifest = child / "manifest.json"
            try:
                protected = bool(json.loads(manifest.read_text(encoding="utf-8")).get("protected"))
            except Exception:
                pass
            sessions.append((child.stat().st_mtime, size, child, protected))
        removed = 0
        for _, size, child, protected in sorted(sessions):
            if total <= self.max_bytes:
                break
            if protected:
                continue
            # The resolved-parent check prevents a malformed session name or
            # symlink from widening deletion beyond data/evidence.
            resolved = child.resolve()
            if resolved.parent != root:
                continue
            shutil.rmtree(resolved)
            total -= size
            removed += 1
        return removed


def _draw_flux_graph(trace: list[dict], path: Path) -> None:
    canvas = np.full((240, 640, 3), 250, dtype=np.uint8)
    cv2.line(canvas, (40, 200), (620, 200), (170, 170, 170), 1)
    cv2.line(canvas, (40, 20), (40, 200), (170, 170, 170), 1)
    if trace:
        incoming = np.asarray([float(row.get("inflow", 0)) for row in trace])
        outgoing = np.asarray([float(row.get("outflow", 0)) for row in trace])
        maximum = max(1e-6, float(max(incoming.max(initial=0), outgoing.max(initial=0))))
        xs = np.linspace(40, 620, len(trace)).astype(np.int32)
        for values, color in ((incoming, (50, 170, 70)), (outgoing, (60, 80, 220))):
            ys = (200 - values / maximum * 165).astype(np.int32)
            points = np.column_stack((xs, ys))
            if len(points) > 1:
                cv2.polylines(canvas, [points], False, color, 2, cv2.LINE_AA)
    cv2.putText(canvas, "inflow", (50, 22), cv2.FONT_HERSHEY_SIMPLEX, .45, (50, 170, 70), 1)
    cv2.putText(canvas, "outflow", (125, 22), cv2.FONT_HERSHEY_SIMPLEX, .45, (60, 80, 220), 1)
    cv2.imwrite(str(path), canvas)
