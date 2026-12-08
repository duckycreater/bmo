"""Versioned calibration for the computational-vision pipeline.

The application may run experimental algorithms with conservative bootstrap
values, but Flux Gate cannot enter enforce mode until a calibration generated
from labelled positive/negative recordings has a valid checksum and is marked
verified.  This keeps operational thresholds out of the event code and makes
every competition result reproducible.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

import numpy as np


CALIBRATION_VERSION = 1


BOOTSTRAP_FLUX = {
    "min_camera_quality": 0.42,
    "min_inflow": 0.14,
    "min_outflow": 0.10,
    "min_motion_density": 0.018,
    "min_downstream": 0.035,
    "quiet_flux": 0.055,
    "quiet_frames": 4,
    "retained_net_flux": 0.20,
    "reject_outflow_ratio": 0.86,
    "max_inflow_seconds": 0.70,
    "max_event_seconds": 1.80,
    "max_bad_quality_frames": 5,
}

BOOTSTRAP_REFLECTANCE = {
    "minimum_quality": 0.62,
    "minimum_snr": 2.5,
    "maximum_alignment_error": 3.5,
    "strong_conflict_quality": 0.82,
}


def _canonical(payload: dict[str, Any]) -> bytes:
    clean = {key: value for key, value in payload.items() if key != "checksum"}
    return json.dumps(
        clean, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")


def checksum_for(payload: dict[str, Any]) -> str:
    return hashlib.sha256(_canonical(payload)).hexdigest()


@dataclass(frozen=True)
class VisionCalibration:
    flux: dict[str, float]
    reflectance: dict[str, float]
    verified: bool
    version: int
    checksum: str
    source: str
    path: str | None = None

    @property
    def enforce_ready(self) -> bool:
        return self.verified and self.version == CALIBRATION_VERSION


def bootstrap_calibration() -> VisionCalibration:
    payload = {
        "version": CALIBRATION_VERSION,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "verified": False,
        "source": "bootstrap-shadow-only",
        "dataset": {"positive": 0, "negative": 0},
        "flux": BOOTSTRAP_FLUX,
        "reflectance": BOOTSTRAP_REFLECTANCE,
    }
    payload["checksum"] = checksum_for(payload)
    return VisionCalibration(
        flux=dict(BOOTSTRAP_FLUX),
        reflectance=dict(BOOTSTRAP_REFLECTANCE),
        verified=False,
        version=CALIBRATION_VERSION,
        checksum=payload["checksum"],
        source=payload["source"],
    )


def load_calibration(path: str | Path) -> VisionCalibration:
    calibration_path = Path(path)
    if not calibration_path.exists():
        return bootstrap_calibration()
    try:
        payload = json.loads(calibration_path.read_text(encoding="utf-8"))
        supplied = str(payload.get("checksum", ""))
        if not supplied or supplied != checksum_for(payload):
            raise ValueError("checksum mismatch")
        version = int(payload.get("version", 0))
        if version != CALIBRATION_VERSION:
            raise ValueError(f"unsupported version {version}")
        flux = {**BOOTSTRAP_FLUX, **dict(payload.get("flux") or {})}
        reflectance = {
            **BOOTSTRAP_REFLECTANCE,
            **dict(payload.get("reflectance") or {}),
        }
        return VisionCalibration(
            flux=flux,
            reflectance=reflectance,
            verified=bool(payload.get("verified", False)),
            version=version,
            checksum=supplied,
            source=str(payload.get("source", "unknown")),
            path=str(calibration_path),
        )
    except Exception:
        fallback = bootstrap_calibration()
        return VisionCalibration(
            **{**fallback.__dict__, "source": "invalid-file-shadow-only", "path": str(calibration_path)}
        )


def generate_flux_calibration(
    samples: Iterable[dict[str, Any]], output_path: str | Path
) -> dict[str, Any]:
    """Generate a verified threshold file from labelled playback summaries.

    Each sample is a JSON object with ``label`` (``positive``/``negative``),
    ``peak_inflow``, ``net_flux``, ``downstream``, and optionally
    ``camera_quality``.  At least ten samples of each class are required so a
    hand-picked single clip cannot accidentally authorize enforce mode.
    """
    rows = list(samples)
    positives = [row for row in rows if row.get("label") == "positive"]
    negatives = [row for row in rows if row.get("label") == "negative"]
    if len(positives) < 10 or len(negatives) < 10:
        raise ValueError("Need at least 10 positive and 10 negative labelled samples")

    def values(group, key):
        return np.asarray([float(row[key]) for row in group if key in row], dtype=np.float64)

    positive_in = values(positives, "peak_inflow")
    positive_net = values(positives, "net_flux")
    positive_downstream = values(positives, "downstream")
    negative_in = values(negatives, "peak_inflow")
    negative_net = values(negatives, "net_flux")
    if min(map(len, (positive_in, positive_net, positive_downstream, negative_in, negative_net))) == 0:
        raise ValueError("Calibration rows are missing required flux metrics")

    # Midpoints between robust class tails. They are data-derived and remain
    # inspectable in the saved file rather than becoming opaque constants.
    min_inflow = float((np.quantile(negative_in, .98) + np.quantile(positive_in, .10)) / 2)
    retained = float((np.quantile(negative_net, .98) + np.quantile(positive_net, .10)) / 2)
    downstream = float(np.quantile(positive_downstream, .10))
    quality_values = values(rows, "camera_quality")
    min_quality = float(np.quantile(quality_values, .05)) if len(quality_values) else BOOTSTRAP_FLUX["min_camera_quality"]
    flux = {
        **BOOTSTRAP_FLUX,
        "min_camera_quality": max(0.1, min(0.95, min_quality)),
        "min_inflow": max(0.01, min_inflow),
        "retained_net_flux": max(0.01, retained),
        "min_downstream": max(0.005, downstream),
    }
    payload: dict[str, Any] = {
        "version": CALIBRATION_VERSION,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "verified": True,
        "source": "labelled-playback",
        "dataset": {"positive": len(positives), "negative": len(negatives)},
        "flux": flux,
        "reflectance": BOOTSTRAP_REFLECTANCE,
    }
    payload["checksum"] = checksum_for(payload)
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return payload
