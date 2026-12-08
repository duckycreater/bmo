from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import cv2

from config import get_config
from groq_classifier import VisionService
from snapshot_recognition import SnapshotCloudRouter, SnapshotRecognizer


def main(snapshot_dir: str) -> int:
    root = Path(snapshot_dir)
    record = json.loads((root / "result.json").read_text(encoding="utf-8"))
    saved = record["burst"]
    frames = []
    for index in saved["aligned_indices"]:
        frame = cv2.imread(str(root / "burst" / f"frame_{index:02d}.jpg"))
        if frame is None:
            raise RuntimeError(f"missing frame {index}")
        frames.append(frame)
    original = cv2.imread(str(root / "original.jpg"))
    cfg = get_config()
    primary_name = cfg.vision_provider if cfg.vision_provider in {"groq", "gemini"} else "groq"
    fallback_name = "gemini" if primary_name == "groq" else "groq"
    router = SnapshotCloudRouter(
        VisionService(provider_override=primary_name, retry_attempts=1),
        VisionService(provider_override=fallback_name, retry_attempts=1),
        open_seconds=300.0,
    )
    burst = SimpleNamespace(
        packet=SimpleNamespace(frame=original),
        accepted=True,
        quality=float(saved["quality"]),
        temporal_uncertainty=float(saved["temporal_uncertainty"]),
        aligned_frames=tuple(frames),
        view_weights=tuple(saved["view_weights"]),
        diagnostics=lambda: saved,
    )
    result = SnapshotRecognizer(router).analyze_burst(burst, root.name + "-replay")
    print(json.dumps(result.as_dict(), ensure_ascii=False, indent=2))
    print(f"provider={router.last_provider}")
    return 0 if result.status == "RESULT" else 2


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1]))
