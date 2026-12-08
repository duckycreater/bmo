"""Run Flux Gate offline on a recorded clip and export per-frame JSONL.

This is the repeatable playback/ablation hook. It uses saved normalized bin
polygons and never writes scores or contacts Groq/Supabase.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import cv2

from bin_zones import BinZones
from camera import FramePacket
from flux_gate import VisualFluxGate
from vision_calibration import load_calibration


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("video", type=Path)
    parser.add_argument("--zones", type=Path, default=Path("data/bin_zones.json"))
    parser.add_argument("--calibration", type=Path, default=Path("data/vision_calibration.json"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    capture = cv2.VideoCapture(str(args.video))
    if not capture.isOpened():
        raise SystemExit(f"Cannot open {args.video}")
    fps = capture.get(cv2.CAP_PROP_FPS) or 30.0
    zones = BinZones(str(args.zones))
    if not zones.calibrated:
        raise SystemExit("Playback needs a saved two-bin polygon file")
    gate = VisualFluxGate(load_calibration(args.calibration))
    rows = []
    index = 0
    while True:
        ok, frame = capture.read()
        if not ok:
            break
        timestamp_ns = int(index / fps * 1e9)
        packet = FramePacket(frame, timestamp_ns, 0.0, 1.0, None, index / fps)
        decision = gate.observe(packet, zones)
        rows.append({"frame": index, "time_s": index / fps, **decision.as_dict()})
        index += 1
    capture.release()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        "\n".join(json.dumps(row, ensure_ascii=False) for row in rows) + "\n",
        encoding="utf-8",
    )
    terminal = [row for row in rows if row["status"] in VisualFluxGate.TERMINAL]
    print(f"Processed {index} frames, terminal decisions={len(terminal)}, output={args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
