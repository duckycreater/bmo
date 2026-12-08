"""Create a checksummed Flux Gate calibration from labelled playback JSONL.

Usage:
    python calibrate_vision.py traces/labelled_flux.jsonl \
        --output data/vision_calibration.json

One line example:
    {"label":"positive","peak_inflow":0.51,"net_flux":0.32,
     "downstream":0.09,"camera_quality":0.81}
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from vision_calibration import generate_flux_calibration


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("input", type=Path, help="Labelled JSONL playback summaries")
    parser.add_argument(
        "--output", type=Path, default=Path("data/vision_calibration.json")
    )
    args = parser.parse_args()
    rows = []
    for line_number, line in enumerate(args.input.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError as exc:
            raise SystemExit(f"Invalid JSON on line {line_number}: {exc}")
    payload = generate_flux_calibration(rows, args.output)
    print(
        f"Wrote verified calibration to {args.output} "
        f"({payload['dataset']['positive']} positive, "
        f"{payload['dataset']['negative']} negative, checksum={payload['checksum']})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
