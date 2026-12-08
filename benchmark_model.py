"""Small repeatable inference benchmark used before switching model backends."""
from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path

import cv2
from ultralytics import YOLO


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("model")
    parser.add_argument("image")
    parser.add_argument("--imgsz", type=int, default=320)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--runs", type=int, default=10)
    args = parser.parse_args()

    image = cv2.imread(args.image)
    if image is None:
        raise SystemExit(f"Cannot read image: {args.image}")
    model = YOLO(args.model)
    for _ in range(args.warmup):
        model.predict(image, imgsz=args.imgsz, verbose=False)

    durations: list[float] = []
    result = None
    for _ in range(args.runs):
        started = time.perf_counter()
        result = model.predict(image, imgsz=args.imgsz, verbose=False)[0]
        durations.append(time.perf_counter() - started)

    boxes = getattr(result, "boxes", None)
    detections = []
    if boxes is not None and boxes.cls is not None:
        names = dict(model.names)
        for cls_id, conf in zip(boxes.cls.cpu().numpy(), boxes.conf.cpu().numpy()):
            detections.append({
                "class": names.get(int(cls_id), str(int(cls_id))),
                "confidence": round(float(conf), 4),
            })
    median_s = statistics.median(durations)
    output = {
        "model": str(Path(args.model)),
        "imgsz": args.imgsz,
        "runs": args.runs,
        "median_ms": round(median_s * 1000, 2),
        "fps": round(1.0 / median_s, 2),
        "min_ms": round(min(durations) * 1000, 2),
        "max_ms": round(max(durations) * 1000, 2),
        "detections": detections,
    }
    print(json.dumps(output, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
