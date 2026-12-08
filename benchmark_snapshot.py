"""Evaluate a locked snapshot release on held-out, manually labelled images.

Manifest format:
{
  "samples": [
    {"image":"images/bottle.jpg", "kind":"positive",
     "accepted_names":["chai nhựa","chai nước"],
     "category":"inorganic", "bbox":[0.2,0.1,0.8,0.9]},
    {"image":"images/empty.jpg", "kind":"negative"}
  ]
}
"""
from __future__ import annotations

import argparse
import json
import time
import unicodedata
from pathlib import Path

import cv2

from groq_classifier import VisionService, get_cloud_vision
from snapshot_recognition import SnapshotCloudRouter, SnapshotRecognizer


def iou(a, b) -> float:
    left, top = max(a[0], b[0]), max(a[1], b[1])
    right, bottom = min(a[2], b[2]), min(a[3], b[3])
    intersection = max(0.0, right - left) * max(0.0, bottom - top)
    union = _area(a) + _area(b) - intersection
    return intersection / union if union > 0 else 0.0


def name_matches(actual: str, accepted: list[str]) -> bool:
    actual_plain = _plain(actual)
    return any(
        _plain(value) in actual_plain or actual_plain in _plain(value)
        for value in accepted if str(value).strip()
    )


def summarize(rows: list[dict]) -> dict:
    positives = [row for row in rows if row["kind"] == "positive"]
    negatives = [row for row in rows if row["kind"] == "negative"]
    correct = sum(bool(row.get("correct")) for row in positives)
    false_positives = sum(bool(row.get("false_positive")) for row in negatives)
    latency = sorted(float(row["latency_ms"]) for row in rows)
    p95_index = max(0, min(len(latency) - 1, int(len(latency) * 0.95) - 1)) if latency else 0
    exact_protocol = len(positives) == 100 and len(negatives) == 30
    return {
        "positive_images": len(positives),
        "negative_images": len(negatives),
        "correct_first_capture": correct,
        "accuracy": correct / len(positives) if positives else 0.0,
        "misses_or_uncertain": len(positives) - correct,
        "false_positives": false_positives,
        "negative_false_positive_rate": false_positives / len(negatives) if negatives else 0.0,
        "mean_latency_ms": sum(latency) / len(latency) if latency else 0.0,
        "p95_latency_ms": latency[p95_index] if latency else 0.0,
        "protocol_complete": exact_protocol,
        "target_verified": exact_protocol and correct >= 91 and false_positives <= 1,
        "claim": (
            "Mục tiêu >90% đã được xác minh trên tập khóa."
            if exact_protocol and correct >= 91 and false_positives <= 1
            else "Chưa xác minh mục tiêu >90%."
        ),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--output", type=Path, default=Path("snapshot-benchmark-result.json"))
    args = parser.parse_args()
    data = json.loads(args.manifest.read_text(encoding="utf-8"))
    samples = data.get("samples", [])
    router = SnapshotCloudRouter(
        get_cloud_vision(), VisionService(provider_override="groq"), open_seconds=300
    )
    recognizer = SnapshotRecognizer(router)
    rows = []
    for index, sample in enumerate(samples):
        image_path = (args.manifest.parent / sample["image"]).resolve()
        frame = cv2.imread(str(image_path))
        if frame is None:
            raise RuntimeError(f"Cannot read {image_path}")
        started = time.monotonic()
        result = recognizer.analyze(frame, f"benchmark-{index:04d}")
        latency_ms = (time.monotonic() - started) * 1000.0
        kind = sample.get("kind", "positive")
        row = {
            "image": sample["image"], "kind": kind,
            "status": result.status, "waste_name": result.waste_name,
            "category": result.category, "bbox": result.bbox,
            "source": result.source, "latency_ms": round(latency_ms, 1),
        }
        if kind == "negative":
            row["false_positive"] = result.status == "RESULT"
        else:
            box_iou = iou(result.bbox, sample["bbox"]) if result.bbox else 0.0
            row["iou"] = round(box_iou, 4)
            row["name_ok"] = name_matches(
                result.waste_name, sample.get("accepted_names", [])
            )
            row["category_ok"] = result.category == sample.get("category")
            row["correct"] = bool(
                result.status == "RESULT" and row["name_ok"]
                and row["category_ok"] and box_iou >= 0.5
            )
        rows.append(row)
        print(f"[{index + 1}/{len(samples)}] {sample['image']}: {result.status}")
    report = {"summary": summarize(rows), "rows": rows}
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report["summary"], ensure_ascii=False, indent=2))
    return 0 if report["summary"]["target_verified"] else 2


def _plain(value: str) -> str:
    return "".join(
        ch for ch in unicodedata.normalize("NFD", str(value).lower())
        if unicodedata.category(ch) != "Mn"
    ).strip()


def _area(box) -> float:
    return max(0.0, box[2] - box[0]) * max(0.0, box[3] - box[1])


if __name__ == "__main__":
    raise SystemExit(main())
