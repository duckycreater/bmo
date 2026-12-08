"""Run a labelled TrashNet durability benchmark on the Pi 5 cloud pipeline."""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import time
import urllib.request
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

import cv2

from groq_classifier import VisionService


LABELS = (
    "biological", "paper", "cardboard", "plastic", "metal", "glass", "trash"
)
PROMPT = r"""
Bạn đang phân loại một lô ảnh rác, mỗi ảnh chỉ có một vật chính. Ảnh được đánh
số theo đúng thứ tự đầu vào từ 0. Với từng ảnh, chọn chính xác MỘT nhãn:
biological, paper, cardboard, plastic, metal, glass, trash.

Biological là thức ăn, rau, củ, quả hoặc phần hữu cơ. Paper là giấy mỏng;
cardboard là bìa/carton dày; plastic là nhựa; metal là kim loại; glass là thủy
tinh. Chỉ chọn trash cho vật hỗn hợp hoặc không thuộc sáu nhóm trên. Category
phải là organic cho biological và inorganic cho mọi nhãn còn lại. Không bỏ qua
ảnh và không đổi thứ tự.

Chỉ trả JSON:
{"predictions":[{"index":0,"label":"plastic","category":"inorganic",
"confidence":0.0,"name_vi":"chai nhựa"}]}
"""


def read_health(url: str) -> bool:
    try:
        with urllib.request.urlopen(url, timeout=1.2) as response:
            return response.status == 200
    except Exception:
        return False


def hardware_sample() -> dict:
    try:
        temp_c = int(Path("/sys/class/thermal/thermal_zone0/temp").read_text()) / 1000
    except Exception:
        temp_c = None
    try:
        throttled = subprocess.run(
            ["vcgencmd", "get_throttled"], capture_output=True, text=True,
            timeout=2, check=False,
        ).stdout.strip()
    except Exception:
        throttled = "unavailable"
    try:
        mem = {}
        for line in Path("/proc/meminfo").read_text().splitlines():
            key, value = line.split(":", 1)
            mem[key] = int(value.strip().split()[0])
        memory_used_mb = (mem["MemTotal"] - mem["MemAvailable"]) / 1024
    except Exception:
        memory_used_mb = None
    try:
        load1, load5, load15 = os.getloadavg()
    except OSError:
        load1 = load5 = load15 = 0.0
    return {
        "temp_c": temp_c,
        "throttled": throttled,
        "memory_used_mb": memory_used_mb,
        "load_1m": load1,
        "load_5m": load5,
        "load_15m": load15,
        "pi5_app_ok": read_health("http://127.0.0.1:8000/health"),
        "pi4_badge_ok": read_health("http://192.168.1.135:8081/api/identity"),
    }


def normalized_predictions(payload, count: int) -> list[dict]:
    # Gemini occasionally omits the outer object and returns the requested
    # prediction array directly. Both forms carry the same information.
    raw = payload if isinstance(payload, list) else payload.get("predictions")
    if not isinstance(raw, list):
        raise ValueError("response has no predictions list")
    by_index = {}
    for item in raw:
        if not isinstance(item, dict):
            continue
        try:
            index = int(item.get("index"))
        except (TypeError, ValueError):
            continue
        label = str(item.get("label", "")).strip().lower()
        if 0 <= index < count and label in LABELS:
            category = str(item.get("category", "")).strip().lower()
            if category not in {"organic", "inorganic"}:
                category = "organic" if label == "biological" else "inorganic"
            try:
                confidence = max(0.0, min(1.0, float(item.get("confidence", 0))))
            except (TypeError, ValueError):
                confidence = 0.0
            by_index[index] = {
                "label": label,
                "category": category,
                "confidence": confidence,
                "name_vi": str(item.get("name_vi", ""))[:120],
            }
    if len(by_index) != count:
        raise ValueError(f"expected {count} predictions, got {len(by_index)}")
    return [by_index[index] for index in range(count)]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--model", default="gemini-3.1-flash-lite")
    parser.add_argument("--retries", type=int, default=4)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--inter-batch-seconds", type=float, default=1.5)
    args = parser.parse_args()

    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    samples = manifest["samples"]
    if args.limit > 0:
        samples = samples[: args.limit]
    root = args.manifest.parent
    args.output.parent.mkdir(parents=True, exist_ok=True)
    jsonl_path = args.output.with_suffix(".jsonl")
    vision = VisionService(provider_override="gemini", retry_attempts=1)
    vision._model = args.model
    if not vision.enabled:
        raise RuntimeError("Gemini vision is not configured")

    rows = []
    started_wall = time.monotonic()
    with jsonl_path.open("w", encoding="utf-8", buffering=1) as log:
        for offset in range(0, len(samples), args.batch_size):
            batch = samples[offset : offset + args.batch_size]
            images = []
            for sample in batch:
                image = cv2.imread(str(root / sample["image"]))
                if image is None:
                    raise RuntimeError(f"cannot read {sample['image']}")
                images.append(image)
            batch_started = time.monotonic()
            error = ""
            predictions = None
            for attempt in range(1, args.retries + 1):
                try:
                    payload = vision._request_json(
                        PROMPT, images, temperature=0.0,
                        max_tokens=max(700, len(batch) * 100),
                    )
                    predictions = normalized_predictions(payload, len(batch))
                    break
                except Exception as exc:
                    error = f"{type(exc).__name__}: {str(exc)[:180]}"
                    if attempt < args.retries:
                        time.sleep(min(12.0, 1.5 * (2 ** (attempt - 1))))
            # A multi-image response can occasionally omit an item. Preserve
            # the benchmark sample by retrying that failed batch image by image.
            if predictions is None:
                predictions = []
                for image in images:
                    single = None
                    single_error = error
                    for attempt in range(1, args.retries + 1):
                        try:
                            payload = vision._request_json(
                                PROMPT, [image], temperature=0.0, max_tokens=700,
                            )
                            single = normalized_predictions(payload, 1)[0]
                            break
                        except Exception as exc:
                            single_error = f"{type(exc).__name__}: {str(exc)[:180]}"
                            if attempt < args.retries:
                                time.sleep(min(12.0, 1.5 * (2 ** (attempt - 1))))
                    predictions.append(single or {
                        "label": "error", "category": "error",
                        "confidence": 0.0, "name_vi": "", "error": single_error,
                    })
            batch_ms = (time.monotonic() - batch_started) * 1000
            hw = hardware_sample()
            for local_index, (sample, prediction) in enumerate(zip(batch, predictions)):
                truth = sample["label"]
                truth_category = sample["category"]
                predicted = prediction["label"]
                row = {
                    "sample_index": offset + local_index,
                    "test_time": sample["test_time"],
                    "observed_at": datetime.now(timezone.utc).astimezone().isoformat(),
                    "image": sample["image"],
                    "truth": truth,
                    "predicted": predicted,
                    "truth_category": truth_category,
                    "predicted_category": prediction["category"],
                    "correct": prediction["category"] == truth_category,
                    "material_correct": predicted == truth,
                    "confidence": prediction["confidence"],
                    "name_vi": prediction["name_vi"],
                    "batch": offset // args.batch_size,
                    "batch_latency_ms": round(batch_ms, 1),
                    "error": prediction.get("error", error) if predicted == "error" else "",
                    "hardware": hw,
                }
                rows.append(row)
                log.write(json.dumps(row, ensure_ascii=False) + "\n")
            correct = sum(row["correct"] for row in rows)
            print(
                f"[{len(rows):04d}/{len(samples)}] correct={correct} "
                f"accuracy={correct / len(rows):.4f} temp={hw['temp_c']}C "
                f"batch={batch_ms:.0f}ms",
                flush=True,
            )
            if offset + len(batch) < len(samples):
                time.sleep(max(0.0, args.inter_batch_seconds))

    confusion = defaultdict(Counter)
    for row in rows:
        confusion[row["truth"]][row["predicted"]] += 1
    correct = sum(row["correct"] for row in rows)
    material_correct = sum(row["material_correct"] for row in rows)
    temperatures = [
        row["hardware"]["temp_c"] for row in rows
        if row["hardware"]["temp_c"] is not None
    ]
    summary = {
        "dataset": manifest.get("dataset"),
        "source": manifest.get("source"),
        "selection_seed": manifest.get("selection_seed"),
        "model": args.model,
        "total": len(rows),
        "correct": correct,
        "incorrect": len(rows) - correct,
        "accuracy": correct / len(rows) if rows else 0.0,
        "material_correct": material_correct,
        "material_accuracy": material_correct / len(rows) if rows else 0.0,
        "target_correct": 980,
        "target_met": correct >= 980,
        "elapsed_seconds": round(time.monotonic() - started_wall, 2),
        "max_temp_c": max(temperatures) if temperatures else None,
        "throttled_samples": sum(
            row["hardware"]["throttled"] not in {"throttled=0x0", "unavailable"}
            for row in rows
        ),
        "pi5_health_failures": sum(not row["hardware"]["pi5_app_ok"] for row in rows),
        "pi4_health_failures": sum(not row["hardware"]["pi4_badge_ok"] for row in rows),
        "errors": sum(row["predicted"] == "error" for row in rows),
        "confusion": {key: dict(value) for key, value in confusion.items()},
        "log": jsonl_path.name,
    }
    args.output.write_text(
        json.dumps({"summary": summary, "rows": rows}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    return 0 if summary["target_met"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
