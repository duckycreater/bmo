"""Pi-only 30/60/120 FPS camera benchmark using the app's dual streams."""
from __future__ import annotations

import argparse
import json
import subprocess
import time


def throttled() -> str:
    try:
        return subprocess.check_output(
            ["vcgencmd", "get_throttled"], text=True, timeout=2
        ).strip()
    except Exception:
        return "unavailable"


def benchmark(target_fps: int, seconds: float, preview, event) -> dict:
    from picamera2 import Picamera2  # type: ignore

    camera = Picamera2()
    result = {"target_fps": target_fps, "success": False}
    try:
        configuration = camera.create_video_configuration(
            main={"size": tuple(event), "format": "RGB888"},
            lores={"size": tuple(preview), "format": "YUV420"},
            controls={"FrameRate": float(target_fps)},
        )
        camera.configure(configuration)
        camera.start()
        timestamps = []
        deadline = time.monotonic() + seconds
        while time.monotonic() < deadline:
            request = camera.capture_request()
            try:
                request.make_array("lores")
                metadata = request.get_metadata() or {}
                timestamps.append(int(metadata.get("SensorTimestamp", 0)))
            finally:
                request.release()
        valid = [value for value in timestamps if value > 0]
        duration = (valid[-1] - valid[0]) / 1e9 if len(valid) > 1 else seconds
        intervals = [b - a for a, b in zip(valid, valid[1:])]
        result.update({
            "success": True,
            "frames": len(timestamps),
            "measured_fps": (len(valid) - 1) / max(1e-6, duration),
            "max_gap_ms": max(intervals, default=0) / 1e6,
            "throttled": throttled(),
        })
    except Exception as exc:
        result["error"] = str(exc)
    finally:
        try:
            camera.stop()
            camera.close()
        except Exception:
            pass
    return result


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--fps", nargs="+", type=int, default=[30, 60, 120])
    parser.add_argument("--seconds", type=float, default=8.0)
    parser.add_argument("--preview", nargs=2, type=int, default=[640, 480])
    parser.add_argument("--event", nargs=2, type=int, default=[1280, 960])
    args = parser.parse_args()
    results = [
        benchmark(value, args.seconds, args.preview, args.event)
        for value in args.fps
    ]
    print(json.dumps(results, ensure_ascii=False, indent=2))
    return 0 if any(row["success"] for row in results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
