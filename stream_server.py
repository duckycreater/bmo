"""MJPEG HTTP stream server.

Exposes the latest processed frame + event overlay so the user can view the
camera + detection results from any browser on the same network:

    http://<pi-ip>:8000/        -> HTML page with <img> tag
    http://<pi-ip>:8000/stream  -> raw MJPEG (multipart/x-mixed-replace)
    http://<pi-ip>:8000/status  -> JSON with last event + uptime

Run inside the main app.py process via `_start_stream_server()`.
Uses only the stdlib (`http.server` + `threading`) so it adds no deps.
"""
from __future__ import annotations

import json
import logging
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Optional

import cv2
import numpy as np

from config import get_config

logger = logging.getLogger("stream_server")


# ---------------------------------------------------------------------------
# Shared frame state
# ---------------------------------------------------------------------------
class _FrameHub:
    """Thread-safe holder for the latest annotated frame + last event."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._frame: Optional[np.ndarray] = None
        self._raw_frame: Optional[np.ndarray] = None
        self._identity_jpeg: Optional[bytes] = None
        self._identity_jpeg_at: float = 0.0
        self._jpeg: Optional[bytes] = None
        self._jpeg_at: float = 0.0
        self._last_event: Optional[dict] = None
        self._detections: list[dict] = []
        self._identity: dict = {}
        self._start_at: float = time.monotonic()
        self._frame_count: int = 0
        self._min_jpeg_interval = 1.0 / get_config().stream_max_fps

    def update(self, frame_bgr: np.ndarray, detections=None, raw_frame=None) -> None:
        """Count every display frame but throttle costly MJPEG encoding."""
        now = time.monotonic()
        with self._lock:
            self._frame = frame_bgr
            if raw_frame is not None:
                self._raw_frame = raw_frame.copy()
            self._frame_count += 1
            if detections is not None:
                self._detections = [
                    {
                        "class": item.class_name,
                        "confidence": round(float(item.confidence), 4),
                        "bbox": [round(float(v), 1) for v in item.bbox],
                    }
                    for item in detections
                ]
            if now - self._jpeg_at < self._min_jpeg_interval:
                return
        ok, buf = cv2.imencode(".jpg", frame_bgr, [cv2.IMWRITE_JPEG_QUALITY, 80])
        with self._lock:
            if ok:
                self._jpeg = buf.tobytes()
                self._jpeg_at = now

    def set_event(self, event: dict) -> None:
        with self._lock:
            self._last_event = event

    def set_identity_frame(self, frame_bgr: np.ndarray) -> bool:
        """Publish a high-resolution, unannotated frame for Pi 4 badge OCR."""
        ok, buf = cv2.imencode(".jpg", frame_bgr, [cv2.IMWRITE_JPEG_QUALITY, 94])
        if not ok:
            return False
        with self._lock:
            self._identity_jpeg = buf.tobytes()
            self._identity_jpeg_at = time.monotonic()
        return True

    def identity_frame_snapshot(self) -> tuple[Optional[bytes], float]:
        with self._lock:
            return self._identity_jpeg, self._identity_jpeg_at

    def set_identity(self, identity: dict) -> None:
        with self._lock:
            self._identity = dict(identity)

    def identity(self) -> dict:
        with self._lock:
            return dict(self._identity)

    def detections(self) -> list[dict]:
        with self._lock:
            return list(self._detections)

    def snapshot(self) -> tuple[Optional[bytes], Optional[dict], int, float]:
        with self._lock:
            return (
                self._jpeg,
                self._last_event,
                self._frame_count,
                time.monotonic() - self._start_at,
            )

    def raw_snapshot(self) -> Optional[np.ndarray]:
        with self._lock:
            return None if self._raw_frame is None else self._raw_frame.copy()


HUB = _FrameHub()


# ---------------------------------------------------------------------------
# HTTP handler
# ---------------------------------------------------------------------------
_HTML_PAGE = """<!doctype html>
<html><head>
<meta charset="utf-8">
<title>Smart Trash Bin</title>
<style>
  body { background:#111; color:#eee; font-family:system-ui; margin:0; padding:20px; }
  h1 { margin:0 0 12px 0; font-size:18px; }
  .frame { display:inline-block; border:2px solid #333; border-radius:8px; overflow:hidden; }
  img { display:block; max-width:100%; }
  .meta { margin-top:16px; font-size:13px; color:#aaa; }
  .event { background:#1a3a1a; border:1px solid #2a5a2a; padding:10px; border-radius:6px; margin-top:10px; }
  .event b { color:#7fdf7f; }
</style>
<meta http-equiv="refresh" content="30">
</head><body>
<h1>Smart Trash Bin — live preview</h1>
<div class="frame"><img src="/stream" alt="stream"></div>
<div class="meta">
  <div>URL: <code>http://&lt;pi-ip&gt;:8000/stream</code> (MJPEG)</div>
  <div id="status">Frames: <span id="fc">--</span> · Uptime: <span id="up">--</span>s</div>
  <div class="event" id="event">No event yet.</div>
</div>
<script>
  setInterval(async () => {
    try {
      const r = await fetch('/status');
      const j = await r.json();
      document.getElementById('fc').textContent = j.frame_count;
      document.getElementById('up').textContent = j.uptime.toFixed(0);
      if (j.last_event) {
        const e = j.last_event;
        const verdict = e.is_correct === true ? 'ĐÚNG' : (e.is_correct === false ? 'SAI' : 'CHƯA RÕ');
        document.getElementById('event').innerHTML =
          '<b>' + (e.student_name || '?') + '</b> lớp ' + (e.class_name || '?') +
          ' vừa vứt <b>' + (e.waste_type_vi || e.waste_type || '?') + '</b>' +
          ' · nhóm ' + (e.waste_category || '?') +
          ' · bên ' + (e.actual_side || '?') + ': <b>' + verdict + '</b>' +
          ' · điểm ' + (e.score_delta >= 0 ? '+' : '') + e.score_delta +
          ' · tổng ' + (e.score_total ?? '?') +
          ' (confidence ' + (e.confidence * 100).toFixed(1) + '%)';
      }
    } catch (err) {}
  }, 1000);
</script>
</body></html>
"""


class _Handler(BaseHTTPRequestHandler):
    # Silence the default per-request log; we have the app logger.
    def log_message(self, fmt: str, *args) -> None:
        logger.debug("stream: " + fmt, *args)

    def _send_bytes(self, body: bytes, content_type: str, status: int = 200) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:  # noqa: N802 (stdlib API)
        path = self.path.split("?", 1)[0]
        if path == "/" or path == "/index.html":
            self._send_bytes(_HTML_PAGE.encode("utf-8"), "text/html; charset=utf-8")
            return
        if path == "/status":
            jpeg, event, count, uptime = HUB.snapshot()
            payload = json.dumps({
                "frame_count": count,
                "uptime": uptime,
                "last_event": event,
                "detections": HUB.detections(),
                "identity": HUB.identity(),
                "jpeg_age_s": (time.monotonic() - HUB._jpeg_at) if jpeg else None,
            }).encode("utf-8")
            self._send_bytes(payload, "application/json")
            return
        if path == "/snapshot.jpg":
            jpeg, _, _, _ = HUB.snapshot()
            if jpeg is None:
                self._send_bytes(b"frame not ready", "text/plain", status=503)
            else:
                self._send_bytes(jpeg, "image/jpeg")
            return
        if path == "/raw.jpg":
            raw = HUB.raw_snapshot()
            if raw is None:
                self._send_bytes(b"frame not ready", "text/plain", status=503)
            else:
                ok, buf = cv2.imencode(".jpg", raw, [cv2.IMWRITE_JPEG_QUALITY, 88])
                if not ok:
                    self._send_bytes(b"encode failed", "text/plain", status=500)
                else:
                    self._send_bytes(buf.tobytes(), "image/jpeg")
            return
        if path == "/identity-frame.jpg":
            jpeg, captured_at = HUB.identity_frame_snapshot()
            if jpeg is None or time.monotonic() - captured_at > 3.0:
                self._send_bytes(b"identity frame not ready", "text/plain", status=503)
            else:
                self._send_bytes(jpeg, "image/jpeg")
            return
        if path == "/stream":
            self._stream_mjpeg()
            return
        if path == "/health":
            self._send_bytes(b"ok", "text/plain")
            return
        self._send_bytes(b"not found", "text/plain", status=404)

    def _stream_mjpeg(self) -> None:
        """Send frames as multipart/x-mixed-replace MJPEG."""
        self.send_response(200)
        self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
        self.send_header("Cache-Control", "no-store, no-cache, must-revalidate")
        self.send_header("Pragma", "no-cache")
        self.end_headers()
        boundary = b"--frame\r\n"
        try:
            while True:
                jpeg, _, _, _ = HUB.snapshot()
                if jpeg is None:
                    time.sleep(0.05)
                    continue
                chunk = (
                    boundary
                    + b"Content-Type: image/jpeg\r\n"
                    + f"Content-Length: {len(jpeg)}\r\n\r\n".encode()
                    + jpeg
                    + b"\r\n"
                )
                try:
                    self.wfile.write(chunk)
                    self.wfile.flush()
                except (BrokenPipeError, ConnectionResetError):
                    return
                # Cap at ~20 fps for the stream — YOLO runs at camera fps anyway.
                time.sleep(0.05)
        except Exception:
            return


# ---------------------------------------------------------------------------
# Lifecycle
# ---------------------------------------------------------------------------
def _start_stream_server(host: str, port: int) -> ThreadingHTTPServer:
    httpd = ThreadingHTTPServer((host, port), _Handler)
    t = threading.Thread(target=httpd.serve_forever, name="mjpeg-stream", daemon=True)
    t.start()
    logger.info("MJPEG stream server started at http://%s:%s/", host, port)
    logger.info("Open http://<pi-ip>:%s/ in your browser to view live preview.", port)
    return httpd
