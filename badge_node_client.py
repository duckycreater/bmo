"""Non-blocking LAN client for the dedicated Raspberry Pi 4 badge node."""
from __future__ import annotations

import json
import logging
import re
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Callable, Optional

import cv2
import numpy as np

from utils import BadgeInfo

logger = logging.getLogger(__name__)

_CLASS_RE = re.compile(r"^(?:[6-9]|1[0-2])[A-Z]\d{1,2}$")


@dataclass(frozen=True)
class BadgeNodeSnapshot:
    badge: BadgeInfo
    state: str
    connected: bool
    event_key: str = ""
    confidence: float = 0.0
    latency_ms: float = 0.0
    reason: str = ""
    updated_at: float = 0.0
    observed_at_ms: int = 0
    source_camera: str = "pi4_camera"
    guidance_code: str = "SHOW_BADGE"
    guidance_text: str = "Đưa phù hiệu vào vùng giữa camera."
    badge_aligned: bool = False
    ocr_attempts: int = 0

    def as_dict(self) -> dict:
        return {
            "state": self.state,
            "connected": self.connected,
            "event_key": self.event_key,
            "confidence": self.confidence,
            "latency_ms": self.latency_ms,
            "reason": self.reason,
            "student_name": self.badge.student_name,
            "class_name": self.badge.class_name,
            "found": self.badge.found,
            "observed_at_ms": self.observed_at_ms,
            "source_camera": self.source_camera,
            "guidance_code": self.guidance_code,
            "guidance_text": self.guidance_text,
            "badge_aligned": self.badge_aligned,
            "ocr_attempts": self.ocr_attempts,
        }


class BadgeNodeClient:
    """Poll Pi 4 in a background thread so camera/UI latency is unaffected."""

    def __init__(
        self,
        base_url: str,
        poll_seconds: float = 0.25,
        timeout_seconds: float = 0.6,
        disconnect_grace_seconds: float = 2.0,
        fetcher: Optional[Callable[[], dict]] = None,
        clearer: Optional[Callable[[], None]] = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.poll_seconds = max(0.10, poll_seconds)
        self.timeout_seconds = max(0.15, timeout_seconds)
        self.disconnect_grace_seconds = max(0.0, disconnect_grace_seconds)
        self._fetcher = fetcher or self._http_fetch
        self._clearer = clearer or self._http_clear
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._clear_requested = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._last_success = float("-inf")
        self._snapshot = BadgeNodeSnapshot(
            BadgeInfo(None, None, False), "connecting", False, reason="starting"
        )

    def start(self) -> None:
        if self._thread and self._thread.is_alive():
            return
        self._stop.clear()
        self._thread = threading.Thread(
            target=self._loop, name="pi4-badge-client", daemon=True
        )
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=2.0)

    def snapshot(self) -> BadgeNodeSnapshot:
        with self._lock:
            return self._snapshot

    def request_clear(self) -> None:
        """Clear Pi 4 after an event without blocking the Pi 5 display loop."""
        self._clear_requested.set()

    def recognize_snapshot(self, frame: np.ndarray) -> dict:
        """Send one explicit high-resolution still to the Pi 4 vision node."""
        if frame is None or frame.size == 0:
            raise ValueError("empty badge snapshot")
        ok, encoded = cv2.imencode(
            ".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 94]
        )
        if not ok:
            raise ValueError("could not encode badge snapshot")
        payload = encoded.tobytes()
        request = urllib.request.Request(
            f"{self.base_url}/api/recognize-snapshot",
            data=payload,
            method="POST",
            headers={
                "Content-Type": "image/jpeg",
                "Content-Length": str(len(payload)),
                "Accept": "application/json",
                "Connection": "close",
            },
        )
        with urllib.request.urlopen(request, timeout=45.0) as response:
            body = json.loads(response.read(32 * 1024).decode("utf-8"))
            if response.status != 200:
                raise RuntimeError(f"badge snapshot returned HTTP {response.status}")
            return body

    def poll_once(self) -> BadgeNodeSnapshot:
        started = time.monotonic()
        try:
            payload = self._fetcher()
            latency_ms = (time.monotonic() - started) * 1000.0
            current = self._parse(payload, latency_ms)
            self._last_success = time.monotonic()
            with self._lock:
                self._snapshot = current
            return current
        except Exception as exc:
            now = time.monotonic()
            with self._lock:
                previous = self._snapshot
                if now - self._last_success <= self.disconnect_grace_seconds:
                    return previous
                self._snapshot = BadgeNodeSnapshot(
                    BadgeInfo(None, None, False),
                    "offline",
                    False,
                    reason=type(exc).__name__,
                    updated_at=now,
                )
                return self._snapshot

    def _loop(self) -> None:
        while not self._stop.is_set():
            if self._clear_requested.is_set():
                try:
                    self._clearer()
                except Exception as exc:
                    logger.warning("Could not clear Pi 4 badge session: %s", exc)
                finally:
                    self._clear_requested.clear()
            previous = self.snapshot()
            current = self.poll_once()
            if current.state != previous.state or current.event_key != previous.event_key:
                logger.info(
                    "Pi 4 badge node: state=%s connected=%s student=%s class=%s latency=%.0fms",
                    current.state,
                    current.connected,
                    current.badge.student_name or "-",
                    current.badge.class_name or "-",
                    current.latency_ms,
                )
            self._stop.wait(self.poll_seconds)

    def _parse(self, payload: dict, latency_ms: float) -> BadgeNodeSnapshot:
        if not isinstance(payload, dict):
            raise ValueError("badge node returned non-object JSON")
        status = str(payload.get("status", "")).upper()
        fresh = payload.get("fresh") is True
        name = " ".join(str(payload.get("student_name", "")).split()).strip()
        school_class = re.sub(r"\s+", "", str(payload.get("class_name", ""))).upper()
        confidence = max(0.0, min(1.0, float(payload.get("confidence", 0.0))))
        reason = str(payload.get("reason", ""))[:120]
        event_key = str(payload.get("key", ""))[:240]
        now = time.monotonic()
        observed_at_ms = int(payload.get("observed_at_ms") or time.time() * 1000)
        source_camera = str(payload.get("source_camera") or "pi4_camera")[:80]
        guidance_code = str(payload.get("guidance_code") or "SHOW_BADGE")[:40]
        guidance_text = str(payload.get("guidance_text") or "Đưa phù hiệu vào vùng giữa camera.")[:180]
        badge_aligned = payload.get("badge_aligned") is True
        ocr_attempts = max(0, int(payload.get("ocr_attempts") or 0))

        if (
            status == "ACCEPTED"
            and fresh
            and 2 <= len(name) <= 80
            and _CLASS_RE.fullmatch(school_class)
            and confidence >= 0.60
        ):
            return BadgeNodeSnapshot(
                BadgeInfo(name, school_class, True, raw_text="pi4_badge_node"),
                "identified",
                True,
                event_key=event_key,
                confidence=confidence,
                latency_ms=latency_ms,
                reason=reason,
                updated_at=now,
                observed_at_ms=observed_at_ms,
                source_camera=source_camera,
                guidance_code=guidance_code,
                guidance_text=guidance_text,
                badge_aligned=badge_aligned,
                ocr_attempts=ocr_attempts,
            )
        uncertain = status == "UNCERTAIN" and reason not in {"", "waiting", "cleared"}
        return BadgeNodeSnapshot(
            BadgeInfo(None, None, False),
            "uncertain" if uncertain else "scanning",
            True,
            confidence=confidence,
            latency_ms=latency_ms,
            reason=reason or ("stale" if status == "ACCEPTED" else "waiting"),
            updated_at=now,
            guidance_code=guidance_code,
            guidance_text=guidance_text,
            badge_aligned=badge_aligned,
            ocr_attempts=ocr_attempts,
        )

    def _http_fetch(self) -> dict:
        request = urllib.request.Request(
            f"{self.base_url}/api/identity",
            headers={"Accept": "application/json", "Connection": "close"},
        )
        with urllib.request.urlopen(request, timeout=self.timeout_seconds) as response:
            if response.status != 200:
                raise urllib.error.HTTPError(
                    request.full_url, response.status, "badge node error", response.headers, None
                )
            return json.loads(response.read(16 * 1024).decode("utf-8"))

    def _http_clear(self) -> None:
        request = urllib.request.Request(
            f"{self.base_url}/api/clear",
            data=b"",
            method="POST",
            headers={"Content-Length": "0", "Connection": "close"},
        )
        with urllib.request.urlopen(request, timeout=self.timeout_seconds) as response:
            if response.status != 200:
                raise RuntimeError(f"badge clear returned HTTP {response.status}")
