"""Picamera2 wrapper.

Falls back to a synthetic frame source when `picamera2` is not available
(e.g. on x86 dev boxes). This lets the rest of the pipeline boot end-to-end
during smoke tests.
"""
from __future__ import annotations

import logging
import threading
import time
from dataclasses import dataclass
from typing import Optional

import cv2
import numpy as np

from config import get_config

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class FramePacket:
    """A frame plus the camera metadata needed by optical measurements."""

    frame: np.ndarray
    sensor_timestamp_ns: int
    exposure_us: float
    gain: float
    lens_position: Optional[float]
    monotonic_time: float


class _SyntheticCamera:
    """Generates a moving test pattern. Used when Picamera2 isn't installed.

    The pattern slowly scrolls so the rest of the pipeline can verify that
    frames are actually changing without a real camera attached.
    """

    def __init__(self, width: int, height: int, fps: int) -> None:
        self._width = width
        self._height = height
        self._delay = max(1, int(1000 / max(1, fps)))
        self._tick = 0

    def start(self) -> None:
        logger.warning(
            "Picamera2 not available — using _SyntheticCamera. "
            "This is for smoke tests only; the real camera will be used on the Pi."
        )

    def capture_array(self) -> np.ndarray:  # pragma: no cover (visual only)
        import time

        self._tick = (self._tick + 1) % 256
        frame = np.zeros((self._height, self._width, 3), dtype=np.uint8)
        # Solid color background that shifts slowly.
        frame[..., 0] = (self._tick * 1) % 256
        frame[..., 1] = (self._tick * 2) % 256
        frame[..., 2] = (self._tick * 3) % 256
        cv2.putText(
            frame,
            "SYNTHETIC FRAME (no camera)",
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 255),
            2,
        )
        time.sleep(self._delay / 1000.0)
        return frame

    def stop(self) -> None:
        return None

    def close(self) -> None:
        self.stop()


class _UnavailableCamera:
    """Keeps the fullscreen kiosk alive when the CSI camera is disconnected."""

    def __init__(self, width: int, height: int, error: str) -> None:
        self._width = width
        self._height = height
        self._error = error

    def start(self) -> None:
        logger.error("Camera unavailable; showing recovery screen: %s", self._error)

    def capture_array(self) -> np.ndarray:
        frame = np.zeros((self._height, self._width, 3), dtype=np.uint8)
        frame[:] = (28, 24, 38)
        cv2.putText(
            frame, "KHONG THAY CAMERA", (70, self._height // 2 - 28),
            cv2.FONT_HERSHEY_SIMPLEX, 1.0, (90, 110, 255), 2, cv2.LINE_AA,
        )
        cv2.putText(
            frame, "Tat nguon va gan lai cap CSI", (92, self._height // 2 + 18),
            cv2.FONT_HERSHEY_SIMPLEX, 0.62, (220, 220, 230), 1, cv2.LINE_AA,
        )
        cv2.putText(
            frame, "App se tu mo lai khi bat may", (95, self._height // 2 + 52),
            cv2.FONT_HERSHEY_SIMPLEX, 0.52, (165, 175, 185), 1, cv2.LINE_AA,
        )
        return frame

    def stop(self) -> None:
        return None

    def close(self) -> None:
        return None


class Camera:
    """Context-managed camera wrapper.

    Returns RGB frames from Picamera2. We convert to BGR for OpenCV consumers
    so that the rest of the codebase stays color-space consistent.
    """

    def __init__(self, width: Optional[int] = None, height: Optional[int] = None,
                 fps: Optional[int] = None) -> None:
        cfg = get_config()
        self._width = width if width is not None else cfg.camera_width
        self._height = height if height is not None else cfg.camera_height
        self._fps = fps if fps is not None else cfg.camera_fps
        self._event_width = cfg.event_camera_width
        self._event_height = cfg.event_camera_height
        self._cam = None
        self._is_synthetic = False

    def open(self) -> None:
        if self._cam is not None:
            return
        try:
            from picamera2 import Picamera2  # type: ignore
        except Exception as exc:
            logger.warning("picamera2 import failed (%s) — falling back to synthetic source", exc)
            self._cam = _SyntheticCamera(self._width, self._height, self._fps)
            self._is_synthetic = True
            self._cam.start()
            return

        picam = None
        try:
            picam = Picamera2()
            # Camera Module 3 (IMX708) has autofocus.  Keep it continuous so
            # the badge and the bin mouth remain readable when the camera is
            # hand-held during setup.  Older modules simply ignore this
            # control when the libcamera stack does not expose it.
            controls = {"FrameRate": float(self._fps)}
            try:
                from libcamera import controls as libcamera_controls  # type: ignore
                controls["AfMode"] = libcamera_controls.AfModeEnum.Continuous
            except Exception:
                pass
            config = picam.create_video_configuration(
                # The low-resolution stream keeps preview and YOLO fast. The main
                # stream is captured only for an event, giving Groq/OCR four times
                # as many pixels without slowing every inference.
                main={"size": (self._event_width, self._event_height), "format": "RGB888"},
                # Picamera2 requires the low-resolution stream to use YUV.
                lores={"size": (self._width, self._height), "format": "YUV420"},
                controls=controls,
            )
            picam.configure(config)
            picam.start()
            self._cam = picam
        except Exception as exc:
            if picam is not None:
                try:
                    picam.close()
                except Exception:
                    pass
            self._cam = _UnavailableCamera(self._width, self._height, str(exc))
            self._is_synthetic = True
            self._cam.start()
            return
        logger.info(
            "Picamera2 opened: preview=%dx%d, event=%dx%d @ %d fps",
            self._width, self._height, self._event_width, self._event_height, self._fps,
        )

    def close(self) -> None:
        if self._cam is None:
            return
        try:
            self._cam.close()
        except Exception as exc:  # pragma: no cover - hardware-specific
            logger.warning("Error closing camera: %s", exc)
        self._cam = None

    def get_frame(self) -> np.ndarray:
        """Capture one frame and return it as a BGR numpy array."""
        return self.get_frame_packet().frame

    def get_frame_packet(self) -> FramePacket:
        """Capture preview plus sensor timing/exposure metadata.

        ``get_frame()`` remains the compatibility API.  Picamera2 requests are
        used here so the array and metadata originate from the same exposure.
        """
        if self._cam is None:
            raise RuntimeError("Camera not opened — call open() first")
        captured_at = time.monotonic()
        if self._is_synthetic:
            rgb = self._cam.capture_array()
            return FramePacket(
                frame=self._rgb_to_bgr(rgb),
                sensor_timestamp_ns=time.monotonic_ns(),
                exposure_us=0.0,
                gain=1.0,
                lens_position=None,
                monotonic_time=captured_at,
            )
        request = self._cam.capture_request()
        try:
            yuv = request.make_array("lores")
            metadata = request.get_metadata() or {}
        finally:
            request.release()
        bgr = cv2.cvtColor(yuv, cv2.COLOR_YUV2BGR_I420)
        # Picamera2 may expose the lores YUV buffer with an aligned row
        # stride wider than the configured stream (notably on Pi 5/PiSP).
        # OpenCV treats that padded stride as visible pixels, so crop back to
        # the requested logical dimensions before any detector/ROI math.
        bgr = bgr[: self._height, : self._width]
        if not bgr.flags["C_CONTIGUOUS"]:
            bgr = np.ascontiguousarray(bgr)
        return FramePacket(
            frame=bgr,
            sensor_timestamp_ns=int(metadata.get("SensorTimestamp", time.monotonic_ns())),
            exposure_us=float(metadata.get("ExposureTime", 0.0)),
            gain=float(metadata.get("AnalogueGain", metadata.get("DigitalGain", 1.0))),
            lens_position=(
                float(metadata["LensPosition"])
                if metadata.get("LensPosition") is not None else None
            ),
            monotonic_time=captured_at,
        )

    def lock_auto_controls(self, packet: FramePacket) -> bool:
        """Freeze radiometry for a reflectance burst when hardware supports it."""
        if self._cam is None or self._is_synthetic or not hasattr(self._cam, "set_controls"):
            return False
        controls = {"AeEnable": False, "AwbEnable": False}
        if packet.exposure_us > 0:
            controls["ExposureTime"] = int(packet.exposure_us)
        if packet.gain > 0:
            controls["AnalogueGain"] = float(packet.gain)
        try:
            self._cam.set_controls(controls)
            return True
        except Exception as exc:  # pragma: no cover - hardware-specific
            logger.warning("Could not lock camera radiometry: %s", exc)
            return False

    def restore_auto_controls(self) -> None:
        if self._cam is None or self._is_synthetic or not hasattr(self._cam, "set_controls"):
            return
        try:
            self._cam.set_controls({"AeEnable": True, "AwbEnable": True})
        except Exception as exc:  # pragma: no cover - hardware-specific
            logger.warning("Could not restore camera auto controls: %s", exc)

    def get_event_frame(self) -> np.ndarray:
        """Capture the high-resolution stream for OCR and Groq vision."""
        if self._cam is None:
            raise RuntimeError("Camera not opened — call open() first")
        if self._is_synthetic:
            rgb = self._cam.capture_array()
        else:
            rgb = self._cam.capture_array("main")
        return self._rgb_to_bgr(rgb)

    def capture_snapshot(self, autofocus_seconds: float = 0.65) -> FramePacket:
        """Autofocus and capture one metadata-aligned high-resolution frame."""
        if self._cam is None:
            raise RuntimeError("Camera not opened — call open() first")
        captured_at = time.monotonic()
        if self._is_synthetic:
            rgb = self._cam.capture_array()
            return FramePacket(
                self._rgb_to_bgr(rgb), time.monotonic_ns(), 0.0, 1.0, None,
                captured_at,
            )
        try:
            from libcamera import controls as libcamera_controls  # type: ignore
            self._cam.set_controls({
                "AfMode": libcamera_controls.AfModeEnum.Auto,
                "AfTrigger": libcamera_controls.AfTriggerEnum.Start,
            })
            time.sleep(max(0.0, autofocus_seconds))
        except Exception as exc:
            logger.debug("Snapshot autofocus unavailable: %s", exc)
        request = self._cam.capture_request()
        try:
            rgb = request.make_array("main")
            metadata = request.get_metadata() or {}
        finally:
            request.release()
        try:
            from libcamera import controls as libcamera_controls  # type: ignore
            self._cam.set_controls({"AfMode": libcamera_controls.AfModeEnum.Continuous})
        except Exception:
            pass
        return FramePacket(
            frame=self._rgb_to_bgr(rgb),
            sensor_timestamp_ns=int(metadata.get("SensorTimestamp", time.monotonic_ns())),
            exposure_us=float(metadata.get("ExposureTime", 0.0)),
            gain=float(metadata.get("AnalogueGain", metadata.get("DigitalGain", 1.0))),
            lens_position=(
                float(metadata["LensPosition"])
                if metadata.get("LensPosition") is not None else None
            ),
            monotonic_time=captured_at,
        )

    def capture_snapshot_burst(
        self,
        count: int = 7,
        autofocus_seconds: float = 0.55,
        interval_seconds: float = 0.025,
    ) -> list[FramePacket]:
        """Capture a metadata-aligned high-resolution burst after one AF cycle.

        Autofocus is triggered only once. Re-triggering it for every exposure
        would deliberately move the lens and destroy the multi-frame geometric
        model. Exposure/gain remain recorded per frame so the fusion stage can
        audit radiometric stability instead of assuming it.
        """
        if self._cam is None:
            raise RuntimeError("Camera not opened — call open() first")
        count = min(9, max(3, int(count)))
        interval_seconds = min(0.12, max(0.0, float(interval_seconds)))
        if self._is_synthetic:
            packets = []
            for _ in range(count):
                captured_at = time.monotonic()
                rgb = self._cam.capture_array()
                packets.append(FramePacket(
                    self._rgb_to_bgr(rgb), time.monotonic_ns(), 0.0, 1.0,
                    None, captured_at,
                ))
            return packets
        try:
            from libcamera import controls as libcamera_controls  # type: ignore
            self._cam.set_controls({
                "AfMode": libcamera_controls.AfModeEnum.Auto,
                "AfTrigger": libcamera_controls.AfTriggerEnum.Start,
            })
            time.sleep(max(0.0, autofocus_seconds))
        except Exception as exc:
            logger.debug("Burst autofocus unavailable: %s", exc)

        packets: list[FramePacket] = []
        try:
            for index in range(count):
                captured_at = time.monotonic()
                request = self._cam.capture_request()
                try:
                    rgb = request.make_array("main")
                    metadata = request.get_metadata() or {}
                finally:
                    request.release()
                packets.append(FramePacket(
                    frame=self._rgb_to_bgr(rgb),
                    sensor_timestamp_ns=int(
                        metadata.get("SensorTimestamp", time.monotonic_ns())
                    ),
                    exposure_us=float(metadata.get("ExposureTime", 0.0)),
                    gain=float(metadata.get(
                        "AnalogueGain", metadata.get("DigitalGain", 1.0)
                    )),
                    lens_position=(
                        float(metadata["LensPosition"])
                        if metadata.get("LensPosition") is not None else None
                    ),
                    monotonic_time=captured_at,
                ))
                if index + 1 < count and interval_seconds:
                    time.sleep(interval_seconds)
        finally:
            try:
                from libcamera import controls as libcamera_controls  # type: ignore
                self._cam.set_controls({
                    "AfMode": libcamera_controls.AfModeEnum.Continuous
                })
            except Exception:
                pass
        return packets

    @staticmethod
    def _rgb_to_bgr(rgb: np.ndarray) -> np.ndarray:
        if rgb.ndim != 3 or rgb.shape[2] != 3:
            raise RuntimeError(f"Unexpected frame shape from camera: {rgb.shape}")
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        if not bgr.flags["C_CONTIGUOUS"]:
            bgr = np.ascontiguousarray(bgr)
        return bgr

    def __enter__(self) -> "Camera":
        self.open()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()


# ---------------------------------------------------------------------------
# Module-level convenience (process-wide single camera instance)
# ---------------------------------------------------------------------------
_camera_lock = threading.Lock()
_camera: Optional[Camera] = None


def get_camera() -> Camera:
    """Return the shared Camera instance, opening it on first call."""
    global _camera
    with _camera_lock:
        if _camera is None:
            _camera = Camera()
            _camera.open()
        return _camera


def shutdown_camera() -> None:
    """Close the shared camera (call from signal handlers / at shutdown)."""
    global _camera
    with _camera_lock:
        if _camera is not None:
            _camera.close()
            _camera = None


def get_frame() -> np.ndarray:
    """Capture one frame from the shared camera."""
    return get_camera().get_frame()


def get_frame_packet() -> FramePacket:
    """Capture one metadata-aligned frame from the shared camera."""
    return get_camera().get_frame_packet()
