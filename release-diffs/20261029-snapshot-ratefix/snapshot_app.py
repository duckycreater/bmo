"""Snapshot-first Pi 5 kiosk with cloud-seeded local bin-mouth tracking.

YOLO, motion scoring, Flux Gate and the reflectance scanner stay disabled. The
Pi 5 locally tracks the two mouths after Groq has semantically verified them.
"""
from __future__ import annotations

import logging
import time
import uuid
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import replace
from typing import Optional

import cv2
import numpy as np

from badge_node_client import BadgeNodeClient
from bin_zones import BinZones
from camera import Camera, FramePacket
from config import get_config
from dynamic_bin_tracker import DynamicBinTracker
from groq_classifier import VisionService
from snapshot_evidence import SnapshotEvidenceStore
from snapshot_recognition import (
    SnapshotCandidate, SnapshotCloudRouter, SnapshotRecognizer, SnapshotResult,
)
from snapshot_ui import SCREEN_H, SCREEN_W, SnapshotUI
from stream_server import HUB, _start_stream_server

logger = logging.getLogger("snapshot_app")


def run() -> int:
    cfg = get_config()
    logging.basicConfig(
        level=getattr(logging, cfg.log_level.upper(), logging.INFO),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    logger.info("Starting BMO snapshot mode; realtime detectors are disabled")
    ui = SnapshotUI()
    camera = Camera()
    camera.open()
    # Snapshot mode owns its circuit breaker: one failed/503 request is enough
    # to use the working fallback, rather than making the user wait for three
    # retries on every photo.  Honour VISION_PROVIDER so an unavailable Gemini
    # endpoint cannot silently remain hard-coded as the primary provider.
    primary_provider = (
        cfg.vision_provider if cfg.vision_provider in {"gemini", "groq"} else "groq"
    )
    fallback_provider = "gemini" if primary_provider == "groq" else "groq"
    primary_vision = VisionService(
        provider_override=primary_provider, retry_attempts=1
    )
    fallback_vision = VisionService(
        provider_override=fallback_provider, retry_attempts=1
    )
    logger.info(
        "Snapshot cloud route: %s primary, %s fallback",
        primary_provider,
        fallback_provider,
    )
    recognizer = SnapshotRecognizer(
        SnapshotCloudRouter(primary_vision, fallback_vision, open_seconds=300.0)
    )
    evidence = SnapshotEvidenceStore(
        cfg.snapshot_evidence_root, cfg.snapshot_evidence_max_gb
    )
    zones = BinZones(cfg.bin_zones_path, cfg.student_left_is_image_right)
    bin_tracker = DynamicBinTracker(
        confirm_frames=2, max_lost_frames=12, locate_every_frames=90
    )
    bin_vision = VisionService(provider_override="groq", retry_attempts=1)
    bin_categories = _loaded_bin_categories(zones)
    badge_node: Optional[BadgeNodeClient] = None
    if cfg.badge_node_enabled:
        badge_node = BadgeNodeClient(
            cfg.badge_node_url,
            poll_seconds=cfg.badge_node_poll_seconds,
            timeout_seconds=cfg.badge_node_timeout_seconds,
            disconnect_grace_seconds=cfg.badge_node_disconnect_grace_seconds,
        )
        badge_node.start()

    stream_server = None
    if cfg.stream_enabled:
        try:
            stream_server = _start_stream_server(cfg.stream_host, cfg.stream_port)
        except OSError as exc:
            logger.warning("Snapshot stream unavailable: %s", exc)

    window_name = "BMO Snapshot"
    show_window = cfg.show_window
    if show_window:
        try:
            cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
            cv2.resizeWindow(window_name, SCREEN_W, SCREEN_H)
            cv2.setMouseCallback(window_name, ui.on_mouse)
            if cfg.show_fullscreen:
                cv2.setWindowProperty(
                    window_name, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN
                )
        except Exception as exc:
            logger.warning("Display unavailable: %s", exc)
            show_window = False

    executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="snapshot-gemini")
    bin_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="bin-groq")
    current_frame = np.zeros((cfg.camera_height, cfg.camera_width, 3), dtype=np.uint8)
    frozen_packet: Optional[FramePacket] = None
    identity_at_capture: dict = {}
    future: Optional[Future] = None
    future_token = 0
    future_started = 0.0
    saved_token = -1
    bin_future: Optional[Future] = None
    bin_scan_frame: Optional[np.ndarray] = None
    bin_last_attempt = float("-inf")
    # A verified lock is persisted.  On restart the Pi 5 seeds its local
    # tracker from that lock instead of paying for (and rate-limiting) another
    # background Groq request.
    bin_cloud_confirmed = (
        zones.calibrated
        and str(zones.reference.get("source", "")) == "groq_auto_pi5_track"
    )
    bin_cache_seeded = False
    bin_cloud_scans_this_run = 0
    bin_frame_index = 0
    should_exit = False

    try:
        while not should_exit:
            identity = badge_node.snapshot().as_dict() if badge_node else {
                "connected": False, "state": "disabled", "found": False,
                "student_name": None, "class_name": None,
            }
            ui.identity = identity_at_capture if frozen_packet is not None else identity
            HUB.set_identity(ui.identity)

            if frozen_packet is None and ui.state == "PREVIEW":
                try:
                    current_frame = camera.get_frame_packet().frame
                    bin_frame_index += 1
                    if bin_cloud_confirmed and not bin_cache_seeded:
                        bin_cache_seeded = bin_tracker.seed(
                            zones.image_polygons(), current_frame
                        )
                        if bin_cache_seeded:
                            ui.bins_ready = True
                            ui.bin_status = "GROQ + PI 5 ĐÃ KHÓA"
                            logger.info(
                                "Restored cloud-verified bin lock from cache; "
                                "no API request needed"
                            )
                    tracked = None
                    if bin_tracker.ready or bin_frame_index % 10 == 0:
                        tracked = bin_tracker.update(current_frame)
                    if tracked is not None:
                        zones.apply_image_polygons(
                            tracked["image_left"], tracked["image_right"], persist=False
                        )
                        ui.bins_ready = True
                        ui.bin_status = (
                            "GROQ + PI 5 ĐÃ KHÓA" if bin_cloud_confirmed
                            else "PI 5 ĐANG BÁM"
                        )
                    elif bin_tracker.ready:
                        ui.bins_ready = True
                    elif bin_cloud_confirmed:
                        # A low-texture cardboard mouth can briefly make LK
                        # lose its feature points. Re-seed from the latest
                        # normalized lock locally; never spend recognition
                        # quota on an automatic cloud re-scan.
                        restored = bin_tracker.seed(
                            zones.image_polygons(), current_frame
                        )
                        bin_cache_seeded = restored
                        ui.bins_ready = restored
                        ui.bin_status = (
                            "GROQ + PI 5 ĐÃ KHÓA"
                            if restored else "PI 5 ĐANG TÌM LẠI THÙNG"
                        )
                except Exception as exc:
                    logger.error("Preview capture failed: %s", exc)

            if bin_future is not None and bin_future.done():
                try:
                    located = bin_future.result()
                except Exception:
                    logger.exception("Automatic Groq bin scan failed")
                    located = None
                bin_future = None
                if (
                    located is not None and bin_scan_frame is not None
                    and bin_tracker.seed(located, bin_scan_frame)
                ):
                    bin_categories = {
                        str(located["image_left_category"]): "image_left",
                        str(located["image_right_category"]): "image_right",
                    }
                    zones.apply_image_polygons(
                        located["image_left"], located["image_right"],
                        reference={
                            "width": int(bin_scan_frame.shape[1]),
                            "height": int(bin_scan_frame.shape[0]),
                            "captured_at": time.time(),
                            "source": "groq_auto_pi5_track",
                            "confidence": located.get("confidence", 0.0),
                            "partly_occluded": located.get("partly_occluded", False),
                            "image_left_category": located["image_left_category"],
                            "image_right_category": located["image_right_category"],
                        },
                    )
                    bin_cloud_confirmed = True
                    bin_cache_seeded = True
                    ui.bins_ready = True
                    ui.bin_status = "GROQ + PI 5 ĐÃ KHÓA"
                    logger.info(
                        "Groq verified two mouths; Pi 5 tracking active (confidence=%.2f)",
                        float(located.get("confidence", 0.0)),
                    )
                else:
                    ui.bin_status = "CHƯA THẤY ĐỦ 2 MIỆNG"
                    logger.warning("Groq could not verify two bin mouths; will retry")
                bin_scan_frame = None

            now = time.monotonic()
            if (
                frozen_packet is None
                and ui.state == "PREVIEW"
                and future is None
                and bin_future is None
                and not bin_cloud_confirmed
                # One automatic semantic scan per process is enough.  Once
                # Groq has verified the pair, Pi 5 optical flow owns tracking;
                # a temporary occlusion must never consume the quota needed
                # by the user's waste snapshot.
                and bin_cloud_scans_this_run == 0
                and now - bin_last_attempt >= 120.0
            ):
                bin_last_attempt = now
                bin_cloud_scans_this_run += 1
                ui.bin_status = "GROQ ĐANG XEM MIỆNG THÙNG"
                try:
                    bin_scan_frame = camera.capture_snapshot(autofocus_seconds=0.20).frame
                except Exception:
                    logger.exception("Could not capture automatic bin scan")
                    bin_scan_frame = current_frame.copy()
                bin_future = bin_executor.submit(
                    bin_vision.locate_bin_mouths, bin_scan_frame.copy()
                )

            if future is not None:
                if future.done():
                    completed_token = future_token
                    try:
                        result = future.result()
                    except Exception as exc:
                        logger.exception("Snapshot worker failed")
                        result = SnapshotResult(
                            snapshot_id=_snapshot_id(), status="ERROR",
                            reason=f"Lỗi xử lý nội bộ: {type(exc).__name__}",
                        )
                    future = None
                    if completed_token == future_token:
                        result = _apply_bin_mapping(result, bin_categories)
                        state = {
                            "RESULT": "RESULT",
                            "MULTIPLE": "SELECT_OBJECT",
                            "ERROR": "ERROR",
                        }.get(result.status, "UNCERTAIN")
                        ui.set_state(state, result)
                        HUB.set_event(_public_result(result, identity_at_capture))
                        if result.status != "MULTIPLE" and frozen_packet is not None:
                            evidence.save(frozen_packet, result, identity_at_capture)
                            saved_token = completed_token
                elif time.monotonic() - future_started > 30.0:
                    future.cancel()
                    future = None
                    future_token += 1
                    timeout_result = SnapshotResult(
                        snapshot_id=_snapshot_id(), status="ERROR",
                        reason="Nhận diện quá 30 giây — kiểm tra mạng rồi thử lại",
                        elapsed_ms=30000.0,
                    )
                    ui.set_state("ERROR", timeout_result)
                    HUB.set_event(_public_result(timeout_result, identity_at_capture))
                    if frozen_packet is not None:
                        evidence.save(frozen_packet, timeout_result, identity_at_capture)
                        saved_token = future_token

            display = ui.render(current_frame)
            HUB.update(display, detections=[], raw_frame=current_frame)
            key = -1
            if show_window:
                cv2.imshow(window_name, display)
                key = cv2.waitKey(1) & 0xFF
            if key in {ord("q"), 27}:
                should_exit = True
            elif key == ord(" "):
                ui._actions.append("capture")
            elif key == ord("c"):
                ui._actions.append("calibrate")
            elif key == ord("r"):
                ui._actions.append("retake")

            action = ui.pop_action()
            if action == "exit":
                should_exit = True
            elif action == "capture" and future is None:
                # A not-yet-started background scan has lower priority than a
                # user capture.  Normally this path is unnecessary because a
                # cached lock prevents all background cloud traffic.
                if bin_future is not None and bin_future.cancel():
                    bin_future = None
                    bin_scan_frame = None
                ui.set_state("CAPTURING")
                _publish_immediate(ui, current_frame, show_window, window_name)
                try:
                    frozen_packet = camera.capture_snapshot()
                    current_frame = frozen_packet.frame.copy()
                    identity_at_capture = dict(identity)
                    snapshot_id = _snapshot_id()
                    future_token += 1
                    saved_token = -1
                    ui.set_state("ANALYZING")
                    future_started = time.monotonic()
                    future = executor.submit(
                        recognizer.analyze, current_frame.copy(), snapshot_id
                    )
                except Exception as exc:
                    result = SnapshotResult(
                        snapshot_id=_snapshot_id(), status="ERROR",
                        reason=f"Không chụp được ảnh: {type(exc).__name__}",
                    )
                    ui.set_state("ERROR", result)
            elif action == "retake":
                future_token += 1
                if future is not None:
                    future.cancel()
                future = None
                frozen_packet = None
                identity_at_capture = {}
                ui.set_state("PREVIEW")
            elif action == "calibrate" and future is None:
                ui.set_state("CAPTURING")
                _publish_immediate(ui, current_frame, show_window, window_name)
                try:
                    frozen_packet = camera.capture_snapshot()
                    current_frame = frozen_packet.frame.copy()
                    identity_at_capture = dict(identity)
                    ui.reset_calibration()
                    ui.set_state("CALIBRATION")
                except Exception as exc:
                    ui.set_state("ERROR", SnapshotResult(
                        snapshot_id=_snapshot_id(), status="ERROR",
                        reason=f"Không chụp được ảnh căn thùng: {type(exc).__name__}",
                    ))
            elif action == "cal_undo":
                if ui.calibration_points:
                    ui.calibration_points.pop()
            elif action == "cal_cancel":
                ui.reset_calibration()
                frozen_packet = None
                identity_at_capture = {}
                ui.set_state("PREVIEW")
            elif action == "cal_save":
                error = _save_calibration(zones, ui.calibration_points, current_frame)
                if error:
                    ui.set_state("CALIBRATION", SnapshotResult(
                        snapshot_id="calibration", status="UNCERTAIN", reason=error
                    ))
                else:
                    manual_left = _ordered_quad(ui.calibration_points[:4])
                    manual_right = _ordered_quad(ui.calibration_points[4:8])
                    manual = {
                        "image_left": manual_left or list(ui.calibration_points[:4]),
                        "image_right": manual_right or list(ui.calibration_points[4:8]),
                    }
                    bin_tracker.seed(manual, current_frame)
                    bin_categories = {"organic": "image_left", "inorganic": "image_right"}
                    ui.bins_ready = True
                    ui.bin_status = "CĂN TAY • PI 5 ĐANG BÁM"
                    result = SnapshotResult(
                        snapshot_id="calibration", status="RESULT",
                        waste_name="Đã lưu vị trí 2 miệng thùng",
                        reason="Trái ảnh hữu cơ • phải ảnh vô cơ",
                    )
                    ui.set_state("RESULT", result)
            elif action and action.startswith("select:") and future is None:
                if ui.result and frozen_packet is not None:
                    try:
                        index = int(action.split(":", 1)[1])
                        candidate = ui.result.candidates[index]
                    except (ValueError, IndexError):
                        candidate = None
                    if candidate is not None:
                        ui.set_state("ANALYZING")
                        future_token += 1
                        saved_token = -1
                        future_started = time.monotonic()
                        future = executor.submit(
                            recognizer.verify,
                            current_frame.copy(), candidate, ui.result.snapshot_id,
                        )

            time.sleep(max(0.001, cfg.loop_sleep_seconds))
    finally:
        executor.shutdown(wait=False, cancel_futures=True)
        bin_executor.shutdown(wait=False, cancel_futures=True)
        if badge_node:
            badge_node.stop()
        if stream_server:
            stream_server.shutdown()
            stream_server.server_close()
        camera.close()
        if show_window:
            cv2.destroyAllWindows()
    return 0


def _publish_immediate(ui, frame, show_window, window_name) -> None:
    display = ui.render(frame)
    HUB.update(display, detections=[], raw_frame=frame)
    if show_window:
        cv2.imshow(window_name, display)
        cv2.waitKey(1)


def _snapshot_id() -> str:
    return time.strftime("%Y%m%d-%H%M%S-") + uuid.uuid4().hex[:8]


def _public_result(result: SnapshotResult, identity: dict) -> dict:
    return {
        "mode": "snapshot",
        "snapshot_id": result.snapshot_id,
        "status": result.status,
        "student_name": identity.get("student_name"),
        "class_name": identity.get("class_name"),
        "waste_name": result.waste_name,
        "waste_category": result.category,
        "bin_recommendation": result.bin_recommendation,
        "reason": result.reason,
        "processing_ms": round(result.elapsed_ms, 1),
        "score_delta": 0,
        "business_event_created": False,
    }


def _loaded_bin_categories(zones: BinZones) -> dict[str, str]:
    left = str(zones.reference.get("image_left_category", "organic"))
    right = str(zones.reference.get("image_right_category", "inorganic"))
    if {left, right} != {"organic", "inorganic"}:
        left, right = "organic", "inorganic"
    return {left: "image_left", right: "image_right"}


def _apply_bin_mapping(
    result: SnapshotResult, category_to_side: dict[str, str]
) -> SnapshotResult:
    if result.status != "RESULT":
        return result
    side = category_to_side.get(result.category, "")
    return replace(result, bin_recommendation=side)


def _save_calibration(
    zones: BinZones,
    points: list[tuple[float, float]],
    frame: np.ndarray,
) -> Optional[str]:
    if len(points) != 8:
        return "Cần chạm đủ 4 góc cho mỗi miệng thùng"
    left = _ordered_quad(points[:4])
    right = _ordered_quad(points[4:8])
    if left is None or right is None:
        return "Vùng miệng thùng quá nhỏ hoặc các điểm không hợp lệ"
    if np.mean([p[0] for p in left]) >= np.mean([p[0] for p in right]):
        return "Hãy chọn thùng trái trước, rồi mới chọn thùng phải"
    left_cv = np.array(left, np.float32)
    right_cv = np.array(right, np.float32)
    intersection, _ = cv2.intersectConvexConvex(left_cv, right_cv)
    min_area = min(abs(cv2.contourArea(left_cv)), abs(cv2.contourArea(right_cv)))
    if min_area <= 0 or intersection / min_area > 0.05:
        return "Hai vùng miệng thùng đang chồng nhau"
    reference_path = zones.path.parent / "bin_reference.jpg"
    reference_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(reference_path), frame, [cv2.IMWRITE_JPEG_QUALITY, 92])
    zones.apply_image_polygons(
        left, right,
        reference={
            "width": int(frame.shape[1]),
            "height": int(frame.shape[0]),
            "orientation": "landscape" if frame.shape[1] >= frame.shape[0] else "portrait",
            "captured_at": time.time(),
            "image": str(reference_path),
            "image_left_category": "organic",
            "image_right_category": "inorganic",
        },
    )
    return None


def _ordered_quad(points) -> Optional[list[tuple[float, float]]]:
    array = np.array(points, dtype=np.float32)
    centre = array.mean(axis=0)
    angles = np.arctan2(array[:, 1] - centre[1], array[:, 0] - centre[0])
    ordered = array[np.argsort(angles)]
    area = abs(float(cv2.contourArea(ordered)))
    if area < 0.003 or not cv2.isContourConvex(ordered):
        return None
    return [(float(x), float(y)) for x, y in ordered]


if __name__ == "__main__":
    raise SystemExit(run())
