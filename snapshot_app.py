"""Snapshot-first Pi 5 kiosk with cloud-seeded local bin-mouth tracking.

YOLO, motion scoring, Flux Gate and the reflectance scanner stay disabled. The
Pi 5 locally tracks the two mouths after Groq has semantically verified them.
"""
from __future__ import annotations

import logging
import hashlib
import json
import queue
import time
import uuid
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

from badge_node_client import BadgeNodeClient
from bin_zones import BinZones
from burst_fusion import BurstFusionResult, fuse_burst
from camera import Camera, FramePacket
from config import get_config
from dynamic_bin_tracker import DynamicBinTracker
from disposal_verifier import DisposalDecision, DisposalVerifier
from event_store import EventStore
from event_sync import EventSyncWorker
from groq_classifier import VisionService
from snapshot_evidence import SnapshotEvidenceStore
from snapshot_recognition import (
    SnapshotCandidate, SnapshotCloudRouter, SnapshotRecognizer, SnapshotResult,
)
from snapshot_ui import SCREEN_H, SCREEN_W, SnapshotUI
from robot_api_client import RobotApiClient, RobotApiError, VerifiedIdentity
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
    event_store = EventStore(cfg.local_db_path)
    robot_api = RobotApiClient(
        cfg.robot_api_url, cfg.robot_shared_secret, cfg.device_id,
        timeout=cfg.robot_api_timeout_seconds,
    )
    receipt_queue: queue.SimpleQueue[dict] = queue.SimpleQueue()
    event_sync = EventSyncWorker(event_store, robot_api, receipt_queue.put)
    event_sync.start()
    disposal = DisposalVerifier(timeout_seconds=45.0, return_window=0.85)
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
    identity_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="bmo-identity")
    badge_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="badge-snapshot")
    current_frame = np.zeros((cfg.camera_height, cfg.camera_width, 3), dtype=np.uint8)
    frozen_packet: Optional[FramePacket] = None
    frozen_burst: Optional[BurstFusionResult] = None
    identity_at_capture: dict = {}
    verified_identity: Optional[VerifiedIdentity] = None
    session_id = _session_id()
    identity_future: Optional[Future] = None
    identity_request_source = ""
    identity_candidate: dict = {}
    badge_capture_future: Optional[Future] = None
    identity_attempt_key = ""
    active_result: Optional[SnapshotResult] = None
    evidence_path = None
    final_event_id = ""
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
    next_identity_frame_at = 0.0
    ui.set_state("WAIT_IDENTITY")

    try:
        while not should_exit:
            identity = badge_node.snapshot().as_dict() if badge_node else {
                "connected": False, "state": "disabled", "found": False,
                "student_name": None, "class_name": None,
            }
            ui.identity = (
                {
                    "found": True,
                    "student_name": verified_identity.full_name,
                    "class_name": verified_identity.class_name,
                    "can_earn_points": verified_identity.can_earn_points,
                }
                if verified_identity is not None
                else (
                    dict(identity_candidate)
                    if ui.state == "IDENTITY_UNMATCHED" and identity_candidate
                    else identity
                )
            )
            HUB.set_identity(ui.identity)

            if badge_capture_future is not None and badge_capture_future.done():
                try:
                    badge_payload = badge_capture_future.result()
                    if str(badge_payload.get("status", "")).upper() == "ACCEPTED":
                        ui.disposal_status = (
                            f"Đã đọc {badge_payload.get('student_name', '')} • "
                            f"{badge_payload.get('class_name', '')}"
                        )
                    else:
                        ui.disposal_status = "Chưa đọc rõ phù hiệu — hãy chụp lại"
                except Exception as exc:
                    logger.warning("Badge snapshot failed: %s", exc)
                    ui.disposal_status = f"Lỗi đọc phù hiệu: {type(exc).__name__}"
                badge_capture_future = None
                ui.set_state("WAIT_IDENTITY")

            while not receipt_queue.empty():
                receipt = receipt_queue.get_nowait()
                if str(receipt.get("event_id", "")) == final_event_id:
                    ui.receipt = receipt
                    ui.set_state("COMPLETE", active_result)
                    ui.disposal_status = (
                        "Đã cộng +10 điểm" if int(receipt.get("points_applied", 0) or 0) > 0
                        else "Đã ghi nhận • không cộng điểm"
                    )

            if identity_future is not None and identity_future.done():
                try:
                    verified_identity = identity_future.result()
                    identity_at_capture = {
                        "found": True,
                        "student_name": verified_identity.full_name,
                        "class_name": verified_identity.class_name,
                        "account_id": verified_identity.account_id,
                        "nickname": verified_identity.nickname,
                        "can_earn_points": verified_identity.can_earn_points,
                    }
                    ui.identity = dict(identity_at_capture)
                    ui.disposal_status = (
                        "Tài khoản đã xác nhận"
                        if verified_identity.can_earn_points
                        else "Hồ sơ chưa đủ điều kiện nhận điểm"
                    )
                    ui.set_state("PREVIEW")
                except RobotApiError as exc:
                    logger.warning("Identity verification failed: %s (%s)", exc, exc.code)
                    if identity_request_source == "badge" and identity_candidate:
                        student = str(identity_candidate.get("student_name", "")).strip()
                        class_name = str(identity_candidate.get("class_name", "")).strip()
                        label = " • ".join(value for value in (student, class_name) if value)
                        ui.disposal_status = (
                            f"Đã đọc {label}, nhưng chưa khớp tài khoản. "
                            "Nhập ID/PIN để tiếp tục."
                        )
                        ui.set_state("IDENTITY_UNMATCHED")
                    else:
                        ui.disposal_status = str(exc)
                        ui.set_state("WAIT_IDENTITY")
                except Exception as exc:
                    logger.exception("Identity worker failed")
                    ui.disposal_status = f"Lỗi xác nhận: {type(exc).__name__}"
                    ui.set_state(
                        "IDENTITY_UNMATCHED"
                        if identity_request_source == "badge" and identity_candidate
                        else "WAIT_IDENTITY"
                    )
                identity_future = None
                identity_request_source = ""

            if (
                ui.state == "WAIT_IDENTITY"
                and identity_future is None
                and identity.get("found")
                and identity.get("event_key")
                and identity.get("event_key") != identity_attempt_key
                and robot_api.configured
            ):
                identity_attempt_key = str(identity["event_key"])
                identity_candidate = dict(identity)
                identity_request_source = "badge"
                ui.set_state("IDENTITY_VERIFYING")
                identity_future = identity_executor.submit(
                    robot_api.verify_badge, session_id, dict(identity)
                )

            if frozen_packet is None and ui.state in {"WAIT_IDENTITY", "PREVIEW", "WAIT_DISPOSAL", "VERIFYING"}:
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

            # Pi 4 must OCR the 1920x1440 main stream, not the 640x480 kiosk
            # preview. Keep this LAN frame alive at 1 Hz whenever the camera
            # is live. Pi 4 owns all badge detection/OCR; Pi 5 only publishes
            # an unannotated frame, so UI state changes cannot starve the
            # headless identity node.
            now = time.monotonic()
            if (
                frozen_packet is None
                and now >= next_identity_frame_at
            ):
                next_identity_frame_at = now + 1.0
                try:
                    HUB.set_identity_frame(camera.get_event_frame())
                except Exception as exc:
                    logger.warning("High-resolution badge frame unavailable: %s", exc)

            if ui.state in {"WAIT_DISPOSAL", "VERIFYING"} and active_result is not None:
                decision = disposal.observe(current_frame, time.monotonic())
                ui.disposal_status = decision.reason
                if decision.state in {"CROSSING", "WAIT_RETURN"}:
                    ui.set_state("VERIFYING", active_result)
                if decision.status in {"CONFIRMED", "WITHDRAWN", "UNCERTAIN", "TIMEOUT"}:
                    final_event_id = _finalize_disposal(
                        cfg, event_store, event_sync, verified_identity,
                        session_id, active_result, decision, bin_categories,
                        evidence_path,
                    )
                    ui.set_state("SYNCING", active_result)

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
                        active_result = result if result.status == "RESULT" else None
                        state = {
                            "RESULT": "RESULT",
                            "MULTIPLE": "SELECT_OBJECT",
                            "ERROR": "ERROR",
                        }.get(result.status, "UNCERTAIN")
                        ui.set_state(state, result)
                        HUB.set_event(_public_result(result, identity_at_capture))
                        if result.status != "MULTIPLE" and frozen_packet is not None:
                            evidence_path = evidence.save(
                                frozen_packet, result, identity_at_capture,
                                burst=frozen_burst,
                            )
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
                        evidence.save(
                            frozen_packet, timeout_result, identity_at_capture,
                            burst=frozen_burst,
                        )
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
            elif action == "manual_identity" and identity_future is None:
                ui.begin_manual_identity()
            elif (
                action in {"capture_badge", "recapture_badge"}
                and badge_node is not None
                and badge_capture_future is None
            ):
                ui.disposal_status = ""
                ui.set_state("BADGE_CAPTURING")
                _publish_immediate(ui, current_frame, show_window, window_name)
                try:
                    badge_packet = camera.capture_snapshot()
                    current_frame = badge_packet.frame.copy()
                    ui.set_state("BADGE_ANALYZING")
                    _publish_immediate(ui, current_frame, show_window, window_name)
                    badge_capture_future = badge_executor.submit(
                        badge_node.recognize_snapshot, current_frame.copy()
                    )
                except Exception as exc:
                    logger.warning("Could not capture badge snapshot: %s", exc)
                    ui.disposal_status = f"Không chụp được phù hiệu: {type(exc).__name__}"
                    ui.set_state("WAIT_IDENTITY")
            elif action == "manual_submit" and identity_future is None:
                submission = ui.take_manual_submission()
                if submission is None or not robot_api.configured:
                    ui.disposal_status = "Máy chủ robot chưa được cấu hình"
                    ui.set_state("WAIT_IDENTITY")
                else:
                    account_id, pin = submission
                    identity_request_source = "pin"
                    ui.set_state("IDENTITY_VERIFYING")
                    identity_future = identity_executor.submit(
                        robot_api.verify_pin, session_id, account_id, pin
                    )
            elif action in {"identity_clear", "cancel_session", "new_session"}:
                future_token += 1
                if future is not None:
                    future.cancel()
                future = None
                frozen_packet = None
                frozen_burst = None
                active_result = None
                evidence_path = None
                final_event_id = ""
                verified_identity = None
                identity_at_capture = {}
                identity_attempt_key = ""
                identity_candidate = {}
                identity_request_source = ""
                session_id = _session_id()
                disposal.reset()
                ui.receipt = {}
                ui.disposal_status = ""
                ui.set_state("WAIT_IDENTITY")
                if badge_node:
                    badge_node.request_clear()
            elif action == "capture" and future is None and verified_identity is not None:
                # A not-yet-started background scan has lower priority than a
                # user capture.  Normally this path is unnecessary because a
                # cached lock prevents all background cloud traffic.
                if bin_future is not None and bin_future.cancel():
                    bin_future = None
                    bin_scan_frame = None
                ui.set_state("CAPTURING")
                _publish_immediate(ui, current_frame, show_window, window_name)
                try:
                    if cfg.snapshot_burst_enabled:
                        packets = camera.capture_snapshot_burst(
                            count=cfg.snapshot_burst_count,
                            interval_seconds=cfg.snapshot_burst_interval_seconds,
                        )
                        frozen_burst = fuse_burst(
                            packets, min_quality=cfg.snapshot_burst_min_quality
                        )
                        frozen_packet = frozen_burst.packet
                    else:
                        frozen_burst = None
                        frozen_packet = camera.capture_snapshot()
                    current_frame = frozen_packet.frame.copy()
                    identity_at_capture = {
                        "found": True,
                        "student_name": verified_identity.full_name,
                        "class_name": verified_identity.class_name,
                        "account_id": verified_identity.account_id,
                        "nickname": verified_identity.nickname,
                        "can_earn_points": verified_identity.can_earn_points,
                    }
                    snapshot_id = _snapshot_id()
                    future_token += 1
                    saved_token = -1
                    ui.set_state("ANALYZING")
                    future_started = time.monotonic()
                    future = executor.submit(
                        recognizer.analyze_burst,
                        frozen_burst,
                        snapshot_id,
                    ) if frozen_burst is not None else executor.submit(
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
                frozen_burst = None
                active_result = None
                evidence_path = None
                ui.set_state("PREVIEW")
            elif action == "start_disposal" and active_result is not None:
                if not zones.calibrated or not active_result.bbox:
                    ui.set_state("UNCERTAIN", replace(
                        active_result,
                        status="UNCERTAIN",
                        reason="Cần căn đủ hai miệng thùng trước khi xác nhận",
                    ))
                else:
                    try:
                        frozen_packet = None
                        frozen_burst = None
                        current_frame = camera.get_frame_packet().frame
                        started = disposal.start(
                            current_frame,
                            active_result.bbox,
                            zones.image_polygons(),
                            time.monotonic(),
                        )
                        if not started:
                            raise RuntimeError("Không đủ đặc trưng trên vật; đưa vật gần camera hơn")
                        ui.disposal_status = "Đã nối vật • hãy đưa vào đúng miệng thùng"
                        ui.set_state("WAIT_DISPOSAL", active_result)
                    except Exception as exc:
                        logger.warning("Could not start disposal tracker: %s", exc)
                        ui.set_state("UNCERTAIN", replace(
                            active_result, status="UNCERTAIN", reason=str(exc)
                        ))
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
                    frozen_packet = None
                    ui.disposal_status = "Đã lưu hai miệng thùng"
                    ui.set_state("PREVIEW" if verified_identity is not None else "WAIT_IDENTITY")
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
        identity_executor.shutdown(wait=False, cancel_futures=True)
        badge_executor.shutdown(wait=False, cancel_futures=True)
        event_sync.stop()
        event_store.close()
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


def _session_id() -> str:
    return "session-" + uuid.uuid4().hex


def _json_safe(value):
    """Convert OpenCV/NumPy values before crossing the JSON boundary."""
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    return value


def _finalize_disposal(
    cfg,
    store: EventStore,
    sync: EventSyncWorker,
    identity: Optional[VerifiedIdentity],
    session_id: str,
    result: SnapshotResult,
    decision: DisposalDecision,
    category_to_side: dict[str, str],
    evidence_path,
) -> str:
    if identity is None:
        raise RuntimeError("A verified identity is required before finalizing")
    event_id = "event-" + uuid.uuid4().hex
    side_to_category = {side: category for category, side in category_to_side.items()}
    actual_bin = side_to_category.get(decision.image_side or "")
    api_decision = {
        "CONFIRMED": "confirmed",
        "WITHDRAWN": "withdrawn",
        "UNCERTAIN": "uncertain",
        "TIMEOUT": "timeout",
    }[decision.status]
    now_ms = int(time.time() * 1000)
    observed_at_ms = now_ms - int(min(45.0, decision.elapsed_seconds) * 1000)
    disposal_manifest = _json_safe({
        "version": 1,
        "event_id": event_id,
        "session_id": session_id,
        "snapshot_id": result.snapshot_id,
        "decision": decision.status,
        "state": decision.state,
        "image_side": decision.image_side,
        "actual_bin": actual_bin,
        "quality": decision.quality,
        "confidence": decision.confidence,
        "reason": decision.reason,
        "trajectory": decision.trajectory,
    })
    if evidence_path is not None:
        try:
            path = evidence_path / "disposal.json"
            path.write_text(
                json.dumps(disposal_manifest, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            evidence_bytes = path.read_bytes()
        except Exception:
            logger.exception("Could not append disposal evidence")
            evidence_bytes = json.dumps(disposal_manifest, sort_keys=True).encode("utf-8")
    else:
        evidence_bytes = json.dumps(disposal_manifest, sort_keys=True).encode("utf-8")
    evidence_hash = hashlib.sha256(evidence_bytes).hexdigest()
    try:
        calibration_bytes = Path(cfg.bin_zones_path).read_bytes()
        calibration_version = "bins-v1:" + hashlib.sha256(calibration_bytes).hexdigest()[:16]
    except OSError:
        calibration_version = "bins-v1:missing"
    payload = {
        "event_id": event_id,
        "session_id": session_id,
        "identity_token": identity.identity_token,
        "observed_at_ms": observed_at_ms,
        "completed_at_ms": now_ms,
        "waste_name": result.waste_name,
        "waste_category": result.category,
        "actual_bin": actual_bin,
        "decision": api_decision,
        "recognition_confidence": float(result.confidence),
        "tracking_quality": float(decision.quality),
        "calibration_version": calibration_version,
        "evidence_hash": evidence_hash,
        "client_version": "bmo-pi5-2.0.0",
    }
    correct = api_decision == "confirmed" and actual_bin == result.category
    local_event = {
        "event_key": event_id,
        "occurred_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "student_name": identity.full_name,
        "class_name": identity.class_name,
        "waste_name": result.waste_name,
        "waste_category": result.category,
        "actual_side": actual_bin or "unknown",
        "expected_side": result.category,
        "is_correct": correct,
        # The server is authoritative. Local storage must not claim a reward
        # before a signed receipt arrives.
        "score_delta": 0,
        "confidence": min(float(result.confidence), float(decision.confidence)),
        "source": "bmo-verified-disposal-v2",
        "device_id": cfg.device_id,
        "image_url": str(evidence_path or ""),
        "metadata": disposal_manifest,
    }
    if store.save_final_and_enqueue(local_event, payload):
        sync.notify()
    return event_id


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
        "burst_quality": round(result.burst_quality, 4),
        "temporal_uncertainty": round(result.temporal_uncertainty, 4),
        "view_consensus": round(result.view_consensus, 4),
        "decision_entropy": round(result.decision_entropy, 4),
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
