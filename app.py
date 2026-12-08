"""Smart Trash Bin AI — main orchestrator loop.

Pipeline per iteration:

    frame -> YOLO detect -> pick best waste -> OCR badge -> print + upload
        -> annotate frame with detection boxes
        -> push annotated frame to MJPEG stream server
        -> show OpenCV preview window (if SHOW_WINDOW=1)

The loop is robust to OCR/Supabase failures. The only fatal conditions are:
  - Camera init failure (no frame source).
  - Missing YOLO weights (cannot detect anything).
"""
from __future__ import annotations

import logging
import json
import signal
import sys
import time
from concurrent.futures import Future, ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np

from async_detector import AsyncDetector, LazyDetector, ProcessAsyncDetector
from badge_node_client import BadgeNodeClient
from bin_zones import BinZones
from camera import get_camera, shutdown_camera
from config import get_config
from detector import get_detector
from dynamic_bin_tracker import DynamicBinTracker
from evidence_archive import EvidenceArchive
from evidence_engine import EvidenceEngine
from event_logic import decide_bin, decide_bin_for_side, make_event_key, resolve_identity
from event_store import EventStore
from flux_gate import FluxDecision, VisualFluxGate
from groq_classifier import get_cloud_vision
from kiosk_ui import KioskUI
from motion_detector import MotionFallback
from stream_server import HUB, _start_stream_server
from supabase_service import get_supabase
from throw_tracker import ThrowTracker
from reflectance_scanner import ActiveReflectanceScanner, ReflectanceResult
from vision_calibration import load_calibration
from utils import (
    Detection,
    BadgeInfo,
    WastePick,
    format_event_block,
    format_event_sentence,
    pick_best_waste,
    pick_waste_candidates,
    setup_logging,
)
from waste_label_vi import to_vietnamese

logger = logging.getLogger("app")

# Module-level flag flipped by the SIGINT handler so the main loop can exit.
_stop_requested = False


def _scene_signature(frame) -> np.ndarray:
    """Tiny grayscale fingerprint used to avoid repeated Groq bin scans."""
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    return cv2.resize(gray, (32, 24), interpolation=cv2.INTER_AREA)


def _scene_changed(previous, current, threshold: float = 12.0) -> bool:
    if previous is None:
        return True
    delta = np.abs(previous.astype(np.int16) - current.astype(np.int16))
    return float(delta.mean()) >= threshold


def _badge_subject_present(detections, frame_width: int, frame_height: int) -> bool:
    """Require a real, reasonably large torso before spending a Groq request."""
    frame_area = max(1.0, float(frame_width * frame_height))
    for item in detections:
        if item.class_name.lower() != "person":
            continue
        x1, y1, x2, y2 = item.bbox
        area = max(0.0, x2 - x1) * max(0.0, y2 - y1)
        if area / frame_area >= 0.10:
            return True
    return False


def _filter_bin_structure_detections(
    detections: list[Detection], zones: BinZones, frame_width: int, frame_height: int
) -> list[Detection]:
    """Remove large boxes that are actually the bin body, lid or background.

    Small objects inside the same region remain eligible, so a bottle/cup being
    dropped through the mouth is still tracked.
    """
    if not zones.calibrated:
        return detections
    frame_area = max(1.0, float(frame_width * frame_height))
    protected: list[tuple[float, float, float, float]] = []
    for side in ("left", "right"):
        polygon = zones.polygon(side, frame_width, frame_height)
        x1, y1 = polygon.min(axis=0).astype(float)
        x2, y2 = polygon.max(axis=0).astype(float)
        mouth_width = max(1.0, x2 - x1)
        mouth_height = max(1.0, y2 - y1)
        protected.append((
            x1 - mouth_width * 0.30,
            y1 - mouth_height * 1.80,
            x2 + mouth_width * 0.30,
            y2 + mouth_height * 2.80,
        ))

    output: list[Detection] = []
    for item in detections:
        if item.class_name.lower() == "person":
            output.append(item)
            continue
        x1, y1, x2, y2 = item.bbox
        area_ratio = max(0.0, x2 - x1) * max(0.0, y2 - y1) / frame_area
        cx, cy = (x1 + x2) * 0.5, (y1 + y2) * 0.5
        belongs_to_bin = any(
            px1 <= cx <= px2 and py1 <= cy <= py2
            for px1, py1, px2, py2 in protected
        )
        bbox_width = max(1.0, x2 - x1)
        horizontally_overlaps_bin = any(
            max(0.0, min(x2, px2) - max(x1, px1)) / bbox_width >= 0.20
            for px1, _py1, px2, _py2 in protected
        )
        large_floor_structure = (
            area_ratio >= 0.12
            and y2 >= frame_height * 0.90
            and horizontally_overlaps_bin
        )
        if (belongs_to_bin and area_ratio >= 0.055) or large_floor_structure:
            continue
        output.append(item)
    return output


def _live_candidate_key(
    waste: WastePick, frame_width: int, frame_height: int
) -> tuple[int, int, int, int]:
    """Coarse geometry key tolerant of detector jitter and label flicker.

    A bottle can alternate between ``bottle``, ``cup`` and the motion
    fallback while it is being held.  The old key included that unstable
    class name, so the live Groq crop was never submitted even though the
    physical object stayed in the same place.
    """
    x1, y1, x2, y2 = waste.bbox
    return (
        round(((x1 + x2) * .5 / max(1, frame_width)) * 8),
        round(((y1 + y2) * .5 / max(1, frame_height)) * 8),
        round(((x2 - x1) / max(1, frame_width)) * 8),
        round(((y2 - y1) / max(1, frame_height)) * 8),
    )


def _same_live_object(
    first: tuple[float, float, float, float] | None,
    second: tuple[float, float, float, float] | None,
) -> bool:
    """Match a tight Groq box to a broader, flickering detector proposal."""
    if first is None or second is None:
        return False
    ax1, ay1, ax2, ay2 = first
    bx1, by1, bx2, by2 = second
    intersection = max(0.0, min(ax2, bx2) - max(ax1, bx1)) * max(
        0.0, min(ay2, by2) - max(ay1, by1)
    )
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - intersection
    iou = intersection / max(1e-9, union)
    containment = intersection / max(1e-9, min(area_a, area_b))
    return iou >= 0.18 or containment >= 0.45


def _select_semantic_candidate(
    detector_waste: WastePick | None,
    motion_waste: WastePick | None,
) -> WastePick | None:
    """Require current motion before asking cloud vision to name an object.

    Static bin bodies, labels and room furniture may be valid COCO detections,
    but they are not objects a student is presenting. When a detector proposal
    overlaps the moving region, its tighter box is useful; otherwise the motion
    region is the safer crop and Gemini must locate the actual object inside it.
    """
    if motion_waste is None:
        return None
    if detector_waste is not None and _same_live_object(
        detector_waste.bbox, motion_waste.bbox
    ):
        return detector_waste
    return motion_waste


def _on_sigint(_sig, _frame) -> None:
    global _stop_requested
    _stop_requested = True
    logger.info("Ctrl+C received — shutting down...")


def _save_event_frame(frame, occurred_at: datetime) -> str | None:
    """Keep the exact high-resolution image used for classification."""
    try:
        folder = Path("data/event_images")
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / f"{occurred_at.strftime('%Y%m%dT%H%M%S_%fZ')}.jpg"
        if not cv2.imwrite(str(path), frame, [cv2.IMWRITE_JPEG_QUALITY, 90]):
            return None
        images = sorted(folder.glob("*.jpg"), key=lambda item: item.stat().st_mtime)
        for old in images[:-200]:
            old.unlink(missing_ok=True)
        return str(path)
    except Exception as exc:
        logger.warning("Could not save local event image: %s", exc)
        return None


def _link_evidence_outcome(
    event_store: EventStore,
    evidence_path: str | None,
    evidence_status: str,
    reason: str,
    event_key: str,
) -> None:
    if not evidence_path:
        return
    try:
        folder = Path(evidence_path).resolve()
        manifest_path = folder / "manifest.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        manifest["status"] = evidence_status
        manifest["reason"] = reason
        manifest["event_key"] = event_key
        manifest_path.write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        event_store.save_evidence_session({
            "session_id": manifest["session_id"],
            "started_at": manifest["started_at"],
            "completed_at": manifest["completed_at"],
            "status": evidence_status,
            "side": manifest.get("side"),
            "quality": manifest.get("flux_decision", {}).get("quality", 0.0),
            "confidence": manifest.get("flux_decision", {}).get("confidence", 0.0),
            "reason": reason,
            "evidence_path": str(folder),
            "protected": manifest.get("protected", False),
            "event_key": event_key,
            "manifest": manifest,
        })
    except Exception as exc:
        logger.warning("Could not link evidence session to event: %s", exc)


def _record_uncertain_flux_event(
    event_store: EventStore,
    cfg,
    flux: FluxDecision,
    badge: BadgeInfo,
    waste: WastePick | None,
    evidence_path: str | None,
    link_evidence: bool = True,
) -> dict | None:
    """Keep an enforce-mode uncertainty locally without changing a score."""
    student_name, class_name, identity_verified = resolve_identity(
        badge.student_name, badge.class_name, badge.found
    )
    occurred_at = datetime.now(timezone.utc)
    event_key = make_event_key(student_name, class_name, occurred_at)
    event = {
        "event_key": event_key,
        "occurred_at": occurred_at.isoformat(),
        "student_name": student_name,
        "class_name": class_name,
        "waste_name": waste.class_name if waste is not None else "rác chưa rõ",
        "waste_category": "unknown",
        "actual_side": flux.side or "unknown",
        "expected_side": None,
        "is_correct": None,
        "score_delta": 0,
        "confidence": flux.confidence,
        "source": "visual_flux_gate",
        "device_id": cfg.device_id,
        "image_url": None,
        "metadata": {
            "identity_verified": identity_verified,
            "evidence_status": "UNCERTAIN",
            "evidence_reason": flux.reason,
            "evidence_path": evidence_path,
            "flux": flux.as_dict(),
        },
    }
    if not event_store.save(event):
        return None
    if link_evidence:
        _link_evidence_outcome(
            event_store, evidence_path, "UNCERTAIN", flux.reason, event_key
        )
    return {
        **event,
        "evidence_status": "UNCERTAIN",
        "identity_verified": identity_verified,
        "waste_type": event["waste_name"],
        "waste_type_vi": event["waste_name"],
        "score_total": event_store.total_score(student_name, class_name),
        "_ts": time.monotonic(),
    }


def _persist_evidence_session(
    session,
    flux: FluxDecision,
    reflectance: ReflectanceResult | None,
    event_store: EventStore,
    archive: EvidenceArchive,
) -> str:
    """Encode crops and prune the ring buffer away from the display loop."""
    evidence_path, manifest = session.finalize(flux, reflectance)
    event_store.save_evidence_session({
        "session_id": session.session_id,
        "started_at": session.started_at,
        "completed_at": manifest["completed_at"],
        "status": flux.status,
        "side": flux.side,
        "quality": flux.quality,
        "confidence": flux.confidence,
        "reason": flux.reason,
        "evidence_path": evidence_path,
        "protected": session.protected,
        "manifest": manifest,
    })
    archive.prune()
    return evidence_path


def _annotate_frame(
    frame,
    detections: list[Detection],
    waste,
    badge_info,
    last_event: dict | None,
    inference_seconds: float = 0.0,
) -> "cv2.Mat":
    """Draw detection boxes, badge text overlay, and the last-event banner."""
    h, w = frame.shape[:2]
    annotated = frame.copy()

    # 1. Detection boxes
    for det in detections:
        if det.class_name.lower().strip() in {
            "hand", "hands", "left_hand", "right_hand", "wrist"
        }:
            continue
        x1, y1, x2, y2 = (int(v) for v in det.bbox)
        color = (0, 200, 255) if det.is_badge else (0, 255, 0)
        cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
        label = f"{det.class_name} {det.confidence:.2f}"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        cv2.rectangle(annotated, (x1, max(y1 - th - 8, 0)), (x1 + tw + 6, y1), color, -1)
        cv2.putText(
            annotated, label, (x1 + 3, max(y1 - 4, th + 2)),
            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA,
        )

    # 2. Badge region rectangle (so you can see what OCR is looking at)
    cfg = get_config()
    rx1, ry1, rx2, ry2 = cfg.badge_region.as_tuple()
    cv2.rectangle(annotated, (rx1, ry1), (rx2, ry2), (200, 200, 200), 1)

    # Bin split. With a front-facing camera, image-right is normally the
    # student's left. Labels make calibration obvious in the live stream.
    split_x = int(w * cfg.bin_split_x_ratio)
    cv2.line(annotated, (split_x, 0), (split_x, h), (255, 180, 0), 2)
    image_left_label = "STUDENT RIGHT: ORGANIC" if cfg.student_left_is_image_right else "STUDENT LEFT: INORGANIC"
    image_right_label = "STUDENT LEFT: INORGANIC" if cfg.student_left_is_image_right else "STUDENT RIGHT: ORGANIC"
    cv2.putText(annotated, image_left_label, (8, h - 42), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 220, 80), 1)
    cv2.putText(annotated, image_right_label, (split_x + 8, h - 42), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 220, 80), 1)

    # 3. Top-left status strip
    badge_status = "OK" if badge_info.found else "—"
    waste_status = waste.class_name if waste else "—"
    # Boxes are already drawn for every detection. Keep a compact object list
    # visible too, so multi-object recognition is obvious even when boxes
    # overlap. De-duplicate class names but preserve confidence order.
    object_names = []
    for det in sorted(detections, key=lambda item: item.confidence, reverse=True):
        if det.class_name not in object_names:
            object_names.append(det.class_name)
    object_summary = ", ".join(object_names[:5]) or "—"
    if len(object_names) > 5:
        object_summary += f" +{len(object_names) - 5}"
    status_lines = [
        f"Device: {cfg.device_id}",
        f"Objects: {len(detections)} [{object_summary}]",
        f"Waste:  {waste_status}  | AI: {(1.0 / inference_seconds):.1f} FPS" if inference_seconds > 0 else f"Waste:  {waste_status}",
        f"Badge:  {badge_status} ({badge_info.student_name or '-'} / {badge_info.class_name or '-'})",
    ]
    for i, line in enumerate(status_lines):
        cv2.putText(
            annotated, line, (8, 20 + i * 18),
            cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA,
        )

    # 4. Last-event banner across the bottom (sticky for ~5s)
    if last_event is not None and (time.monotonic() - last_event["_ts"]) < 5.0:
        student = last_event.get("student_name") or "?"
        cls = last_event.get("class_name") or "?"
        w_vi = last_event.get("waste_type_vi") or last_event.get("waste_type") or "?"
        conf = last_event.get("confidence", 0.0)
        text = f"  {student} lop {cls} vua vot {w_vi}  ({conf*100:.0f}%)"
        ok = last_event.get("is_correct")
        color = (40, 140, 40) if ok else ((40, 40, 190) if ok is False else (80, 80, 80))
        if ok is True:
            verdict = "DUNG"
        elif ok is False and last_event.get("score_delta", 0) < 0:
            verdict = f"SAI {last_event['score_delta']:+d}"
        elif ok is False:
            verdict = "SAI - CHUA GAN DANH TINH"
        else:
            verdict = "CHUA RO"
        text = f"  {student} lop {cls}: {w_vi} | {verdict}"
        cv2.rectangle(annotated, (0, h - 30), (w, h), color, -1)
        cv2.putText(
            annotated, text, (10, h - 10),
            cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2, cv2.LINE_AA,
        )

    return annotated


def _process_event(
    frame,
    vision_frame,
    detections,
    waste,
    badge_reader,
    groq_vision,
    supabase,
    event_store,
    cfg,
    actual_side: str | None = None,
    known_badge: BadgeInfo | None = None,
    flux_decision: FluxDecision | None = None,
    reflectance_result: ReflectanceResult | None = None,
    evidence_path: str | None = None,
    evidence_future: Future | None = None,
) -> tuple[BadgeInfo, dict | None]:
    """Run slow OCR, Groq, storage and upload work outside the display loop."""
    if evidence_future is not None:
        try:
            evidence_path = evidence_future.result(timeout=15.0)
        except Exception as exc:
            logger.warning("Evidence persistence did not complete: %s", exc)
    # Pi 4 is the identity authority. Never re-read a badge from the Pi 5
    # waste camera: its framing is optimized for held objects and bin mouths.
    local_badge = (
        known_badge
        if known_badge is not None and known_badge.found
        else BadgeInfo(None, None, False)
    )
    frame_h, frame_w = frame.shape[:2]
    vision_h, vision_w = vision_frame.shape[:2]
    sx = vision_w / max(1, frame_w)
    sy = vision_h / max(1, frame_h)
    vision_waste = type(waste)(
        class_name=waste.class_name,
        confidence=waste.confidence,
        bbox=(
            waste.bbox[0] * sx,
            waste.bbox[1] * sy,
            waste.bbox[2] * sx,
            waste.bbox[3] * sy,
        ),
    )
    reflectance_hint = None
    if reflectance_result is not None and reflectance_result.valid:
        reflectance_hint = {
            "available": True,
            "valid": True,
            "calibrated": reflectance_result.calibrated,
            "quality": reflectance_result.quality,
            "profile": reflectance_result.profile,
            "descriptor": reflectance_result.descriptor,
        }
    if reflectance_hint is None:
        vision = groq_vision.analyze(vision_frame, vision_waste, local_badge)
    else:
        vision = groq_vision.analyze(
            vision_frame, vision_waste, local_badge, reflectance_hint=reflectance_hint
        )
    badge = local_badge
    student_name, class_name, identity_verified = resolve_identity(
        badge.student_name,
        badge.class_name,
        badge.found,
    )
    if not identity_verified:
        logger.warning(
            "Student identity is not readable; keeping the waste event as anonymous "
            "(source=%s)",
            vision.source,
        )

    if actual_side is not None:
        decision = decide_bin_for_side(
            actual_side,
            vision.category,
            cfg.correct_score_delta,
            cfg.wrong_score_delta,
        )
    else:
        # Backward-compatible fallback for tests and non-calibrated callers.
        decision = decide_bin(
            waste.bbox,
            frame.shape[1],
            vision.category,
            cfg.bin_split_x_ratio,
            cfg.student_left_is_image_right,
            cfg.correct_score_delta,
            cfg.wrong_score_delta,
        )
    if flux_decision is None:
        # Compatibility path for unit tests and Flux shadow rollout. The old
        # tracker remains the trigger, while this synthetic proof is labelled
        # clearly in metadata and never confused with an enforced flux result.
        flux_decision = FluxDecision(
            "RETAINED", actual_side, 0.0, 0.0, None, 0.0, 0.0, 0.0,
            "legacy_tracker_shadow",
        )
    material_family = getattr(vision, "material_family", None)
    calibration = load_calibration(
        getattr(cfg, "vision_calibration_path", "data/vision_calibration.json")
    )
    evidence = EvidenceEngine(
        float(calibration.reflectance["strong_conflict_quality"])
    ).evaluate(
        flux_decision,
        identity_verified,
        groq_category=vision.category,
        material_family=material_family,
        reflectance=reflectance_result,
        evidence_path=evidence_path,
    )
    occurred_at = datetime.now(timezone.utc)
    event_key = make_event_key(student_name, class_name, occurred_at)
    local_image_path = _save_event_frame(vision_frame, occurred_at)
    # A wrong throw may be observed without a badge, but it must not deduct
    # points from an invented identity. Keep the raw verdict for later review.
    score_delta = decision.score_delta if evidence.score_allowed else 0
    print(format_event_block(
        student_name=student_name,
        class_name=class_name,
        waste_type_vi=vision.waste_name,
        waste_type_en=vision.category,
        confidence=vision.confidence,
    ))
    print(format_event_sentence(
        student_name=student_name,
        class_name=class_name,
        waste_class=vision.waste_name,
    ))
    event = {
        "event_key": event_key,
        "occurred_at": occurred_at.isoformat(),
        "student_name": student_name,
        "class_name": class_name,
        "waste_name": vision.waste_name,
        "waste_category": vision.category,
        "actual_side": decision.actual_side,
        "expected_side": decision.expected_side,
        "is_correct": decision.is_correct if evidence.status == "ACCEPTED" else None,
        "score_delta": score_delta,
        "confidence": vision.confidence,
        "source": vision.source,
        "device_id": cfg.device_id,
        "image_url": None,
        "metadata": {
            "yolo_class": waste.class_name,
            "yolo_confidence": waste.confidence,
            "bbox": list(waste.bbox),
            "vision_resolution": [vision_w, vision_h],
            "identity_verified": identity_verified,
            "unattributed_score_delta": decision.score_delta if not identity_verified else 0,
            "local_image_path": local_image_path,
            "bin_zone_confirmed": actual_side is not None,
            "evidence_status": evidence.status,
            "evidence_reason": evidence.reason,
            "evidence_path": evidence.evidence_path,
            "flux": flux_decision.as_dict(),
            "reflectance": (
                reflectance_result.serializable() if reflectance_result is not None else None
            ),
            "material_family": material_family,
        },
    }
    if not event_store.save(event):
        logger.warning("Duplicate event key ignored: %s", event_key)
        return badge, None
    _link_evidence_outcome(
        event_store, evidence_path, evidence.status, evidence.reason, event_key
    )
    score_total = event_store.total_score(student_name, class_name)
    display_event = {
        **event,
        "evidence_status": evidence.status,
        "identity_verified": identity_verified,
        "waste_type": vision.waste_name,
        "waste_type_vi": vision.waste_name,
        "score_total": score_total,
        "_ts": time.monotonic(),
    }
    logger.info(
        "Event %s | category=%s actual=%s expected=%s correct=%s delta=%+d total=%d",
        event_key, vision.category, decision.actual_side, decision.expected_side,
        decision.is_correct, score_delta, score_total,
    )
    if not cfg.upload_on_console_only and evidence.status == "ACCEPTED":
        inserted = supabase.upload_event(
            event_key=event_key,
            occurred_at=occurred_at.isoformat(),
            student_name=student_name,
            class_name=class_name,
            waste_type=vision.waste_name,
            waste_category=vision.category,
            actual_side=decision.actual_side,
            expected_side=decision.expected_side,
            is_correct=decision.is_correct,
            score_delta=score_delta,
            confidence=vision.confidence,
            source=vision.source,
            image_bgr=vision_frame,
        )
        if inserted:
            logger.info("Uploaded event id=%s", inserted.get("id"))
    elif cfg.upload_on_console_only:
        logger.info("Skipping Supabase upload (UPLOAD_ON_CONSOLE_ONLY=true)")
    else:
        logger.info("Keeping UNCERTAIN event local; Supabase schema is unchanged")
    return badge, display_event


def run() -> int:
    global _stop_requested
    _stop_requested = False
    cfg = get_config()
    setup_logging(cfg.log_level, log_dir=Path("logs"))
    logger.info("Smart Trash Bin MVP v2 starting (device=%s)", cfg.device_id)

    signal.signal(signal.SIGINT, _on_sigint)
    signal.signal(signal.SIGTERM, _on_sigint)

    # Initialize subsystems in dependency order. Each one logs but does not
    # raise — except YOLO weights and camera, where failing means we cannot
    # function at all.
    try:
        get_camera()
    except Exception as exc:
        logger.fatal("Camera init failed: %s", exc)
        return 2
    # Build PyTorch/YOLO inside its inference worker. On Raspberry Pi ARM,
    # constructing the OpenMP backend on the UI thread and consuming it from
    # another thread can intermittently corrupt the prediction tensor.
    detector = LazyDetector(get_detector)

    # These may fail safely — the app still runs in console-only mode.
    # Badge OCR lives on the dedicated Pi 4. Keeping this as None also avoids
    # loading PaddleOCR/model memory on the Pi 5.
    badge_reader = None
    badge_node = BadgeNodeClient(
        cfg.badge_node_url,
        cfg.badge_node_poll_seconds,
        cfg.badge_node_timeout_seconds,
        cfg.badge_node_disconnect_grace_seconds,
    ) if cfg.badge_node_enabled else None
    if badge_node is not None:
        badge_node.start()
        logger.info("Pi 4 badge node enabled at %s", cfg.badge_node_url)
    groq_vision = get_cloud_vision()
    logger.info(
        "Cloud vision provider: %s (enabled=%s)",
        groq_vision.provider,
        groq_vision.enabled,
    )
    supabase = get_supabase()
    event_store = EventStore(cfg.local_db_path)
    calibration = load_calibration(cfg.vision_calibration_path)
    requested_flux_mode = cfg.flux_mode if cfg.flux_mode in {"shadow", "enforce"} else "shadow"
    flux_mode = requested_flux_mode
    if requested_flux_mode == "enforce" and not calibration.enforce_ready:
        flux_mode = "shadow"
        logger.warning(
            "FLUX_MODE=enforce refused: calibration is not verified (%s); running shadow",
            calibration.source,
        )
    flux_gate = VisualFluxGate(calibration)
    evidence_archive = EvidenceArchive(cfg.evidence_root, cfg.evidence_max_gb)
    reflectance_scanner = ActiveReflectanceScanner(
        calibration, cfg.reflectance_white_calibration_path
    )
    bin_zones = BinZones(cfg.bin_zones_path, cfg.student_left_is_image_right)
    # A mounted camera uses installer-tagged polygons. Auto mode deliberately
    # discards saved geometry and reacquires the mouths after every start.
    if cfg.auto_bin_tracking_enabled:
        bin_zones.calibrated = False
    dynamic_bin_tracker = (
        DynamicBinTracker(
            # Six consistent geometric observations prevent a face, phone or
            # hand passing the camera from becoming a fake bin calibration.
            confirm_frames=6, max_lost_frames=8, locate_every_frames=3,
        )
        if cfg.bin_tracking_enabled and cfg.auto_bin_tracking_enabled else None
    )
    kiosk_ui = KioskUI(cfg.maintenance_debug, cfg.bin_tracking_enabled)
    try:
        async_detector = ProcessAsyncDetector()
        logger.info("YOLO running in an isolated process")
    except Exception as exc:
        logger.warning("Process detector unavailable (%s); using thread fallback", exc)
        async_detector = AsyncDetector(detector)
    motion_fallback = MotionFallback(
        min_area_ratio=cfg.motion_min_area_ratio,
        max_area_ratio=cfg.motion_max_area_ratio,
    ) if cfg.motion_fallback_enabled else None
    event_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="event-worker")
    vision_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="vision-worker")
    evidence_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="evidence-worker")
    logger.info(
        "Pipeline ready (supabase=%s, console_only=%s, flux=%s, calibration=%s, scanner=%s)",
        "on" if supabase.enabled else "off",
        cfg.upload_on_console_only,
        flux_mode,
        "verified" if calibration.enforce_ready else "shadow-only",
        "calibrated" if reflectance_scanner.calibrated else "shadow",
    )

    # Start the MJPEG stream server (no-op if STREAM_ENABLED=0).
    if cfg.stream_enabled:
        try:
            _start_stream_server(cfg.stream_host, cfg.stream_port)
        except OSError as exc:
            logger.warning("Stream server failed to start (%s) — continuing without it.", exc)

    # Optionally show an OpenCV window on the HDMI display.
    window_name = "Smart Trash Bin"
    if cfg.show_window:
        try:
            cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
            cv2.resizeWindow(window_name, kiosk_ui.WIDTH, kiosk_ui.HEIGHT)
            cv2.setMouseCallback(
                window_name,
                lambda event, x, y, _flags, _param: kiosk_ui.handle_mouse(
                    event, x, y, bin_zones
                ),
            )
            if cfg.show_fullscreen:
                cv2.setWindowProperty(
                    window_name,
                    cv2.WND_PROP_FULLSCREEN,
                    cv2.WINDOW_FULLSCREEN,
                )
        except Exception as exc:
            logger.warning("OpenCV window unavailable (%s) — set SHOW_WINDOW=0 to silence.", exc)
            cfg_show_window = False
        else:
            cfg_show_window = True
    else:
        cfg_show_window = False

    last_skip_log = 0.0
    last_event: dict | None = None
    last_badge = BadgeInfo(None, None, False)
    identity_node_state = "connecting" if badge_node is not None else "disabled"
    last_remote_identity_key = ""
    throw_tracker = ThrowTracker(bin_zones)
    detections: list[Detection] = []
    waste = None
    inference_seconds = 0.0
    last_detection_sequence = -1
    motion_waste: WastePick | None = None
    semantic_candidate: WastePick | None = None
    display_detections: list[Detection] = []
    pending_event: Future | None = None
    pending_identity: Future | None = None
    pending_bin_scan: Future | None = None
    pending_live_classification: Future | None = None
    pending_live_local_class: str | None = None
    pending_live_source_bbox = None
    pending_live_frame_size = (cfg.camera_width, cfg.camera_height)
    live_classification = None
    live_classification_bbox = None
    live_classification_local_class: str | None = None
    live_classification_at = float("-inf")
    live_stable_key = None
    live_stable_frames = 0
    live_last_requested_key = None
    live_last_request_at = float("-inf")
    live_clear_frames = 0
    pending_bin_candidate: dict[str, list[tuple[float, float]]] | None = None
    bin_candidate_misses = 0
    last_event_started = float("-inf")
    last_identity_attempt = float("-inf")
    identity_expires_at = 0.0
    last_bin_scan_attempt = time.monotonic() - 55.0
    last_bin_signature = None
    person_absent_frames = 0
    # Local OpenCV verification is faster and deterministic for the two open
    # cardboard/plastic bins.  Keep the network locator as an emergency code
    # path, but do not spend Groq quota while the camera is being positioned.
    semantic_bin_scan_enabled = False
    if not cfg.bin_tracking_enabled:
        logger.info("Waste-recognition-only mode: bin locating and scoring are disabled")
    elif not cfg.auto_bin_tracking_enabled:
        logger.info(
            "Fixed bin zones: calibrated=%s path=%s",
            bin_zones.calibrated,
            cfg.bin_zones_path,
        )
    flux_decision = FluxDecision("IDLE", None, 0.0, 0.0, None, 0.0, 0.0, 0.0)
    evidence_session = None
    latest_reflectance: ReflectanceResult | None = None
    queued_event = None
    baseline_candidate = None
    recent_candidate = None
    recent_candidate_at = float("-inf")
    white_calibration_requested = False

    try:
        while not _stop_requested:
            try:
                packet = get_camera().get_frame_packet()
                frame = packet.frame
            except Exception as exc:
                logger.error("Frame capture failed: %s", exc)
                time.sleep(cfg.loop_sleep_seconds)
                continue

            # A scanner frame belongs to the pattern that was rendered during
            # the preceding display refresh. Advance only after that exposure.
            if cfg.reflectance_enabled and reflectance_scanner.active:
                scan_result = reflectance_scanner.ingest(packet)
                if scan_result is not None:
                    latest_reflectance = scan_result
                    get_camera().restore_auto_controls()
                    if white_calibration_requested:
                        try:
                            reflectance_scanner.save_white_calibration(scan_result)
                            logger.info("A4 white reflectance calibration saved")
                        except Exception as exc:
                            logger.warning("A4 white calibration rejected: %s", exc)
                        white_calibration_requested = False
                    logger.info(
                        "Reflectance burst %s (profile=%s quality=%.2f calibrated=%s)",
                        scan_result.reason, scan_result.profile, scan_result.quality,
                        scan_result.calibrated,
                    )

            # Bin geometry and physical-retention evidence are updated at
            # camera rate, independently of the slower detector snapshots.
            if dynamic_bin_tracker is not None:
                bins_were_ready = bin_zones.calibrated
                tracked_bins = dynamic_bin_tracker.update(frame)
                if tracked_bins is not None:
                    bin_zones.apply_image_polygons(
                        tracked_bins["image_left"], tracked_bins["image_right"], persist=False
                    )
                    if not bins_were_ready:
                        throw_tracker.reset()
                        flux_gate.reset()
                        logger.info("Automatic moving-camera bin tracking locked")
                else:
                    bin_zones.calibrated = False
                    if bins_were_ready:
                        throw_tracker.reset()
                        flux_gate.reset()
                        logger.info("Bin tracking lost; scoring paused until automatic reacquire")
            elif cfg.auto_bin_tracking_enabled:
                # Auto mode must pause scoring while the moving-camera tracker
                # is unavailable.  In fixed mode, however, the installer-tagged
                # polygons loaded at startup remain authoritative.
                bin_zones.calibrated = False

            flux_decision = flux_gate.observe(packet, bin_zones)
            candidate_for_evidence = waste
            if (
                candidate_for_evidence is None
                and baseline_candidate is not None
                and time.monotonic() - baseline_candidate[1] <= 2.5
            ):
                candidate_for_evidence = baseline_candidate[0].waste
            if (
                candidate_for_evidence is None
                and recent_candidate is not None
                and time.monotonic() - recent_candidate_at <= 2.5
            ):
                candidate_for_evidence = recent_candidate
            if evidence_session is None and flux_decision.status == "INFLOW":
                evidence_session = evidence_archive.start(candidate_for_evidence)
            if evidence_session is not None:
                evidence_session.add_flux(flux_decision)
                if flux_gate.active or flux_decision.status in VisualFluxGate.TERMINAL:
                    evidence_session.add_frame(packet, candidate_for_evidence)

            if flux_decision.status in VisualFluxGate.TERMINAL:
                associated_reflectance = (
                    latest_reflectance
                    if latest_reflectance is not None
                    and latest_reflectance.completed_at > 0
                    and time.monotonic() - latest_reflectance.completed_at <= 3.0
                    else None
                )
                evidence_path = None
                evidence_future = None
                if evidence_session is not None:
                    evidence_path = str(evidence_session.path)
                    evidence_future = evidence_executor.submit(
                        _persist_evidence_session,
                        evidence_session,
                        flux_decision,
                        associated_reflectance,
                        event_store,
                        evidence_archive,
                    )
                if flux_decision.status == "RETAINED" and flux_mode == "enforce":
                    event_waste = candidate_for_evidence
                    if event_waste is None and flux_decision.side is not None:
                        polygon = bin_zones.polygon(
                            flux_decision.side, frame.shape[1], frame.shape[0]
                        )
                        x1, y1 = polygon.min(axis=0)
                        x2, y2 = polygon.max(axis=0)
                        event_waste = WastePick(
                            "unclassified_object", 0.0,
                            (float(x1), float(y1), float(x2), float(y2)),
                        )
                    if event_waste is not None:
                        queued_event = {
                            "waste": event_waste,
                            "side": flux_decision.side,
                            "flux": flux_decision,
                            "reflectance": associated_reflectance,
                            "evidence_path": evidence_path,
                            "evidence_future": evidence_future,
                            "frame": frame.copy(),
                            "detections": list(detections),
                        }
                elif flux_decision.status == "UNCERTAIN" and flux_mode == "enforce":
                    uncertain_event = _record_uncertain_flux_event(
                        event_store, cfg, flux_decision, last_badge,
                        candidate_for_evidence, evidence_path,
                        link_evidence=evidence_future is None,
                    )
                    if uncertain_event is not None:
                        last_event = uncertain_event
                        HUB.set_event(last_event)
                        if evidence_future is not None:
                            event_key = uncertain_event["event_key"]
                            reason = flux_decision.reason
                            evidence_future.add_done_callback(
                                lambda future, key=event_key, why=reason: _link_evidence_outcome(
                                    event_store,
                                    future.result() if not future.exception() else None,
                                    "UNCERTAIN",
                                    why,
                                    key,
                                )
                            )
                evidence_session = None

            # Camera/display never waits for YOLO. The worker consumes only the
            # newest submitted frame and discards stale queued frames.
            async_detector.submit(frame)
            snapshot = async_detector.snapshot()
            if snapshot.sequence >= 0:
                detections = _filter_bin_structure_detections(
                    snapshot.detections,
                    bin_zones,
                    frame.shape[1],
                    frame.shape[0],
                )
                waste = pick_best_waste(detections, (frame.shape[1], frame.shape[0]))
                if waste is not None:
                    recent_candidate = waste
                    recent_candidate_at = time.monotonic()
                inference_seconds = snapshot.inference_seconds
            motion_frame = snapshot.frame if snapshot.frame is not None else frame
            if (
                motion_fallback is not None
                and snapshot.sequence >= 0
                and snapshot.sequence != last_detection_sequence
            ):
                motion_waste = motion_fallback.detect(motion_frame)
            # Raw YOLO labels are internal proposals only. Requiring overlap
            # with current motion prevents static bins, their paper signs and
            # background furniture from being sent to Gemini or shown as rác.
            semantic_candidate = _select_semantic_candidate(waste, motion_waste)
            display_detections = []

            is_fresh_snapshot = (
                snapshot.sequence >= 0
                and snapshot.sequence != last_detection_sequence
            )
            now_live = time.monotonic()
            if pending_live_classification is not None and pending_live_classification.done():
                try:
                    live_classification = pending_live_classification.result()
                    if (
                        not live_classification.source.endswith("_live_crop")
                        or live_classification.confidence < 0.60
                        or "không rõ" in live_classification.waste_name.lower()
                    ):
                        logger.info(
                            "Ignoring non-cloud/low-quality live classification: %s (%s, %.2f)",
                            live_classification.waste_name,
                            live_classification.source,
                            live_classification.confidence,
                        )
                        live_classification = None
                        live_classification_bbox = None
                        # A temporary API/quality failure must not blacklist
                        # the object until it leaves the scene. Retry after the
                        # normal four-second rate limit instead.
                        live_last_requested_key = None
                        pending_live_classification = None
                        continue
                    live_classification_at = now_live
                    live_classification_local_class = pending_live_local_class
                    live_classification_bbox = pending_live_source_bbox
                    if live_classification.object_bbox is not None:
                        nx1, ny1, nx2, ny2 = live_classification.object_bbox
                        source_width, source_height = pending_live_frame_size
                        live_classification_bbox = (
                            nx1 * source_width, ny1 * source_height,
                            nx2 * source_width, ny2 * source_height,
                        )
                    logger.info(
                        "Live waste classified: %s (%s, %.2f)",
                        live_classification.waste_name,
                        live_classification.category,
                        live_classification.confidence,
                    )
                except Exception:
                    logger.exception("Live waste classification failed")
                    live_classification = None
                pending_live_classification = None

            # Live semantic naming is independent from throw/bin tracking.
            # Previously this whole branch was disabled whenever bin tracking
            # was enabled, so the kiosk showed raw YOLO labels even though the
            # crop-to-Groq implementation existed and the API was healthy.
            if is_fresh_snapshot:
                if semantic_candidate is None:
                    live_stable_key = None
                    live_stable_frames = 0
                    live_clear_frames += 1
                    if live_clear_frames >= 2:
                        live_last_requested_key = None
                else:
                    live_clear_frames = 0
                    candidate_key = _live_candidate_key(
                        semantic_candidate, frame.shape[1], frame.shape[0]
                    )
                    if candidate_key == live_stable_key:
                        live_stable_frames += 1
                    else:
                        live_stable_key = candidate_key
                        live_stable_frames = 1
                        if (
                            live_classification_bbox is not None
                            and not _same_live_object(
                                live_classification_bbox, semantic_candidate.bbox
                            )
                        ):
                            live_classification = None
                            live_classification_bbox = None
                    required_stable_frames = 2
                    if (
                        groq_vision.enabled
                        and live_stable_frames >= required_stable_frames
                        and pending_live_classification is None
                        and live_last_requested_key is None
                        and now_live - live_last_request_at >= 4.0
                        and snapshot.frame is not None
                    ):
                        live_last_requested_key = candidate_key
                        live_last_request_at = now_live
                        pending_live_local_class = semantic_candidate.class_name
                        pending_live_source_bbox = semantic_candidate.bbox
                        pending_live_frame_size = (
                            snapshot.frame.shape[1], snapshot.frame.shape[0]
                        )
                        # The preview stays cheap at 640x480, but semantic
                        # classification gets the synchronized high-resolution
                        # stream. Scale the detector box to the main stream so
                        # Groq receives both useful context and a sharp crop.
                        classification_frame = snapshot.frame.copy()
                        classification_waste = waste
                        try:
                            event_frame = get_camera().get_event_frame()
                            event_h, event_w = event_frame.shape[:2]
                            preview_h, preview_w = snapshot.frame.shape[:2]
                            scale_x = event_w / max(1, preview_w)
                            scale_y = event_h / max(1, preview_h)
                            x1, y1, x2, y2 = semantic_candidate.bbox
                            classification_frame = event_frame
                            classification_waste = WastePick(
                                semantic_candidate.class_name,
                                semantic_candidate.confidence,
                                (
                                    x1 * scale_x,
                                    y1 * scale_y,
                                    x2 * scale_x,
                                    y2 * scale_y,
                                ),
                            )
                        except Exception as exc:
                            logger.debug(
                                "High-resolution live crop unavailable; using preview: %s",
                                exc,
                            )
                        pending_live_classification = vision_executor.submit(
                            groq_vision.classify_waste,
                            classification_frame,
                            classification_waste,
                        )

            display_waste = None
            if (
                live_classification is not None
                and live_classification_bbox is not None
                and now_live - live_classification_at <= 8.0
                and (
                    semantic_candidate is None
                    or _same_live_object(
                        live_classification_bbox, semantic_candidate.bbox
                    )
                )
            ):
                live_display_name = live_classification.waste_name
                if live_classification.category == "organic":
                    live_display_name += " • hữu cơ"
                elif live_classification.category == "inorganic":
                    live_display_name += " • vô cơ"
                display_waste = WastePick(
                    live_display_name,
                    live_classification.confidence,
                    live_classification_bbox,
                )
                display_detections.append(
                    Detection(
                        live_display_name,
                        live_classification.confidence,
                        live_classification_bbox,
                        -2,
                    )
                )

            # Collect a completed OCR/Groq/upload job without blocking video.
            if badge_node is not None:
                remote_identity = badge_node.snapshot()
                identity_node_state = remote_identity.state
                HUB.set_identity(remote_identity.as_dict())
                if remote_identity.badge.found:
                    last_badge = remote_identity.badge
                    if remote_identity.event_key != last_remote_identity_key:
                        last_remote_identity_key = remote_identity.event_key
                        logger.info(
                            "Student received from Pi 4: %s / %s",
                            last_badge.student_name,
                            last_badge.class_name,
                        )
                else:
                    last_badge = BadgeInfo(None, None, False)

            if pending_event is not None and pending_event.done():
                try:
                    completed_badge, completed_event = pending_event.result()
                    if badge_node is None:
                        last_badge = completed_badge
                    if completed_badge.found and badge_node is None:
                        # Keep the identity visible with the result, then make
                        # the next student scan their own badge.
                        identity_expires_at = time.monotonic() + 12.0
                    if completed_event is not None:
                        last_event = completed_event
                        HUB.set_event(last_event)
                        if badge_node is not None:
                            badge_node.request_clear()
                except Exception:
                    logger.exception("Background event processing failed")
                pending_event = None

            if pending_identity is not None and pending_identity.done():
                try:
                    identity = pending_identity.result()
                    if identity.found:
                        last_badge = identity
                        # Badge and bin views are intentionally sequential: the
                        # camera may no longer see the student while it watches
                        # the throw, so never clear identity on person absence.
                        identity_expires_at = time.monotonic() + 45.0
                        logger.info(
                            "Student ready: %s / %s",
                            identity.student_name,
                            identity.class_name,
                        )
                except Exception:
                    logger.exception("Background badge pre-scan failed")
                pending_identity = None

            if pending_bin_scan is not None and pending_bin_scan.done():
                try:
                    located = pending_bin_scan.result()
                    if located:
                        bin_zones.apply_image_polygons(
                            located["image_left"], located["image_right"]
                        )
                        throw_tracker.reset()
                        logger.info("Two physical trash-bin mouths verified and locked")
                    else:
                        logger.warning("Bin scan rejected: two clear trash-bin mouths not visible")
                except Exception:
                    logger.exception("Background bin scan failed")
                pending_bin_scan = None

            # Annotate + publish every frame, regardless of whether an event
            # was detected. This makes the live preview useful for camera /
            # lighting tuning even when nothing is happening.
            annotated = kiosk_ui.render(
                frame,
                display_detections,
                display_waste,
                last_badge,
                last_event,
                inference_seconds,
                bin_zones,
                processing=(
                    pending_event is not None
                    or pending_live_classification is not None
                ),
                tracking_state=(
                    flux_decision.status
                    if flux_decision.status in {"INFLOW", "WAIT_RETURN"}
                    else throw_tracker.state
                ),
                bin_candidate=pending_bin_candidate,
                evidence_state=(
                    "SCANNING" if reflectance_scanner.active else flux_decision.status
                ),
                scan_pattern=reflectance_scanner.current_pattern,
                identity_node_state=identity_node_state,
            )
            try:
                HUB.update(annotated, display_detections, raw_frame=frame)
            except Exception as exc:
                logger.debug("Stream push failed: %s", exc)

            if cfg_show_window:
                try:
                    cv2.imshow(window_name, annotated)
                    key = cv2.waitKey(1) & 0xFF
                    if key == ord("q"):
                        _stop_requested = True
                    elif key == ord("f"):
                        current = cv2.getWindowProperty(window_name, cv2.WND_PROP_FULLSCREEN)
                        target = cv2.WINDOW_NORMAL if current == cv2.WINDOW_FULLSCREEN else cv2.WINDOW_FULLSCREEN
                        cv2.setWindowProperty(window_name, cv2.WND_PROP_FULLSCREEN, target)
                    elif key == ord("c") and not reflectance_scanner.active:
                        # Maintenance-only one-time A4 calibration. Hold a
                        # white A4 sheet in the central scan region and press C.
                        h, w = frame.shape[:2]
                        calibration_target = WastePick(
                            "a4_white", 1.0,
                            (w * .32, h * .18, w * .68, h * .78),
                        )
                        locked = get_camera().lock_auto_controls(packet)
                        if reflectance_scanner.start(calibration_target, locked):
                            white_calibration_requested = True
                            logger.info("A4 white calibration burst started")
                except Exception as exc:
                    logger.warning("imshow failed (%s) — disabling window.", exc)
                    cfg_show_window = False
            if cfg_show_window and reflectance_scanner.current_pattern is not None:
                reflectance_scanner.mark_pattern_displayed()

            if kiosk_ui.exit_requested:
                logger.info("Touchscreen maintenance exit requested")
                _stop_requested = True
                continue

            # Network classification is queued only after the selected gate
            # (legacy tracker in shadow, Flux Gate in enforce) has fired.
            if queued_event is not None and pending_event is None:
                now = time.monotonic()
                if now - last_event_started >= cfg.event_cooldown_seconds:
                    last_event_started = now
                    event_frame = queued_event["frame"]
                    try:
                        vision_frame = get_camera().get_event_frame()
                    except Exception as exc:
                        logger.warning("High-resolution event capture failed: %s", exc)
                        vision_frame = event_frame
                    pending_event = event_executor.submit(
                        _process_event,
                        event_frame,
                        vision_frame,
                        queued_event["detections"],
                        queued_event["waste"],
                        badge_reader,
                        groq_vision,
                        supabase,
                        event_store,
                        cfg,
                        queued_event["side"],
                        last_badge,
                        queued_event["flux"],
                        queued_event["reflectance"],
                        queued_event["evidence_path"],
                        queued_event.get("evidence_future"),
                    )
                    queued_event = None
                else:
                    logger.info("Queued event discarded during %.1fs cooldown", cfg.event_cooldown_seconds)
                    queued_event = None

            # Debounce only on fresh AI results, not repeated display frames.
            is_new_detection = snapshot.sequence >= 0 and snapshot.sequence != last_detection_sequence
            if not is_new_detection:
                time.sleep(cfg.loop_sleep_seconds)
                continue
            last_detection_sequence = snapshot.sequence

            # Create an identity session before the throw. A successful badge
            # is held while the same student remains in view and cleared after
            # the scene has been empty for a short period.
            person_present = any(d.class_name.lower() == "person" for d in detections)
            badge_subject_present = _badge_subject_present(
                detections, frame.shape[1], frame.shape[0]
            )

            now = time.monotonic()
            if badge_node is None and last_badge.found and now >= identity_expires_at:
                last_badge = BadgeInfo(None, None, False)

            if (
                semantic_bin_scan_enabled
                and
                not bin_zones.calibrated
                and not person_present
                and pending_bin_scan is None
                and pending_identity is None
                and now - last_bin_scan_attempt >= 60.0
            ):
                last_bin_scan_attempt = now
                try:
                    bin_frame = get_camera().get_event_frame()
                    signature = _scene_signature(bin_frame)
                    if _scene_changed(last_bin_signature, signature):
                        last_bin_signature = signature
                        pending_bin_scan = vision_executor.submit(
                            groq_vision.locate_bin_mouths, bin_frame
                        )
                    else:
                        logger.debug("Bin scene unchanged; skipping repeated Groq scan")
                except Exception as exc:
                    logger.warning("Bin scan capture failed: %s", exc)

            if badge_node is None and badge_subject_present:
                if (
                    not last_badge.found
                    and pending_identity is None
                    and now - last_identity_attempt >= cfg.identity_scan_interval_seconds
                ):
                    last_identity_attempt = now
                    try:
                        identity_frame = get_camera().get_event_frame()
                        pending_identity = vision_executor.submit(
                            groq_vision.identify_student, identity_frame
                        )
                    except Exception as exc:
                        logger.warning("Badge pre-scan capture failed: %s", exc)

            # Motion fallback runs only when a fresh AI result arrives. Running
            # background subtraction on all 30 display frames needlessly costs
            # preview FPS on a Pi 4.
            candidates = pick_waste_candidates(detections)
            if (
                cfg.reflectance_enabled
                and cfg_show_window
                and bin_zones.calibrated
                and candidates
                and not reflectance_scanner.active
                and reflectance_scanner.should_trigger(
                    candidates[0], bin_zones, motion_frame.shape[1], motion_frame.shape[0]
                )
            ):
                locked = get_camera().lock_auto_controls(packet)
                reflectance_scanner.start(candidates[0], controls_locked=locked)
            # Motion is allowed only to continue an already-proven hand-held
            # track. ThrowTracker intentionally refuses to start from motion.
            if motion_waste is not None and throw_tracker.active_waste is not None:
                candidates.append(motion_waste)
            throw_event = throw_tracker.observe(
                candidates,
                detections,
                motion_frame.shape[1],
                motion_frame.shape[0],
            )
            if throw_event is None:
                now = time.monotonic()
                if now - last_skip_log > 2.0:
                    logger.debug(
                        "Waiting (tracker=%s, waste=%s, badge_found=%s, bins=%s)",
                        throw_tracker.state,
                        waste.class_name if waste else None,
                        last_badge.found,
                        bin_zones.calibrated,
                    )
                    last_skip_log = now
                time.sleep(cfg.loop_sleep_seconds)
                continue

            baseline_candidate = (throw_event, time.monotonic())
            if flux_mode == "shadow" and queued_event is None:
                # During rollout A the old tracker remains authoritative while
                # Flux Gate records evidence for the ablation study.
                if throw_event.waste.class_name != "unclassified_object" and snapshot.frame is not None:
                    event_frame = snapshot.frame.copy()
                else:
                    event_frame = frame.copy()
                queued_event = {
                    "waste": throw_event.waste,
                    "side": throw_event.side,
                    "flux": None,
                    "reflectance": (
                        latest_reflectance
                        if latest_reflectance is not None
                        and latest_reflectance.completed_at > 0
                        and time.monotonic() - latest_reflectance.completed_at <= 3.0
                        else None
                    ),
                    "evidence_path": None,
                    "evidence_future": None,
                    "frame": event_frame,
                    "detections": list(detections),
                }
                logger.info("Legacy tracker candidate queued (Flux Gate shadow mode)")

            time.sleep(cfg.loop_sleep_seconds)
    finally:
        if reflectance_scanner.active:
            reflectance_scanner.abort("shutdown")
            get_camera().restore_auto_controls()
        async_detector.stop()
        event_executor.shutdown(wait=True, cancel_futures=True)
        evidence_executor.shutdown(wait=True, cancel_futures=False)
        vision_executor.shutdown(wait=False, cancel_futures=True)
        if badge_node is not None:
            badge_node.stop()
        shutdown_camera()
        event_store.close()
        if cfg_show_window:
            try:
                cv2.destroyAllWindows()
            except Exception:
                pass
        logging.shutdown()
    return 0


if __name__ == "__main__":
    if get_config().app_mode == "snapshot":
        from snapshot_app import run as run_snapshot
        sys.exit(run_snapshot())
    sys.exit(run())
