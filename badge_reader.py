"""Badge OCR with PaddleOCR.

Two strategies:

1. If the YOLO model exposes a `badge` class, we crop the highest-confidence
   badge detection and OCR it.
2. Otherwise, we OCR a fixed rectangle in the frame (configured via
   `BADGE_REGION_*` env vars) and optionally apply a perspective warp if a
   4-sided contour is detected inside that crop.

The result is a `BadgeInfo` with `student_name` and `class_name`. On any
failure (no badge, OCR error, empty text), we return the Unknown placeholders
and the caller decides what to do.
"""
from __future__ import annotations

import logging
import re
import threading
from typing import Optional

import cv2
import numpy as np

from config import get_config
from utils import (
    BadgeInfo,
    Detection,
    crop_region,
    find_largest_quad,
    four_point_warp,
    safe_crop,
)

logger = logging.getLogger(__name__)


# Class label patterns we accept for the "class name" line on the badge.
# Examples we want to match: "Lớp: 7A1", "Lop 7A1", "Lớp 7A1", "Lớp:7A4",
# "Lop:7A4", "Lơp 7A1", "Lưp 7A1", "CLASS 10A2", "7A7", "10 A 1".
# The first pattern is intentionally permissive: it accepts any of the
# Vietnamese vowel variants of "o" (ơ, ớ, ô, ư, ớ, Ơ…) and the no-diacritic
# "o" form because PaddleOCR often drops diacritics on lower-resolution
# captures.
_O_VARIANTS = "o\u00f4\u01a1\u01b0\u01a3\u1edb\u1eda\u01a1"
_CLASS_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(rf"^l[{_O_VARIANTS}]{{1,3}}p\s*[:\-]?\s*(.+)$", re.IGNORECASE),
    re.compile(r"^class\s*[:\-]?\s*(.+)$", re.IGNORECASE),
    re.compile(r"^(\d+\s*[A-Z]\s*\d*)$"),
    re.compile(r"^(\d+[A-Z]\d*)$"),
)


class BadgeReader:
    def __init__(self, lang: Optional[str] = None,
                 use_angle_cls: Optional[bool] = None) -> None:
        cfg = get_config()
        self._lang = (lang or cfg.ocr_lang).split(",")[0].strip() or "vi"
        self._use_angle_cls = cfg.ocr_use_angle_cls if use_angle_cls is None else use_angle_cls
        self._ocr = self._build_ocr()

    def _build_ocr(self):
        try:
            from paddleocr import PaddleOCR  # type: ignore
        except Exception as exc:
            logger.error("PaddleOCR import failed: %s — badge OCR will be unavailable", exc)
            return None
        try:
            return PaddleOCR(use_angle_cls=self._use_angle_cls, lang=self._lang, show_log=False)
        except Exception as exc:
            logger.error("PaddleOCR init failed: %s", exc)
            return None

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    def read(self, frame: np.ndarray, detections: list[Detection]) -> BadgeInfo:
        """OCR the badge in `frame` using either a `badge` detection or the
        configured region. Never raises.
        """
        if frame is None or frame.size == 0:
            return self._unknown("")

        try:
            crop = self._select_crop(frame, detections)
            if crop is None or crop.size == 0:
                return self._unknown("")

            text = self._run_ocr(crop)
            if not text.strip():
                return self._unknown(text)

            return self._parse_text(text)
        except Exception as exc:
            logger.warning("Badge OCR failed: %s", exc)
            return self._unknown("")

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------
    def _select_crop(
        self, frame: np.ndarray, detections: list[Detection]
    ) -> Optional[np.ndarray]:
        badge_dets = [d for d in detections if d.is_badge]
        if badge_dets:
            best = max(badge_dets, key=lambda d: d.confidence)
            crop = safe_crop(frame, best.bbox, padding=0.10)
        else:
            cfg = get_config()
            crop = crop_region(frame, cfg.badge_region.as_tuple())

        if crop is None or crop.size == 0:
            return None

        # Try to find a quad inside the crop and warp it flat. This makes
        # the OCR more reliable on photos taken at an angle.
        quad = find_largest_quad(crop, min_area_ratio=0.10)
        if quad is not None:
            try:
                warped = four_point_warp(crop, quad)
                if warped is not None and warped.size > 0:
                    crop = warped
            except Exception as exc:
                logger.debug("Perspective warp skipped: %s", exc)
        return crop

    def _run_ocr(self, crop_bgr: np.ndarray) -> str:
        if self._ocr is None:
            return ""
        # PaddleOCR v2.7+ accepts numpy arrays directly and returns either
        # `[[[box, (text, conf)], ...]]` or, with newer versions, a list of
        # results objects. We handle both.
        result = self._ocr.ocr(crop_bgr, cls=self._use_angle_cls)
        lines: list[str] = []
        if not result:
            return ""
        # Older API: result[0] is the list of (box, (text, conf)) tuples.
        first = result[0]
        if first is None:
            return ""
        # Some versions return a list of OCRResult objects.
        try:
            for entry in first:
                if isinstance(entry, (list, tuple)) and len(entry) >= 2:
                    payload = entry[1]
                    if isinstance(payload, (list, tuple)) and len(payload) >= 1:
                        text = payload[0]
                        if text:
                            lines.append(str(text))
                    else:
                        lines.append(str(payload))
                elif isinstance(entry, str):
                    lines.append(entry)
        except Exception as exc:
            logger.debug("Unexpected OCR result shape: %s (%s)", type(first), exc)
            return ""
        return "\n".join(lines)

    def _parse_text(self, text: str) -> BadgeInfo:
        lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
        if not lines:
            return self._unknown(text)

        student_name: Optional[str] = None
        class_name: Optional[str] = None

        # First pass: find the class line. This is the highest-confidence
        # signal because the format is more constrained than a name.
        for ln in lines:
            for pat in _CLASS_PATTERNS:
                m = pat.match(ln)
                if m:
                    class_name = m.group(1).strip()
                    break
            if class_name:
                break

        if class_name is None and len(lines) >= 2:
            # Heuristic: short token that looks like a class code (digit + letter + digits).
            for ln in lines[1:]:
                if re.match(r"^\d+\s*[A-Z]\s*\d*$", ln):
                    class_name = ln
                    break

        # Build the candidate name lines after removing the class line.
        skip = {"student", "hoc sinh", "học sinh", "name", "ten", "tên"}
        name_lines: list[str] = []
        for ln in lines:
            if class_name is not None and ln == class_name:
                continue
            if ln.lower() in skip:
                continue
            # Skip very short tokens that look like noise (single chars,
            # stray punctuation).
            if len(ln) <= 2:
                continue
            name_lines.append(ln)

        # PaddleOCR sometimes splits a long name across two lines when the
        # text wraps in the image. Re-join consecutive short lines that
        # together spell a typical Vietnamese name (each < 12 chars and
        # the joined length is reasonable).
        if len(name_lines) >= 2:
            first, second = name_lines[0], name_lines[1]
            if len(first) < 12 and len(second) < 12 and _looks_like_name_part(first):
                joined = f"{first} {second}"
                if len(joined) <= 40:
                    name_lines = [joined] + name_lines[2:]

        if name_lines:
            student_name = _normalize_name(name_lines[0])

        if student_name is None and class_name is None:
            return self._unknown(text)
        if student_name is None:
            student_name = "Unknown Student"
        if class_name is None:
            class_name = "Unknown Class"
        return BadgeInfo(
            student_name=student_name,
            class_name=class_name,
            found=True,
            raw_text=text,
        )

    @staticmethod
    def _unknown(raw_text: str) -> BadgeInfo:
        return BadgeInfo(
            student_name="Unknown Student",
            class_name="Unknown Class",
            found=False,
            raw_text=raw_text or None,
        )


def _normalize_name(raw: str) -> str:
    """Trim, collapse internal whitespace, title-case for display."""
    s = re.sub(r"\s+", " ", raw).strip()
    if not s:
        return ""
    # Keep Vietnamese diacritics — title-case preserves them. We avoid
    # `.title()` here because it lowercases everything else; instead we
    # capitalize the first letter of each whitespace-separated word.
    parts = []
    for token in s.split(" "):
        if not token:
            continue
        parts.append(token[:1].upper() + token[1:])
    return " ".join(parts)


def _looks_like_name_part(token: str) -> bool:
    """Return True if `token` looks like a Vietnamese name fragment.

    Used to decide whether two short OCR lines should be rejoined as a
    single multi-word name. We accept anything that contains at least one
    letter and no digits / class-code punctuation.
    """
    if not token:
        return False
    cleaned = token.strip(" .,'`\"")
    if not cleaned:
        return False
    if re.search(r"\d", cleaned):
        return False
    if re.search(r"[;:]", cleaned):
        return False
    return bool(re.search(r"[A-Za-z\u00C0-\u1EF9]", cleaned))


# ---------------------------------------------------------------------------
# Module-level convenience
# ---------------------------------------------------------------------------
_reader_lock = threading.Lock()
_reader: Optional[BadgeReader] = None


def get_badge_reader() -> BadgeReader:
    """Return the shared BadgeReader instance."""
    global _reader
    with _reader_lock:
        if _reader is None:
            _reader = BadgeReader()
        return _reader


def read_badge(frame: np.ndarray, detections: list[Detection]) -> BadgeInfo:
    """Convenience wrapper around the shared badge reader."""
    return get_badge_reader().read(frame, detections)