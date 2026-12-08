"""Pure event rules: debouncing, bin-side mapping, keys, and scoring."""
from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Optional

from utils import WastePick


ORGANIC = "organic"
INORGANIC = "inorganic"
UNKNOWN_STUDENT = "Chưa xác định"
UNKNOWN_CLASS = "Chưa xác định"


@dataclass(frozen=True)
class BinDecision:
    actual_side: str
    expected_side: Optional[str]
    is_correct: Optional[bool]
    score_delta: int


def resolve_identity(
    student_name: str | None,
    class_name: str | None,
    badge_found: bool,
) -> tuple[str, str, bool]:
    """Return a safe identity without ever inventing missing badge text.

    Waste recognition and scoring must not disappear just because a badge is
    absent.  The final boolean tells callers whether the identity was actually
    verified and may be attributed to a student.
    """
    name = (student_name or "").strip()
    school_class = (class_name or "").strip()
    verified = bool(badge_found and name and school_class)
    if not verified:
        return UNKNOWN_STUDENT, UNKNOWN_CLASS, False
    return name, school_class, True


class EventGate:
    """Fire once for a stable object, then wait until the bin is clear.

    This prevents one object held in view for several seconds from producing
    many API requests and duplicate score deductions.
    """

    def __init__(self, stable_frames: int = 3, clear_frames: int = 5) -> None:
        self.stable_frames = max(1, stable_frames)
        self.clear_frames = max(1, clear_frames)
        self._candidate: Optional[str] = None
        self._stable_count = 0
        self._clear_count = 0
        self._armed = True

    def observe(self, waste: Optional[WastePick]) -> bool:
        if waste is None:
            self._candidate = None
            self._stable_count = 0
            self._clear_count += 1
            if self._clear_count >= self.clear_frames:
                self._armed = True
            return False

        self._clear_count = 0
        if not self._armed:
            return False
        label = waste.class_name.lower().strip()
        if label == self._candidate:
            self._stable_count += 1
        else:
            self._candidate = label
            self._stable_count = 1
        if self._stable_count < self.stable_frames:
            return False
        self._armed = False
        self._stable_count = 0
        return True


def normalize_category(value: str | None) -> str:
    raw = (value or "").strip().lower()
    aliases = {
        "organic": ORGANIC,
        "hữu cơ": ORGANIC,
        "huu co": ORGANIC,
        "inorganic": INORGANIC,
        "non-organic": INORGANIC,
        "nonorganic": INORGANIC,
        "vô cơ": INORGANIC,
        "vo co": INORGANIC,
    }
    return aliases.get(raw, "unknown")


def fallback_category(yolo_class: str) -> str:
    """Safe fallback if Groq is unavailable or returns an unknown category."""
    label = yolo_class.strip().lower()
    if label == "organic":
        return ORGANIC
    if label in {"plastic", "paper", "cardboard", "metal", "glass", "trash"}:
        return INORGANIC
    # A motion-only trigger contains no semantic information. Calling it
    # inorganic would create a confident but fabricated classification.
    return "unknown"


def decide_bin(
    bbox: tuple[float, float, float, float],
    frame_width: int,
    category: str,
    split_x_ratio: float = 0.5,
    student_left_is_image_right: bool = True,
    correct_score_delta: int = 1,
    wrong_score_delta: int = -1,
) -> BinDecision:
    center_x = (bbox[0] + bbox[2]) / 2.0
    image_side = "left" if center_x < frame_width * split_x_ratio else "right"
    if student_left_is_image_right:
        actual_side = "left" if image_side == "right" else "right"
    else:
        actual_side = image_side

    normalized = normalize_category(category)
    expected_side = "right" if normalized == ORGANIC else (
        "left" if normalized == INORGANIC else None
    )
    is_correct = None if expected_side is None else actual_side == expected_side
    score_delta = 0 if is_correct is None else (
        correct_score_delta if is_correct else wrong_score_delta
    )
    return BinDecision(actual_side, expected_side, is_correct, score_delta)


def decide_bin_for_side(
    actual_side: str,
    category: str,
    correct_score_delta: int = 1,
    wrong_score_delta: int = -1,
) -> BinDecision:
    """Score an event whose physical bin was resolved by a calibrated ROI."""
    if actual_side not in {"left", "right"}:
        raise ValueError("actual_side must be 'left' or 'right'")
    normalized = normalize_category(category)
    expected_side = "right" if normalized == ORGANIC else (
        "left" if normalized == INORGANIC else None
    )
    is_correct = None if expected_side is None else actual_side == expected_side
    score_delta = 0 if is_correct is None else (
        correct_score_delta if is_correct else wrong_score_delta
    )
    return BinDecision(actual_side, expected_side, is_correct, score_delta)


def make_event_key(student_name: str, class_name: str, now: datetime | None = None) -> str:
    """Return the requested `time:name:class` key with a compact UTC time."""
    stamp = (now or datetime.now(timezone.utc)).astimezone(timezone.utc)
    time_part = stamp.strftime("%Y%m%dT%H%M%S.%fZ")
    return f"{time_part}:{_clean_key_part(student_name)}:{_clean_key_part(class_name)}"


def _clean_key_part(value: str) -> str:
    value = unicodedata.normalize("NFC", value or "unknown").strip()
    value = re.sub(r"[\r\n:]+", "-", value)
    return re.sub(r"\s+", " ", value)[:80] or "unknown"
