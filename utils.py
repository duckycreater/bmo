"""Small helpers: logging setup, dataclasses, console formatting, image utils."""
from __future__ import annotations

import logging
import logging.handlers
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

from waste_label_vi import to_vietnamese


# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
_LOG_FORMAT = "%(asctime)s %(levelname)-7s %(name)s | %(message)s"
_DATE_FORMAT = "%Y-%m-%d %H:%M:%S"


def setup_logging(level: str = "INFO", log_dir: Path | None = None) -> None:
    """Configure root logger with a console handler and (optionally) a rotating
    file handler under `log_dir/app.log`.
    """
    root = logging.getLogger()
    root.setLevel(level.upper())

    # Replace handlers so repeated calls (e.g. in tests) do not double-log.
    for handler in list(root.handlers):
        root.removeHandler(handler)

    formatter = logging.Formatter(_LOG_FORMAT, datefmt=_DATE_FORMAT)

    console = logging.StreamHandler()
    console.setFormatter(formatter)
    root.addHandler(console)

    if log_dir is not None:
        log_dir.mkdir(parents=True, exist_ok=True)
        file_handler = logging.handlers.RotatingFileHandler(
            log_dir / "app.log",
            maxBytes=2 * 1024 * 1024,
            backupCount=3,
            encoding="utf-8",
        )
        file_handler.setFormatter(formatter)
        root.addHandler(file_handler)


# ---------------------------------------------------------------------------
# Data containers
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class Detection:
    """A single YOLO detection."""

    class_name: str
    confidence: float
    bbox: tuple[float, float, float, float]  # x1, y1, x2, y2
    class_id: int

    @property
    def is_waste(self) -> bool:
        """Whether this detection is a waste class (not a badge)."""
        return self.class_name.lower() != "badge"

    @property
    def is_badge(self) -> bool:
        return self.class_name.lower() == "badge"


@dataclass(frozen=True)
class BadgeInfo:
    """Result of trying to OCR the badge."""

    student_name: Optional[str]
    class_name: Optional[str]
    found: bool
    raw_text: Optional[str] = None  # full OCR text for debugging


@dataclass(frozen=True)
class WastePick:
    """The highest-confidence waste detection in a frame."""

    class_name: str
    confidence: float
    bbox: tuple[float, float, float, float]


# COCO does not have a generic "trash" class. These are common objects that
# may plausibly be put into a school bin. All detections are still drawn on
# screen; this set only controls what can trigger a disposal event.
WASTE_LIKE_CLASSES = {
    "plastic", "paper", "cardboard", "metal", "glass", "organic", "trash",
    "waste", "garbage", "litter", "unclassified_object", "recyclable waste", "food waste",
    "plastic bottle", "glass bottle", "aluminum can", "metal can", "tin can",
    "crumpled paper", "paper cup", "plastic cup", "cardboard box", "carton",
    "plastic bag", "food wrapper", "snack wrapper", "plastic packaging",
    "styrofoam", "foam box", "tissue", "napkin", "banana peel", "orange peel",
    "apple core", "leftover food", "battery", "electronic waste",
    "bottle", "wine glass", "cup", "fork", "knife", "spoon", "bowl",
    "banana", "apple", "sandwich", "orange", "broccoli", "carrot",
    "hot dog", "pizza", "donut", "cake", "book", "scissors", "toothbrush",
    # Portable COCO objects that a student may carry toward the bin. Large,
    # normally-static scene objects (chair, table, TV, etc.) stay excluded so
    # they cannot continuously create disposal events.
    "backpack", "umbrella", "handbag", "tie", "suitcase", "frisbee",
    "sports ball", "kite", "baseball bat", "baseball glove", "skateboard",
    "surfboard", "tennis racket", "remote", "keyboard", "cell phone",
    "mouse", "teddy bear", "hair drier", "vase", "clock",
    # Open Images V7 names. This wide-vocabulary supplement catches common
    # school rubbish that COCO does not label (bags, cans, paper towels...).
    "bagel", "bread", "candy", "coffee cup", "container", "drink",
    "drinking straw", "egg (food)", "fast food", "food", "fruit", "juice",
    "kitchen knife", "measuring cup", "milk", "mixing bowl", "paper towel",
    "pineapple", "pitcher (container)", "plastic bag", "plate", "seafood",
    "snack", "strawberry", "tin can", "toilet paper", "vegetable",
    "watermelon", "cookie", "cucumber", "doughnut", "lemon", "mango",
    "pancake", "peach", "pear", "potato", "salad", "tomato",
    "mobile phone", "remote control", "computer keyboard", "computer mouse",
    "tablet computer", "coin", "pen", "pencil case", "pencil sharpener",
    "eraser", "stapler",
}


def pick_best_waste(
    detections: list[Detection],
    frame_size: tuple[int, int] | None = None,
) -> Optional[WastePick]:
    """Return the highest-confidence waste detection, ignoring `badge`.

    Returns None if no waste class is present.
    """
    candidates = [
        d for d in detections
        if d.is_waste and d.class_name.lower().strip() in WASTE_LIKE_CLASSES
    ]
    if not candidates:
        return None
    if frame_size is None:
        best = max(candidates, key=lambda d: d.confidence)
    else:
        width, height = frame_size

        def salience(det: Detection) -> float:
            x1, y1, x2, y2 = det.bbox
            cx = (x1 + x2) * 0.5 / max(1.0, width)
            cy = (y1 + y2) * 0.5 / max(1.0, height)
            distance = min(1.0, ((cx - .5) ** 2 + (cy - .5) ** 2) ** .5 / .707)
            centrality = 1.0 - distance
            area_ratio = min(1.0, max(0.0, x2 - x1) * max(0.0, y2 - y1) / max(1.0, width * height))
            edge_margin = .02
            touched = sum((
                x1 <= width * edge_margin,
                y1 <= height * edge_margin,
                x2 >= width * (1.0 - edge_margin),
                y2 >= height * (1.0 - edge_margin),
            ))
            return (
                det.confidence
                + .20 * centrality
                + .12 * area_ratio ** .5
                - .08 * max(0, touched - 1)
            )

        best = max(candidates, key=salience)
    return WastePick(
        class_name=best.class_name,
        confidence=best.confidence,
        bbox=best.bbox,
    )


def pick_waste_candidates(detections: list[Detection]) -> list[WastePick]:
    """Return every plausible portable item, strongest first."""
    return [
        WastePick(d.class_name, d.confidence, d.bbox)
        for d in sorted(detections, key=lambda item: item.confidence, reverse=True)
        if d.is_waste and d.class_name.lower().strip() in WASTE_LIKE_CLASSES
    ]


# ---------------------------------------------------------------------------
# Console formatting
# ---------------------------------------------------------------------------
def format_event_block(
    student_name: str,
    class_name: str,
    waste_type_vi: str,
    waste_type_en: str,
    confidence: float,
) -> str:
    """Return a bordered multi-line block for the console."""
    bar = "=" * 60
    conf_pct = f"{confidence * 100:.1f}%"
    lines = [
        bar,
        "  SMART TRASH BIN — EVENT DETECTED",
        bar,
        f"  Học sinh : {student_name}",
        f"  Lớp      : {class_name}",
        f"  Loại rác : {waste_type_vi}  ({waste_type_en})",
        f"  Độ tin cậy: {conf_pct}",
        bar,
    ]
    return "\n".join(lines)


def format_event_sentence(student_name: str, class_name: str, waste_class: str) -> str:
    """Return the single Vietnamese sentence for the user-facing line."""
    waste_vi = to_vietnamese(waste_class)
    return f"{student_name} lớp {class_name} vừa vứt {waste_vi}."


# ---------------------------------------------------------------------------
# Image helpers
# ---------------------------------------------------------------------------
def safe_crop(
    frame: np.ndarray,
    bbox: tuple[float, float, float, float] | tuple[int, int, int, int],
    padding: float = 0.0,
) -> np.ndarray:
    """Crop `frame` to `bbox` (x1,y1,x2,y2) with optional fractional padding.

    Clamps to frame bounds, swaps inverted boxes, and always returns a valid
    (non-empty) crop.
    """
    h, w = frame.shape[:2]
    values = np.asarray(bbox, dtype=np.float64).reshape(-1)
    if values.size != 4 or not np.isfinite(values).all():
        # A corrupt detector proposal must not take down the kiosk or evidence
        # writer.  The full frame remains useful for remote classification.
        return frame.copy()
    x1, y1, x2, y2 = values.tolist()
    if x2 < x1:
        x1, x2 = x2, x1
    if y2 < y1:
        y1, y2 = y2, y1
    if padding > 0:
        bw = x2 - x1
        bh = y2 - y1
        x1 -= bw * padding
        y1 -= bh * padding
        x2 += bw * padding
        y2 += bh * padding
    x1i = max(int(round(x1)), 0)
    y1i = max(int(round(y1)), 0)
    x2i = min(int(round(x2)), w)
    y2i = min(int(round(y2)), h)
    if x2i <= x1i or y2i <= y1i:
        # Degenerate crop — return the whole frame so OCR still has something.
        return frame.copy()
    return frame[y1i:y2i, x1i:x2i].copy()


def crop_region(
    frame: np.ndarray,
    region: tuple[int, int, int, int],
) -> np.ndarray:
    """Crop a fixed rectangle `(x1,y1,x2,y2)` from `frame`.

    Used for the badge area when we don't have a `badge` YOLO class.
    """
    return safe_crop(frame, region)


def order_points(pts: np.ndarray) -> np.ndarray:
    """Order 4 points as top-left, top-right, bottom-right, bottom-left."""
    rect = np.zeros((4, 2), dtype=np.float32)
    s = pts.sum(axis=1)
    diff = np.diff(pts, axis=1)
    rect[0] = pts[np.argmin(s)]
    rect[2] = pts[np.argmax(s)]
    rect[1] = pts[np.argmin(diff)]
    rect[3] = pts[np.argmax(diff)]
    return rect


def four_point_warp(image: np.ndarray, pts: np.ndarray) -> np.ndarray:
    """Apply a perspective warp so that the 4-point quad becomes a flat rect."""
    rect = order_points(pts.astype(np.float32))
    (tl, tr, br, bl) = rect
    width_a = np.linalg.norm(br - bl)
    width_b = np.linalg.norm(tr - tl)
    height_a = np.linalg.norm(tr - br)
    height_b = np.linalg.norm(tl - bl)
    max_w = int(max(width_a, width_b))
    max_h = int(max(height_a, height_b))
    if max_w < 16 or max_h < 16:
        return image
    dst = np.array(
        [[0, 0], [max_w - 1, 0], [max_w - 1, max_h - 1], [0, max_h - 1]],
        dtype=np.float32,
    )
    M = cv2.getPerspectiveTransform(rect, dst)
    return cv2.warpPerspective(image, M, (max_w, max_h))


def find_largest_quad(
    image: np.ndarray,
    min_area_ratio: float = 0.05,
) -> np.ndarray | None:
    """Find the largest 4-point contour in `image` (likely the badge).

    Returns the 4 corners or None if no plausible quad was found.
    """
    h, w = image.shape[:2]
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blurred, 50, 150)
    edges = cv2.dilate(edges, np.ones((3, 3), np.uint8), iterations=1)
    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    min_area = h * w * min_area_ratio
    best: tuple[float, np.ndarray] | None = None
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < min_area:
            continue
        peri = cv2.arcLength(cnt, True)
        approx = cv2.approxPolyDP(cnt, 0.02 * peri, True)
        if len(approx) == 4:
            if best is None or area > best[0]:
                best = (area, approx.reshape(4, 2))
    return best[1] if best is not None else None
