"""YOLO detector wrapper.

Loads a YOLO `.pt` file once and exposes a `detect(frame)` method that
returns a list of `Detection` dataclasses. Designed to be cheap to call in
a tight loop (no re-initialization).
"""
from __future__ import annotations

import logging
import threading
from pathlib import Path
from typing import Optional

import numpy as np

from config import get_config
from utils import Detection, WASTE_LIKE_CLASSES

logger = logging.getLogger(__name__)


# We don't strictly require every class to be present — the model trained on
# the Tikusu 6-class set is the expected one, but the detector logs a warning
# (not an error) if it differs.
EXPECTED_CLASSES = {
    "plastic", "paper", "cardboard", "metal", "glass", "organic",
}


class WasteDetector:
    def __init__(
        self,
        model_path: Optional[str] = None,
        confidence: Optional[float] = None,
        iou: Optional[float] = None,
        img_size: Optional[int] = None,
    ) -> None:
        cfg = get_config()
        path = Path(model_path or cfg.model_path)
        self._confidence = cfg.yolo_confidence if confidence is None else confidence
        self._iou = cfg.yolo_iou if iou is None else iou
        self._img_size = cfg.yolo_img_size if img_size is None else img_size

        # PyTorch/ONNX models are files; NCNN exports are directories.
        if not path.exists():
            raise FileNotFoundError(
                f"YOLO model not found at {path.resolve()}. "
                "Drop your trained weights/export into models/ or set "
                "MODEL_PATH in .env."
            )

        # Lazy import so module load is fast and the rest of the app can boot
        # even on systems where ultralytics fails to import.
        import torch  # type: ignore
        torch.set_num_threads(cfg.yolo_threads)
        try:
            torch.set_num_interop_threads(1)
        except RuntimeError:
            # PyTorch only allows setting this once per process.
            pass
        from ultralytics import YOLO  # type: ignore

        logger.info("Loading YOLO model from %s", path)
        self._model = YOLO(str(path), task="detect")
        self._names: dict[int, str] = dict(self._model.names)
        self._verify_classes()
        logger.info(
            "YOLO ready (classes=%d, conf=%.2f, iou=%.2f, imgsz=%d, threads=%d)",
            len(self._names),
            self._confidence,
            self._iou,
            self._img_size,
            cfg.yolo_threads,
        )

    @property
    def class_names(self) -> dict[int, str]:
        return self._names

    def _verify_classes(self) -> None:
        present = {name.lower() for name in self._names.values()}
        if {"person", "bottle", "cup"}.issubset(present):
            logger.info("General COCO detector active (person + common objects).")
            return
        if "badge" in present:
            logger.info("Model includes a `badge` class — using it for badge detection.")
            return
        missing = EXPECTED_CLASSES - present
        if missing:
            logger.warning(
                "Model is missing some expected waste classes: %s. "
                "Detections will still work; only the listed classes will never fire.",
                sorted(missing),
            )

    def detect(self, frame: np.ndarray) -> list[Detection]:
        """Run inference on a single BGR frame and return a list of detections."""
        if frame is None or frame.size == 0:
            return []
        try:
            results = self._model.predict(
                source=frame,
                conf=self._confidence,
                iou=self._iou,
                imgsz=self._img_size,
                verbose=False,
            )
        except Exception as exc:
            logger.warning("YOLO inference failed: %s", exc)
            return []

        if not results:
            return []

        result = results[0]
        boxes = getattr(result, "boxes", None)
        if boxes is None or boxes.cls is None:
            return []

        out: list[Detection] = []
        cls_arr = boxes.cls.cpu().numpy().astype(int)
        conf_arr = boxes.conf.cpu().numpy().astype(float)
        xyxy = boxes.xyxy.cpu().numpy().astype(float)
        # Some ARM/PyTorch combinations can rarely emit a corrupt grid-like
        # tensor: dozens of boxes with near-perfect confidence. A real kiosk
        # frame cannot plausibly contain that result, so fail this frame
        # closed instead of flooding the display with false boxes.
        if _suspicious_batch(conf_arr, xyxy):
            logger.warning(
                "Discarding suspicious detector batch (boxes=%d, high_conf=%d)",
                len(conf_arr), int(np.count_nonzero(conf_arr >= 0.98)),
            )
            return []
        frame_height, frame_width = frame.shape[:2]
        for cls_id, conf, box in zip(cls_arr, conf_arr, xyxy):
            coords = np.asarray(box, dtype=np.float64).reshape(-1)
            # Some Torch/ARM backend combinations can occasionally emit a
            # non-finite proposal.  Never let one poisoned box reach crop,
            # tracking or evidence code.
            if coords.size != 4 or not np.isfinite(coords).all() or not np.isfinite(conf):
                logger.debug("Discarding non-finite YOLO proposal: conf=%r box=%r", conf, box)
                continue
            x1, y1, x2, y2 = coords.tolist()
            x1 = float(np.clip(x1, 0.0, max(0, frame_width - 1)))
            y1 = float(np.clip(y1, 0.0, max(0, frame_height - 1)))
            x2 = float(np.clip(x2, 0.0, frame_width))
            y2 = float(np.clip(y2, 0.0, frame_height))
            if x2 <= x1 or y2 <= y1:
                continue
            name = self._names.get(int(cls_id), str(cls_id))
            out.append(
                Detection(
                    class_name=name,
                    confidence=float(conf),
                    bbox=(x1, y1, x2, y2),
                    class_id=int(cls_id),
                )
            )
        return _deduplicate_overlaps(out)


class HybridDetector:
    """Fast COCO detector plus a cached wide-vocabulary detector.

    YOLO11n runs for every submitted frame.  The Open Images model runs less
    often and its result is cached, adding 601-class coverage without making
    every inference cycle pay for both networks.
    """

    def __init__(self) -> None:
        cfg = get_config()
        waste_path = Path(cfg.waste_model_path)
        self._general = WasteDetector(cfg.model_path)
        self._wide = (
            WasteDetector(
                str(waste_path),
                confidence=cfg.waste_yolo_confidence,
                img_size=cfg.yolo_img_size,
            )
            if waste_path.exists() and waste_path.resolve() != Path(cfg.model_path).resolve()
            else None
        )
        self._wide_every = cfg.general_detector_every
        self._counter = 0
        self._wide_cache: list[Detection] = []
        if self._wide is not None:
            logger.info(
                "Hybrid detector active: fast COCO every frame, 601-class supplement every %d frames",
                self._wide_every,
            )

    @property
    def class_names(self) -> dict[int, str]:
        return self._general.class_names

    def detect(self, frame: np.ndarray) -> list[Detection]:
        self._counter += 1
        if self._wide is None:
            return self._general.detect(frame)
        frame_area = float(frame.shape[0] * frame.shape[1])
        general = [
            item for item in self._general.detect(frame)
            if item.class_name.lower().strip() == "person"
            or item.class_name.lower().strip() in WASTE_LIKE_CLASSES
        ]
        if self._counter == 1 or self._counter % self._wide_every == 0:
            self._wide_cache = [
                item for item in self._wide.detect(frame)
                if item.class_name.lower().strip() in WASTE_LIKE_CLASSES
                and _bbox_area(item.bbox) <= frame_area * 0.55
            ]
        return self._deduplicate(general + self._wide_cache)

    @staticmethod
    def _deduplicate(items: list[Detection]) -> list[Detection]:
        output: list[Detection] = []
        for item in sorted(items, key=lambda det: det.confidence, reverse=True):
            duplicate = False
            for kept in output:
                if _bbox_iou(item.bbox, kept.bbox) > 0.70:
                    duplicate = True
                    break
            if not duplicate:
                output.append(item)
        return output


def _bbox_iou(a, b) -> float:
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    return inter / max(1e-9, area_a + area_b - inter)


def _intersection_over_smaller(a, b) -> float:
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    return inter / max(1e-9, min(_bbox_area(a), _bbox_area(b)))


def _deduplicate_overlaps(items: list[Detection]) -> list[Detection]:
    """Keep one clean object box when the model proposes nested labels."""
    output: list[Detection] = []
    for item in sorted(items, key=lambda det: det.confidence, reverse=True):
        duplicate = False
        item_name = item.class_name.lower().strip()
        for kept in output:
            kept_name = kept.class_name.lower().strip()
            # A held object legitimately sits inside a person box. Never let
            # the hidden person proposal suppress the visible object.
            if (item_name == "person") != (kept_name == "person"):
                continue
            if (
                _bbox_iou(item.bbox, kept.bbox) > 0.45
                or _intersection_over_smaller(item.bbox, kept.bbox) > 0.78
            ):
                duplicate = True
                break
        if not duplicate:
            output.append(item)
    return output


def _bbox_area(box) -> float:
    return max(0.0, box[2] - box[0]) * max(0.0, box[3] - box[1])


def _suspicious_batch(confidences: np.ndarray, boxes: np.ndarray) -> bool:
    """Reject impossible backend output without hiding a normal busy scene."""
    if confidences.size == 0:
        return False
    if confidences.size > 30:
        return True
    if int(np.count_nonzero(confidences >= 0.98)) >= 3:
        return True
    if confidences.size >= 8 and float(np.median(confidences)) >= 0.80:
        return True
    return boxes.ndim != 2 or boxes.shape[1:] != (4,) or not np.isfinite(boxes).all()


# ---------------------------------------------------------------------------
# Module-level convenience (process-wide single detector instance)
# ---------------------------------------------------------------------------
_detector_lock = threading.Lock()
_detector: Optional[HybridDetector] = None


def get_detector() -> HybridDetector:
    """Return the shared WasteDetector instance."""
    global _detector
    with _detector_lock:
        if _detector is None:
            _detector = HybridDetector()
        return _detector


def detect(frame: np.ndarray) -> list[Detection]:
    """Convenience wrapper around the shared detector."""
    return get_detector().detect(frame)
