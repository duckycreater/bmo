"""Persistent bin-mouth geometry and entry detection.

The detector does not need to guess whether a rectangle in the scene is a
trash bin.  The installer teaches the kiosk the two physical mouths once by
touching their corners.  From then on an event is accepted only when the
bottom-centre of a moving/detected object enters one of those polygons.
"""
from __future__ import annotations

import json
import logging
import math
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

from utils import WastePick

logger = logging.getLogger(__name__)

STUDENT_LEFT = "left"
STUDENT_RIGHT = "right"


class BinZones:
    """Two normalized polygons, named from the student's perspective."""

    def __init__(
        self,
        path: str = "data/bin_zones.json",
        student_left_is_image_right: bool = True,
    ) -> None:
        self.path = Path(path)
        self.student_left_is_image_right = student_left_is_image_right
        self.zones = self._defaults()
        self.reference: dict = {}
        self.calibrated = False
        self._load()

    def _defaults(self) -> dict[str, list[tuple[float, float]]]:
        # Broad lower-frame defaults keep the first boot usable.  Touch
        # calibration replaces them with the exact physical bin mouths.
        image_left = [(0.03, 0.62), (0.47, 0.62), (0.47, 0.97), (0.03, 0.97)]
        image_right = [(0.53, 0.62), (0.97, 0.62), (0.97, 0.97), (0.53, 0.97)]
        if self.student_left_is_image_right:
            return {STUDENT_LEFT: image_right, STUDENT_RIGHT: image_left}
        return {STUDENT_LEFT: image_left, STUDENT_RIGHT: image_right}

    def _load(self) -> None:
        try:
            if not self.path.exists():
                return
            data = json.loads(self.path.read_text(encoding="utf-8"))
            loaded: dict[str, list[tuple[float, float]]] = {}
            for side in (STUDENT_LEFT, STUDENT_RIGHT):
                points = data.get(side)
                if not isinstance(points, list) or len(points) < 3:
                    raise ValueError(f"invalid {side} polygon")
                loaded[side] = [
                    (min(1.0, max(0.0, float(p[0]))), min(1.0, max(0.0, float(p[1]))))
                    for p in points
                ]
            self.zones = loaded
            self.reference = data.get("reference") if isinstance(data.get("reference"), dict) else {}
            self.calibrated = bool(data.get("calibrated", True))
            logger.info("Loaded bin-mouth calibration from %s", self.path)
        except Exception as exc:
            logger.warning("Could not load bin-mouth calibration (%s); using defaults", exc)

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "version": 1,
            "calibrated": True,
            STUDENT_LEFT: self.zones[STUDENT_LEFT],
            STUDENT_RIGHT: self.zones[STUDENT_RIGHT],
            "reference": self.reference,
        }
        self.path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        self.calibrated = True
        logger.info("Saved bin-mouth calibration to %s", self.path)

    def apply_image_polygons(
        self,
        image_left: list[tuple[float, float]],
        image_right: list[tuple[float, float]],
        persist: bool = True,
        reference: Optional[dict] = None,
    ) -> None:
        """Install normalized polygons reported in image coordinates."""
        if self.student_left_is_image_right:
            self.zones = {STUDENT_LEFT: image_right, STUDENT_RIGHT: image_left}
        else:
            self.zones = {STUDENT_LEFT: image_left, STUDENT_RIGHT: image_right}
        if reference is not None:
            self.reference = dict(reference)
        if persist:
            self.save()
        else:
            self.calibrated = True

    def image_polygons(self) -> dict[str, list[tuple[float, float]]]:
        """Return the stored mouths in camera/image order.

        ``self.zones`` is intentionally named from the student's point of
        view, which is mirrored by the front-facing camera.  Local tracking
        needs image-left/image-right order instead.  Keeping this conversion
        here also lets a cloud-verified lock survive an app restart without
        spending another API request.
        """
        if self.student_left_is_image_right:
            return {
                "image_left": list(self.zones[STUDENT_RIGHT]),
                "image_right": list(self.zones[STUDENT_LEFT]),
            }
        return {
            "image_left": list(self.zones[STUDENT_LEFT]),
            "image_right": list(self.zones[STUDENT_RIGHT]),
        }

    def set_zone(
        self,
        side: str,
        points: list[tuple[float, float]],
        frame_width: int,
        frame_height: int,
    ) -> None:
        if side not in (STUDENT_LEFT, STUDENT_RIGHT) or len(points) < 3:
            raise ValueError("A bin zone needs a valid side and at least 3 points")
        # Sort around the centre, so the user may tap the corners in any order.
        cx = sum(p[0] for p in points) / len(points)
        cy = sum(p[1] for p in points) / len(points)
        ordered = sorted(points, key=lambda p: math.atan2(p[1] - cy, p[0] - cx))
        self.zones[side] = [
            (
                min(1.0, max(0.0, x / max(1, frame_width))),
                min(1.0, max(0.0, y / max(1, frame_height))),
            )
            for x, y in ordered
        ]

    def polygon(self, side: str, frame_width: int, frame_height: int) -> np.ndarray:
        points = self.zones[side]
        return np.array(
            [[round(x * frame_width), round(y * frame_height)] for x, y in points],
            dtype=np.int32,
        )

    def side_for_bbox(
        self,
        bbox: tuple[float, float, float, float],
        frame_width: int,
        frame_height: int,
    ) -> Optional[str]:
        # The lower centre is the point that crosses the mouth first when an
        # object is lowered or dropped into a bin.
        point = ((bbox[0] + bbox[2]) / 2.0, bbox[1] * 0.2 + bbox[3] * 0.8)
        for side in (STUDENT_LEFT, STUDENT_RIGHT):
            poly = self.polygon(side, frame_width, frame_height)
            if cv2.pointPolygonTest(poly.astype(np.float32), point, False) >= 0:
                return side
        return None


class BinEntryGate:
    """Fire once when an object is stably inside either calibrated mouth."""

    def __init__(self, zones: BinZones, stable_frames: int = 2, clear_frames: int = 5) -> None:
        self.zones = zones
        self.stable_frames = max(1, stable_frames)
        self.clear_frames = max(1, clear_frames)
        self._candidate_side: Optional[str] = None
        self._stable_count = 0
        self._clear_count = 0
        self._armed = True

    def observe(
        self,
        waste: Optional[WastePick],
        frame_width: int,
        frame_height: int,
    ) -> Optional[str]:
        side = None if waste is None else self.zones.side_for_bbox(
            waste.bbox, frame_width, frame_height
        )
        if side is None:
            self._candidate_side = None
            self._stable_count = 0
            self._clear_count += 1
            if self._clear_count >= self.clear_frames:
                self._armed = True
            return None

        self._clear_count = 0
        if not self._armed:
            return None
        if side == self._candidate_side:
            self._stable_count += 1
        else:
            self._candidate_side = side
            self._stable_count = 1
        if self._stable_count < self.stable_frames:
            return None
        self._armed = False
        self._stable_count = 0
        return side
