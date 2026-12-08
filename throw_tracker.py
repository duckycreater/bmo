"""Temporal proof that a person actually throws an object into a bin.

A single-frame overlap is never accepted. A valid throw must be observed near
a person outside both bin mouths, move toward a tracked mouth, and then remain
inside it for multiple fresh detector frames. Movement is measured relative to
the mouth instead of the screen, so hand-held camera motion does not look like
a throw.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from bin_zones import BinZones
from utils import Detection, WastePick


@dataclass(frozen=True)
class ThrowEvent:
    waste: WastePick
    side: str
    drop_ratio: float


def _center(bbox):
    return ((bbox[0] + bbox[2]) / 2.0, (bbox[1] + bbox[3]) / 2.0)


def _distance_sq(a, b):
    return (a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2


def _near_person(waste: WastePick, people: list[Detection], fw: int, fh: int) -> bool:
    cx, cy = _center(waste.bbox)
    for person in people:
        x1, y1, x2, y2 = person.bbox
        pad_x = max(20.0, (x2 - x1) * 0.22)
        pad_y = max(15.0, (y2 - y1) * 0.08)
        if x1 - pad_x <= cx <= x2 + pad_x and y1 - pad_y <= cy <= y2 + pad_y:
            return True
    return False


class ThrowTracker:
    """Small nearest-neighbour tracker tuned for one disposal action at a time."""

    def __init__(
        self,
        zones: BinZones,
        held_frames: int = 2,
        inside_frames: int = 2,
        max_missing_frames: int = 2,
        min_drop_ratio: float = 0.06,
    ) -> None:
        self.zones = zones
        self.held_frames = max(1, held_frames)
        self.inside_frames = max(1, inside_frames)
        self.max_missing_frames = max(1, max_missing_frames)
        self.min_drop_ratio = max(0.01, min_drop_ratio)
        self.reset()

    def reset(self) -> None:
        self._active: Optional[WastePick] = None
        self._start_y = 0.0
        self._start_gap: dict[str, float] = {}
        self._held = 0
        self._inside = 0
        self._side: Optional[str] = None
        self._missing = 0
        self._cooldown_clear = 0
        self._armed = True

    @property
    def state(self) -> str:
        if not self.zones.calibrated:
            return "need_bins"
        if not self._armed:
            return "wait_clear"
        if self._inside:
            return "entering_bin"
        if self._active is not None:
            return "tracking_hand"
        return "ready"

    @property
    def active_waste(self) -> Optional[WastePick]:
        return self._active

    def observe(
        self,
        candidates: list[WastePick],
        detections: list[Detection],
        frame_width: int,
        frame_height: int,
    ) -> Optional[ThrowEvent]:
        if not self.zones.calibrated:
            self._drop_active()
            return None

        people = [d for d in detections if d.class_name.lower() == "person"]
        if not self._armed:
            occupied = any(
                self.zones.side_for_bbox(item.bbox, frame_width, frame_height)
                for item in candidates
            )
            self._cooldown_clear = 0 if occupied else self._cooldown_clear + 1
            if self._cooldown_clear >= 4:
                self._armed = True
                self._cooldown_clear = 0
            return None

        if self._active is None:
            # Start only with an object physically associated with a person and
            # still outside both mouths. Motion-only blobs may continue a track
            # but may not start one because they commonly include whole arms.
            for item in candidates:
                if item.class_name == "unclassified_object":
                    continue
                if self.zones.side_for_bbox(item.bbox, frame_width, frame_height) is not None:
                    continue
                if not people or not _near_person(item, people, frame_width, frame_height):
                    continue
                self._active = item
                self._start_y = _center(item.bbox)[1]
                point_y = item.bbox[1] * 0.2 + item.bbox[3] * 0.8
                self._start_gap = {}
                for zone_side in ("left", "right"):
                    polygon = self.zones.polygon(zone_side, frame_width, frame_height)
                    mouth_top = float(polygon[:, 1].min())
                    self._start_gap[zone_side] = (
                        mouth_top - point_y
                    ) / max(1, frame_height)
                self._held = 1
                self._inside = 0
                self._side = None
                self._missing = 0
                break
            return None

        matched = self._match(candidates, frame_width, frame_height)
        if matched is None:
            self._missing += 1
            if self._missing > self.max_missing_frames:
                self._drop_active()
            return None

        self._missing = 0
        self._active = matched
        side = self.zones.side_for_bbox(matched.bbox, frame_width, frame_height)
        current_y = _center(matched.bbox)[1]
        drop_ratio = (current_y - self._start_y) / max(1, frame_height)

        if side is None:
            if people and _near_person(matched, people, frame_width, frame_height):
                self._held += 1
            self._inside = 0
            self._side = None
            return None

        polygon = self.zones.polygon(side, frame_width, frame_height)
        mouth_top = float(polygon[:, 1].min())
        point_y = matched.bbox[1] * 0.2 + matched.bbox[3] * 0.8
        relative_drop = self._start_gap.get(side, 0.0) + (
            point_y - mouth_top
        ) / max(1, frame_height)

        if self._held < self.held_frames or relative_drop < self.min_drop_ratio:
            # It appeared in a mouth without a proven held/downward trajectory.
            self._drop_active()
            return None

        if self._side == side:
            self._inside += 1
        else:
            self._side = side
            self._inside = 1
        if self._inside < self.inside_frames:
            return None

        event = ThrowEvent(matched, side, relative_drop)
        self._drop_active()
        self._armed = False
        return event

    def _match(self, candidates, fw, fh) -> Optional[WastePick]:
        assert self._active is not None
        old_center = _center(self._active.bbox)
        # Fresh bin tracking compensates the scene, but an object box may still
        # jump farther between low-FPS detector frames when the camera is held.
        max_distance_sq = (max(fw, fh) * 0.45) ** 2
        ranked = sorted(candidates, key=lambda item: _distance_sq(old_center, _center(item.bbox)))
        for item in ranked:
            # Prefer a stable class, but permit detector label changes when the
            # geometry is close (e.g. cup becomes bottle while rotating).
            distance = _distance_sq(old_center, _center(item.bbox))
            if distance > max_distance_sq:
                continue
            same = item.class_name == self._active.class_name
            if same or distance <= max_distance_sq * 0.35 or item.class_name == "unclassified_object":
                return item
        return None

    def _drop_active(self) -> None:
        self._active = None
        self._start_y = 0.0
        self._start_gap = {}
        self._held = 0
        self._inside = 0
        self._side = None
        self._missing = 0
