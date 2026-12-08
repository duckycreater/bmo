import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from app import (
    _filter_bin_structure_detections,
    _process_event,
    _scene_changed,
    _scene_signature,
)
from bin_zones import BinZones
from event_store import EventStore
from groq_classifier import VisionResult
from utils import BadgeInfo, Detection, WastePick


class _BadgeReader:
    def read(self, frame, detections):
        return BadgeInfo(None, None, False)


class _GroqVision:
    def analyze(self, frame, waste, badge):
        return VisionResult(
            student_name=None,
            class_name=None,
            badge_found=False,
            waste_name="chai nhựa",
            category="inorganic",
            confidence=0.91,
            source="test",
        )


class _GroqVisionWithWrongStudent(_GroqVision):
    def analyze(self, frame, waste, badge):
        result = super().analyze(frame, waste, badge)
        return VisionResult(
            student_name="Sai Người",
            class_name="8A8",
            badge_found=True,
            waste_name=result.waste_name,
            category=result.category,
            confidence=result.confidence,
            source=result.source,
        )


class _Supabase:
    def upload_event(self, **kwargs):
        raise AssertionError("upload must be disabled in this test")


class EventProcessingTests(unittest.TestCase):
    def test_bin_scan_only_retries_after_scene_changes(self):
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        signature = _scene_signature(frame)
        self.assertFalse(_scene_changed(signature, signature.copy()))
        changed = frame.copy()
        changed[:, :400] = 255
        self.assertTrue(_scene_changed(signature, _scene_signature(changed)))

    def test_large_bin_body_boxes_are_removed_but_small_trash_remains(self):
        zones = BinZones("does-not-exist.json")
        zones.apply_image_polygons(
            [(0.16, 0.38), (0.48, 0.38), (0.48, 0.60), (0.16, 0.60)],
            [(0.54, 0.38), (0.86, 0.38), (0.86, 0.60), (0.54, 0.60)],
            persist=False,
        )
        items = [
            Detection("cup", .9, (110, 180, 340, 450), 1),
            Detection("bottle", .8, (205, 205, 250, 300), 2),
            Detection("person", .8, (50, 10, 590, 470), 0),
        ]
        filtered = _filter_bin_structure_detections(items, zones, 640, 480)
        assert [item.class_name for item in filtered] == ["bottle", "person"]

    def test_wide_bottom_box_overlapping_tagged_bin_is_structure(self):
        zones = BinZones("does-not-exist.json", student_left_is_image_right=False)
        zones.apply_image_polygons(
            [(0.37, 0.58), (0.54, 0.58), (0.54, 0.72), (0.37, 0.72)],
            [(0.51, 0.54), (0.99, 0.54), (0.99, 0.72), (0.51, 0.72)],
            persist=False,
        )
        items = [
            Detection("cup", .6, (0, 200, 344, 479), 1),
            Detection("cup", .5, (320, 170, 639, 478), 1),
            Detection("bottle", .8, (250, 230, 290, 330), 2),
        ]
        filtered = _filter_bin_structure_detections(items, zones, 640, 480)
        self.assertEqual([item.class_name for item in filtered], ["bottle"])

    def test_waste_event_is_kept_when_badge_is_missing(self):
        frame = np.zeros((100, 100, 3), dtype=np.uint8)
        # Image-left is the student's right: wrong for inorganic waste.
        waste = WastePick("plastic", 0.8, (10, 20, 30, 80))
        cfg = SimpleNamespace(
            bin_split_x_ratio=0.5,
            student_left_is_image_right=True,
            correct_score_delta=0,
            wrong_score_delta=-1,
            device_id="test-pi",
            upload_on_console_only=True,
        )
        with tempfile.TemporaryDirectory() as tmp:
            store = EventStore(str(Path(tmp) / "events.db"))
            try:
                with patch("builtins.print"), patch("app._save_event_frame", return_value=None):
                    badge, event = _process_event(
                        frame, frame, [], waste, _BadgeReader(), _GroqVision(),
                        _Supabase(), store, cfg,
                    )
                self.assertFalse(badge.found)
                self.assertIsNotNone(event)
                self.assertEqual(event["student_name"], "Chưa xác định")
                self.assertEqual(event["class_name"], "Chưa xác định")
                self.assertFalse(event["metadata"]["identity_verified"])
                self.assertEqual(event["score_delta"], 0)
                self.assertEqual(event["metadata"]["unattributed_score_delta"], -1)
                self.assertEqual(len(store.recent()), 1)
            finally:
                store.close()

    def test_pi4_identity_is_authoritative_for_event(self):
        frame = np.zeros((100, 100, 3), dtype=np.uint8)
        waste = WastePick("plastic", 0.8, (70, 20, 90, 80))
        cfg = SimpleNamespace(
            bin_split_x_ratio=0.5,
            student_left_is_image_right=True,
            correct_score_delta=1,
            wrong_score_delta=-1,
            device_id="test-pi",
            upload_on_console_only=True,
        )
        pi4_badge = BadgeInfo("Hà Vy", "7A7", True, "pi4_badge_node")
        with tempfile.TemporaryDirectory() as tmp:
            store = EventStore(str(Path(tmp) / "events.db"))
            try:
                with patch("builtins.print"), patch("app._save_event_frame", return_value=None):
                    badge, event = _process_event(
                        frame, frame, [], waste, None, _GroqVisionWithWrongStudent(),
                        _Supabase(), store, cfg, known_badge=pi4_badge,
                    )
                self.assertEqual(badge.student_name, "Hà Vy")
                self.assertEqual(badge.class_name, "7A7")
                self.assertEqual(event["student_name"], "Hà Vy")
                self.assertEqual(event["class_name"], "7A7")
                self.assertTrue(event["metadata"]["identity_verified"])
            finally:
                store.close()


if __name__ == "__main__":
    unittest.main()
