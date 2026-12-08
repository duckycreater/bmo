from datetime import datetime, timezone
import tempfile
import unittest
from pathlib import Path

from event_logic import (
    EventGate,
    decide_bin,
    decide_bin_for_side,
    fallback_category,
    make_event_key,
    normalize_category,
    resolve_identity,
)
from event_store import EventStore
from utils import Detection, WastePick, pick_best_waste


class EventLogicTests(unittest.TestCase):
    def test_front_camera_mirrors_student_sides(self):
        # Object at image-right is student-left => correct for inorganic.
        result = decide_bin((500, 0, 600, 100), 640, "inorganic")
        self.assertEqual(result.actual_side, "left")
        self.assertTrue(result.is_correct)
        self.assertEqual(result.score_delta, 1)

        # Object at image-left is student-right => wrong for inorganic.
        result = decide_bin((0, 0, 100, 100), 640, "inorganic")
        self.assertEqual(result.actual_side, "right")
        self.assertFalse(result.is_correct)
        self.assertEqual(result.score_delta, -1)

    def test_organic_goes_student_right(self):
        result = decide_bin((0, 0, 100, 100), 640, "hữu cơ")
        self.assertEqual(result.expected_side, "right")
        self.assertTrue(result.is_correct)
        self.assertEqual(normalize_category("vô cơ"), "inorganic")
        self.assertEqual(fallback_category("unclassified_object"), "unknown")

    def test_calibrated_side_scoring(self):
        self.assertEqual(decide_bin_for_side("left", "inorganic").score_delta, 1)
        self.assertEqual(decide_bin_for_side("right", "inorganic").score_delta, -1)

    def test_gate_fires_once_until_clear(self):
        gate = EventGate(stable_frames=2, clear_frames=2)
        waste = WastePick("plastic", 0.9, (1, 2, 3, 4))
        self.assertFalse(gate.observe(waste))
        self.assertTrue(gate.observe(waste))
        self.assertFalse(gate.observe(waste))
        self.assertFalse(gate.observe(None))
        self.assertFalse(gate.observe(None))
        self.assertFalse(gate.observe(waste))
        self.assertTrue(gate.observe(waste))

    def test_general_detector_does_not_treat_person_as_waste(self):
        detections = [
            Detection("person", 0.99, (0, 0, 100, 200), 0),
            Detection("bottle", 0.72, (120, 20, 160, 140), 39),
        ]
        waste = pick_best_waste(detections)
        self.assertIsNotNone(waste)
        self.assertEqual(waste.class_name, "bottle")
        self.assertIsNone(pick_best_waste(detections[:1]))

    def test_portable_objects_can_trigger_but_static_scene_objects_cannot(self):
        detections = [
            Detection("chair", 0.98, (0, 0, 100, 200), 56),
            Detection("backpack", 0.74, (120, 20, 200, 180), 24),
        ]
        waste = pick_best_waste(detections)
        self.assertIsNotNone(waste)
        self.assertEqual(waste.class_name, "backpack")
        self.assertIsNone(pick_best_waste(detections[:1]))

    def test_center_object_beats_slightly_stronger_edge_clutter(self):
        detections = [
            Detection("cup", .257, (491, 306, 640, 479), 41),
            Detection("wine glass", .230, (175, 110, 549, 479), 40),
        ]
        waste = pick_best_waste(detections, (640, 480))
        self.assertIsNotNone(waste)
        self.assertEqual(waste.class_name, "wine glass")

    def test_event_key_shape(self):
        now = datetime(2026, 9, 16, 1, 2, 3, 456000, tzinfo=timezone.utc)
        key = make_event_key("Nguyễn: Văn A", "7A1", now)
        self.assertEqual(key, "20260916T010203.456000Z:Nguyễn- Văn A:7A1")

    def test_missing_badge_becomes_anonymous_without_losing_event(self):
        name, school_class, verified = resolve_identity("Hà Vy", None, False)
        self.assertEqual(name, "Chưa xác định")
        self.assertEqual(school_class, "Chưa xác định")
        self.assertFalse(verified)

        name, school_class, verified = resolve_identity("Hà Vy", "7A7", True)
        self.assertEqual((name, school_class), ("Hà Vy", "7A7"))
        self.assertTrue(verified)

    def test_store_deduplicates_and_scores(self):
        with tempfile.TemporaryDirectory() as tmp:
            store = EventStore(str(Path(tmp) / "events.db"))
            event = {
                "event_key": "k1", "occurred_at": "2026-09-16T00:00:00+00:00",
                "student_name": "An", "class_name": "7A1", "waste_name": "chai nhựa",
                "waste_category": "inorganic", "actual_side": "right",
                "expected_side": "left", "is_correct": False, "score_delta": -1,
                "confidence": 0.9, "source": "test", "device_id": "pi",
            }
            self.assertTrue(store.save(event))
            self.assertFalse(store.save(event))
            self.assertEqual(store.total_score("An", "7A1"), -1)
            store.close()


if __name__ == "__main__":
    unittest.main()
