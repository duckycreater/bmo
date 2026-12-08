import tempfile
import unittest
from pathlib import Path

from bin_zones import BinEntryGate, BinZones
from groq_classifier import _validated_bbox, _validated_polygon
from utils import WastePick


class BinZoneTests(unittest.TestCase):
    def test_default_front_camera_mapping(self):
        zones = BinZones("does-not-exist.json", student_left_is_image_right=True)
        # Image-right is the student's left.
        self.assertEqual(zones.side_for_bbox((500, 300, 600, 470), 640, 480), "left")
        self.assertEqual(zones.side_for_bbox((20, 300, 120, 470), 640, 480), "right")
        self.assertIsNone(zones.side_for_bbox((250, 20, 380, 180), 640, 480))

    def test_entry_gate_fires_once_until_both_mouths_clear(self):
        zones = BinZones("does-not-exist.json")
        gate = BinEntryGate(zones, stable_frames=2, clear_frames=2)
        waste = WastePick("bottle", 0.9, (500, 300, 600, 470))
        self.assertIsNone(gate.observe(waste, 640, 480))
        self.assertEqual(gate.observe(waste, 640, 480), "left")
        self.assertIsNone(gate.observe(waste, 640, 480))
        self.assertIsNone(gate.observe(None, 640, 480))
        self.assertIsNone(gate.observe(None, 640, 480))
        self.assertIsNone(gate.observe(waste, 640, 480))
        self.assertEqual(gate.observe(waste, 640, 480), "left")

    def test_touch_calibration_persists(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = str(Path(tmp) / "zones.json")
            zones = BinZones(path)
            zones.set_zone("left", [(400, 250), (600, 250), (600, 450), (400, 450)], 640, 480)
            zones.set_zone("right", [(10, 250), (200, 250), (200, 450), (10, 450)], 640, 480)
            zones.save()
            loaded = BinZones(path)
            self.assertTrue(loaded.calibrated)
            self.assertEqual(loaded.side_for_bbox((450, 300, 550, 430), 640, 480), "left")

    def test_reference_metadata_persists(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = str(Path(tmp) / "zones.json")
            zones = BinZones(path)
            zones.apply_image_polygons(
                [(0.05, 0.5), (0.4, 0.5), (0.4, 0.9), (0.05, 0.9)],
                [(0.6, 0.5), (0.95, 0.5), (0.95, 0.9), (0.6, 0.9)],
                reference={
                    "width": 1920,
                    "height": 1440,
                    "image_left_category": "organic",
                },
            )
            loaded = BinZones(path)
            self.assertEqual(loaded.reference["width"], 1920)
            self.assertEqual(loaded.reference["image_left_category"], "organic")

    def test_persisted_student_sides_restore_image_order(self):
        zones = BinZones("does-not-exist.json", student_left_is_image_right=True)
        left = [(0.05, 0.5), (0.4, 0.5), (0.4, 0.9), (0.05, 0.9)]
        right = [(0.6, 0.5), (0.95, 0.5), (0.95, 0.9), (0.6, 0.9)]
        zones.apply_image_polygons(left, right, persist=False)
        restored = zones.image_polygons()
        self.assertEqual(restored["image_left"], left)
        self.assertEqual(restored["image_right"], right)

    def test_ai_bin_polygon_requires_sane_area_and_coordinates(self):
        self.assertIsNotNone(_validated_polygon([[.1, .5], [.4, .5], [.4, .8], [.1, .8]]))
        self.assertIsNone(_validated_polygon([[0, 0], [.001, 0], [.001, .001], [0, .001]]))
        self.assertIsNone(_validated_polygon([[-.1, .5], [.4, .5], [.4, .8], [.1, .8]]))

    def test_vision_bbox_rejects_full_frame_and_bad_coordinates(self):
        self.assertEqual(_validated_bbox([.2, .1, .8, .9]), (.2, .1, .8, .9))
        self.assertIsNone(_validated_bbox([0, 0, 1, 1]))
        self.assertIsNone(_validated_bbox([-.1, .1, .5, .5]))


if __name__ == "__main__":
    unittest.main()
