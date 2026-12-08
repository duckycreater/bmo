import unittest
from unittest.mock import patch

import numpy as np

from bin_zones import BinZones
from kiosk_ui import KioskUI
from utils import BadgeInfo, Detection, WastePick


class KioskUITests(unittest.TestCase):
    def test_renders_native_touchscreen_resolution(self):
        ui = KioskUI()
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        detections = [Detection("person", 0.9, (30, 20, 300, 450), 0)]
        rendered = ui.render(
            frame,
            detections,
            WastePick("bottle", 0.8, (450, 300, 540, 440)),
            BadgeInfo("Hà Vy", "7A7", True),
            None,
            0.12,
            BinZones("does-not-exist.json"),
        )
        self.assertEqual(rendered.shape, (480, 800, 3))
        self.assertGreater(int(rendered.mean()), 0)

    def test_touch_exit_requires_three_second_hold(self):
        ui = KioskUI()
        zones = BinZones("does-not-exist.json")
        x, y = 560, 458
        with patch("kiosk_ui.time.monotonic", side_effect=[10.0, 12.0]):
            ui.handle_mouse(1, x, y, zones)
            ui.handle_mouse(4, x, y, zones)
        self.assertFalse(ui.exit_requested)
        with patch("kiosk_ui.time.monotonic", side_effect=[20.0, 23.1]):
            ui.handle_mouse(1, x, y, zones)
            ui.handle_mouse(4, x, y, zones)
        self.assertTrue(ui.exit_requested)

    def test_tracked_bins_require_explicit_touch_confirmation(self):
        ui = KioskUI()
        zones = BinZones("does-not-exist.json")
        frame = np.full((480, 640, 3), 100, dtype=np.uint8)
        candidate = {
            "image_left": [(0.05, 0.55), (0.42, 0.55), (0.42, 0.92), (0.05, 0.92)],
            "image_right": [(0.58, 0.55), (0.95, 0.55), (0.95, 0.92), (0.58, 0.92)],
        }
        rendered = ui.render(
            frame, [], None, BadgeInfo(None, None, False), None, 0.1, zones,
            bin_candidate=candidate,
        )
        self.assertEqual(rendered.shape, (480, 800, 3))
        self.assertFalse(zones.calibrated)
        ui.handle_mouse(1, 583, 384, zones)
        self.assertTrue(ui.confirm_bins_requested)

    def test_hand_detection_is_never_drawn_on_kiosk_preview(self):
        ui = KioskUI(maintenance_debug=True)
        zones = BinZones("does-not-exist.json")
        frame = np.full((480, 640, 3), 80, dtype=np.uint8)
        plain = ui._camera_preview(frame, [], zones)
        with_hand = ui._camera_preview(
            frame, [Detection("hand", .99, (100, 100, 300, 320), 1)], zones
        )
        np.testing.assert_array_equal(plain, with_hand)

    def test_person_detection_is_never_drawn_on_public_preview(self):
        ui = KioskUI()
        zones = BinZones("does-not-exist.json")
        frame = np.full((480, 640, 3), 80, dtype=np.uint8)
        plain = ui._camera_preview(frame, [], zones)
        with_person = ui._camera_preview(
            frame, [Detection("person", .99, (40, 20, 500, 470), 0)], zones
        )
        np.testing.assert_array_equal(plain, with_person)

    def test_portable_object_is_boxed_on_public_preview(self):
        ui = KioskUI()
        zones = BinZones("does-not-exist.json")
        frame = np.full((480, 640, 3), 80, dtype=np.uint8)
        plain = ui._camera_preview(frame, [], zones)
        with_bottle = ui._camera_preview(
            frame, [Detection("bottle", .87, (100, 100, 260, 390), 39)], zones
        )
        self.assertFalse(np.array_equal(plain, with_bottle))

    def test_tracked_bin_polygons_are_never_drawn_on_preview(self):
        ui = KioskUI()
        zones = BinZones("does-not-exist.json")
        zones.apply_image_polygons(
            [(0.05, 0.55), (0.42, 0.55), (0.42, 0.92), (0.05, 0.92)],
            [(0.58, 0.55), (0.95, 0.55), (0.95, 0.92), (0.58, 0.92)],
            persist=False,
        )
        frame = np.full((480, 640, 3), 91, dtype=np.uint8)
        expected = ui._camera_preview(frame, [], BinZones("missing.json"))
        actual = ui._camera_preview(frame, [], zones)
        np.testing.assert_array_equal(expected, actual)

    def test_recognition_only_ui_accepts_multiple_waste_detections(self):
        ui = KioskUI(bin_tracking_enabled=False)
        frame = np.full((480, 640, 3), 80, dtype=np.uint8)
        detections = [
            Detection("plastic bottle", .86, (20, 30, 140, 300), 1),
            Detection("snack wrapper", .74, (180, 80, 300, 260), 2),
            Detection("banana peel", .61, (330, 120, 470, 290), 3),
        ]
        result = ui.render(
            frame, detections, WastePick("plastic bottle", .86, detections[0].bbox),
            BadgeInfo(None, None, False), None, .2, BinZones("missing.json"),
        )
        self.assertEqual(result.shape, (480, 800, 3))
        self.assertFalse(ui.bin_tracking_enabled)

    def test_identity_node_state_changes_student_card(self):
        ui = KioskUI()
        frame = np.full((480, 640, 3), 80, dtype=np.uint8)
        zones = BinZones("missing.json")
        offline = ui.render(
            frame, [], None, BadgeInfo(None, None, False), None, .2, zones,
            identity_node_state="offline",
        )
        scanning = ui.render(
            frame, [], None, BadgeInfo(None, None, False), None, .2, zones,
            identity_node_state="scanning",
        )
        self.assertFalse(np.array_equal(offline, scanning))


if __name__ == "__main__":
    unittest.main()
