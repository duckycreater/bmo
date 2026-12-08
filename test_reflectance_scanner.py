import unittest

import cv2
import numpy as np

from camera import FramePacket
from reflectance_scanner import PATTERNS, analyze_reflectance_burst
from vision_calibration import BOOTSTRAP_REFLECTANCE


def packet(frame, index):
    return FramePacket(frame, index, 5000.0, 1.0, 1.2, index / 60.0)


class ReflectanceTests(unittest.TestCase):
    def burst(self, shift=0):
        rng = np.random.default_rng(4)
        base = rng.integers(35, 90, (180, 240, 3), dtype=np.uint8)
        cv2.rectangle(base, (82, 45), (158, 135), (105, 105, 105), -1)
        frames = []
        for name in PATTERNS:
            frame = base.copy().astype(np.int16)
            if name in {"left", "right", "top", "bottom"}:
                frame[45:135, 82:158] += 42
            elif name == "red":
                frame[45:135, 82:158, 2] += 55
            elif name == "green":
                frame[45:135, 82:158, 1] += 55
            elif name == "blue":
                frame[45:135, 82:158, 0] += 55
            frame = np.clip(frame, 0, 255).astype(np.uint8)
            if shift:
                matrix = np.float32([[1, 0, shift], [0, 1, 0]])
                frame = cv2.warpAffine(frame, matrix, (240, 180))
            frames.append(frame)
        return [packet(frame, index) for index, frame in enumerate(frames)]

    def test_ambient_is_subtracted_and_patterns_decode(self):
        result = analyze_reflectance_burst(
            self.burst(), (82, 45, 158, 135), BOOTSTRAP_REFLECTANCE,
            calibrated=True, white_reference={"checksum": "test"},
        )
        self.assertTrue(result.valid, result.reason)
        rgb = result.descriptor["rgb_response"]
        self.assertGreater(rgb["red"], 0)
        self.assertGreater(result.descriptor["snr"], BOOTSTRAP_REFLECTANCE["minimum_snr"])

    def test_incomplete_burst_is_rejected(self):
        result = analyze_reflectance_burst(
            self.burst()[:-1], (82, 45, 158, 135), BOOTSTRAP_REFLECTANCE, False
        )
        self.assertFalse(result.valid)
        self.assertEqual(result.reason, "incomplete_burst")

    def test_object_motion_inside_aligned_scene_is_rejected(self):
        packets = self.burst()
        moved = []
        for index, item in enumerate(packets):
            frame = item.frame.copy()
            frame[55:125, 88:152] = 105
            centre_x = 125 if index >= 3 else 105
            cv2.circle(frame, (centre_x, 90), 13, (25, 210, 245), -1)
            moved.append(packet(frame, index))
        result = analyze_reflectance_burst(
            moved, (82, 45, 158, 135), BOOTSTRAP_REFLECTANCE, True,
            white_reference={"checksum": "test"},
        )
        self.assertFalse(result.valid)
        self.assertIn(result.reason, {"object_moved_during_burst", "burst_misaligned"})


if __name__ == "__main__":
    unittest.main()
