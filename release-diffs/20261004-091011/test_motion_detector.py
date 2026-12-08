import unittest

import cv2
import numpy as np

from motion_detector import MotionFallback


class MotionFallbackTests(unittest.TestCase):
    def test_detects_new_object_after_background_warmup(self):
        detector = MotionFallback(warmup_frames=3, process_every=1)
        empty = np.zeros((240, 320, 3), dtype=np.uint8)
        for _ in range(5):
            self.assertIsNone(detector.detect(empty))

        changed = empty.copy()
        cv2.rectangle(changed, (120, 90), (180, 160), (255, 255, 255), -1)
        result = detector.detect(changed)
        self.assertIsNotNone(result)
        self.assertEqual(result.class_name, "unclassified_object")
        self.assertLess(result.bbox[0], 130)
        self.assertGreater(result.bbox[2], 170)

    def test_ignores_whole_frame_change(self):
        detector = MotionFallback(warmup_frames=2, process_every=1)
        empty = np.zeros((240, 320, 3), dtype=np.uint8)
        detector.detect(empty)
        detector.detect(empty)
        detector.detect(empty)
        self.assertIsNone(detector.detect(np.full_like(empty, 255)))


if __name__ == "__main__":
    unittest.main()
