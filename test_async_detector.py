import time
import threading
import unittest

import numpy as np

from async_detector import AsyncDetector, LazyDetector
from utils import Detection


class _FakeDetector:
    def detect(self, frame):
        time.sleep(0.03)
        value = int(frame[0, 0, 0])
        return [Detection(str(value), 1.0, (0, 0, 1, 1), value)]


class AsyncDetectorTests(unittest.TestCase):
    def test_lazy_detector_is_created_inside_inference_worker(self):
        created_on = []

        def factory():
            created_on.append(threading.get_ident())
            return _FakeDetector()

        main_thread = threading.get_ident()
        worker = AsyncDetector(LazyDetector(factory))
        worker.submit(np.zeros((2, 2, 3), dtype=np.uint8))
        deadline = time.monotonic() + 1.0
        while not created_on and time.monotonic() < deadline:
            time.sleep(0.01)
        worker.stop()
        self.assertTrue(created_on)
        self.assertNotEqual(created_on[0], main_thread)

    def test_returns_results_without_blocking_submitter(self):
        worker = AsyncDetector(_FakeDetector())
        started = time.monotonic()
        worker.submit(np.full((2, 2, 3), 7, dtype=np.uint8))
        self.assertLess(time.monotonic() - started, 0.02)
        deadline = time.monotonic() + 1.0
        snapshot = worker.snapshot()
        while snapshot.sequence < 0 and time.monotonic() < deadline:
            time.sleep(0.01)
            snapshot = worker.snapshot()
        worker.stop()
        self.assertEqual(snapshot.detections[0].class_name, "7")
        self.assertGreater(snapshot.inference_seconds, 0)

    def test_latest_waiting_frame_replaces_stale_one(self):
        worker = AsyncDetector(_FakeDetector())
        worker.submit(np.full((2, 2, 3), 1, dtype=np.uint8))
        time.sleep(0.005)  # let frame 1 enter inference
        worker.submit(np.full((2, 2, 3), 2, dtype=np.uint8))
        worker.submit(np.full((2, 2, 3), 3, dtype=np.uint8))
        deadline = time.monotonic() + 1.0
        snapshot = worker.snapshot()
        while (not snapshot.detections or snapshot.detections[0].class_name != "3") and time.monotonic() < deadline:
            time.sleep(0.01)
            snapshot = worker.snapshot()
        worker.stop()
        self.assertEqual(snapshot.detections[0].class_name, "3")


if __name__ == "__main__":
    unittest.main()
