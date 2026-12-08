import unittest
import tempfile
from pathlib import Path

import cv2
import numpy as np

from bin_zones import BinZones
from camera import FramePacket
from flux_gate import FluxMetrics, VisualFluxGate
from vision_calibration import bootstrap_calibration


class FluxGateStateTests(unittest.TestCase):
    def setUp(self):
        self.gate = VisualFluxGate(bootstrap_calibration())

    def _run(self, samples):
        result = None
        now = 10.0
        for sample in samples:
            result = self.gate.observe_metrics(
                {"left": sample}, quality=.9, timestamp_ns=int(now * 1e9), now=now
            )
            now += .10
        return result

    def test_hand_in_then_out_cancels_and_rejects(self):
        samples = [
            FluxMetrics(.30, 0, .30, .08, .08),
            FluxMetrics(.20, 0, .20, .06, .05),
            FluxMetrics(0, .46, -.46, .00, .06),
        ] + [FluxMetrics() for _ in range(4)]
        result = self._run(samples)
        self.assertEqual(result.status, "REJECTED")
        self.assertLess(abs(result.net_flux), .1)

    def test_object_retained_has_positive_residual(self):
        samples = [
            FluxMetrics(.42, 0, .42, .12, .10),
            FluxMetrics(.30, 0, .30, .10, .07),
            FluxMetrics(0, .18, -.18, .02, .04),
        ] + [FluxMetrics() for _ in range(4)]
        result = self._run(samples)
        self.assertEqual(result.status, "RETAINED")
        self.assertGreater(result.net_flux, 0)

    def test_object_taken_back_is_rejected(self):
        samples = [
            FluxMetrics(.35, 0, .35, .08, .08),
            FluxMetrics(.25, 0, .25, .08, .08),
            FluxMetrics(0, .60, -.60, 0, .08),
        ] + [FluxMetrics() for _ in range(4)]
        self.assertEqual(self._run(samples).status, "REJECTED")

    def test_low_quality_camera_motion_never_arms(self):
        decision = self.gate.observe_metrics(
            {"left": FluxMetrics(2.0, 0, 2.0, 1.0, .8)},
            quality=.1,
            now=10.0,
        )
        self.assertEqual(decision.status, "IDLE")

    def test_only_strongest_bin_owns_the_event(self):
        decision = self.gate.observe_metrics(
            {
                "left": FluxMetrics(.20, 0, .20, .05, .05),
                "right": FluxMetrics(.45, 0, .45, .08, .08),
            }, quality=.9, now=10.0,
        )
        self.assertEqual(decision.side, "right")

    def test_global_camera_translation_does_not_create_event(self):
        rng = np.random.default_rng(12)
        base = rng.integers(0, 255, (240, 320, 3), dtype=np.uint8)
        with tempfile.TemporaryDirectory() as directory:
            zones = BinZones(str(Path(directory) / "zones.json"))
            zones.set_zone("left", [(180, 130), (300, 130), (300, 225), (180, 225)], 320, 240)
            zones.set_zone("right", [(20, 130), (140, 130), (140, 225), (20, 225)], 320, 240)
            zones.calibrated = True
            statuses = []
            for index in range(12):
                matrix = np.float32([[1, 0, index * .7], [0, 1, index * .3]])
                frame = cv2.warpAffine(base, matrix, (320, 240), borderMode=cv2.BORDER_REFLECT101)
                decision = self.gate.observe(
                    FramePacket(frame, index, 5000, 1.0, None, index / 30), zones
                )
                statuses.append(decision.status)
            self.assertNotIn("RETAINED", statuses)
            self.assertNotIn("REJECTED", statuses)


if __name__ == "__main__":
    unittest.main()
