import unittest

from evidence_engine import EvidenceEngine
from flux_gate import FluxDecision
from reflectance_scanner import ReflectanceResult


class EvidenceEngineTests(unittest.TestCase):
    def retained(self):
        return FluxDecision("RETAINED", "left", .9, .9, 1, 1.0, .2, .8, "ok")

    def test_accept_needs_identity_to_score(self):
        engine = EvidenceEngine()
        accepted = engine.evaluate(self.retained(), True, "inorganic")
        anonymous = engine.evaluate(self.retained(), False, "inorganic")
        self.assertEqual(accepted.status, "ACCEPTED")
        self.assertTrue(accepted.score_allowed)
        self.assertFalse(anonymous.score_allowed)

    def test_calibrated_strong_conflict_becomes_uncertain(self):
        scan = ReflectanceResult(True, .95, "specular_smooth", {}, None, "ok", True)
        result = EvidenceEngine(.8).evaluate(
            self.retained(), True, "organic", "food", scan
        )
        self.assertEqual(result.status, "UNCERTAIN")
        self.assertFalse(result.score_allowed)

    def test_uncalibrated_scan_cannot_veto(self):
        scan = ReflectanceResult(True, .95, "specular_smooth", {}, None, "ok", False)
        result = EvidenceEngine(.8).evaluate(
            self.retained(), True, "organic", "food", scan
        )
        self.assertEqual(result.status, "ACCEPTED")


if __name__ == "__main__":
    unittest.main()
