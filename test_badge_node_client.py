import unittest
from unittest.mock import patch

from badge_node_client import BadgeNodeClient


class BadgeNodeClientTests(unittest.TestCase):
    def test_accepts_fresh_verified_identity(self):
        client = BadgeNodeClient("http://pi4", fetcher=lambda: {
            "status": "ACCEPTED", "fresh": True,
            "student_name": "Hà Vy", "class_name": "7 a 7",
            "confidence": .94, "key": "time:HA VY:7A7", "reason": "cross_verified",
        })
        result = client.poll_once()
        self.assertTrue(result.connected)
        self.assertEqual(result.state, "identified")
        self.assertTrue(result.badge.found)
        self.assertEqual(result.badge.class_name, "7A7")

    def test_rejects_stale_identity(self):
        client = BadgeNodeClient("http://pi4", fetcher=lambda: {
            "status": "ACCEPTED", "fresh": False,
            "student_name": "Hà Vy", "class_name": "7A7", "confidence": .99,
        })
        result = client.poll_once()
        self.assertEqual(result.state, "scanning")
        self.assertFalse(result.badge.found)

    def test_rejects_invalid_class(self):
        client = BadgeNodeClient("http://pi4", fetcher=lambda: {
            "status": "ACCEPTED", "fresh": True,
            "student_name": "Hà Vy", "class_name": "unknown", "confidence": .99,
        })
        self.assertFalse(client.poll_once().badge.found)

    def test_connection_failure_becomes_offline(self):
        def fail():
            raise TimeoutError("offline")
        client = BadgeNodeClient(
            "http://pi4", disconnect_grace_seconds=0, fetcher=fail
        )
        result = client.poll_once()
        self.assertFalse(result.connected)
        self.assertEqual(result.state, "offline")

    def test_uncertain_result_is_visible_but_not_identity(self):
        client = BadgeNodeClient("http://pi4", fetcher=lambda: {
            "status": "UNCERTAIN", "fresh": False, "reason": "ocr_conflict",
            "confidence": .7,
        })
        result = client.poll_once()
        self.assertEqual(result.state, "uncertain")
        self.assertFalse(result.badge.found)

    def test_alignment_guidance_is_forwarded_to_ui(self):
        client = BadgeNodeClient("http://pi4", fetcher=lambda: {
            "status": "UNCERTAIN", "fresh": False, "reason": "waiting",
            "guidance_code": "MOVE_LEFT",
            "guidance_text": "Dịch phù hiệu sang trái trong khung.",
            "badge_aligned": False,
            "ocr_attempts": 1,
        })
        result = client.poll_once().as_dict()
        self.assertEqual(result["guidance_code"], "MOVE_LEFT")
        self.assertIn("sang trái", result["guidance_text"])
        self.assertEqual(result["ocr_attempts"], 1)


if __name__ == "__main__":
    unittest.main()
