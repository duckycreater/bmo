import tempfile
import unittest
from pathlib import Path

from bin_zones import BinZones
from throw_tracker import ThrowTracker
from utils import Detection, WastePick


def person():
    return Detection("person", .9, (100, 20, 540, 470), 0)


class ThrowTrackerTests(unittest.TestCase):
    def zones(self):
        tmp = tempfile.TemporaryDirectory()
        zones = BinZones(str(Path(tmp.name) / "zones.json"))
        zones.set_zone("left", [(400, 330), (620, 330), (620, 470), (400, 470)], 640, 480)
        zones.set_zone("right", [(20, 330), (240, 330), (240, 470), (20, 470)], 640, 480)
        zones.save()
        self.addCleanup(tmp.cleanup)
        return zones

    def test_static_object_in_bin_never_counts(self):
        tracker = ThrowTracker(self.zones(), held_frames=2, inside_frames=2)
        item = WastePick("bottle", .8, (470, 350, 520, 430))
        for _ in range(8):
            self.assertIsNone(tracker.observe([item], [person()], 640, 480))

    def test_actual_held_downward_entry_counts(self):
        tracker = ThrowTracker(self.zones(), held_frames=2, inside_frames=2, min_drop_ratio=.05)
        outside1 = WastePick("bottle", .8, (300, 170, 350, 250))
        outside2 = WastePick("bottle", .8, (330, 220, 380, 300))
        inside1 = WastePick("bottle", .8, (430, 310, 480, 390))
        inside2 = WastePick("bottle", .8, (455, 350, 505, 430))
        self.assertIsNone(tracker.observe([outside1], [person()], 640, 480))
        self.assertIsNone(tracker.observe([outside2], [person()], 640, 480))
        self.assertIsNone(tracker.observe([inside1], [person()], 640, 480))
        event = tracker.observe([inside2], [person()], 640, 480)
        self.assertIsNotNone(event)
        self.assertEqual(event.side, "left")

    def test_no_person_no_throw(self):
        tracker = ThrowTracker(self.zones())
        outside = WastePick("bottle", .8, (300, 170, 350, 250))
        inside = WastePick("bottle", .8, (455, 350, 505, 430))
        for item in (outside, outside, inside, inside):
            self.assertIsNone(tracker.observe([item], [], 640, 480))

    def test_throw_is_measured_relative_to_bin_when_camera_moves(self):
        zones = self.zones()
        tracker = ThrowTracker(zones, held_frames=2, inside_frames=2, min_drop_ratio=.05)
        start = WastePick("bottle", .8, (300, 170, 350, 250))
        self.assertIsNone(tracker.observe([start], [person()], 640, 480))

        # The hand-held camera tilts upward: both the person and bin move up
        # on screen, while the object continues toward the same physical mouth.
        zones.set_zone("left", [(400, 150), (620, 150), (620, 290), (400, 290)], 640, 480)
        zones.set_zone("right", [(20, 150), (240, 150), (240, 290), (20, 290)], 640, 480)
        shifted_person = Detection("person", .9, (100, 0, 540, 300), 0)
        outside = WastePick("bottle", .8, (330, 60, 380, 140))
        inside1 = WastePick("bottle", .8, (430, 120, 480, 200))
        inside2 = WastePick("bottle", .8, (455, 140, 505, 220))
        self.assertIsNone(tracker.observe([outside], [shifted_person], 640, 480))
        self.assertIsNone(tracker.observe([inside1], [shifted_person], 640, 480))
        event = tracker.observe([inside2], [shifted_person], 640, 480)
        self.assertIsNotNone(event)
        self.assertEqual(event.side, "left")


if __name__ == "__main__":
    unittest.main()
