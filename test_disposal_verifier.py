import cv2
import numpy as np

from disposal_verifier import DisposalVerifier


POLYGONS = {
    "image_left": [(0.05, 0.62), (0.46, 0.62), (0.46, 0.96), (0.05, 0.96)],
    "image_right": [(0.54, 0.62), (0.95, 0.62), (0.95, 0.96), (0.54, 0.96)],
}


def frame_at(cx: int, cy: int, visible: bool = True):
    image = np.full((240, 320, 3), 215, np.uint8)
    for y in range(12, 220, 28):
        for x in range(12, 310, 32):
            cv2.circle(image, (x, y), 2, (80, 80, 80), -1)
    if visible:
        x1, y1 = cx - 30, cy - 24
        cv2.rectangle(image, (x1, y1), (cx + 30, cy + 24), (30, 80, 190), -1)
        for dy in (-14, 0, 14):
            for dx in (-20, 0, 20):
                cv2.circle(image, (cx + dx, cy + dy), 3, (245, 245, 245), -1)
    return image


def test_real_trajectory_into_one_bin_is_confirmed():
    tracker = DisposalVerifier(timeout_seconds=10, return_window=0.4)
    first = frame_at(82, 60)
    assert tracker.start(first, (52 / 320, 36 / 240, 112 / 320, 84 / 240), POLYGONS, 0.0)
    decision = None
    for index, cy in enumerate((68, 78, 90, 104, 120, 138, 156, 174, 188), 1):
        decision = tracker.observe(frame_at(82, cy), index * 0.12)
    for index in range(16):
        decision = tracker.observe(frame_at(82, 190), 1.2 + index * 0.12)
        if decision.status == "CONFIRMED":
            break
    assert decision is not None
    assert decision.status == "CONFIRMED"
    assert decision.image_side == "image_left"


def test_disappearance_before_mouth_never_confirms():
    tracker = DisposalVerifier(timeout_seconds=10)
    first = frame_at(82, 60)
    assert tracker.start(first, (52 / 320, 36 / 240, 112 / 320, 84 / 240), POLYGONS, 0.0)
    decision = None
    for index in range(12):
        decision = tracker.observe(frame_at(82, 60, visible=False), 0.1 * (index + 1))
    assert decision is not None
    assert decision.status in {"UNCERTAIN", "TRACKING"}
    assert decision.status != "CONFIRMED"
