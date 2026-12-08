import cv2
import numpy as np

from auto_bin_locator import AutoBinLocator


def _two_bins() -> np.ndarray:
    frame = np.full((480, 640, 3), 205, dtype=np.uint8)
    # Slightly perspective, dark open mouths with bright cardboard rims.
    left = np.array([[45, 250], [285, 235], [300, 425], [30, 435]], np.int32)
    right = np.array([[350, 245], [605, 260], [620, 430], [335, 420]], np.int32)
    cv2.polylines(frame, [left, right], True, (150, 160, 170), 18)
    cv2.fillPoly(frame, [left, right], (45, 50, 55))
    return frame


def test_locates_two_open_mouths_left_to_right():
    pair = AutoBinLocator(stable_frames=3).locate(_two_bins())
    assert pair is not None
    assert pair[0][:, 0].mean() < pair[1][:, 0].mean()


def test_requires_multiple_stable_frames_before_locking():
    locator = AutoBinLocator(stable_frames=3)
    frame = _two_bins()
    assert locator.observe(frame) is None
    assert locator.observe(frame) is None
    located = locator.observe(frame)
    assert located is not None
    assert len(located["image_left"]) == 4
    assert len(located["image_right"]) == 4


def test_rejects_blank_or_covered_camera():
    locator = AutoBinLocator(stable_frames=2)
    assert locator.locate(np.full((480, 640, 3), 20, dtype=np.uint8)) is None
    assert locator.locate(np.full((480, 640, 3), 120, dtype=np.uint8)) is None


def test_rejects_only_one_opening():
    frame = np.full((480, 640, 3), 210, dtype=np.uint8)
    cv2.rectangle(frame, (80, 220), (300, 430), (40, 40, 40), -1)
    assert AutoBinLocator().locate(frame) is None


def test_rejects_dark_pair_confined_to_upper_half():
    frame = np.full((480, 640, 3), 205, dtype=np.uint8)
    cv2.rectangle(frame, (35, 55), (245, 175), (35, 35, 35), -1)
    cv2.rectangle(frame, (365, 65), (595, 185), (42, 42, 42), -1)
    assert AutoBinLocator().locate(frame) is None


def test_locates_yellow_and_cyan_pedal_bin_mouths():
    frame = np.full((480, 640, 3), (120, 105, 95), dtype=np.uint8)
    cv2.ellipse(frame, (215, 235), (110, 48), 0, 0, 360, (0, 235, 245), -1)
    cv2.rectangle(frame, (115, 235), (315, 430), (0, 190, 220), -1)
    cv2.ellipse(frame, (440, 235), (100, 46), 0, 0, 360, (235, 195, 0), -1)
    cv2.rectangle(frame, (350, 235), (530, 420), (205, 155, 0), -1)
    pair = AutoBinLocator().locate(frame)
    assert pair is not None
    centres = [polygon.mean(axis=0) for polygon in pair]
    assert centres[0][0] < centres[1][0]
    assert 180 < centres[0][1] < 300
    assert 180 < centres[1][1] < 300
