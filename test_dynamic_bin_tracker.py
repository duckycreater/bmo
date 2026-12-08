import cv2
import numpy as np

from dynamic_bin_tracker import DynamicBinTracker


def scene(shift_x=0, shift_y=0):
    rng = np.random.default_rng(42)
    base = rng.integers(155, 225, size=(480, 640), dtype=np.uint8)
    frame = cv2.cvtColor(base, cv2.COLOR_GRAY2BGR)
    left = np.array([[35, 245], [285, 235], [295, 425], [25, 435]], np.int32)
    right = np.array([[350, 240], [610, 250], [620, 430], [340, 420]], np.int32)
    cv2.fillPoly(frame, [left, right], (42, 47, 52))
    cv2.polylines(frame, [left, right], True, (130, 145, 155), 16)
    if shift_x or shift_y:
        matrix = np.float32([[1, 0, shift_x], [0, 1, shift_y]])
        frame = cv2.warpAffine(frame, matrix, (640, 480), borderMode=cv2.BORDER_REFLECT)
    return frame


def test_automatically_locks_after_two_consistent_frames():
    tracker = DynamicBinTracker(confirm_frames=2)
    assert tracker.update(scene()) is None
    result = tracker.update(scene())
    assert result is not None
    assert tracker.ready


def test_tracks_when_camera_moves():
    tracker = DynamicBinTracker(confirm_frames=2)
    tracker.update(scene())
    before = tracker.update(scene())
    after = tracker.update(scene(35, 14))
    assert before is not None and after is not None
    before_x = sum(x for x, _ in before["image_left"]) / 4
    after_x = sum(x for x, _ in after["image_left"]) / 4
    assert after_x > before_x


def test_blank_scene_never_becomes_ready():
    tracker = DynamicBinTracker(confirm_frames=2)
    blank = np.full((480, 640, 3), 100, dtype=np.uint8)
    for _ in range(5):
        assert tracker.update(blank) is None
    assert not tracker.ready


def test_cloud_seed_tracks_across_highres_to_preview_resize():
    tracker = DynamicBinTracker(confirm_frames=2, locate_every_frames=90)
    highres = cv2.resize(scene(), (1920, 1440))
    located = {
        "image_left": [(0.05, 0.5), (0.44, 0.5), (0.44, 0.9), (0.05, 0.9)],
        "image_right": [(0.55, 0.5), (0.96, 0.5), (0.96, 0.9), (0.55, 0.9)],
    }
    assert tracker.seed(located, highres)
    assert tracker.ready
    tracked = tracker.update(scene())
    assert tracked is not None
    assert len(tracked["image_left"]) == 4
