import numpy as np

from detector import _deduplicate_overlaps, _suspicious_batch
from utils import Detection, safe_crop


def test_safe_crop_falls_back_for_non_finite_detector_box():
    frame = np.zeros((24, 32, 3), dtype=np.uint8)
    result = safe_crop(frame, (float("nan"), 1.0, 10.0, 12.0))
    assert result.shape == frame.shape


def test_safe_crop_still_clamps_finite_box():
    frame = np.zeros((24, 32, 3), dtype=np.uint8)
    result = safe_crop(frame, (-5.0, 2.0, 9.0, 12.0))
    assert result.shape == (10, 9, 3)


def test_suspicious_detector_grid_is_rejected():
    confidences = np.full(40, 1.0, dtype=np.float32)
    boxes = np.zeros((40, 4), dtype=np.float32)
    assert _suspicious_batch(confidences, boxes)


def test_normal_detector_batch_is_kept():
    confidences = np.array([0.91, 0.72, 0.43], dtype=np.float32)
    boxes = np.array([[1, 2, 20, 30], [30, 20, 80, 90], [5, 5, 15, 18]], dtype=np.float32)
    assert not _suspicious_batch(confidences, boxes)


def test_nested_object_boxes_are_merged_but_person_does_not_hide_object():
    items = [
        Detection("person", .90, (0, 0, 300, 470), 0),
        Detection("wine glass", .82, (110, 90, 250, 350), 40),
        Detection("cup", .60, (115, 95, 248, 348), 41),
    ]
    kept = _deduplicate_overlaps(items)
    assert [item.class_name for item in kept] == ["person", "wine glass"]
