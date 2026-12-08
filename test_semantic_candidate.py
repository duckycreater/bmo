from app import _select_semantic_candidate
from utils import WastePick


def test_static_yolo_background_is_not_a_semantic_candidate() -> None:
    static_bin_label = WastePick("book", 0.91, (40, 220, 260, 470))
    assert _select_semantic_candidate(static_bin_label, None) is None


def test_overlapping_detector_box_tightens_motion_crop() -> None:
    bottle = WastePick("plastic bottle", 0.72, (250, 130, 340, 350))
    hand_motion = WastePick("unclassified_object", 0.48, (200, 90, 390, 410))
    assert _select_semantic_candidate(bottle, hand_motion) is bottle


def test_unknown_moving_item_still_reaches_gemini() -> None:
    wrong_background = WastePick("cell phone", 0.88, (20, 20, 100, 100))
    moving_item = WastePick("unclassified_object", 0.51, (280, 160, 410, 330))
    assert _select_semantic_candidate(wrong_background, moving_item) is moving_item
