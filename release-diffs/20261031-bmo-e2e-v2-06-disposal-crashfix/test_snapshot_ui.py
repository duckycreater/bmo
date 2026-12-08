import cv2
import numpy as np

from snapshot_recognition import SnapshotCandidate, SnapshotResult
from snapshot_ui import SnapshotUI


def test_touch_capture_and_calibration_points_map_to_image():
    ui = SnapshotUI()
    ui.render(np.zeros((480, 640, 3), np.uint8))
    ui.on_mouse(cv2.EVENT_LBUTTONUP, 670, 370)
    assert ui.pop_action() == "capture"
    ui.set_state("CALIBRATION")
    ui.on_mouse(cv2.EVENT_LBUTTONUP, 100, 150)
    assert len(ui.calibration_points) == 1
    x, y = ui.calibration_points[0]
    assert 0 <= x <= 1 and 0 <= y <= 1


def test_select_object_emits_candidate_index():
    ui = SnapshotUI()
    ui.render(np.zeros((480, 640, 3), np.uint8))
    candidate = SnapshotCandidate((0.1, 0.1, 0.5, 0.6), 0.9)
    ui.set_state("SELECT_OBJECT", SnapshotResult(
        snapshot_id="x", status="MULTIPLE", candidates=(candidate,)
    ))
    left, top, right, bottom = ui._image_rect
    ui.on_mouse(
        cv2.EVENT_LBUTTONUP, int(left + 0.3 * (right - left)),
        int(top + 0.3 * (bottom - top)),
    )
    assert ui.pop_action() == "select:0"


def test_result_render_has_expected_size():
    ui = SnapshotUI()
    ui.set_state("RESULT", SnapshotResult(
        snapshot_id="x", status="RESULT", waste_name="giấy",
        category="inorganic", bbox=(0.2, 0.2, 0.5, 0.5),
    ))
    image = ui.render(np.zeros((480, 640, 3), np.uint8))
    assert image.shape == (480, 800, 3)


def test_wait_identity_uses_pi4_alignment_instruction():
    ui = SnapshotUI()
    ui.identity = {
        "guidance_code": "MOVE_RIGHT",
        "guidance_text": "Dịch phù hiệu sang phải trong khung.",
    }
    ui.set_state("WAIT_IDENTITY")
    title, body = ui._state_copy()
    assert title == "Dịch sang phải"
    assert "sang phải" in body


def test_wait_identity_renders_static_badge_guide():
    ui = SnapshotUI()
    ui.set_state("WAIT_IDENTITY")
    frame = np.zeros((480, 640, 3), np.uint8)
    rendered = ui.render(frame)
    # Yellow guide adds a strong blue+green pixel signal to the black preview.
    camera = rendered[52:470, 10:546]
    assert int(camera[:, :, 1].max()) > 180
    assert int(camera[:, :, 2].max()) > 180
