import cv2
import numpy as np

from burst_fusion import fuse_burst
from camera import FramePacket


def _packet(frame, index):
    return FramePacket(frame, index * 1_000_000, 5000.0, 1.2, 1.0, index / 30)


def _textured_scene(seed=7):
    rng = np.random.default_rng(seed)
    frame = rng.integers(20, 220, (360, 480, 3), dtype=np.uint8)
    frame = cv2.GaussianBlur(frame, (3, 3), 0)
    cv2.rectangle(frame, (150, 90), (335, 285), (20, 180, 250), -1)
    cv2.putText(frame, "BMO", (180, 205), cv2.FONT_HERSHEY_SIMPLEX, 1.4,
                (255, 255, 255), 3, cv2.LINE_AA)
    return frame


def test_affine_ransac_aligns_shifted_burst_and_rejects_outlier():
    base = _textured_scene()
    packets = []
    for i, (dx, dy) in enumerate([(-4, 2), (-2, 1), (0, 0), (3, -2), (5, 1)]):
        moved = cv2.warpAffine(base, np.float32([[1, 0, dx], [0, 1, dy]]),
                               (base.shape[1], base.shape[0]),
                               borderMode=cv2.BORDER_REFLECT_101)
        packets.append(_packet(moved, i))
    # A completely unrelated exposure must not influence the robust median.
    packets.append(_packet(np.zeros_like(base), 5))
    result = fuse_burst(packets, min_frames=3)
    assert result.accepted
    assert result.fusion_applied
    assert len(result.aligned_frames) >= 3
    assert not result.metrics[5].accepted
    assert result.temporal_uncertainty < 0.05
    assert result.packet.frame.shape == base.shape


def test_motion_disagreement_preserves_a_real_frame_instead_of_ghosting():
    base = _textured_scene()
    packets = []
    for i in range(5):
        frame = base.copy()
        x = 30 + i * 75
        cv2.circle(frame, (x, 55), 38, (255, 255, 255), -1)
        packets.append(_packet(frame, i))
    result = fuse_burst(packets, min_frames=3)
    assert result.accepted
    assert not result.fusion_applied
    assert "khung thật" in result.reason.lower()


def test_empty_burst_is_rejected_explicitly():
    try:
        fuse_burst([])
    except ValueError as exc:
        assert "empty" in str(exc)
    else:
        raise AssertionError("empty burst was accepted")
