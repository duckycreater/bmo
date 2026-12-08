import cv2
import numpy as np
from types import SimpleNamespace

from snapshot_recognition import (
    SnapshotCandidate, SnapshotCloudRouter, SnapshotRecognizer, _blur_score,
)


class FakeVision:
    enabled = True

    def __init__(self, replies):
        self.replies = list(replies)
        self.images = []
        self.prompts = []

    def _request_json(self, prompt, images, **_kwargs):
        self.prompts.append(prompt)
        self.images.append(images[0].copy())
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply


def sharp_frame():
    yy, xx = np.indices((480, 640))
    pattern = ((xx // 8 + yy // 8) % 2 * 255).astype(np.uint8)
    return np.dstack([pattern, 255 - pattern, pattern])


def test_one_object_uses_crop_second_pass_and_project_category():
    service = FakeVision([
        {"objects": [{"bbox": [0.2, 0.2, 0.6, 0.7], "confidence": 0.92}], "image_quality": "good"},
        {"object_present": True, "waste_name_vi": "chai nhựa", "material_family": "plastic", "category": "organic", "confidence": 0.88, "image_quality": "good"},
    ])
    frame = sharp_frame()
    result = SnapshotRecognizer(service).analyze(frame, "snap-1")
    assert result.status == "RESULT"
    assert result.category == "inorganic"
    assert result.bin_recommendation == "image_right"
    assert service.images[0].shape == frame.shape
    assert service.images[1].shape[0] < frame.shape[0]
    assert service.images[1].shape[1] < frame.shape[1]
    assert "chai nhựa" not in service.prompts[1]


def test_multiple_objects_waits_for_touch_selection():
    service = FakeVision([{
        "objects": [
            {"bbox": [0.1, 0.2, 0.3, 0.5], "confidence": 0.8},
            {"bbox": [0.6, 0.2, 0.9, 0.6], "confidence": 0.9},
        ], "image_quality": "good",
    }])
    result = SnapshotRecognizer(service).analyze(sharp_frame(), "snap-2")
    assert result.status == "MULTIPLE"
    assert len(result.candidates) == 2
    assert len(service.images) == 1


def test_empty_or_invalid_box_is_uncertain_without_fallback():
    for objects in ([], [{"bbox": [0.8, 0.2, 0.1, 0.5], "confidence": 0.99}]):
        service = FakeVision([{"objects": objects, "image_quality": "good"}])
        result = SnapshotRecognizer(service).analyze(sharp_frame(), "snap-empty")
        assert result.status == "UNCERTAIN"
        assert not result.waste_name


def test_verification_rejects_hand_or_low_confidence():
    candidate = SnapshotCandidate((0.2, 0.2, 0.8, 0.8), 0.9)
    for reply in (
        {"object_present": False, "confidence": 0.9, "image_quality": "good"},
        {"object_present": True, "waste_name_vi": "vật lạ", "material_family": "other", "category": "unknown", "confidence": 0.3, "image_quality": "good"},
    ):
        service = FakeVision([reply])
        result = SnapshotRecognizer(service).verify(sharp_frame(), candidate, "snap-3")
        assert result.status == "UNCERTAIN"


def test_phone_is_named_and_routed_as_inorganic_not_rejected_as_non_waste():
    service = FakeVision([{
        "object_present": True,
        "waste_name_vi": "điện thoại thông minh",
        "material_family": "electronics",
        "category": "inorganic",
        "confidence": 0.93,
        "image_quality": "good",
    }])
    result = SnapshotRecognizer(service).verify(
        sharp_frame(), SnapshotCandidate((0.1, 0.1, 0.9, 0.9), 0.95), "phone"
    )
    assert result.status == "RESULT"
    assert result.category == "inorganic"
    assert result.bin_recommendation == "image_right"


def test_network_failure_is_explicit_error():
    result = SnapshotRecognizer(FakeVision([RuntimeError("429 quota")])).analyze(
        sharp_frame(), "snap-4"
    )
    assert result.status == "ERROR"
    assert "giới hạn" in result.reason.lower()


def test_fallback_rate_limit_names_groq_not_gemini():
    primary = FakeVision([RuntimeError("timeout")])
    primary.provider = "gemini"
    fallback = FakeVision([RuntimeError("429 Too Many Requests")])
    fallback.provider = "groq"
    router = SnapshotCloudRouter(primary, fallback, open_seconds=60)
    result = SnapshotRecognizer(router).analyze(sharp_frame(), "snap-rate")
    assert result.status == "ERROR"
    assert "groq" in result.reason.lower()
    assert "gemini hết quota" not in result.reason.lower()


def test_cloud_router_opens_circuit_and_uses_independent_provider():
    primary = FakeVision([RuntimeError("timeout")])
    primary.provider = "gemini"
    fallback = FakeVision([{"ok": 1}, {"ok": 2}])
    fallback.provider = "groq"
    router = SnapshotCloudRouter(primary, fallback, open_seconds=60)
    image = np.zeros((8, 8, 3), np.uint8)
    assert router._request_json("x", [image], temperature=0, max_tokens=5)["ok"] == 1
    assert router._request_json("x", [image], temperature=0, max_tokens=5)["ok"] == 2
    assert len(primary.images) == 1
    assert router.last_provider == "groq"


def _fake_burst(frame):
    return SimpleNamespace(
        packet=SimpleNamespace(frame=frame),
        accepted=True,
        quality=0.88,
        temporal_uncertainty=0.02,
        aligned_frames=(frame.copy(), frame.copy(), frame.copy()),
        view_weights=(0.34, 0.33, 0.33),
        diagnostics=lambda: {"algorithm": "test-burst"},
    )


def test_multiview_log_odds_accepts_consistent_views():
    frame = sharp_frame()
    service = FakeVision([
        {"objects": [{"bbox": [0.2, 0.2, 0.8, 0.8], "confidence": 0.96}]},
        {"views": [
            {"index": 0, "object_present": True, "waste_name_vi": "chai nhựa",
             "material_family": "plastic", "category": "inorganic",
             "confidence": 0.94, "image_quality": "good"},
            {"index": 1, "object_present": True, "waste_name_vi": "chai nhựa",
             "material_family": "plastic", "category": "inorganic",
             "confidence": 0.91, "image_quality": "good"},
            {"index": 2, "object_present": True, "waste_name_vi": "chai nhựa",
             "material_family": "plastic", "category": "inorganic",
             "confidence": 0.90, "image_quality": "good"},
        ]},
    ])
    result = SnapshotRecognizer(service).analyze_burst(_fake_burst(frame), "burst-ok")
    assert result.status == "RESULT"
    assert result.category == "inorganic"
    assert result.view_consensus == 1.0
    assert result.decision_entropy < 0.76
    assert result.burst_diagnostics["algorithm"] == "test-burst"


def test_temporal_verifier_keeps_clear_low_texture_object():
    # A smooth transparent bottle has little Laplacian energy even when its
    # silhouette is perfectly usable.  The old absolute >=14 gate rejected it
    # before cloud verification.
    frame = np.full((480, 640, 3), 128, dtype=np.uint8)
    cv2.rectangle(frame, (190, 60), (450, 430), (132, 132, 132), 2)
    assert _blur_score(frame[60:430, 190:450]) < 14.0
    service = FakeVision([
        {"objects": [{"bbox": [0.28, 0.10, 0.72, 0.92], "confidence": 0.96}]},
        {"views": [
            {"index": index, "object_present": True, "waste_name_vi": "chai nhựa",
             "material_family": "plastic", "category": "inorganic",
             "confidence": 0.90, "image_quality": "good"}
            for index in range(3)
        ]},
    ])
    result = SnapshotRecognizer(service).analyze_burst(_fake_burst(frame), "smooth-pet")
    assert result.status == "RESULT"
    assert result.waste_name == "chai nhựa"
    assert result.category == "inorganic"


def test_selected_temporal_weights_are_renormalized():
    frame = sharp_frame()
    burst = _fake_burst(frame)
    # Mimic five-frame fusion weights while exposing three selected frames.
    burst.view_weights = (0.20, 0.20, 0.20)
    service = FakeVision([
        {"objects": [{"bbox": [0.2, 0.2, 0.8, 0.8], "confidence": 0.95}]},
        {"views": [
            {"index": index, "object_present": True, "waste_name_vi": "hộp giấy",
             "material_family": "cardboard", "category": "inorganic",
             "confidence": 0.90, "image_quality": "good"}
            for index in range(3)
        ]},
    ])
    result = SnapshotRecognizer(service).analyze_burst(burst, "normalized-weights")
    assert result.status == "RESULT"
    assert result.confidence > 0.85


def test_multiview_conflict_is_selectively_rejected():
    frame = sharp_frame()
    service = FakeVision([
        {"objects": [{"bbox": [0.2, 0.2, 0.8, 0.8], "confidence": 0.95}]},
        {"views": [
            {"index": 0, "object_present": True, "waste_name_vi": "vỏ chuối",
             "material_family": "food", "category": "organic",
             "confidence": 0.95, "image_quality": "good"},
            {"index": 1, "object_present": True, "waste_name_vi": "túi nhựa",
             "material_family": "plastic", "category": "inorganic",
             "confidence": 0.95, "image_quality": "good"},
            {"index": 2, "object_present": True, "waste_name_vi": "vỏ chuối",
             "material_family": "food", "category": "organic",
             "confidence": 0.55, "image_quality": "good"},
        ]},
    ])
    result = SnapshotRecognizer(service).analyze_burst(_fake_burst(frame), "burst-x")
    assert result.status == "UNCERTAIN"
    assert "mâu thuẫn" in result.reason.lower()
    assert result.decision_entropy > 0.0
