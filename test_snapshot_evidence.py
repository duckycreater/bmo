import json
import numpy as np

from camera import FramePacket
from snapshot_evidence import SnapshotEvidenceStore
from snapshot_recognition import SnapshotResult


def packet():
    return FramePacket(
        frame=np.full((120, 160, 3), 127, np.uint8), sensor_timestamp_ns=123,
        exposure_us=4000, gain=1.5, lens_position=2.0, monotonic_time=3.0,
    )


def test_evidence_saves_original_crop_manifest_without_score(tmp_path):
    store = SnapshotEvidenceStore(str(tmp_path), max_gb=0.1)
    result = SnapshotResult(
        snapshot_id="sample-1", status="RESULT", waste_name="chai nhựa",
        category="inorganic", bbox=(0.2, 0.2, 0.8, 0.8),
        bin_recommendation="image_right", confidence=0.8,
    )
    session = store.save(packet(), result, {"student_name": "An", "class_name": "8A3"})
    assert (session / "original.jpg").exists()
    assert (session / "crop.jpg").exists()
    data = json.loads((session / "result.json").read_text(encoding="utf-8"))
    assert data["score_delta"] == 0
    assert data["business_event_created"] is False
    assert data["identity_at_capture"]["class_name"] == "8A3"


def test_prune_preserves_marked_research_session(tmp_path):
    store = SnapshotEvidenceStore(str(tmp_path), max_gb=0.00001)
    store.max_bytes = 1
    kept = tmp_path / "kept"
    kept.mkdir()
    (kept / ".keep").write_text("1")
    (kept / "large.bin").write_bytes(b"x" * 100)
    old = tmp_path / "old"
    old.mkdir()
    (old / "large.bin").write_bytes(b"x" * 100)
    store.prune()
    assert kept.exists()
    assert not old.exists()
