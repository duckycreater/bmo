from event_store import EventStore


def _event():
    return {
        "event_key": "event-00000001",
        "occurred_at": "2026-10-31T08:00:00Z",
        "student_name": "HOANG SON",
        "class_name": "8A3",
        "waste_name": "chai nhua",
        "waste_category": "inorganic",
        "actual_side": "inorganic",
        "expected_side": "inorganic",
        "is_correct": True,
        "score_delta": 10,
        "confidence": 0.9,
        "source": "bmo-v2",
        "device_id": "pi5",
        "metadata": {},
    }


def test_event_and_outbox_are_atomic_and_idempotent(tmp_path):
    store = EventStore(str(tmp_path / "events.db"))
    payload = {"event_id": "event-00000001"}
    assert store.save_final_and_enqueue(_event(), payload) is True
    assert store.save_final_and_enqueue(_event(), payload) is False
    pending = store.pending_outbox()
    assert len(pending) == 1
    assert pending[0]["payload"] == payload
    store.mark_outbox_synced("event-00000001", {"points_applied": 10})
    assert store.pending_outbox() == []
    assert store.total_score("HOANG SON", "8A3") == 10
    store.close()


def test_retry_is_bounded_and_permanent_errors_stop(tmp_path):
    store = EventStore(str(tmp_path / "events.db"))
    store.save_final_and_enqueue(_event(), {"event_id": "event-00000001"})
    store.mark_outbox_failed("event-00000001", "offline")
    assert store.pending_outbox(now=10**12)[0]["attempts"] == 1
    store.mark_outbox_failed("event-00000001", "unauthorized", permanent=True)
    assert store.pending_outbox(now=10**12) == []
    store.close()
