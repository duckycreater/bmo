from benchmark_snapshot import iou, name_matches, summarize


def test_iou_and_vietnamese_name_matching():
    assert iou((0, 0, 1, 1), (0.5, 0.5, 1, 1)) == 0.25
    assert name_matches("Chai nhựa trong", ["chai nhựa"])


def test_benchmark_claim_requires_exact_held_out_protocol():
    incomplete = summarize([{"kind": "positive", "correct": True, "latency_ms": 10}])
    assert not incomplete["target_verified"]
    positives = [{"kind": "positive", "correct": index < 91, "latency_ms": 10} for index in range(100)]
    negatives = [{"kind": "negative", "false_positive": index == 0, "latency_ms": 10} for index in range(30)]
    complete = summarize(positives + negatives)
    assert complete["protocol_complete"]
    assert complete["target_verified"]
    assert complete["accuracy"] == 0.91
