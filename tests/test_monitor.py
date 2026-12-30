from mlops.monitor import summarize_inferences


def test_monitor_summarizes_verdict_latency_and_disagreement():
    events = [{
        "event_type": "inference",
        "timestamp": "2026-01-01T00:00:00+00:00",
        "verdict": "REVIEW",
        "latency_ms": 10,
        "confidence": 0.4,
        "layer_scores": {"cnn": 0.7},
        "layer_decisions": {"cnn": "FAKE", "reference": "ORIGINAL"},
    }]

    summary = summarize_inferences(events)

    assert summary["inference_count"] == 1
    assert summary["verdict_distribution"]["REVIEW"] == 1
    assert summary["average_latency_ms"] == 10
    assert summary["inter_layer_conflict_count"] == 1
    assert summary["review_pressure_count"] == 1
