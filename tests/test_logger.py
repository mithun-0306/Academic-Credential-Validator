from pathlib import Path
import tempfile

from mlops.logger import AuditLogger, read_recent_events


def test_experiment_and_inference_are_written_to_audit():
    with tempfile.TemporaryDirectory() as temp_dir:
        logger = AuditLogger(Path(temp_dir))
        experiment = logger.log_experiment(
            name="pytest-check",
            metrics={"accuracy": 0.9},
            parameters={"threshold": 0.5},
            timestamp="2026-01-01T00:00:00+00:00",
        )
        inference = logger.log_inference(
            input_filename="sample.png",
            input_type=".png",
            input_sha256="abc",
            verdict="REVIEW",
            confidence=0.5,
            margin=0.1,
            layer_scores={"cnn": 0.6},
            layer_decisions={"cnn": "FAKE"},
            latency_ms=12.0,
            components=[],
            timestamp="2026-01-01T00:00:01+00:00",
        )

        events, malformed = read_recent_events(Path(temp_dir))
        assert experiment["success"] is True
        assert inference["success"] is True
        assert malformed == 0
        assert [event["event_type"] for event in events] == ["experiment", "inference"]
        assert logger.csv_path.is_file()
