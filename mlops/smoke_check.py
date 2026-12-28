"""Verify local MLOps telemetry and, by default, the engine's no-weight fallback."""

from __future__ import annotations

import argparse
from pathlib import Path
import tempfile
from types import SimpleNamespace
from unittest.mock import patch

from mlops.logger import AuditLogger, read_recent_events
from mlops.monitor import summarize_inferences
from mlops.registry import build_component_registry


def _telemetry_smoke(root: Path) -> int:
    missing = root / "not-installed"
    quarantined_artifact = root / "bad-cnn-checkpoint.pth"
    quarantined_artifact.write_bytes(b"not-a-real-model")
    engine_stub = SimpleNamespace(
        model_path=quarantined_artifact,
        siamese_model_path=missing / "siamese.pth",
        anchor_dir=missing / "anchors",
        reference_model_path=missing / "reference.json",
        cnn_model=None,
        cnn_error="Artifact intentionally invalid for registry smoke validation.",
        siamese_model=None,
        siamese_error="Weights intentionally omitted for smoke validation.",
        demo_reference_labels={},
        anchor_paths=[],
    )
    registry = build_component_registry(engine_stub)
    if not registry or any(
        item["state"] not in {"loaded", "degraded", "quarantined"}
        for item in registry
    ):
        raise RuntimeError("Component registry smoke validation failed.")
    cnn_record = next(
        item for item in registry if item["component_id"] == "tampering-cnn"
    )
    if cnn_record["state"] != "quarantined" or not cnn_record["sha256"]:
        raise RuntimeError("Registry did not hash and quarantine a broken artifact.")

    logger = AuditLogger(root / "logs")
    experiment_result = logger.log_experiment(
        name="smoke-telemetry-check",
        metrics=None,
        parameters={"mode": "smoke"},
        dataset_notes=None,
        source_notes="Synthetic smoke validation only; not an evaluation run.",
    )
    if not experiment_result["success"]:
        raise OSError("; ".join(experiment_result["errors"]))
    log_result = logger.log_inference(
        input_filename="synthetic-smoke-image.png",
        input_type=".png",
        input_sha256=None,
        verdict="REVIEW",
        confidence=None,
        margin=None,
        layer_scores={"cnn_tampering_score": None},
        layer_decisions={
            "tampering_cnn": "FAKE",
            "siamese_reference_match": "ORIGINAL",
        },
        latency_ms=None,
        components=registry,
    )
    if not log_result["success"]:
        raise OSError("; ".join(log_result["errors"]))
    if (
        not logger.csv_path.is_file()
        or len(logger.csv_path.read_text(encoding="utf-8").splitlines()) != 3
    ):
        raise RuntimeError("CSV audit smoke validation failed.")
    events, malformed = read_recent_events(root / "logs")
    summary = summarize_inferences(events)
    if malformed or len(events) != 2 or summary["inference_count"] != 1:
        raise RuntimeError("Local JSONL audit/monitor smoke validation failed.")
    if summary["average_latency_ms"] is not None:
        raise RuntimeError("Missing smoke latency should remain uncomputed.")
    if (
        summary["inter_layer_conflict_count"] != 1
        or summary["review_pressure_count"] != 1
        or summary["inter_layer_disagreement_count"] != 1
    ):
        raise RuntimeError("Inter-layer disagreement smoke validation failed.")
    return len(registry)


def _engine_smoke(root: Path) -> tuple[str, int]:
    try:
        import forensic_engine
        from PIL import Image
    except ImportError as exc:
        raise RuntimeError(
            "Full smoke check requires project dependencies; install requirements.txt."
        ) from exc

    missing = root / "not-installed"
    with (
        patch.object(forensic_engine, "SIAMESE_MODEL_PATH", missing / "siamese.pth"),
        patch.object(forensic_engine, "ANCHOR_DIR", missing / "anchors"),
        patch.object(
            forensic_engine, "DEMO_REFERENCE_MODEL_PATH", missing / "reference.json"
        ),
    ):
        engine = forensic_engine.ForensicEngine(model_path=missing / "cnn.pth")
        image = Image.new("RGB", (96, 128), color=(238, 241, 247))
        result = engine.analyze(image, 2019, 2023, 8.0)
        if result.get("verdict") != "REVIEW":
            raise RuntimeError(
                "No-weight fallback did not preserve the REVIEW safety outcome."
            )
        registry = build_component_registry(engine)
        return result["verdict"], len(registry)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--telemetry-only",
        action="store_true",
        help="Skip importing the ML engine and validate standard-library telemetry only.",
    )
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix="credential-validator-smoke-") as directory:
        root = Path(directory)
        registry_count = _telemetry_smoke(root)
        if args.telemetry_only:
            print(
                "Telemetry smoke check passed: "
                f"{registry_count} registry components; no metrics fabricated."
            )
            return
        verdict, engine_registry_count = _engine_smoke(root)
        print(
            "Engine smoke check passed: "
            f"synthetic fallback verdict={verdict}; "
            f"{engine_registry_count} components registered; "
            "no evaluation metrics were generated."
        )


if __name__ == "__main__":
    main()
