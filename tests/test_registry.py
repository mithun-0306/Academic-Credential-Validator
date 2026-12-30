from pathlib import Path
from types import SimpleNamespace
import tempfile

from mlops.registry import build_component_registry


def test_registry_identifies_broken_artifact_and_sha256():
    with tempfile.TemporaryDirectory() as temp_dir:
        root = Path(temp_dir)
        broken = root / "broken.pth"
        broken.write_bytes(b"not-a-checkpoint")
        engine = SimpleNamespace(
            model_path=broken,
            siamese_model_path=root / "missing-siamese.pth",
            anchor_dir=root / "missing-anchors",
            reference_model_path=root / "missing-reference.json",
            cnn_model=None,
            cnn_error="invalid checkpoint",
            siamese_model=None,
            siamese_error="missing checkpoint",
            anchor_error="missing anchors",
            demo_reference_labels={},
            demo_reference_error="missing reference",
            anchor_paths=[],
        )

        registry = build_component_registry(engine)
        cnn = next(item for item in registry if item["component_id"] == "tampering-cnn")

        assert cnn["state"] == "quarantined"
        assert cnn["sha256"]
