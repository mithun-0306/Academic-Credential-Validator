"""Local artifact and verification-component registry."""

from __future__ import annotations

from datetime import datetime, timezone
from functools import lru_cache
import hashlib
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _file_metadata(path: Path) -> dict[str, Any]:
    stat = path.stat()
    return {
        "size_bytes": stat.st_size,
        "mtime_utc": datetime.fromtimestamp(
            stat.st_mtime, timezone.utc
        ).isoformat(),
        "sha256": _cached_file_hash(str(path.resolve()), stat.st_size, stat.st_mtime_ns),
    }


@lru_cache(maxsize=64)
def _cached_file_hash(path: str, size: int, mtime_ns: int) -> str:
    del size, mtime_ns
    digest = hashlib.sha256()
    with Path(path).open("rb") as artifact:
        for chunk in iter(lambda: artifact.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _artifact_metadata(path: Path | None) -> dict[str, Any]:
    if path is None or not path.exists():
        return {
            "artifact_path": str(path.resolve()) if path is not None else None,
            "size_bytes": None,
            "mtime_utc": None,
            "sha256": None,
        }
    if path.is_file():
        try:
            return {"artifact_path": str(path.resolve()), **_file_metadata(path)}
        except OSError as exc:
            stat = path.stat()
            return {
                "artifact_path": str(path.resolve()),
                "size_bytes": stat.st_size,
                "mtime_utc": datetime.fromtimestamp(
                    stat.st_mtime, timezone.utc
                ).isoformat(),
                "sha256": None,
                "artifact_error": str(exc),
            }

    files = sorted(item for item in path.rglob("*") if item.is_file())
    digest = hashlib.sha256()
    total_size = 0
    hashed_files = 0
    latest_mtime = path.stat().st_mtime
    for item in files:
        try:
            metadata = _file_metadata(item)
        except OSError:
            continue
        total_size += metadata["size_bytes"]
        hashed_files += 1
        latest_mtime = max(latest_mtime, item.stat().st_mtime)
        digest.update(item.relative_to(path).as_posix().encode("utf-8"))
        digest.update(metadata["sha256"].encode("ascii"))
    return {
        "artifact_path": str(path.resolve()),
        "size_bytes": total_size,
        "mtime_utc": datetime.fromtimestamp(
            latest_mtime, timezone.utc
        ).isoformat(),
        "sha256": digest.hexdigest() if hashed_files else None,
    }


def _record(
    component_id: str,
    layer: str,
    artifact_path: Path | None,
    state: str,
    detail: str,
    fallback: str | None = None,
) -> dict[str, Any]:
    metadata = _artifact_metadata(artifact_path)
    digest = metadata["sha256"]
    return {
        "component_id": component_id,
        "layer": layer,
        "version_id": f"sha256:{digest[:12]}" if digest else "unversioned",
        **metadata,
        "state": state,
        "detail": detail,
        "fallback": fallback,
    }


def build_component_registry(engine: Any) -> list[dict[str, Any]]:
    """Describe configured verification layers and their current runtime state."""
    cnn_path = Path(
        getattr(engine, "model_path", PROJECT_ROOT / "cnn_casia_model.pth")
    )
    siamese_path = Path(
        getattr(engine, "siamese_model_path", PROJECT_ROOT / "siamese_model.pth")
    )
    anchor_path = Path(
        getattr(engine, "anchor_dir", PROJECT_ROOT / "reference_anchors")
    )
    reference_path = Path(
        getattr(
            engine,
            "reference_model_path",
            PROJECT_ROOT / "demo_reference_model.json",
        )
    )

    cnn_error = getattr(engine, "cnn_error", None)
    siamese_error = getattr(engine, "siamese_error", None)
    anchor_error = getattr(engine, "anchor_error", None)
    reference_error = getattr(engine, "demo_reference_error", None)
    cnn_loaded = getattr(engine, "cnn_model", None) is not None
    siamese_loaded = (
        getattr(engine, "siamese_model", None) is not None
        and not siamese_error
    )
    reference_loaded = bool(getattr(engine, "demo_reference_labels", {}))
    anchors = getattr(engine, "anchor_paths", [])
    baseline_path = PROJECT_ROOT / "academic_records_baseline.csv"

    records = [
        _record(
            "tampering-cnn",
            "Tampering CNN / heatmap",
            cnn_path,
            "loaded"
            if cnn_loaded
            else "quarantined"
            if cnn_error and cnn_path.is_file()
            else "degraded",
            "CNN checkpoint is active."
            if cnn_loaded
            else cnn_error or "CNN checkpoint is unavailable; ELA fallback is used.",
            None
            if cnn_loaded
            else (
                "ELA indicator is uncalibrated; the CNN verdict is unavailable. "
                "The demo reference layer may still classify a sample."
            ),
        ),
        _record(
            "ela-fallback",
            "ELA fallback",
            None,
            "loaded",
            "Built-in fallback is available; its indicator is uncalibrated.",
        ),
        _record(
            "siamese-seal-signature",
            "Siamese seal/signature",
            siamese_path,
            "loaded"
            if siamese_loaded
            else "quarantined"
            if (siamese_error or anchor_error) and siamese_path.is_file()
            else "degraded",
            "Siamese checkpoint and reference anchors are active."
            if siamese_loaded
            else siamese_error or "Siamese verification is unavailable.",
            None if siamese_loaded else "Continue without the Siamese score.",
        ),
        _record(
            "reference-anchors",
            "Seal/signature reference anchors",
            anchor_path,
            "quarantined"
            if anchor_error and not anchors
            else "degraded"
            if not anchors or anchor_error
            else "loaded",
            (
                f"{len(anchors)} usable anchor image(s) discovered. {anchor_error}"
                if anchor_error
                else f"{len(anchors)} anchor image(s) discovered."
                if anchors
                else "No reference anchor images were discovered."
            ),
            "Continue with the usable anchors."
            if anchors
            else "Siamese layer remains unavailable.",
        ),
        _record(
            "record-anomaly",
            "Isolation Forest / record anomaly",
            baseline_path if baseline_path.is_file() else None,
            "loaded" if baseline_path.is_file() else "degraded",
            "Record detector is available; runtime baseline is fitted lazily. "
            + (
                " Uses academic_records_baseline.csv."
                if baseline_path.is_file()
                else " Uses the engine's built-in fallback baseline; no persisted model artifact is configured."
            ),
            None
            if baseline_path.is_file()
            else "Built-in baseline only; validate and provide an institution-specific baseline.",
        ),
        _record(
            "demo-reference",
            "Demo nearest-reference classifier",
            reference_path,
            "loaded"
            if reference_loaded
            else "quarantined"
            if reference_error and reference_path.is_file()
            else "degraded",
            f"{len(getattr(engine, 'demo_reference_labels', {}))} reference sample(s) loaded."
            if reference_loaded
            else reference_error or "No demo reference samples are active.",
            None if reference_loaded else "Use forensic layers and manual review.",
        ),
    ]
    return records
