"""Append-only local experiment and inference audit logging."""

from __future__ import annotations

from datetime import datetime, timezone
import csv
import json
from pathlib import Path
import threading
from typing import Any


DEFAULT_LOG_DIR = Path(__file__).with_name("logs")
_WRITE_LOCK = threading.Lock()


def _json_default(value: Any) -> Any:
    if hasattr(value, "item"):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    return str(value)


class AuditLogger:
    def __init__(self, log_dir: Path = DEFAULT_LOG_DIR) -> None:
        self.log_dir = Path(log_dir)
        self.jsonl_path = self.log_dir / "audit.jsonl"
        self.csv_path = self.log_dir / "audit.csv"

    def log_experiment(
        self,
        *,
        name: str,
        metrics: dict[str, Any] | None = None,
        parameters: dict[str, Any] | None = None,
        thresholds: dict[str, Any] | None = None,
        dataset_notes: str | None = None,
        source_notes: str | None = None,
        timestamp: str | None = None,
    ) -> dict[str, Any]:
        event = {
            "event_type": "experiment",
            "timestamp": timestamp or datetime.now(timezone.utc).isoformat(),
            "name": name,
            "metrics": metrics or {},
            "parameters": parameters or {},
            "thresholds": thresholds or {},
            "dataset_notes": dataset_notes,
            "source_notes": source_notes,
        }
        return self._append(event)

    def log_inference(
        self,
        *,
        input_filename: str | None,
        input_type: str | None,
        input_sha256: str | None,
        verdict: str,
        confidence: float | None,
        margin: float | None,
        layer_scores: dict[str, Any] | None,
        layer_decisions: dict[str, str] | None,
        latency_ms: float | None,
        components: list[dict[str, Any]] | None,
        timestamp: str | None = None,
    ) -> dict[str, Any]:
        component_versions = [
            {
                "component_id": component.get("component_id"),
                "version_id": component.get("version_id"),
                "state": component.get("state"),
            }
            for component in (components or [])
        ]
        event = {
            "event_type": "inference",
            "timestamp": timestamp or datetime.now(timezone.utc).isoformat(),
            "input_filename": input_filename,
            "input_type": input_type,
            "input_sha256": input_sha256,
            "verdict": verdict,
            "confidence": confidence,
            "margin": margin,
            "layer_scores": layer_scores or {},
            "layer_decisions": layer_decisions or {},
            "latency_ms": latency_ms,
            "components": component_versions,
        }
        return self._append(event)

    def _append(self, event: dict[str, Any]) -> dict[str, Any]:
        errors: list[str] = []
        written: list[str] = []
        try:
            serialized = json.dumps(
                event, ensure_ascii=False, default=_json_default, allow_nan=False
            )
        except (TypeError, ValueError) as exc:
            return {"success": False, "written": [], "errors": [str(exc)]}

        with _WRITE_LOCK:
            try:
                self.log_dir.mkdir(parents=True, exist_ok=True)
                with self.jsonl_path.open("a", encoding="utf-8") as handle:
                    handle.write(serialized + "\n")
                written.append(str(self.jsonl_path))
            except OSError as exc:
                errors.append(f"JSONL: {exc}")

            try:
                self.log_dir.mkdir(parents=True, exist_ok=True)
                needs_header = (
                    not self.csv_path.is_file()
                    or self.csv_path.stat().st_size == 0
                )
                with self.csv_path.open("a", newline="", encoding="utf-8") as handle:
                    writer = csv.DictWriter(
                        handle,
                        fieldnames=("timestamp", "event_type", "payload_json"),
                    )
                    if needs_header:
                        writer.writeheader()
                    writer.writerow(
                        {
                            "timestamp": event["timestamp"],
                            "event_type": event["event_type"],
                            "payload_json": serialized,
                        }
                    )
                written.append(str(self.csv_path))
            except OSError as exc:
                errors.append(f"CSV: {exc}")
        return {"success": not errors, "written": written, "errors": errors}


def read_recent_events(
    log_dir: Path = DEFAULT_LOG_DIR, limit: int = 100
) -> tuple[list[dict[str, Any]], int]:
    path = Path(log_dir) / "audit.jsonl"
    if not path.is_file():
        return [], 0
    events: list[dict[str, Any]] = []
    malformed = 0
    try:
        with path.open("r", encoding="utf-8") as handle:
            for line in handle:
                try:
                    event = json.loads(line)
                except json.JSONDecodeError:
                    malformed += 1
                    continue
                if isinstance(event, dict):
                    events.append(event)
                else:
                    malformed += 1
    except OSError:
        raise
    return (events[-limit:] if limit > 0 else []), malformed


def read_latest_evaluation(log_dir: Path = DEFAULT_LOG_DIR) -> dict[str, Any] | None:
    """Read the latest offline evaluation snapshot, if one exists."""
    path = Path(log_dir) / "latest_evaluation.json"
    if not path.is_file():
        return None
    try:
        with path.open("r", encoding="utf-8") as handle:
            event = json.load(handle)
        return event if isinstance(event, dict) else None
    except (OSError, json.JSONDecodeError):
        return None
