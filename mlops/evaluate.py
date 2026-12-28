"""Run a real, offline evaluation against labeled credential images."""

from __future__ import annotations

import argparse
import csv
import json
from datetime import datetime, timezone
from pathlib import Path
import time
from typing import Iterable

from PIL import Image
from sklearn.metrics import accuracy_score, precision_recall_fscore_support

from forensic_engine import (
    ForensicEngine,
    SUPPORTED_IMAGE_SUFFIXES,
)
from mlops.logger import AuditLogger


LABEL_ALIASES = {
    "0": "ORIGINAL",
    "authentic": "ORIGINAL",
    "original": "ORIGINAL",
    "real": "ORIGINAL",
    "au": "ORIGINAL",
    "1": "FAKE",
    "tampered": "FAKE",
    "fake": "FAKE",
    "spoof": "FAKE",
    "tp": "FAKE",
}


def normalize_label(value: object) -> str | None:
    if isinstance(value, bool):
        return "FAKE" if value else "ORIGINAL"
    text = str(value).strip().lower()
    return LABEL_ALIASES.get(text)


def resolve_image_path(dataset: Path, value: str) -> Path:
    path = Path(value)
    if not path.is_absolute():
        path = dataset / path
    return path


def load_manifest(dataset: Path, manifest: Path) -> list[tuple[Path, str]]:
    manifest = manifest.resolve()
    base = manifest.parent if manifest.is_file() else dataset
    suffix = manifest.suffix.lower()
    rows: list[tuple[Path, str]] = []

    if suffix == ".csv":
        with manifest.open("r", newline="", encoding="utf-8-sig") as handle:
            reader = csv.DictReader(handle)
            if reader.fieldnames is None:
                raise ValueError("Label CSV has no header.")
            path_keys = [key for key in ("path", "image", "filename", "file") if key in reader.fieldnames]
            label_keys = [key for key in ("label", "ground_truth", "y_true", "actual") if key in reader.fieldnames]
            if not path_keys or not label_keys:
                raise ValueError("Label CSV requires path/image/filename and label/ground_truth columns.")
            for row in reader:
                path = resolve_image_path(base, str(row[path_keys[0]]).strip())
                label = normalize_label(row[label_keys[0]])
                if label is not None:
                    rows.append((path, label))
    elif suffix in {".json", ".jsonl"}:
        entries: list[object]
        if suffix == ".jsonl":
            entries = [
                json.loads(line)
                for line in manifest.read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
        else:
            payload = json.loads(manifest.read_text(encoding="utf-8"))
            entries = payload if isinstance(payload, list) else payload.get("samples", [])
        for entry in entries:
            if not isinstance(entry, dict):
                continue
            path_value = next(
                (entry[key] for key in ("path", "image", "filename", "file") if key in entry),
                None,
            )
            label_value = next(
                (entry[key] for key in ("label", "ground_truth", "y_true", "actual") if key in entry),
                None,
            )
            label = normalize_label(label_value)
            if path_value is not None and label is not None:
                rows.append((resolve_image_path(base, str(path_value)), label))
    else:
        raise ValueError("Labels manifest must be CSV, JSON, or JSONL.")
    return [(path.resolve(), label) for path, label in rows if path.is_file()]


def infer_folder_labels(dataset: Path) -> list[tuple[Path, str]]:
    rows: list[tuple[Path, str]] = []
    for path in sorted(dataset.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in SUPPORTED_IMAGE_SUFFIXES:
            continue
        relative = path.resolve().relative_to(dataset.resolve()).parts
        folder_names = {part.lower() for part in relative[:-1]}
        label = None
        for name in folder_names:
            label = LABEL_ALIASES.get(name)
            if label:
                break
        if label:
            rows.append((path.resolve(), label))
    return rows


def per_class_metrics(y_true: list[str], y_pred: list[str]) -> dict[str, object]:
    classes = ["ORIGINAL", "FAKE", "REVIEW"]
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true,
        y_pred,
        labels=classes,
        average=None,
        zero_division=0,
    )
    values = {
        name: {"precision": float(p), "recall": float(r), "f1": float(f)}
        for name, p, r, f in zip(classes, precision, recall, f1)
    }

    confusion = {
        actual: {
            predicted: sum(t == actual and p == predicted for t, p in zip(y_true, y_pred))
            for predicted in classes
        }
        for actual in classes
    }
    tp = sum(t == "FAKE" and p == "FAKE" for t, p in zip(y_true, y_pred))
    fp = sum(t != "FAKE" and p == "FAKE" for t, p in zip(y_true, y_pred))
    fn = sum(t == "FAKE" and p != "FAKE" for t, p in zip(y_true, y_pred))
    tn = sum(t != "FAKE" and p != "FAKE" for t, p in zip(y_true, y_pred))
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision_recall_f1": values,
        "fake_precision": values["FAKE"]["precision"],
        "fake_recall": values["FAKE"]["recall"],
        "fake_f1": values["FAKE"]["f1"],
        "confusion_matrix": confusion,
        "fake_confusion": {"TP": tp, "FP": fp, "FN": fn, "TN": tn},
        "sample_count": len(y_true),
    }


def build_gates(
    metrics: dict[str, object] | None,
    args: argparse.Namespace,
) -> dict[str, object]:
    requirements: dict[str, float] = {}
    if args.min_accuracy is not None:
        requirements["accuracy"] = args.min_accuracy
    if args.min_precision is not None:
        requirements["fake_precision"] = args.min_precision
    if args.min_recall is not None:
        requirements["fake_recall"] = args.min_recall
    if args.min_f1 is not None:
        requirements["fake_f1"] = args.min_f1
    if not requirements:
        return {"status": "not_configured", "requirements": {}, "results": {}}
    if metrics is None:
        return {"status": "pending", "requirements": requirements, "results": {}}
    results = {}
    passed = True
    for name, minimum in requirements.items():
        actual = float(metrics[name])
        result_passed = actual >= minimum
        results[name] = {"minimum": minimum, "actual": actual, "passed": result_passed}
        passed = passed and result_passed
    return {"status": "passed" if passed else "failed", "requirements": requirements, "results": results}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", "--data", type=Path, help="Folder containing labeled subfolders or unlabeled images.")
    parser.add_argument("--labels", type=Path, help="CSV, JSON, or JSONL ground-truth manifest.")
    parser.add_argument("--output", type=Path, default=Path(__file__).with_name("logs"))
    parser.add_argument("--admission-year", type=int, default=2019)
    parser.add_argument("--graduation-year", type=int, default=2023)
    parser.add_argument("--cgpa", type=float, default=8.0)
    parser.add_argument("--min-accuracy", type=float)
    parser.add_argument("--min-precision", type=float)
    parser.add_argument("--min-recall", type=float)
    parser.add_argument("--min-f1", type=float)
    args = parser.parse_args()

    dataset = args.dataset.resolve() if args.dataset else None
    rows: list[tuple[Path, str]] = []
    if args.labels:
        if dataset is None:
            dataset = args.labels.parent.resolve()
        rows = load_manifest(dataset, args.labels.resolve())
    elif dataset and dataset.is_dir():
        rows = infer_folder_labels(dataset)

    engine = ForensicEngine()
    y_true: list[str] = []
    y_pred: list[str] = []
    latencies: list[float] = []

    for path, actual in rows:
        try:
            with Image.open(path) as image:
                started = time.perf_counter()
                result = engine.analyze(
                    image,
                    args.admission_year,
                    args.graduation_year,
                    args.cgpa,
                )
                latencies.append((time.perf_counter() - started) * 1000.0)
            predicted = str(result.get("verdict", "REVIEW")).upper()
            if predicted not in {"ORIGINAL", "FAKE", "REVIEW"}:
                predicted = "REVIEW"
            y_true.append(actual)
            y_pred.append(predicted)
        except (OSError, RuntimeError, ValueError, TypeError) as exc:
            print(f"Skipped {path}: {exc}")

    timestamp = datetime.now(timezone.utc).isoformat()
    status = "computed" if y_true else "uncomputed"
    metrics: dict[str, object] | None = None
    if y_true:
        metrics = per_class_metrics(y_true, y_pred)
        metrics["average_latency_ms"] = (
            sum(latencies) / len(latencies) if latencies else None
        )
        metrics["evaluated_count"] = len(y_true)
        metrics["skipped_count"] = len(rows) - len(y_true)

    thresholds = {
        "cnn_decision_threshold": engine.cnn_threshold,
        "siamese_decision_threshold": engine.siamese_threshold,
        "record_detector": "decision_function<0 is anomalous",
    }
    gates = build_gates(metrics, args)
    dataset_notes = (
        f"Dataset: {dataset}. "
        + (
            f"{len(y_true)} labeled image(s) produced actual predictions."
            if y_true
            else "No labeled test dataset or ground-truth labels were available; metrics are uncomputed."
        )
    )
    event = {
        "event_type": "experiment",
        "timestamp": timestamp,
        "name": "offline-credential-evaluation",
        "metrics_status": status,
        "metrics": metrics or {},
        "thresholds": thresholds,
        "gates": gates,
        "parameters": {
            "dataset": str(dataset) if dataset else None,
            "labels": str(args.labels.resolve()) if args.labels else None,
            "admission_year": args.admission_year,
            "graduation_year": args.graduation_year,
            "cgpa": args.cgpa,
        },
        "dataset_notes": dataset_notes,
        "source_notes": "Offline runner used actual ForensicEngine predictions and supplied/inferred ground truth.",
    }

    args.output.mkdir(parents=True, exist_ok=True)
    latest_path = args.output / "latest_evaluation.json"
    latest_path.write_text(json.dumps(event, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    run_path = args.output / f"evaluation-{timestamp.replace(':', '-').replace('.', '-')}.json"
    run_path.write_text(json.dumps(event, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    runs_path = args.output / "evaluation_runs.jsonl"
    with runs_path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(event, ensure_ascii=False) + "\n")

    logger_result = AuditLogger(args.output).log_experiment(
        name=event["name"],
        metrics={"metrics_status": status, **(metrics or {})},
        parameters=event["parameters"],
        thresholds=thresholds,
        dataset_notes=dataset_notes,
        source_notes=event["source_notes"] + f" Gate status: {gates['status']}.",
        timestamp=timestamp,
    )

    print(json.dumps({
        "metrics_status": status,
        "metrics": metrics,
        "thresholds": thresholds,
        "gates": gates,
        "dataset_notes": dataset_notes,
        "logged": logger_result["success"],
    }, indent=2))
    return 0 if logger_result["success"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
