"""Observational drift and inter-layer disagreement summaries."""

from __future__ import annotations

from collections import defaultdict
from datetime import datetime
from math import isfinite
from typing import Any, Iterable


VERDICTS = ("ORIGINAL", "FAKE", "REVIEW")


def _number(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    result = float(value)
    return result if isfinite(result) else None


def _mean(values: list[float]) -> float | None:
    return sum(values) / len(values) if values else None


def _percentile(values: list[float], percentile: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    position = (len(ordered) - 1) * percentile
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    weight = position - lower
    return ordered[lower] * (1 - weight) + ordered[upper] * weight


def summarize_inferences(events: Iterable[dict[str, Any]]) -> dict[str, Any]:
    runs = [event for event in events if event.get("event_type") == "inference"]
    verdicts = {verdict: 0 for verdict in VERDICTS}
    latencies: list[float] = []
    confidences: list[float] = []
    scores: dict[str, list[float]] = defaultdict(list)
    disagreement_count = 0
    review_pressure_count = 0
    disagreement_or_review_count = 0
    daily: dict[str, list[dict[str, Any]]] = defaultdict(list)

    for run in runs:
        verdict = run.get("verdict")
        if isinstance(verdict, str) and verdict in verdicts:
            verdicts[verdict] += 1
        latency = _number(run.get("latency_ms"))
        confidence = _number(run.get("confidence"))
        if latency is not None:
            latencies.append(latency)
        if confidence is not None:
            confidences.append(confidence)
        layer_scores = run.get("layer_scores")
        if isinstance(layer_scores, dict):
            for name, value in layer_scores.items():
                score = _number(value)
                if score is not None:
                    scores[name].append(score)

        decisions = run.get("layer_decisions")
        valid_decisions = {
            decision
            for decision in decisions.values()
            if decision in VERDICTS
        } if isinstance(decisions, dict) else set()
        conflict = len(valid_decisions.intersection({"ORIGINAL", "FAKE"})) > 1
        review_pressure = verdict == "REVIEW" or "REVIEW" in valid_decisions
        disagreement_count += int(conflict)
        review_pressure_count += int(review_pressure)
        disagreement_or_review_count += int(conflict or review_pressure)

        try:
            day = datetime.fromisoformat(str(run.get("timestamp"))).date().isoformat()
        except (TypeError, ValueError):
            day = "unknown"
        daily[day].append(run)

    daily_summary = []
    for day, day_runs in sorted(daily.items()):
        day_verdicts = {
            verdict: sum(run.get("verdict") == verdict for run in day_runs)
            for verdict in VERDICTS
        }
        day_latencies = [
            value for run in day_runs
            if (value := _number(run.get("latency_ms"))) is not None
        ]
        day_confidences = [
            value for run in day_runs
            if (value := _number(run.get("confidence"))) is not None
        ]
        day_scores: dict[str, list[float]] = defaultdict(list)
        for run in day_runs:
            layer_scores = run.get("layer_scores")
            if isinstance(layer_scores, dict):
                for name, value in layer_scores.items():
                    score = _number(value)
                    if score is not None:
                        day_scores[name].append(score)
        daily_summary.append(
            {
                "date": day,
                "count": len(day_runs),
                "verdicts": day_verdicts,
                "average_latency_ms": _mean(day_latencies),
                "average_confidence": _mean(day_confidences),
                "average_layer_scores": {
                    name: _mean(values) for name, values in sorted(day_scores.items())
                },
            }
        )

    return {
        "inference_count": len(runs),
        "verdict_distribution": verdicts,
        "average_latency_ms": _mean(latencies),
        "p95_latency_ms": _percentile(latencies, 0.95),
        "average_confidence": _mean(confidences),
        "average_layer_scores": {
            name: _mean(values) for name, values in sorted(scores.items())
        },
        "inter_layer_conflict_count": disagreement_count,
        "inter_layer_conflict_rate": disagreement_count / len(runs) if runs else None,
        "review_pressure_count": review_pressure_count,
        "review_pressure_rate": review_pressure_count / len(runs) if runs else None,
        "inter_layer_disagreement_count": disagreement_or_review_count,
        "inter_layer_disagreement_rate": (
            disagreement_or_review_count / len(runs) if runs else None
        ),
        "daily": daily_summary,
    }
