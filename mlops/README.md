# Local MLOps telemetry

The registry, append-only audit logger, and monitor operate locally. Runtime
events are written to `mlops/logs/audit.jsonl` and `mlops/logs/audit.csv`;
these generated logs are git-ignored. Missing weights are shown as degraded
components, while present-but-unloadable artifacts are shown as quarantined.
The ELA fallback and record detector are reported separately from trained
artifacts.

Run the full no-weight fallback check from the repository root:

```powershell
python -m mlops.smoke_check
```

The smoke check uses a generated image in a temporary directory, does not
require CASIA2 or model checkpoints, and does not produce evaluation metrics.
The CI workflow uses `--telemetry-only` so it does not install or load the ML
runtime.

Start the Streamlit application from the repository root:

```powershell
python -m streamlit run app.py
```

To record a real evaluation from a training or evaluation script, call
`AuditLogger.log_experiment` after computing metrics on the actual evaluation
split. For example:

```python
from mlops import AuditLogger

AuditLogger().log_experiment(
    name="tampering-cnn-evaluation",
    metrics=measured_metrics,
    parameters=training_parameters,
    thresholds={"decision_threshold": measured_threshold},
    dataset_notes="Describe the actual held-out split and its provenance.",
    source_notes="Record the code revision or evaluation command.",
)
```

Pass only measured values and their source context. Leave unavailable values
out rather than filling them with estimates. The Streamlit telemetry panel
summarizes observed inference runs; it does not treat inference summaries as
model-quality evaluation.

## Real offline evaluation

Run the evaluator from the repository root:

```powershell
python -m mlops.evaluate --dataset C:\path\to\test-set
```

For an inferred CASIA-style folder layout, files under `Au`, `authentic`,
`original`, or `real` are labeled `ORIGINAL`; files under `Tp`, `tampered`,
`fake`, or `spoof` are labeled `FAKE`.

For an explicit manifest:

```powershell
python -m mlops.evaluate --dataset C:\path\to\test-set --labels C:\path\to\labels.csv
```

CSV manifests need `path` plus `label` (or `ground_truth`) columns. JSON/JSONL
manifests use `path`/`image` and `label`/`ground_truth` fields. The runner
records real engine verdicts and only reports metrics when at least one labeled
image is successfully evaluated. With no labels it writes an explicit
`uncomputed/pending` record instead of fabricated numbers.

Optional quality gates are supplied by minimum values:

```powershell
python -m mlops.evaluate --dataset C:\path\to\test-set --min-accuracy 0.80 --min-f1 0.75
```

Runs are written under `mlops/logs/`, including `latest_evaluation.json`,
`evaluation_runs.jsonl`, timestamped JSON runs, and the existing JSONL/CSV audit.
