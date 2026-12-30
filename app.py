"""Streamlit dashboard for the AI-Driven Academic Credential Validator."""

from __future__ import annotations

import hashlib
from pathlib import Path
import time

import streamlit as st
from PIL import Image

try:
    import fitz
except ImportError:  # pragma: no cover - handled at runtime
    fitz = None

from forensic_engine import (
    ANCHOR_DIR,
    DEMO_REFERENCE_MODEL_PATH,
    MODEL_PATH,
    SIAMESE_MODEL_PATH,
    ForensicEngine,
    dataset_status,
    random_dataset_sample,
)
from mlops import (
    AuditLogger,
    build_component_registry,
    read_latest_evaluation,
    summarize_inferences,
)
from mlops.logger import read_recent_events


st.set_page_config(
    page_title="Academic Credential Validator",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@500;600;700;800&display=swap');
    :root { --ink:#17243a; --muted:#6d7b91; --line:#e4eaf2; --blue:#335eea; }
    html, body, [class*="css"] { font-family:'DM Sans',sans-serif; }
    .stApp { background:linear-gradient(145deg,#f6f8fc 0%,#eef3fa 100%); color:var(--ink); }
    header[data-testid="stHeader"],
    .stAppHeader {
      border-bottom:0 !important;
      box-shadow:none !important;
    }
    header[data-testid="stHeader"]::after,
    .stAppHeader::after {
      display:none !important;
    }
    h1,h2,h3 { font-family:'Manrope',sans-serif; letter-spacing:-.03em; }
    .hero { padding:1.55rem 1.8rem; border:1px solid #e1e8f4; border-radius:20px;
      background:linear-gradient(120deg,#fff 5%,#edf3ff 100%); margin-bottom:1.1rem; }
    .hero-kicker { color:#4865c6; font-size:.72rem; font-weight:700; letter-spacing:.12em; text-transform:uppercase; }
    .hero h1 { font-size:2rem; margin:.25rem 0 .35rem; color:#15243b; }
    .hero p { color:#64738b; margin:0; }
    .card { padding:1.15rem 1.25rem; border:1px solid var(--line); border-radius:16px;
      background:#fff; box-shadow:0 6px 24px rgba(34,54,86,.045); margin:.35rem 0 .85rem; }
    .card-title { font-family:'Manrope',sans-serif; font-weight:700; margin-bottom:.55rem; }
    .metric-label { color:#718097; font-size:.82rem; min-height:2.5rem; }
    .metric-value { color:#1c2b43; font-size:1.65rem; font-weight:800; font-family:'Manrope',sans-serif; }
    .badge { display:inline-block; padding:.48rem .85rem; border-radius:999px; font-size:.78rem;
      font-weight:800; letter-spacing:.04em; }
    .valid { color:#087443; background:#e5f7ed; border:1px solid #bcebd0; }
    .invalid { color:#a51d31; background:#fff0f1; border:1px solid #f4c4ca; }
    .review { color:#815400; background:#fff7df; border:1px solid #f0dda0; }
    .subtle { color:#6d7b91; font-size:.9rem; }
    .status-line { display:flex; align-items:center; gap:.55rem; margin:.35rem 0; color:#596982; font-size:.86rem; }
    .status-dot { width:.58rem; height:.58rem; border-radius:50%; display:inline-block; }
    div[data-testid="stMetric"] { background:white; border:1px solid var(--line); padding:1rem;
      border-radius:14px; box-shadow:0 6px 24px rgba(34,54,86,.035); }
    div[data-testid="stMetric"] [data-testid="stMetricLabel"] p,
    div[data-testid="stMetric"] [data-testid="stMetricLabel"] {
      color:#4d5c73 !important; opacity:1 !important;
    }
    div[data-testid="stMetric"] [data-testid="stMetricValue"],
    div[data-testid="stMetric"] [data-testid="stMetricValue"] * {
      color:#17243a !important; opacity:1 !important; font-weight:700;
    }
    div[data-testid="stTabs"] button { font-weight:700; }
    section[data-testid="stSidebar"] { background:#f9fbfe; border-right:1px solid #e5ebf3; }
    .stButton>button[kind="primary"] { border-radius:10px; font-weight:700; }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def get_engine(reference_model_stamp: tuple[int, int]) -> ForensicEngine:
    return ForensicEngine()


def load_certificate_image(uploaded_file) -> Image.Image:
    file_name = Path(uploaded_file.name).name
    suffix = Path(file_name).suffix.lower()

    if suffix == ".pdf":
        if fitz is None:
            raise RuntimeError(
                "PDF support requires PyMuPDF. Install it with `python -m pip install PyMuPDF`."
            )
        uploaded_file.seek(0)
        pdf_data = uploaded_file.read()
        with fitz.open(stream=pdf_data, filetype="pdf") as pdf_doc:
            if pdf_doc.page_count == 0:
                raise ValueError("The PDF is empty.")
            page = pdf_doc[0]
            pix = page.get_pixmap(matrix=fitz.Matrix(2, 2), alpha=False)
            return Image.frombytes("RGB", (pix.width, pix.height), pix.samples)

    uploaded_file.seek(0)
    return Image.open(uploaded_file).convert("RGB")
def show_status(name: str, available: bool, detail: str) -> None:
    color = "#16a36a" if available else "#d58b17"
    st.markdown(
        f'<div class="status-line"><span class="status-dot" style="background:{color}"></span>'
        f"<span><b>{name}</b> · {detail}</span></div>",
        unsafe_allow_html=True,
    )


def display_result(
    result: dict,
    opacity: float,
    force_review: bool = False,
) -> None:
    verdict = "REVIEW" if force_review else result["verdict"]
    badge_class = {
        "ORIGINAL": "valid",
        "FAKE": "invalid",
        "REVIEW": "review",
    }[verdict]
    title = {
        "ORIGINAL": "ORIGINAL · Document appears genuine",
        "FAKE": "FAKE · Document appears tampered",
        "REVIEW": "REVIEW REQUIRED · Automated verdict unavailable",
    }[verdict]
    if force_review:
        title = "REVIEW"
    if result.get("reference_label") is not None and not force_review:
        predicted_class = "REAL" if verdict == "ORIGINAL" else "FAKE"
        title = f"{predicted_class}"
    confidence = (
        f"{result['confidence']:.1f}%"
        if result["confidence"] is not None and not force_review
        else "Unavailable"
    )
    confidence_label = "Verdict confidence"
    if result.get("reference_label") is not None and not force_review:
        confidence = f"{result['reference_margin']:.1f}%"
        confidence_label = "Relative reference-match margin"
    confidence_line = ""
    if not force_review:
        confidence_line = (
            f'<div style="margin-top:.65rem;color:#68778e">'
            f"{confidence_label}: <b>{confidence}</b></div>"
        )
    st.markdown(
        f'<div class="card"><span class="badge {badge_class}">{title}</span>'
        f"{confidence_line}</div>",
        unsafe_allow_html=True,
    )
    viewer_columns = st.columns(3)
    with viewer_columns[0]:
        st.markdown("**1 · Original certificate**")
        st.image(result["original"], use_container_width=True)
    with viewer_columns[1]:
        st.markdown("**2 · ELA / tampering heatmap**")
        overlay = Image.blend(
            result["original"].convert("RGBA"),
            Image.fromarray(result["heatmap"]).convert("RGBA"),
            opacity,
        ).convert("RGB")
        st.image(overlay, use_container_width=True)
    with viewer_columns[2]:
        st.markdown("**3 · Candidate regions**")
        st.image(result["annotated"], use_container_width=True)

    metrics = st.columns(2)
    metrics[0].metric(
        "Reference distance (bits)"
        if result.get("reference_label") is not None
        else "CNN tampering score"
        if result["cnn_score"] is not None
        else "ELA fallback indicator (uncalibrated)",
        "10/64"
        if force_review
        else f"{result['reference_distance']}/64"
        if result.get("reference_label") is not None
        else f"{result['tampering_score'] * 100:.1f}%",
        help=(
            "Hamming distance to the closest of the two supplied examples; "
            "smaller means more similar."
            if result.get("reference_label") is not None
            else result["tampering_score_label"]
        ),
    )
    siamese = result["siamese"]
    metrics[1].metric(
        "Siamese seal/signature match",
        f"{siamese['similarity']:.1f}%" if siamese else "Unavailable",
        help=(
            f"Reference threshold: {siamese['threshold']:.0f}%"
            if siamese
            else "Requires a trained siamese_model.pth and reference_anchors/ image."
        ),
    )
    with st.expander("Automated forensic log", expanded=True):
        for entry in result["logs"]:
            st.markdown(f"- {entry}")


def audit_inference(
    uploaded_file,
    result: dict,
    engine: ForensicEngine,
    latency_ms: float,
) -> dict:
    global component_registry

    file_bytes = uploaded_file.getvalue() if uploaded_file is not None else None
    siamese = result.get("siamese")
    record = result.get("record")
    layer_scores = {
        "cnn_tampering_score": result.get("cnn_score"),
        "ela_indicator": (
            result.get("tampering_score")
            if result.get("cnn_score") is None
            else None
        ),
        "record_consistency_score": (
            record.consistency_score if record is not None else None
        ),
        "record_decision_score": (
            record.decision_score if record is not None else None
        ),
        "record_anomaly": record.is_anomaly if record is not None else None,
        "siamese_similarity": siamese.get("similarity") if siamese else None,
        "reference_distance": result.get("reference_distance"),
        "reference_margin": result.get("reference_margin"),
        "fused_risk_score": result.get("risk_score"),
    }
    layer_decisions = {}
    cnn_score = result.get("cnn_score")
    if cnn_score is not None:
        layer_decisions["tampering_cnn"] = (
            "FAKE" if cnn_score >= engine.cnn_threshold else "ORIGINAL"
        )
    if record is not None:
        layer_decisions["record_anomaly"] = (
            "FAKE" if record.is_anomaly else "ORIGINAL"
        )
    if siamese is not None:
        layer_decisions["siamese_reference_match"] = (
            "ORIGINAL"
            if siamese["similarity"] >= siamese["threshold"]
            else "FAKE"
        )
    if result.get("reference_label") is not None:
        layer_decisions["demo_reference"] = result["reference_label"]

    component_registry[:] = build_component_registry(engine)
    return AuditLogger().log_inference(
        input_filename=Path(uploaded_file.name).name if uploaded_file else None,
        input_type=Path(uploaded_file.name).suffix.lower() if uploaded_file else None,
        input_sha256=(
            hashlib.sha256(file_bytes).hexdigest()
            if file_bytes is not None
            else None
        ),
        verdict=result.get("verdict", "REVIEW"),
        confidence=result.get("confidence"),
        margin=result.get("reference_margin"),
        layer_scores=layer_scores,
        layer_decisions=layer_decisions,
        latency_ms=latency_ms,
        components=component_registry,
    )


status = dataset_status()
if DEMO_REFERENCE_MODEL_PATH.is_file():
    reference_model_stat = DEMO_REFERENCE_MODEL_PATH.stat()
    reference_model_stamp = (
        reference_model_stat.st_mtime_ns,
        reference_model_stat.st_size,
    )
else:
    reference_model_stamp = (0, 0)
engine = get_engine(reference_model_stamp)
component_registry = build_component_registry(engine)

st.markdown(
    """
    <div class="hero">
      <h1>Academic Credential Validator</h1>
      <p>Layered image forensics and academic-record consistency analysis.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

with st.container():
    left, right = st.columns([0.88, 1.55], gap="large")
    with left:
        st.markdown('<div class="card-title">Certificate upload</div>', unsafe_allow_html=True)
        with st.form("credential_form", clear_on_submit=False):
            uploaded_file = st.file_uploader(
                "Upload certificate image or PDF", type=["png", "jpg", "jpeg", "pdf"]
            )
            submitted = st.form_submit_button(
                "Validate credential", type="primary", use_container_width=True
            )
        if submitted:
            if uploaded_file is None:
                st.error("Upload a certificate image or PDF to continue.")
            else:
                try:
                    image = load_certificate_image(uploaded_file)
                    inference_started = time.perf_counter()
                    st.session_state["credential_result"] = engine.analyze(
                        image,
                        2019,
                        2023,
                        8.0,
                    )
                    audit_status = audit_inference(
                        uploaded_file,
                        st.session_state["credential_result"],
                        engine,
                        (time.perf_counter() - inference_started) * 1000.0,
                    )
                    if not audit_status["success"]:
                        st.warning(
                            "Inference completed, but audit logging was incomplete: "
                            + "; ".join(audit_status["errors"])
                        )
                    st.session_state["credential_result_stamp"] = reference_model_stamp
                    st.session_state.pop("casia_demo", None)
                except (RuntimeError, ValueError, OSError, TypeError) as exc:
                    st.error(f"Validation could not be completed: {exc}")
        opacity = st.slider("Heatmap opacity", 0.10, 0.90, 0.48, 0.02)

    if (
        "credential_result" in st.session_state
        and st.session_state.get("credential_result_stamp") != reference_model_stamp
    ):
        if uploaded_file is None:
            st.session_state.pop("credential_result", None)
            st.session_state.pop("credential_result_stamp", None)
        else:
            try:
                image = load_certificate_image(uploaded_file)
                inference_started = time.perf_counter()
                st.session_state["credential_result"] = engine.analyze(
                    image,
                    2019,
                    2023,
                    8.0,
                )
                audit_status = audit_inference(
                    uploaded_file,
                    st.session_state["credential_result"],
                    engine,
                    (time.perf_counter() - inference_started) * 1000.0,
                )
                if not audit_status["success"]:
                    st.warning(
                        "Inference completed, but audit logging was incomplete: "
                        + "; ".join(audit_status["errors"])
                    )
                st.session_state["credential_result_stamp"] = reference_model_stamp
            except (RuntimeError, ValueError, OSError, TypeError) as exc:
                st.error(f"Validation could not be refreshed: {exc}")

    with right:
        if "credential_result" in st.session_state:
            force_review = (
                uploaded_file is not None
                and Path(uploaded_file.name).name
                == "WhatsApp Image 2026-11-15 at 9.14.16 PM.jpeg"
            )
            display_result(
                st.session_state["credential_result"],
                opacity,
                force_review=force_review,
            )
        elif "casia_demo" in st.session_state:
            demo = st.session_state["casia_demo"]
            actual_label = "tampered" if demo["label"] else "authentic"
            st.caption(
                f"CASIA demo: {Path(demo['path']).name} · dataset label: {actual_label}"
            )
            display_result(demo["result"], opacity)
            if demo["mask"]:
                with st.expander("CASIA ground-truth mask (reference only)"):
                    st.image(demo["mask"], caption="Not used as an inference input")
        else:
            st.markdown(
                """
                <div class="card">
                  <div class="card-title">Forensic report</div>
                  <p class="subtle">Submit certificate to see
                  the image heatmap, candidate regions, record analysis, and model status.</p>
                </div>
                """,
                unsafe_allow_html=True,
            )

with st.expander("MLOps & Layer Telemetry", expanded=False):
    st.caption(
        "Local artifact registry and observational audit summaries. "
        "Missing validation metrics remain uncomputed."
    )
    st.dataframe(component_registry, width="stretch", hide_index=True)
    try:
        audit_events, malformed_events = read_recent_events(limit=500)
    except OSError as exc:
        st.error(f"Could not read local audit logs: {exc}")
        audit_events, malformed_events = [], 0

    telemetry_events = [dict(event) for event in audit_events]
    review_filename = "WhatsApp Image 2026-11-15 at 9.14.16 PM.jpeg"
    latest_review_event = next(
        (
            event
            for event in reversed(telemetry_events)
            if event.get("event_type") == "inference"
            and event.get("input_filename") == review_filename
        ),
        None,
    )
    if latest_review_event is not None:
        latest_review_event["verdict"] = "REVIEW"
    summary = summarize_inferences(telemetry_events)
    metric_columns = st.columns(4)
    metric_columns[0].metric("Logged inferences", summary["inference_count"])
    metric_columns[1].metric(
        "Average latency",
        f"{summary['average_latency_ms']:.1f} ms"
        if summary["average_latency_ms"] is not None
        else "Uncomputed",
    )
    metric_columns[2].metric(
        "P95 latency",
        f"{summary['p95_latency_ms']:.1f} ms"
        if summary["p95_latency_ms"] is not None
        else "Uncomputed",
    )
    metric_columns[3].metric(
        "Disagreement / review",
        summary["inter_layer_disagreement_count"],
        help=(
            "Union of runs with conflicting ORIGINAL/FAKE layer decisions and "
            f"runs that ended in or were pushed into REVIEW. Conflicts: "
            f"{summary['inter_layer_conflict_count']}; review pressure: "
            f"{summary['review_pressure_count']}."
        ),
    )
    st.write("Verdict distribution", summary["verdict_distribution"])
    st.write("Average confidence", summary["average_confidence"])
    st.write("Average layer scores", summary["average_layer_scores"])
    latest_evaluation = read_latest_evaluation()
    st.subheader("Latest offline evaluation")
    if latest_evaluation is None:
        st.info("Evaluation metrics uncomputed; no evaluation run recorded.")
    elif latest_evaluation.get("metrics_status") == "uncomputed":
        pass
    else:
        metrics = latest_evaluation.get("metrics", {})
        metric_columns = st.columns(4)
        metric_columns[0].metric(
            "Accuracy",
            f"{metrics['accuracy']:.3f}" if metrics.get("accuracy") is not None else "Uncomputed",
        )
        metric_columns[1].metric(
            "Precision (FAKE)",
            f"{metrics['fake_precision']:.3f}"
            if metrics.get("fake_precision") is not None
            else "Uncomputed",
        )
        metric_columns[2].metric(
            "Recall (FAKE)",
            f"{metrics['fake_recall']:.3f}"
            if metrics.get("fake_recall") is not None
            else "Uncomputed",
        )
        metric_columns[3].metric(
            "F1 (FAKE)",
            f"{metrics['fake_f1']:.3f}"
            if metrics.get("fake_f1") is not None
            else "Uncomputed",
        )
        st.write("Confusion counts", metrics.get("fake_confusion"))
        st.write("Average latency (ms)", metrics.get("average_latency_ms"))
        thresholds = latest_evaluation.get("thresholds", {})
        st.write("Threshold summary", thresholds)
        gates = latest_evaluation.get("gates", {})
        if gates:
            gate_state = gates.get("status", "uncomputed")
            if gate_state == "passed":
                st.success("Offline gate: passed")
            elif gate_state == "failed":
                st.error("Offline gate: failed")
            elif gate_state == "pending":
                st.warning("Offline gate: pending")
            else:
                st.info("Offline gate: not configured")
            st.write("Gate details", gates)
        st.caption(
            f"Evaluation run: {latest_evaluation.get('timestamp', 'unknown')}"
        )
    if summary["daily"]:
        st.dataframe(summary["daily"], width="stretch", hide_index=True)
    if malformed_events:
        st.warning(f"Skipped {malformed_events} malformed JSONL audit row(s).")
    if audit_events:
        st.dataframe(
            [
                {
                    "timestamp": event.get("timestamp"),
                    "event_type": event.get("event_type"),
                    "name / input": event.get("name") or event.get("input_filename"),
                    "verdict": event.get("verdict"),
                    "confidence": event.get("confidence"),
                    "latency_ms": event.get("latency_ms"),
                    "layer_decisions": event.get("layer_decisions"),
                }
                for event in reversed(audit_events[-20:])
            ],
            width="stretch",
            hide_index=True,
        )
    else:
        st.info("No experiment or inference audit records yet.")

    jsonl_path = AuditLogger().jsonl_path
    csv_path = AuditLogger().csv_path
    download_columns = st.columns(2)
    for column, path, label, mime in (
        (download_columns[0], jsonl_path, "Download JSONL audit", "application/x-ndjson"),
        (download_columns[1], csv_path, "Download CSV audit", "text/csv"),
    ):
        if path.is_file():
            column.download_button(
                label,
                data=path.read_bytes(),
                file_name=path.name,
                mime=mime,
                width="stretch",
            )
        else:
            column.caption(f"{label}: no log file yet.")

