"""
app.py — Zero-Day Attack Detection Dashboard (Streamlit)
Matches the 5-view offline anomaly-detection demonstration layout:
Overview, Dataset, Models, Alerts, and Evaluation.
"""

from __future__ import annotations

import html
import importlib
import os
import sys

import pandas as pd
import streamlit as st

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC_DIR = os.path.join(BASE_DIR, "src")
RESULTS_DIR = os.path.join(BASE_DIR, "results")

if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

import synthetic_pipeline  # noqa: E402

importlib.reload(synthetic_pipeline)
FEATURE_LABELS = synthetic_pipeline.FEATURE_LABELS
load_or_build_bundle = synthetic_pipeline.load_or_build_bundle
score_uploaded_csv = synthetic_pipeline.score_uploaded_csv

st.set_page_config(
    page_title="Zero-Day Attack Detection",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

NAV_PAGES = ["Overview", "Dataset", "Models", "Alerts", "Evaluation"]


@st.cache_resource
def get_pipeline_artifacts(cache_version: str = "v2"):
    return load_or_build_bundle()


@st.cache_data
def get_sample_csv_bytes() -> bytes:
    sample_path = os.path.join(RESULTS_DIR, "sample-flows.csv")
    with open(sample_path, "rb") as f:
        return f.read()


def inject_theme_css() -> None:
    st.markdown(
        """
        <style>
        /* Hide default Streamlit header chrome */
        header[data-testid="stHeader"] {
            display: none !important;
        }
        [data-testid="stToolbar"],
        [data-testid="stDecoration"],
        [data-testid="stSidebarCollapseButton"],
        button[kind="header"] {
            display: none !important;
        }

        /* Global dark canvas */
        .stApp {
            background-color: #08101a;
            color: #e2e8f0;
            font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Inter, sans-serif;
        }

        /* Full-width fixed top bar */
        .top-bar {
            position: fixed;
            top: 0;
            left: 0;
            right: 0;
            height: 46px;
            background: #0b1420;
            border-bottom: 1px solid #1a293a;
            display: flex;
            align-items: center;
            justify-content: space-between;
            padding: 0 22px;
            z-index: 999999;
        }
        .top-bar-title {
            font-size: 13.5px;
            font-weight: 700;
            color: #f1f5f9;
            letter-spacing: 0.01em;
        }
        .top-bar-subtitle {
            font-size: 12px;
            color: #8da2b5;
        }

        /* Left sidebar pinned below top bar */
        section[data-testid="stSidebar"] {
            top: 46px !important;
            height: calc(100vh - 46px) !important;
            width: 210px !important;
            min-width: 210px !important;
            max-width: 210px !important;
            background-color: #0a131f !important;
            border-right: 1px solid #1a293a !important;
        }
        section[data-testid="stSidebar"] > div:first-child {
            padding-top: 16px !important;
            padding-left: 12px !important;
            padding-right: 12px !important;
        }

        /* Sidebar navigation buttons */
        section[data-testid="stSidebar"] div[data-testid="stButton"] {
            margin-bottom: 4px;
        }
        section[data-testid="stSidebar"] button > div,
        section[data-testid="stSidebar"] button p {
            justify-content: flex-start !important;
            text-align: left !important;
            width: 100% !important;
        }
        section[data-testid="stSidebar"] button {
            justify-content: flex-start !important;
            text-align: left !important;
            border-radius: 8px !important;
            padding: 8px 12px !important;
            font-size: 13px !important;
            font-weight: 500 !important;
            box-shadow: none !important;
        }
        section[data-testid="stSidebar"] button[kind="primary"] {
            background: rgba(16, 185, 129, 0.14) !important;
            border: 1px solid rgba(52, 211, 153, 0.38) !important;
            color: #6ee7b7 !important;
            font-weight: 600 !important;
        }
        section[data-testid="stSidebar"] button[kind="secondary"] {
            background: transparent !important;
            border: 1px solid transparent !important;
            color: #94a3b8 !important;
        }
        section[data-testid="stSidebar"] button[kind="secondary"]:hover {
            background: rgba(148, 163, 184, 0.08) !important;
            color: #e2e8f0 !important;
        }

        /* Main container spacing */
        .block-container {
            padding-top: 66px !important;
            padding-bottom: 32px !important;
            padding-left: 28px !important;
            padding-right: 28px !important;
            max-width: 1120px !important;
        }

        /* Primary action buttons in main content */
        .main button[kind="primary"],
        div[data-testid="stMain"] button[kind="primary"],
        div[data-testid="stDownloadButton"] button {
            background-color: #34d399 !important;
            color: #052e26 !important;
            border: 1px solid #34d399 !important;
            border-radius: 8px !important;
            font-weight: 700 !important;
            font-size: 12.5px !important;
            padding: 6px 14px !important;
        }
        .main button[kind="primary"]:hover,
        div[data-testid="stMain"] button[kind="primary"]:hover,
        div[data-testid="stDownloadButton"] button:hover {
            background-color: #2dd4bf !important;
            border-color: #2dd4bf !important;
        }

        /* File uploader compact styling */
        [data-testid="stFileUploader"] section {
            background-color: #0a121d !important;
            border: 1px dashed #24364a !important;
            border-radius: 8px !important;
            padding: 10px 14px !important;
        }
        [data-testid="stFileUploader"] small {
            color: #7c93aa !important;
        }

        /* Selectbox dark styling */
        div[data-baseweb="select"] > div {
            background-color: #0b1420 !important;
            border-color: #223246 !important;
            color: #e2e8f0 !important;
            border-radius: 8px !important;
        }

        /* Styled native Streamlit border containers as dark panel cards */
        div[data-testid="stVerticalBlockBorderWrapper"],
        div[data-testid="stVerticalBlock"] > div[style*="border"] {
            background-color: #0d1724 !important;
            border: 1px solid #1b2a3b !important;
            border-radius: 10px !important;
            padding: 14px 16px !important;
        }

        /* Custom components */
        .eyebrow-pill {
            display: inline-block;
            padding: 3px 10px;
            font-size: 10.5px;
            font-weight: 700;
            letter-spacing: 0.06em;
            color: #34d399;
            background: rgba(16, 185, 129, 0.12);
            border: 1px solid rgba(52, 211, 153, 0.34);
            border-radius: 999px;
            margin-bottom: 8px;
        }
        .page-title {
            font-size: 27px;
            font-weight: 700;
            color: #f8fafc;
            margin: 0 0 4px 0;
            line-height: 1.2;
        }
        .page-subtitle {
            font-size: 13px;
            color: #8da2b5;
            margin: 0 0 18px 0;
        }
        .panel-card {
            background: #0d1724;
            border: 1px solid #1b2a3b;
            border-radius: 10px;
            padding: 16px 18px;
            margin-bottom: 14px;
        }
        .panel-title {
            font-size: 14.5px;
            font-weight: 700;
            color: #f1f5f9;
            margin: 0 0 4px 0;
        }
        .panel-caption {
            font-size: 12px;
            color: #8da2b5;
            margin: 0 0 12px 0;
        }
        .kpi-grid-4 {
            display: grid;
            grid-template-columns: repeat(4, minmax(0, 1fr));
            gap: 12px;
            margin-bottom: 14px;
        }
        .kpi-grid-3 {
            display: grid;
            grid-template-columns: repeat(3, minmax(0, 1fr));
            gap: 12px;
            margin-bottom: 14px;
        }
        .kpi-card {
            background: #0f1b2b;
            border: 1px solid #1d2d40;
            border-radius: 9px;
            padding: 13px 15px;
        }
        .kpi-label {
            font-size: 11.5px;
            color: #8da2b5;
            margin-bottom: 6px;
        }
        .kpi-value {
            font-size: 24px;
            font-weight: 700;
            color: #f8fafc;
            line-height: 1.1;
        }
        .kpi-sub {
            font-size: 11px;
            color: #6b8197;
            margin-top: 6px;
        }
        .grid-2 {
            display: grid;
            grid-template-columns: repeat(2, minmax(0, 1fr));
            gap: 14px;
            margin-bottom: 14px;
        }
        .bar-item {
            margin-bottom: 12px;
        }
        .bar-header {
            display: flex;
            justify-content: space-between;
            font-size: 12.5px;
            color: #dbe6f0;
            margin-bottom: 5px;
        }
        .bar-track {
            width: 100%;
            height: 7px;
            background: #172536;
            border-radius: 999px;
            overflow: hidden;
        }
        .bar-fill {
            height: 100%;
            background: linear-gradient(90deg, #2dd4bf, #34d399);
            border-radius: 999px;
        }
        .dark-table {
            width: 100%;
            border-collapse: collapse;
            font-size: 12.5px;
            margin-top: 4px;
        }
        .dark-table th {
            color: #8da2b5;
            font-weight: 600;
            text-align: left;
            padding: 9px 10px;
            border-bottom: 1px solid #1e2f42;
            font-size: 11.5px;
        }
        .dark-table td {
            color: #e2e8f0;
            padding: 9px 10px;
            border-bottom: 1px solid #152232;
        }
        .dark-table tr:last-child td {
            border-bottom: none;
        }
        .risk-pill {
            display: inline-block;
            padding: 2px 9px;
            border-radius: 999px;
            font-size: 11px;
            font-weight: 600;
        }
        .risk-high {
            background: rgba(244, 63, 94, 0.16);
            border: 1px solid rgba(244, 63, 94, 0.36);
            color: #fda4af;
        }
        .risk-medium {
            background: rgba(245, 158, 11, 0.16);
            border: 1px solid rgba(245, 158, 11, 0.36);
            color: #fcd34d;
        }
        .feature-list {
            margin: 6px 0 10px 0;
            padding-left: 0;
            list-style: none;
            font-size: 12.5px;
            color: #dbe6f0;
        }
        .feature-list li {
            padding: 4px 0;
            border-bottom: 1px solid #152232;
        }
        .feature-list li:last-child {
            border-bottom: none;
        }
        .calib-item {
            margin-bottom: 12px;
        }
        .calib-label {
            font-size: 12.5px;
            font-weight: 600;
            color: #e2e8f0;
            margin-bottom: 3px;
        }
        .calib-text {
            font-size: 12px;
            color: #8da2b5;
            line-height: 1.45;
        }
        .page-footer {
            font-size: 11.5px;
            color: #6b8197;
            margin-top: 10px;
            padding-top: 8px;
            border-top: 1px solid #132030;
        }
        .sample-link-btn div[data-testid="stDownloadButton"] button {
            background: transparent !important;
            color: #34d399 !important;
            border: none !important;
            padding: 0 !important;
            font-weight: 600 !important;
            text-decoration: underline !important;
            font-size: 12px !important;
        }
        </style>
        <div class="top-bar">
            <div class="top-bar-title">Zero-Day Attack Detection</div>
            <div class="top-bar-subtitle">Offline anomaly-detection demonstration</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _risk_badge(risk: str) -> str:
    cls = "risk-high" if risk == "High" else "risk-medium"
    return f'<span class="risk-pill {cls}">{html.escape(risk)}</span>'


def _kpi_card(label: str, value: str, sub: str) -> str:
    return (
        '<div class="kpi-card">'
        f'<div class="kpi-label">{html.escape(label)}</div>'
        f'<div class="kpi-value">{html.escape(value)}</div>'
        f'<div class="kpi-sub">{html.escape(sub)}</div>'
        "</div>"
    )


def _progress_bar(label: str, right_text: str, pct: float) -> str:
    clamped = max(0.0, min(100.0, pct))
    return (
        '<div class="bar-item">'
        '<div class="bar-header">'
        f"<span>{html.escape(label)}</span>"
        f"<span>{html.escape(right_text)}</span>"
        "</div>"
        '<div class="bar-track">'
        f'<div class="bar-fill" style="width: {clamped:.1f}%;"></div>'
        "</div>"
        "</div>"
    )


def render_overview(bundle, experiment: dict) -> None:
    st.markdown(
        '<h1 class="page-title">Detection overview</h1>'
        '<div class="page-subtitle">Analyze network-flow data or inspect the recorded demonstration.</div>',
        unsafe_allow_html=True,
    )

    with st.container(border=True):
        st.markdown(
            '<div class="panel-title">Upload and analyze flows</div>'
            '<div class="panel-caption" style="margin-bottom: 4px;">Choose a UTF-8 CSV file up to 256 MiB.</div>'
            '<div class="panel-caption" style="margin-bottom: 10px;">'
            "Required columns: Duration (ms), Packets, Bytes per packet, Interarrival (ms), and Inbound share (0 to 1)."
            "</div>",
            unsafe_allow_html=True,
        )

        col_up, col_btn = st.columns([3.2, 1.2], vertical_alignment="bottom")
        with col_up:
            uploaded = st.file_uploader(
                "Network-flow CSV",
                type=["csv"],
                key="overview_csv_uploader",
            )
        with col_btn:
            run_upload = st.button("Upload CSV", type="primary", width="stretch")

        st.markdown('<div class="sample-link-btn">', unsafe_allow_html=True)
        st.download_button(
            "Download sample CSV",
            data=get_sample_csv_bytes(),
            file_name="sample-flows.csv",
            mime="text/csv",
        )
        st.markdown(
            '</div><div class="panel-caption" style="margin-top: 6px; margin-bottom: 0;">'
            "Flows are scored locally against the demonstration model's synthetic baseline."
            "</div>",
            unsafe_allow_html=True,
        )

        if run_upload:
            if uploaded is None:
                st.error("Choose a UTF-8 CSV file before clicking Upload CSV.")
            else:
                try:
                    result = score_uploaded_csv(uploaded.getvalue(), bundle)
                    st.session_state["upload_result"] = {
                        "filename": uploaded.name,
                        "result": result,
                    }
                except Exception as exc:
                    st.session_state.pop("upload_result", None)
                    st.error(f"Upload rejected: {exc}")

        upload_state = st.session_state.get("upload_result")
        if upload_state:
            fname = html.escape(upload_state["filename"])
            res = upload_state["result"]
            alerts_tbl: pd.DataFrame = res["alerts_table"]

            st.markdown(
                f'<div class="panel-caption" style="color: #cbd5e1; margin-top: 12px;">'
                f"Analysis complete for <strong>{fname}</strong>."
                "</div>"
                '<div class="panel-title" style="margin-top: 6px; margin-bottom: 8px;">Upload results</div>'
                '<div class="kpi-grid-4">'
                + _kpi_card("Flows scored", f"{res['flows_scored']:,}", "Valid flows processed")
                + _kpi_card("Medium alerts", f"{res['medium_alerts']:,}", "Above 95th percentile")
                + _kpi_card("High alerts", f"{res['high_alerts']:,}", "Above 99th percentile")
                + _kpi_card("Invalid records skipped", f"{res['invalid_skipped']:,}", "Non-finite or out of range")
                + "</div>",
                unsafe_allow_html=True,
            )

            if res["total_alerts"] > 0:
                shown = len(alerts_tbl)
                total_al = res["total_alerts"]
                rows_html = "".join(
                    f"<tr><td>{int(r['CSV record'])}</td>"
                    f"<td>{_risk_badge(str(r['Risk']))}</td>"
                    f"<td>{float(r['Score']):.4f}</td></tr>"
                    for _, r in alerts_tbl.iterrows()
                )
                st.markdown(
                    f'<div class="panel-caption">Showing the {shown} highest-scoring alerts of {total_al}. '
                    "The header is record 1.</div>"
                    '<table class="dark-table">'
                    "<thead><tr><th>CSV record</th><th>Risk</th><th>Score</th></tr></thead>"
                    f"<tbody>{rows_html}</tbody>"
                    "</table>",
                    unsafe_allow_html=True,
                )
            else:
                st.markdown(
                    '<div class="panel-caption">No Medium or High alerts flagged in the uploaded flows.</div>',
                    unsafe_allow_html=True,
                )

    hm = experiment["hybrid_metrics"]
    st.markdown(
        '<div class="panel-card">'
        '<div class="panel-title">Recorded demonstration</div>'
        '<div class="panel-caption">Synthetic flow data from the report.</div>'
        '<div class="kpi-grid-4" style="margin-bottom: 0;">'
        + _kpi_card(
            "Test flows",
            f"{hm['test_flows']:,}",
            f"{hm['normal_flows']} normal · {hm['shifted_flows']} shifted",
        )
        + _kpi_card(
            "Hybrid alerts",
            f"{hm['total_alerts']:,}",
            f"{hm['high_alerts']} High · {hm['medium_alerts']} Medium",
        )
        + _kpi_card(
            "Hybrid recall",
            f"{hm['recall_pct']:.1f}%",
            "Synthetic shift profiles",
        )
        + _kpi_card(
            "False-positive rate",
            f"{hm['fpr_pct']:.1f}%",
            "Normal test flows",
        )
        + "</div></div>",
        unsafe_allow_html=True,
    )


def render_dataset(experiment: dict) -> None:
    sp = experiment["splits"]
    total = sp["test_total"]
    norm_pct = sp["test_normal"] / total * 100.0
    burst_pct = sp["test_burst"] / total * 100.0
    sparse_pct = sp["test_sparse"] / total * 100.0

    feat_items = "".join(
        f"<li>{idx}. {html.escape(name)}</li>"
        for idx, name in enumerate(FEATURE_LABELS, 1)
    )

    st.markdown(
        '<span class="eyebrow-pill">SYNTHETIC FLOW DATA</span>'
        '<h1 class="page-title">Dataset and splits</h1>'
        '<div class="page-subtitle">The evaluation uses generated network-flow records with five numeric features.</div>'
        '<div class="kpi-grid-3">'
        + _kpi_card("Training", f"{sp['training']}", "Normal flows")
        + _kpi_card("Calibration", f"{sp['calibration']}", "Normal flows")
        + _kpi_card("Test", f"{sp['test_total']}", "Normal and shifted flows")
        + "</div>"
        '<div class="grid-2">'
        '<div class="panel-card" style="margin-bottom: 0;">'
        '<div class="panel-title" style="margin-bottom: 14px;">Test composition</div>'
        + _progress_bar("Normal", f"{sp['test_normal']} flows", norm_pct)
        + _progress_bar("Burst profile", f"{sp['test_burst']} flows", burst_pct)
        + _progress_bar("Sparse-flow profile", f"{sp['test_sparse']} flows", sparse_pct)
        + f'<div class="panel-caption" style="margin-top: 12px; margin-bottom: 0;">'
        f"Random seed {experiment['seed']} reproduces all three partitions."
        "</div>"
        "</div>"
        '<div class="panel-card" style="margin-bottom: 0;">'
        '<div class="panel-title" style="margin-bottom: 8px;">Feature contract</div>'
        f'<ul class="feature-list">{feat_items}</ul>'
        '<div class="panel-caption" style="margin-top: 10px; margin-bottom: 0;">'
        "The scaler is fitted on the normal training split."
        "</div>"
        "</div>"
        "</div>"
        f'<div class="page-footer">Fixed run · seed {experiment["seed"]}</div>',
        unsafe_allow_html=True,
    )


def render_models(experiment: dict) -> None:
    rows_html = "".join(
        "<tr>"
        f"<td>{html.escape(r['Model'])}</td>"
        f"<td>{r['Alert threshold']:.3f}</td>"
        f"<td>{r['Precision']:.1f}%</td>"
        f"<td>{r['Recall']:.1f}%</td>"
        f"<td>{r['F1']:.1f}%</td>"
        f"<td>{r['False positives']}</td>"
        "</tr>"
        for r in experiment["model_comparison"]
    )
    th = experiment["thresholds"]

    st.markdown(
        '<span class="eyebrow-pill">SYNTHETIC FLOW DATA</span>'
        '<h1 class="page-title">Anomaly models</h1>'
        '<div class="page-subtitle">Compare four scoring configurations against the same synthetic holdout.</div>'
        '<div class="panel-card">'
        '<div class="panel-title" style="margin-bottom: 8px;">Model comparison</div>'
        '<table class="dark-table">'
        "<thead><tr>"
        "<th>Model</th><th>Alert threshold</th><th>Precision</th><th>Recall</th><th>F1</th><th>False positives</th>"
        "</tr></thead>"
        f"<tbody>{rows_html}</tbody>"
        "</table>"
        "</div>"
        '<div class="grid-2">'
        '<div class="panel-card" style="margin-bottom: 0;">'
        '<div class="panel-title" style="margin-bottom: 12px;">Calibration</div>'
        '<div class="calib-item">'
        '<div class="calib-label">Reference scores</div>'
        '<div class="calib-text">Map each raw detector score to its rank among normal calibration scores.</div>'
        "</div>"
        '<div class="calib-item" style="margin-bottom: 0;">'
        '<div class="calib-label">Threshold selection</div>'
        f'<div class="calib-text">Alert boundary at 95th normal-calibration percentile ({th["hybrid_alert"]:.3f}); '
        f'High tier at 99th ({th["hybrid_high"]:.3f}).</div>'
        "</div>"
        "</div>"
        '<div class="panel-card" style="margin-bottom: 0;">'
        '<div class="panel-title" style="margin-bottom: 12px;">Hybrid configuration</div>'
        + _progress_bar("Isolation Forest", "50%", 50.0)
        + _progress_bar("Autoencoder", "50%", 50.0)
        + '<div class="panel-caption" style="margin-top: 12px; margin-bottom: 0;">'
        "One-Class SVM is compared independently."
        "</div>"
        "</div>"
        "</div>"
        f'<div class="page-footer">Fixed run · seed {experiment["seed"]}</div>',
        unsafe_allow_html=True,
    )


def render_alerts(alerts_df: pd.DataFrame, experiment: dict) -> None:
    st.markdown(
        '<span class="eyebrow-pill">SYNTHETIC FLOW DATA</span>'
        '<h1 class="page-title">Alert queue</h1>'
        '<div class="page-subtitle">'
        "Review risk tiers, scores and flow measurements. Synthetic profile labels are shown for verification."
        "</div>",
        unsafe_allow_html=True,
    )

    with st.container(border=True):
        c1, c2, c3 = st.columns([1.4, 2.2, 1.4], vertical_alignment="bottom")
        with c1:
            tier = st.selectbox("Risk tier", ["High", "Medium", "All"], index=0)

        if tier == "All":
            filtered = alerts_df
        else:
            filtered = alerts_df[alerts_df["Risk"] == tier]

        shown_df = filtered.head(8)
        with c2:
            st.markdown(
                f'<div class="panel-caption" style="margin-bottom: 10px;">'
                f"Showing {len(shown_df)} of {len(filtered)} alerts"
                "</div>",
                unsafe_allow_html=True,
            )
        with c3:
            st.download_button(
                "Export alert CSV",
                data=alerts_df.to_csv(index=False).encode("utf-8"),
                file_name="alerts.csv",
                mime="text/csv",
                width="stretch",
            )

        rows_html = "".join(
            "<tr>"
            f"<td>{html.escape(str(r['Flow']))}</td>"
            f"<td>{_risk_badge(str(r['Risk']))}</td>"
            f"<td>{float(r['Score']):.4f}</td>"
            f"<td>{html.escape(str(r['Test profile']))}</td>"
            f"<td>{float(r['Duration (ms)']):.1f}</td>"
            f"<td>{int(r['Packets'])}</td>"
            f"<td>{float(r['Interarrival (ms)']):.2f}</td>"
            "</tr>"
            for _, r in shown_df.iterrows()
        )

        st.markdown(
            '<table class="dark-table">'
            "<thead><tr>"
            "<th>Flow</th><th>Risk</th><th>Score</th><th>Test profile</th>"
            "<th>Duration (ms)</th><th>Packets</th><th>Interarrival (ms)</th>"
            "</tr></thead>"
            f"<tbody>{rows_html}</tbody>"
            "</table>",
            unsafe_allow_html=True,
        )

    st.markdown(
        f'<div class="page-footer">Fixed run · seed {experiment["seed"]}</div>',
        unsafe_allow_html=True,
    )


def render_evaluation(experiment: dict) -> None:
    hm = experiment["hybrid_metrics"]
    cm = hm["confusion_matrix"]
    th = experiment["thresholds"]["hybrid_alert"]

    st.markdown(
        '<span class="eyebrow-pill">SYNTHETIC FLOW DATA</span>'
        '<h1 class="page-title">Evaluation results</h1>'
        f'<div class="page-subtitle">Review the hybrid operating point on the fixed {hm["test_flows"]}-flow synthetic test split.</div>'
        '<div class="kpi-grid-4">'
        + _kpi_card("Precision", f"{hm['precision_pct']:.1f}%", "Of flagged test flows")
        + _kpi_card("Recall", f"{hm['recall_pct']:.1f}%", "Of shifted test flows")
        + _kpi_card("F1 score", f"{hm['f1_pct']:.1f}%", "Precision and recall")
        + _kpi_card("Average precision", f"{hm['average_precision_pct']:.1f}%", "Ranking across thresholds")
        + "</div>"
        '<div class="grid-2">'
        '<div class="panel-card" style="margin-bottom: 0;">'
        '<div class="panel-title" style="margin-bottom: 8px;">Confusion matrix</div>'
        '<table class="dark-table">'
        "<thead><tr><th>Actual</th><th>Predicted normal</th><th>Predicted alert</th></tr></thead>"
        "<tbody>"
        f"<tr><td>Normal</td><td>{cm['tn']}</td><td>{cm['fp']}</td></tr>"
        f"<tr><td>Shift profile</td><td>{cm['fn']}</td><td>{cm['tp']}</td></tr>"
        "</tbody>"
        "</table>"
        f'<div class="panel-caption" style="margin-top: 12px; margin-bottom: 0;">Alert threshold &gt; {th:.3f}</div>'
        "</div>"
        '<div class="panel-card" style="margin-bottom: 0;">'
        '<div class="panel-title" style="margin-bottom: 12px;">Holdout detection</div>'
        + _progress_bar("Burst profile", f"{hm['burst_recall_pct']:.1f}%", hm["burst_recall_pct"])
        + _progress_bar("Sparse-flow profile", f"{hm['sparse_recall_pct']:.1f}%", hm["sparse_recall_pct"])
        + f'<div class="panel-caption" style="margin-top: 12px; margin-bottom: 0;">'
        f"ROC AUC {hm['roc_auc']:.3f} on generated traffic."
        "</div>"
        "</div>"
        "</div>"
        f'<div class="page-footer">Fixed run · seed {experiment["seed"]}</div>',
        unsafe_allow_html=True,
    )


def main() -> None:
    inject_theme_css()

    if "active_page" not in st.session_state:
        st.session_state["active_page"] = "Overview"

    with st.sidebar:
        for page in NAV_PAGES:
            is_active = st.session_state["active_page"] == page
            if st.button(
                page,
                key=f"nav_{page}",
                type="primary" if is_active else "secondary",
                width="stretch",
            ):
                st.session_state["active_page"] = page
                st.rerun()

    bundle, experiment, alerts_df = get_pipeline_artifacts("v2")
    page = st.session_state["active_page"]

    if page == "Overview":
        render_overview(bundle, experiment)
    elif page == "Dataset":
        render_dataset(experiment)
    elif page == "Models":
        render_models(experiment)
    elif page == "Alerts":
        render_alerts(alerts_df, experiment)
    else:
        render_evaluation(experiment)


if __name__ == "__main__":
    main()
