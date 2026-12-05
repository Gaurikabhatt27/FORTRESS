"""FORTRESS – Fraud Detection & Risk Intelligence Platform (Command Center)."""

from __future__ import annotations

import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import List, Tuple

import numpy as np
import plotly.graph_objects as go
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.validation import validate_files
from src.database.connection import init_db
from src.database.history import PredictionHistory
from src.utils.config import Config
from src.utils.ui_theme import (
    apply_fintech_theme,
    get_cached_prediction_service,
    load_json_report,
    render_navigation_rail,
    style_plotly_fig,
)

st.set_page_config(
    page_title="FORTRESS | Command Center",
    page_icon="🏰",
    layout="wide",
    initial_sidebar_state="expanded",
)


def _inject_command_center_css() -> None:
    st.markdown(
        """
        <style>
        .cc-topbar {
            display: flex;
            justify-content: flex-end;
            align-items: center;
            gap: 10px;
            margin-bottom: 0.55rem;
        }
        .cc-live-badge {
            display: inline-flex;
            align-items: center;
            gap: 6px;
            font-size: 0.78rem;
            font-weight: 600;
            color: #F8FAFC;
        }
        .cc-pill {
            background: #11192C;
            border: 1px solid #1E293B;
            border-radius: 7px;
            padding: 0.28rem 0.75rem;
            font-size: 0.76rem;
            font-weight: 600;
            color: #CBD5E1;
            font-variant-numeric: tabular-nums;
        }
        .cc-hero {
            position: relative;
            overflow: hidden;
            display: flex;
            justify-content: space-between;
            align-items: center;
            background: linear-gradient(105deg, #0B1528 0%, #161836 52%, #591B42 84%, #88294B 100%);
            border: 1px solid #1E293B;
            border-radius: 12px;
            padding: 1.55rem 1.75rem;
            margin-bottom: 0.9rem;
            box-shadow: 0 10px 28px rgba(0, 0, 0, 0.42);
        }
        .cc-hero-kicker {
            font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
            font-size: 0.72rem;
            font-weight: 700;
            letter-spacing: 0.08em;
            color: #20D9F2;
            margin-bottom: 0.35rem;
        }
        .cc-hero-title {
            font-size: 1.9rem;
            font-weight: 800;
            color: #FFFFFF;
            margin: 0;
            line-height: 1.15;
        }
        .cc-hero-sub {
            font-size: 0.88rem;
            color: #CBD5E1;
            margin-top: 0.35rem;
        }
        .cc-kpi {
            display: flex;
            align-items: center;
            gap: 0.9rem;
            background: linear-gradient(160deg, #11192C 0%, #0E1628 100%);
            border: 1px solid #1E293B;
            border-radius: 10px;
            padding: 0.85rem 1.05rem;
            min-height: 82px;
            transition: border-color 0.18s ease, transform 0.15s ease;
            margin-bottom: 0.75rem;
        }
        .cc-kpi:hover {
            border-color: rgba(32, 217, 242, 0.5);
            transform: translateY(-1px);
        }
        .cc-kpi-icon {
            width: 40px;
            height: 40px;
            border-radius: 9px;
            display: flex;
            align-items: center;
            justify-content: center;
            flex-shrink: 0;
        }
        .cc-kpi-val {
            font-size: 1.55rem;
            font-weight: 700;
            color: #FFFFFF;
            font-variant-numeric: tabular-nums;
            line-height: 1.15;
        }
        .cc-kpi-lbl {
            font-size: 0.78rem;
            color: #94A3B8;
            margin-top: 2px;
        }
        .cc-panel {
            background-color: #0E1628;
            border: 1px solid #1E293B;
            border-radius: 10px;
            padding: 0.9rem 1rem;
            height: 100%;
        }
        .cc-panel-head {
            display: flex;
            justify-content: space-between;
            align-items: center;
            margin-bottom: 0.55rem;
        }
        .cc-panel-title {
            font-size: 0.92rem;
            font-weight: 700;
            color: #F8FAFC;
        }
        .cc-alert-row {
            display: flex;
            justify-content: space-between;
            align-items: center;
            padding: 0.55rem 0;
            border-bottom: 1px solid rgba(30, 41, 59, 0.8);
            font-size: 0.81rem;
        }
        .cc-alert-row:last-child { border-bottom: none; }
        .cc-alert-left {
            display: flex;
            align-items: center;
            gap: 8px;
            color: #F8FAFC;
        }
        .cc-alert-time {
            font-size: 0.73rem;
            color: #94A3B8;
            font-variant-numeric: tabular-nums;
        }
        .cc-dot-red { width: 8px; height: 8px; border-radius: 50%; background: #EF4444; display: inline-block; }
        .cc-dot-amber { width: 8px; height: 8px; border-radius: 50%; background: #F59E0B; display: inline-block; }
        .cc-dot-cyan { width: 8px; height: 8px; border-radius: 50%; background: #20D9F2; display: inline-block; }
        .cc-health-row {
            display: flex;
            justify-content: space-between;
            align-items: center;
            padding: 0.45rem 0;
            border-bottom: 1px solid rgba(30, 41, 59, 0.75);
            font-size: 0.8rem;
        }
        .cc-health-row:last-child { border-bottom: none; }
        .cc-ws-tile {
            background: #11192C;
            border: 1px solid #1E293B;
            border-radius: 9px;
            padding: 0.7rem 0.4rem;
            text-align: center;
            margin-bottom: 0.25rem;
            transition: border-color 0.18s ease;
        }
        .cc-ws-tile:hover { border-color: #20D9F2; }
        .cc-disclaimer {
            margin-top: 0.6rem;
            font-size: 0.72rem;
            color: #64748B;
            text-align: center;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def _compute_partition_fraud_trend(cfg: Config, eval_details: dict | None = None) -> Tuple[List[str], List[float], float]:
    """Compute real fraud rates across chronological partitions from prepared arrays or saved reports."""
    proc = cfg.get_data_dir("processed")
    labels, rates = [], []
    total_pos, total_n = 0, 0
    for name, label in [("y_train.npy", "Train (70%)"), ("y_cal.npy", "Cal (10%)"), ("y_val.npy", "Val (10%)"), ("y_test.npy", "Test (10%)")]:
        p = proc / name
        if p.exists():
            arr = np.load(p)
            n = len(arr)
            pos = int(np.sum(arr == 1))
            if n > 0:
                labels.append(label)
                rates.append(round(100.0 * pos / n, 3))
                total_pos += pos
                total_n += n
    if not labels and eval_details and "partition_summary" in eval_details:
        ps = eval_details["partition_summary"]
        for key, label in [("validation", "Val (10%)"), ("test", "Test (10%)")]:
            part = ps.get(key, {})
            n = int(part.get("total_samples", 0))
            pos = int(part.get("positive_fraud_count", 0))
            if n > 0:
                labels.append(label)
                rates.append(round(100.0 * pos / n, 3))
                total_pos += pos
                total_n += n
    mean_rate = round(100.0 * total_pos / total_n, 3) if total_n > 0 else 0.0
    return labels, rates, mean_rate


def _get_best_test_roc_auc(
    cal_eval: dict | None,
    eval_details: dict | None,
    comp_report: dict | None,
) -> Tuple[str, str]:
    """Extract highest held-out test ROC-AUC from real saved evaluation reports."""
    best_val = None
    best_model = None
    if cal_eval and "models" in cal_eval:
        for name, m in cal_eval["models"].items():
            roc = m.get("roc_auc")
            if roc is not None and (best_val is None or float(roc) > best_val):
                best_val = float(roc)
                best_model = name
    elif eval_details and "models" in eval_details:
        for name, m in eval_details["models"].items():
            roc = (m.get("test_metrics") or {}).get("roc_auc")
            if roc is not None and (best_val is None or roc > best_val):
                best_val = float(roc)
                best_model = name
    elif comp_report:
        for name, m in comp_report.items():
            if isinstance(m, dict) and m.get("roc_auc") is not None:
                roc = float(m["roc_auc"])
                if best_val is None or roc > best_val:
                    best_val = roc
                    best_model = name
    if best_val is None:
        return "N/A", "Run evaluate_calibrated.py"
    return f"{best_val:.2f}", f"ROC-AUC · {best_model}"


def main() -> None:
    cfg = Config()
    init_db({"database": cfg.database.to_dict()})
    history = PredictionHistory({"database": cfg.database.to_dict()})

    svc = get_cached_prediction_service()
    loaded_models = svc.get_available_models()
    n_features = len(svc.get_feature_names())
    eda_summary = load_json_report("eda_summary.json")
    cal_eval = load_json_report("calibrated_test_evaluation.json")
    eval_details = load_json_report("evaluation_details.json")
    comp_report = load_json_report("model_comparison.json")

    inference_ready = bool(loaded_models) and (svc._preprocessor is not None) and (n_features > 0)
    reports_ready = bool(eda_summary) and bool(cal_eval or eval_details or comp_report)
    shap_ready = (
        (cfg.get_data_dir("processed") / "X_val.npy").exists()
        or (cfg.get_artifacts_dir("explainability") / "shap_background_sample.npy").exists()
    )

    if not inference_ready:
        system_status = "Unavailable"
        dot_cls = "dot-amber"
    elif reports_ready and shap_ready:
        system_status = "Ready"
        dot_cls = "dot-green"
    else:
        system_status = "Partially Ready"
        dot_cls = "dot-amber"

    apply_fintech_theme()
    _inject_command_center_css()
    render_navigation_rail(status_ok=inference_ready, status_label=system_status)

    # Top-Right Status Bar
    st.markdown(
        f"""
        <div class="cc-topbar">
            <span class="cc-live-badge"><span class="{dot_cls}"></span>{system_status}</span>
            <span class="cc-pill">{len(loaded_models)}/4 Models · {n_features} Features</span>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Wide Branded FORTRESS Hero Banner
    st.markdown(
        """
        <div class="cc-hero">
            <div style="z-index:2;max-width:68%;">
                <div class="cc-hero-kicker">| PLATFORM_SHELL</div>
                <div class="cc-hero-title">FORTRESS Command Center</div>
                <div class="cc-hero-sub">
                    Quantitative Fraud Intelligence, Deep Autoencoder Anomaly Scoring &amp; Explainable Risk Operations
                </div>
            </div>
            <svg width="240" height="104" viewBox="0 0 260 110" fill="none" xmlns="http://www.w3.org/2000/svg"
                 style="position:absolute;right:18px;bottom:0;opacity:0.9;">
                <path d="M0 110 Q60 72 130 88 T260 76 L260 110 Z" fill="#0B1221" fill-opacity="0.65"/>
                <path d="M128 110 V52 H142 V40 H154 V52 H164 V24 H172 V14 L176 8 L180 14 V24 H188 V52 H198 V40 H210 V52 H224 V110 Z"
                      fill="#111D35" stroke="#20D9F2" stroke-opacity="0.55" stroke-width="1.4"/>
                <rect x="174" y="34" width="4" height="9" rx="1" fill="#20D9F2"/>
                <rect x="150" y="64" width="4" height="8" rx="1" fill="#20D9F2" fill-opacity="0.8"/>
                <rect x="198" y="64" width="4" height="8" rx="1" fill="#FB7185" fill-opacity="0.8"/>
                <path d="M170 110 V84 C170 79.5 173 76 176 76 C179 76 182 79.5 182 84 V110"
                      fill="#09111F" stroke="#20D9F2" stroke-width="1.3"/>
            </svg>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Four Prominent KPI Cards in One Horizontal Row
    total_tx = eda_summary.get("total_transactions", 0) if eda_summary else 0
    fraud_tx = eda_summary.get("fraud_count", 0) if eda_summary else 0
    fraud_pct = eda_summary.get("fraud_percentage", 0.0) if eda_summary else 0.0
    legit_pct = max(0.0, 100.0 - float(fraud_pct)) if eda_summary else 0.0
    best_auc_str, best_auc_lbl = _get_best_test_roc_auc(cal_eval, eval_details, comp_report)

    k1, k2, k3, k4 = st.columns(4, gap="medium")
    with k1:
        st.markdown(
            f"""
            <div class="cc-kpi">
                <div class="cc-kpi-icon" style="background:rgba(6,182,212,0.14);border:1px solid rgba(32,217,242,0.3);">
                    <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="#20D9F2" stroke-width="2">
                        <ellipse cx="12" cy="5" rx="9" ry="3"/><path d="M3 5v14c0 1.66 4 3 9 3s9-1.34 9-3V5"/>
                        <path d="M3 12c0 1.66 4 3 9 3s9-1.34 9-3"/>
                    </svg>
                </div>
                <div>
                    <div class="cc-kpi-val">{total_tx:,}</div>
                    <div class="cc-kpi-lbl">Transactions</div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with k2:
        st.markdown(
            f"""
            <div class="cc-kpi">
                <div class="cc-kpi-icon" style="background:rgba(136,41,75,0.22);border:1px solid rgba(251,113,133,0.4);">
                    <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="#FB7185" stroke-width="2">
                        <path d="M10.29 3.86L1.82 18a2 2 0 0 0 1.71 3h16.94a2 2 0 0 0 1.71-3L13.71 3.86a2 2 0 0 0-3.42 0z"/>
                        <line x1="12" y1="9" x2="12" y2="13"/><line x1="12" y1="17" x2="12.01" y2="17"/>
                    </svg>
                </div>
                <div>
                    <div class="cc-kpi-val">{fraud_tx:,}</div>
                    <div class="cc-kpi-lbl">Fraudulent ({fraud_pct:.2f}%)</div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with k3:
        st.markdown(
            f"""
            <div class="cc-kpi">
                <div class="cc-kpi-icon" style="background:rgba(6,182,212,0.14);border:1px solid rgba(32,217,242,0.3);">
                    <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="#20D9F2" stroke-width="2">
                        <path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z"/>
                        <path d="M9 12l2 2 4-4"/>
                    </svg>
                </div>
                <div>
                    <div class="cc-kpi-val">{legit_pct:.2f}%</div>
                    <div class="cc-kpi-lbl">Legitimate</div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with k4:
        st.markdown(
            f"""
            <div class="cc-kpi">
                <div class="cc-kpi-icon" style="background:rgba(6,182,212,0.14);border:1px solid rgba(32,217,242,0.3);">
                    <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="#20D9F2" stroke-width="2">
                        <polyline points="22 7 13.5 15.5 8.5 10.5 2 17"/>
                        <polyline points="16 7 22 7 22 13"/>
                    </svg>
                </div>
                <div>
                    <div class="cc-kpi-val">{best_auc_str}</div>
                    <div class="cc-kpi-lbl">{best_auc_lbl}</div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    # Three-Panel Analytics Section: Fraud Risk Trend | Risk Distribution | Recent Alerts
    p1, p2, p3 = st.columns([1.15, 1.0, 1.05], gap="medium")

    with p1:
        labels, rates, mean_rate = _compute_partition_fraud_trend(cfg, eval_details=eval_details)
        fig_trend = go.Figure()
        if labels:
            fig_trend.add_trace(
                go.Scatter(
                    x=labels,
                    y=rates,
                    mode="lines+markers",
                    name="Fraud Rate (%)",
                    line={"color": "#20D9F2", "width": 2.5, "shape": "spline"},
                    marker={"size": 7, "color": "#20D9F2"},
                    fill="tozeroy",
                    fillcolor="rgba(32, 217, 242, 0.12)",
                )
            )
            fig_trend.add_hline(
                y=mean_rate,
                line_dash="dash",
                line_color="#64748B",
                annotation_text=f"Mean {mean_rate:.2f}%",
                annotation_font_color="#94A3B8",
            )
        fig_trend = style_plotly_fig(fig_trend, height=250, title="Fraud Risk Trend (Chronological Splits)")
        fig_trend.update_layout(margin={"l": 40, "r": 32, "t": 38, "b": 34})
        fig_trend.update_yaxes(ticksuffix="%", rangemode="tozero")
        st.plotly_chart(fig_trend, use_container_width=True)

    with p2:
        legit_tx = eda_summary.get("legitimate_count", 0) if eda_summary else 0
        fig_donut = go.Figure(
            go.Pie(
                labels=["Legitimate", "Fraud"],
                values=[legit_tx, fraud_tx] if (legit_tx + fraud_tx) > 0 else [1, 0],
                hole=0.68,
                domain={"x": [0.0, 0.72]},
                marker={"colors": ["#06B6D4", "#EF4444"]},
                textinfo="none",
                sort=False,
            )
        )
        fig_donut.add_annotation(
            x=0.36,
            y=0.5,
            text=f"<b>{fraud_pct:.2f}%</b><br><span style='font-size:11px;color:#94A3B8;'>Fraud</span>",
            showarrow=False,
            font={"size": 17, "color": "#FFFFFF"},
        )
        fig_donut = style_plotly_fig(fig_donut, height=250, title="Risk Distribution")
        fig_donut.update_layout(
            margin={"l": 14, "r": 14, "t": 38, "b": 14},
            legend={"orientation": "v", "x": 0.74, "y": 0.5, "bgcolor": "rgba(0,0,0,0)", "borderwidth": 0},
        )
        st.plotly_chart(fig_donut, use_container_width=True)

    with p3:
        with st.container(border=True):
            h_l, h_r = st.columns([1.4, 0.8])
            with h_l:
                st.markdown("**Recent Alerts**")
            with h_r:
                st.page_link("pages/2_Transaction_Monitoring.py", label="View All →")

            recent = history.get_recent(n=4) if cfg.database.enabled else []
            if recent:
                rows_html = []
                for r in recent:
                    cat = (r.risk_category or "Low Risk").lower()
                    dot = "cc-dot-red" if ("high" in cat or "critical" in cat) else ("cc-dot-amber" if "mod" in cat or "med" in cat else "cc-dot-cyan")
                    ts = r.timestamp.strftime("%m-%d %H:%M") if r.timestamp else "—"
                    rows_html.append(
                        f'<div class="cc-alert-row">'
                        f'<span class="cc-alert-left"><span class="{dot}"></span>'
                        f'<span>#{r.id} · {r.risk_category} ({r.risk_score:.2f})</span></span>'
                        f'<span class="cc-alert-time">{ts}</span></div>'
                    )
                st.markdown(f'<div style="min-height:192px;">{"".join(rows_html)}</div>', unsafe_allow_html=True)
            else:
                # Show real pipeline readiness / evaluation events (never fake alerts)
                sel_model = (eval_details or {}).get("selected_supervised_model", "None")
                st.markdown(
                    f"""
                    <div class="cc-alert-row">
                        <span class="cc-alert-left"><span class="cc-dot-cyan"></span><span>No live alerts logged yet</span></span>
                        <span class="cc-alert-time">DB ready</span>
                    </div>
                    <div class="cc-alert-row">
                        <span class="cc-alert-left"><span class="cc-dot-cyan"></span><span>Selected model: {sel_model}</span></span>
                        <span class="cc-alert-time">Val PR-AUC</span>
                    </div>
                    <div class="cc-alert-row">
                        <span class="cc-alert-left"><span class="cc-dot-amber"></span><span>Score a tx in Risk Assessment</span></span>
                        <span class="cc-alert-time">Action</span>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

    # Bottom Section: Quick Workspaces (left) + System Health (right)
    b_left, b_right = st.columns([2.15, 1.0], gap="medium")

    with b_left:
        with st.container(border=True):
            wl, wr = st.columns([2.5, 0.8])
            with wl:
                st.markdown("**Quick Workspaces**")
            with wr:
                st.page_link("pages/1_Overview.py", label="View All →")

            ws_cols = st.columns(6, gap="small")
            workspaces = [
                ("pages/1_Overview.py", "📊", "Executive Briefing"),
                ("pages/3_Fraud_Prediction.py", "🛡️", "Risk Assessment"),
                ("pages/2_Transaction_Monitoring.py", "🔍", "Investigation Queue"),
                ("pages/4_Model_Performance.py", "📈", "Model Evaluation"),
                ("pages/5_Explainable_AI.py", "🧠", "SHAP Attribution"),
                ("pages/6_Data_Insights.py", "🔬", "Data Research"),
            ]
            for col, (target, ico, title) in zip(ws_cols, workspaces):
                with col:
                    st.markdown(
                        f'<div class="cc-ws-tile"><div style="font-size:1.2rem;">{ico}</div>'
                        f'<div style="font-size:0.74rem;font-weight:600;color:#CBD5E1;margin-top:4px;">{title}</div></div>',
                        unsafe_allow_html=True,
                    )
                    st.page_link(target, label="Open →")

    with b_right:
        with st.container(border=True):
            hl, hr = st.columns([1.2, 1.0])
            with hl:
                st.markdown("**System Health**")
            with hr:
                hdr_color = "#34D399" if system_status == "Ready" else ("#F59E0B" if system_status == "Partially Ready" else "#FB7185")
                st.markdown(
                    f'<div style="text-align:right;font-size:0.78rem;font-weight:600;color:{hdr_color};">'
                    f'<span class="{dot_cls}"></span> {system_status}</div>',
                    unsafe_allow_html=True,
                )
            db_txt = "Connected" if cfg.database.enabled else "Disabled"
            hist_txt = "Available" if eda_summary else "Missing"
            eval_txt = "Available" if (cal_eval or eval_details or comp_report) else "Missing"
            shap_txt = "Available" if shap_ready else "Missing"
            pipe_txt = f"{n_features} Features" if (svc._preprocessor is not None and n_features > 0) else "Unavailable"
            api_txt = f"FastAPI :{cfg.api.port}"
            st.markdown(
                f"""
                <div class="cc-health-row"><span style="color:#94A3B8;">Models Loaded</span><span style="color:#F8FAFC;font-weight:600;">{len(loaded_models)}/4</span></div>
                <div class="cc-health-row"><span style="color:#94A3B8;">Feature Pipeline</span><span style="color:#F8FAFC;font-weight:600;">{pipe_txt}</span></div>
                <div class="cc-health-row"><span style="color:#94A3B8;">Database</span><span style="color:#20D9F2;font-weight:600;">{db_txt}</span></div>
                <div class="cc-health-row"><span style="color:#94A3B8;">Historical Reports</span><span style="color:#20D9F2;font-weight:600;">{hist_txt}</span></div>
                <div class="cc-health-row"><span style="color:#94A3B8;">Evaluation Reports</span><span style="color:#20D9F2;font-weight:600;">{eval_txt}</span></div>
                <div class="cc-health-row"><span style="color:#94A3B8;">SHAP Explainability</span><span style="color:#20D9F2;font-weight:600;">{shap_txt}</span></div>
                <div class="cc-health-row"><span style="color:#94A3B8;">Prediction API</span><span style="color:#CBD5E1;font-weight:600;">{api_txt}</span></div>
                """,
                unsafe_allow_html=True,
            )

    st.markdown(
        '<div class="cc-disclaimer">Research &amp; Demonstration Platform — FORTRESS provides decision-support '
        'risk signals on historical IEEE-CIS data, not proof of fraud or automated transaction blocking.</div>',
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()
