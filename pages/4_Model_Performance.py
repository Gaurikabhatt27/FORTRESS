"""Page 4: Quantitative Model Evaluation Laboratory."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.evaluation.comparison import ModelComparison
from src.evaluation.metrics import plot_confusion_matrix
from src.evaluation.threshold_optimization import plot_threshold_analysis
from src.utils.config import Config
from src.utils.ui_theme import (
    load_json_report,
    render_hero_stat,
    render_kv_ledger,
    render_page_header,
    render_section_title,
    render_styled_table,
    style_plotly_fig,
)

st.set_page_config(page_title="Model Evaluation | FORTRESS", page_icon="📈", layout="wide")
render_page_header(
    "Quantitative Model Evaluation Laboratory",
    "Comparative Held-Out Test Benchmarks, PR/ROC Curves, Threshold Tuning & Autoencoder Loss",
    tag="Evaluation Lab",
    status_pill="Chronological 70/10/10/10 Split",
)

cfg = Config()
comp_path = cfg.get_reports_dir() / "model_comparison.json"
details = load_json_report("evaluation_details.json")
cal_eval = load_json_report("calibrated_test_evaluation.json")

if not comp_path.exists() and not cal_eval:
    st.info(
        "No saved evaluation results found (`artifacts/reports/calibrated_test_evaluation.json` or `model_comparison.json`). "
        "Train and evaluate models first:\n"
        "1. `python scripts/prepare_data.py`\n"
        "2. `python scripts/train.py`\n"
        "3. `python scripts/evaluate.py`\n"
        "4. `python scripts/evaluate_calibrated.py`"
    )
    st.stop()

mc = ModelComparison.load_comparison(comp_path) if comp_path.exists() else None
comp_df = mc.get_comparison_table() if mc is not None else pd.DataFrame()

# Champion & Partition Briefing
if cal_eval and "models" in cal_eval:
    cal_models = cal_eval["models"]
    tp_info = cal_eval.get("test_partition", {})
    val_p = (details or {}).get("partition_summary", {}).get("validation", {})
    primary_name = max(cal_models.keys(), key=lambda k: cal_models[k].get("pr_auc", 0.0))
    primary_m = cal_models[primary_name]
    rf_m = cal_models.get("random_forest", {})
    top_l, top_r = st.columns([1.0, 1.35], gap="medium")
    with top_l:
        render_hero_stat(
            "Primary Model (Test PR-AUC)",
            str(primary_name),
            meta=(
                f"Test PR-AUC: {primary_m.get('pr_auc', 0.0):.4f} · "
                f"Calibrated ({primary_m.get('calibration_method', 'sigmoid')} @ {primary_m.get('operating_threshold', 0.26):.2f})"
                + (
                    f" · Note: random_forest leads Precision ({rf_m.get('precision', 0.0):.4f} vs {primary_m.get('precision', 0.0):.4f})"
                    if rf_m
                    else ""
                )
            ),
        )
    with top_r:
        render_kv_ledger(
            [
                ("Validation Partition (Selection & Thresholds)", f"{val_p.get('total_samples', 59054):,} rows ({val_p.get('positive_fraud_count', 1851):,} fraud)", "cyan"),
                ("Held-Out Test Partition (Calibrated)", f"{tp_info.get('total_samples', 0):,} rows ({tp_info.get('positive_fraud_count', 0):,} fraud, {tp_info.get('fraud_prevalence', 0.0)*100:.2f}%)", "burgundy"),
                ("Calibrated Supervised Models", f"{len(cal_models)} models (v{cal_eval.get('calibration_version', '1')}, {tp_info.get('n_features', 448)} features)", "default"),
            ]
        )
elif details and "partition_summary" in details:
    ps = details["partition_summary"]
    val_p = ps.get("validation", {})
    test_p = ps.get("test", {})
    top_l, top_r = st.columns([1.0, 1.35], gap="medium")
    with top_l:
        render_hero_stat(
            "Selected Supervised Model",
            str(details.get("selected_supervised_model", "N/A")),
            meta=f"Selection criterion: {details.get('selection_criterion', 'validation_pr_auc')}",
        )
    with top_r:
        render_kv_ledger(
            [
                ("Validation Partition (Selection & Thresholds)", f"{val_p.get('total_samples', 0):,} rows ({val_p.get('positive_fraud_count', 0)} fraud)", "cyan"),
                ("Held-Out Test Partition (Final Evaluation)", f"{test_p.get('total_samples', 0):,} rows ({test_p.get('positive_fraud_count', 0)} fraud)", "burgundy"),
                ("Models Evaluated", f"{len(comp_df)} architectures", "default"),
            ]
        )

if cal_eval and "models" in cal_eval:
    render_section_title("Held-Out Test Evaluation (Calibrated)")
    cal_rows = []
    for m_name, m_vals in cal_eval["models"].items():
        cal_rows.append(
            {
                "Model": m_name,
                "Calibration": m_vals.get("calibration_method", "N/A"),
                "Threshold": m_vals.get("operating_threshold", 0.0),
                "PR_AUC": m_vals.get("pr_auc", 0.0),
                "ROC_AUC": m_vals.get("roc_auc", 0.0),
                "Precision": m_vals.get("precision", 0.0),
                "Recall": m_vals.get("recall", 0.0),
                "F1": m_vals.get("f1", 0.0),
                "FPR": m_vals.get("fpr", 0.0),
                "Brier_Score": m_vals.get("brier_score", 0.0),
                "Log_Loss": m_vals.get("log_loss", 0.0),
                "ECE": m_vals.get("ece_10_bins", 0.0),
            }
        )
    cal_df = pd.DataFrame(cal_rows).sort_values("PR_AUC", ascending=False)
    render_styled_table(
        cal_df,
        bar_cols=["PR_AUC", "ROC_AUC", "F1"],
        float_decimals=4,
    )
    st.caption(
        "XGBoost is the primary model by held-out test PR-AUC (0.5090); "
        "Random Forest achieves higher precision (0.5888) and lower FPR (0.0106) at its fixed 0.29 threshold."
    )
elif not comp_df.empty:
    render_section_title("Held-Out Test Leaderboard")
    render_styled_table(
        comp_df.sort_values("PR_AUC", ascending=False),
        bar_cols=["PR_AUC", "ROC_AUC", "F1"],
        float_decimals=4,
    )

# Tabbed Quantitative Analysis
tab_curves, tab_cm, tab_ae = st.tabs(["PR & ROC Curves", "Confusion Matrix & Thresholds", "Autoencoder Training Loss"])

with tab_curves:
    if mc is not None:
        c1, c2 = st.columns(2, gap="medium")
        with c1:
            st.plotly_chart(style_plotly_fig(mc.plot_pr_comparison(), height=360), use_container_width=True)
        with c2:
            st.plotly_chart(style_plotly_fig(mc.plot_roc_comparison(), height=360), use_container_width=True)
        st.plotly_chart(style_plotly_fig(mc.plot_comparison_chart(), height=340), use_container_width=True)
    elif cal_eval and "models" in cal_eval:
        fig_bar = go.Figure()
        m_names = list(cal_eval["models"].keys())
        for metric_key, label_txt in [
            ("pr_auc", "PR-AUC"),
            ("roc_auc", "ROC-AUC"),
            ("precision", "Precision"),
            ("recall", "Recall"),
            ("f1", "F1"),
        ]:
            fig_bar.add_trace(
                go.Bar(
                    name=label_txt,
                    x=m_names,
                    y=[cal_eval["models"][m].get(metric_key, 0.0) for m in m_names],
                )
            )
        fig_bar.update_layout(barmode="group")
        st.plotly_chart(
            style_plotly_fig(fig_bar, height=380, title="Calibrated Held-Out Test Metric Comparison"),
            use_container_width=True,
        )
        st.caption("Full PR/ROC curve arrays (`model_comparison.json`) are omitted from lightweight deployment bundles.")
    else:
        st.info("`model_comparison.json` unavailable for curve plots.")

with tab_cm:
    cal_model_names = list(cal_eval.get("models", {}).keys()) if cal_eval else []
    mc_model_names = comp_df["Model"].tolist() if not comp_df.empty else []
    model_names = cal_model_names + [m for m in mc_model_names if m not in cal_model_names]
    if model_names:
        selected = st.selectbox("Inspect Model", model_names)
        if cal_eval and selected in cal_eval.get("models", {}):
            cm_vals = cal_eval["models"][selected]
            cm = np.asarray(cm_vals["confusion_matrix"], dtype=int)
            c_left, c_right = st.columns(2, gap="medium")
            with c_left:
                fig_cm = go.Figure(
                    data=go.Heatmap(
                        z=cm,
                        x=["Predicted Legit", "Predicted Fraud"],
                        y=["Actual Legit", "Actual Fraud"],
                        text=[[f"{v:,}" for v in row] for row in cm],
                        texttemplate="%{text}",
                        colorscale=[[0.0, "#0E1628"], [1.0, "#06B6D4"]],
                        showscale=False,
                    )
                )
                fig_cm = style_plotly_fig(
                    fig_cm,
                    height=360,
                    title=(
                        f"Calibrated Confusion Matrix — {selected} "
                        f"({cm_vals.get('calibration_method', 'sigmoid')} @ {cm_vals.get('operating_threshold', 0.0):.2f})"
                    ),
                )
                fig_cm.update_yaxes(autorange="reversed")
                st.plotly_chart(fig_cm, use_container_width=True)
            with c_right:
                bins = cm_vals.get("reliability_bins", [])
                if bins:
                    bx = [b["mean_predicted"] for b in bins]
                    by = [b["empirical_fraud_rate"] for b in bins]
                    fig_rel = go.Figure()
                    fig_rel.add_trace(
                        go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="Perfect", line={"dash": "dash", "color": "#64748B"})
                    )
                    fig_rel.add_trace(
                        go.Scatter(x=bx, y=by, mode="lines+markers", name="Calibrated", line={"color": "#20D9F2"})
                    )
                    fig_rel = style_plotly_fig(fig_rel, height=360, title=f"Held-Out Reliability Diagram — {selected}")
                    fig_rel.update_xaxes(title_text="Mean Predicted Probability", range=[0, 1])
                    fig_rel.update_yaxes(title_text="Empirical Fraud Rate", range=[0, 1])
                    st.plotly_chart(fig_rel, use_container_width=True)
                else:
                    st.info("Reliability bins unavailable.")
        elif mc is not None and selected in mc._models:
            m_data = mc._models[selected]
            y_true = np.asarray(m_data["y_true"])
            y_pred = np.asarray(m_data["y_pred"])
            y_proba = m_data.get("y_proba")

            c_left, c_right = st.columns(2, gap="medium")
            with c_left:
                st.plotly_chart(
                    style_plotly_fig(plot_confusion_matrix(y_true, y_pred), height=360),
                    use_container_width=True,
                )
            with c_right:
                if y_proba is not None:
                    st.plotly_chart(
                        style_plotly_fig(plot_threshold_analysis(y_true, np.asarray(y_proba)), height=360),
                        use_container_width=True,
                    )
                else:
                    st.info("Probability scores unavailable for threshold curve.")

with tab_ae:
    ae_details = (details.get("models", details) or {}).get("autoencoder", {}) if details else {}
    hist = ae_details.get("history", {}) if ae_details else {}
    train_loss = hist.get("train_loss", [])
    val_loss = hist.get("val_loss", [])
    if train_loss:
        fig_ae = go.Figure()
        fig_ae.add_trace(
            go.Scatter(y=train_loss, mode="lines+markers", name="Train MSE", line={"color": "#20D9F2"})
        )
        if val_loss:
            fig_ae.add_trace(
                go.Scatter(y=val_loss, mode="lines+markers", name="Val MSE", line={"color": "#88294B"})
            )
        fig_ae = style_plotly_fig(fig_ae, height=360, title="Autoencoder MSE Reconstruction Loss per Epoch")
        fig_ae.update_xaxes(title_text="Epoch")
        fig_ae.update_yaxes(title_text="MSE Loss")
        st.plotly_chart(fig_ae, use_container_width=True)
    else:
        st.info("Autoencoder training history is not present in `evaluation_details.json`.")
