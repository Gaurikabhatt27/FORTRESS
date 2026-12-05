"""Page 1: Executive Fraud Intelligence Briefing."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.database.connection import init_db
from src.database.history import PredictionHistory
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

st.set_page_config(page_title="Executive Briefing | FORTRESS", page_icon="📊", layout="wide")
render_page_header(
    "Executive Fraud Intelligence Briefing",
    "Historical IEEE-CIS Sample Telemetry, Held-Out Test Benchmarks & Live Scoring Activity",
    tag="Executive Briefing",
    status_pill="Historical vs Live Separated",
)

cfg = Config()
init_db({"database": cfg.database.to_dict()})
history = PredictionHistory({"database": cfg.database.to_dict()})

eda_summary = load_json_report("eda_summary.json")
cal_eval = load_json_report("calibrated_test_evaluation.json")
comparison_report = load_json_report("model_comparison.json")

# --- Top Asymmetric Briefing Strip ---
render_section_title("1. Historical Dataset Briefing (Training Sample)")
if eda_summary:
    amt_stats = eda_summary.get("amount_stats", {})
    b_left, b_mid, b_right = st.columns([1.0, 1.0, 1.25], gap="medium")
    with b_left:
        render_hero_stat(
            "Sample Fraud Prevalence",
            f"{eda_summary.get('fraud_percentage', 0):.2f}%",
            meta=f"{eda_summary.get('fraud_count', 0):,} fraud / {eda_summary.get('total_transactions', 0):,} total",
            burgundy=True,
        )
    with b_mid:
        amt_mean = amt_stats.get("mean")
        amt_med = amt_stats.get("median")
        render_hero_stat(
            "Mean Transaction Value",
            f"${amt_mean:,.2f}" if amt_mean is not None else "N/A",
            meta=f"Median ${amt_med:,.2f} · 95th pct ${amt_stats.get('q95', 0):,.2f}" if amt_med else None,
        )
    with b_right:
        render_kv_ledger(
            [
                ("Legitimate Transactions", f"{eda_summary.get('legitimate_count', 0):,}", "cyan"),
                ("Fraud Mean Amount", f"${amt_stats.get('fraud_mean', 0):,.2f}", "burgundy"),
                ("Legitimate Mean Amount", f"${amt_stats.get('legit_mean', 0):,.2f}", "default"),
                ("Raw Schema Columns", f"{eda_summary.get('n_columns', 0):,}", "default"),
            ]
        )

    # --- Asymmetric Analytics + Held-Out Test Leaderboard ---
    render_section_title("2. Distribution Profile & Held-Out Test Leaderboard")
    col_l, col_r = st.columns([1.0, 1.45], gap="medium")
    with col_l:
        if "fraud_mean" in amt_stats and "legit_mean" in amt_stats:
            fig_amt = px.bar(
                x=["Legitimate Mean", "Fraud Mean", "Overall Median"],
                y=[
                    amt_stats["legit_mean"],
                    amt_stats["fraud_mean"],
                    amt_stats.get("median", 0),
                ],
                color=["Legitimate", "Fraud", "Median"],
                color_discrete_sequence=["#06B6D4", "#88294B", "#20D9F2"],
            )
            fig_amt = style_plotly_fig(fig_amt, height=300, title="Transaction Amount Comparison (USD)")
            fig_amt.update_layout(showlegend=False)
            st.plotly_chart(fig_amt, use_container_width=True)
        else:
            fig_class = px.pie(
                names=["Legitimate", "Fraud"],
                values=[eda_summary.get("legitimate_count", 0), eda_summary.get("fraud_count", 0)],
                color_discrete_sequence=["#06B6D4", "#88294B"],
                hole=0.55,
            )
            st.plotly_chart(style_plotly_fig(fig_class, height=300, title="Class Distribution"), use_container_width=True)

    with col_r:
        if cal_eval and isinstance(cal_eval.get("models"), dict):
            rows = [
                {
                    "Model": name,
                    "Precision": vals.get("precision"),
                    "Recall": vals.get("recall"),
                    "F1": vals.get("f1"),
                    "PR-AUC": vals.get("pr_auc"),
                    "ROC-AUC": vals.get("roc_auc"),
                }
                for name, vals in cal_eval["models"].items()
                if isinstance(vals, dict)
            ]
            if rows:
                render_styled_table(
                    pd.DataFrame(rows).sort_values("PR-AUC", ascending=False),
                    bar_cols=["PR-AUC", "ROC-AUC"],
                    float_decimals=4,
                )
        elif comparison_report:
            models_data = comparison_report.get("models", comparison_report)
            if isinstance(models_data, dict):
                rows = [
                    {
                        "Model": name,
                        "Precision": vals.get("precision"),
                        "Recall": vals.get("recall"),
                        "F1": vals.get("f1"),
                        "PR-AUC": vals.get("pr_auc"),
                        "ROC-AUC": vals.get("roc_auc"),
                    }
                    for name, vals in models_data.items()
                    if isinstance(vals, dict)
                ]
                if rows:
                    render_styled_table(
                        pd.DataFrame(rows).sort_values("PR-AUC", ascending=False),
                        bar_cols=["PR-AUC", "ROC-AUC"],
                        float_decimals=4,
                    )
        else:
            st.info("No saved model evaluation results yet. Run `python scripts/train.py` and `python scripts/evaluate_calibrated.py`.")
else:
    st.info(
        "No historical dataset summary found (`artifacts/reports/eda_summary.json`). "
        "Place the IEEE-CIS CSVs in `data/raw/` and run `python scripts/prepare_data.py`."
    )

# --- Section 3: Live Prediction Activity ---
render_section_title("3. Live Prediction Activity (Persisted SQLite History)")
if not cfg.database.enabled:
    st.warning("Persistent prediction history is disabled in `configs/config.yaml`.")
else:
    stats = history.get_statistics()
    recent = history.get_recent(n=20)
    total_live = stats.get("total_predictions", 0)
    if total_live == 0:
        st.info("No live predictions recorded yet. Score a transaction on the **Risk Assessment** page.")
    else:
        col_stat, col_tbl = st.columns([1.0, 1.8], gap="medium")
        with col_stat:
            render_kv_ledger(
                [
                    ("Live Predictions Logged", f"{total_live:,}", "cyan"),
                    ("Mean Fraud Probability", f"{stats.get('avg_fraud_probability', 0.0):.4f}", "default"),
                    ("Mean Hybrid Risk Score", f"{stats.get('avg_risk_score', 0.0):.4f}", "burgundy"),
                ]
            )
            by_cat = stats.get("by_category") or stats.get("by_risk_category", {})
            if by_cat:
                fig_cat = px.bar(
                    x=list(by_cat.keys()),
                    y=list(by_cat.values()),
                    color=list(by_cat.keys()),
                    color_discrete_sequence=["#06B6D4", "#F59E0B", "#FB923C", "#88294B"],
                )
                fig_cat = style_plotly_fig(fig_cat, height=220, title="Risk Tier Distribution")
                fig_cat.update_layout(showlegend=False)
                st.plotly_chart(fig_cat, use_container_width=True)
        with col_tbl:
            recent_rows = [r.to_dict() for r in recent]
            recent_df = pd.DataFrame(recent_rows)[
                ["id", "timestamp", "model_name", "fraud_probability", "risk_score", "risk_category", "prediction_label"]
            ]
            render_styled_table(recent_df.head(10), badge_cols=["risk_category"], float_decimals=4)
