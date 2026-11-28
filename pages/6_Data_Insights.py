"""Page 6: Data Exploration & Statistical Research Workspace."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.utils.ui_theme import (
    load_json_report,
    render_hero_stat,
    render_kv_ledger,
    render_page_header,
    render_section_title,
    render_styled_table,
    style_plotly_fig,
)

st.set_page_config(page_title="Data Research | FORTRESS", page_icon="🔬", layout="wide")
render_page_header(
    "Data Exploration & Statistical Research Workspace",
    "Class Imbalance, Missingness Structure, Amount Moments & ProductCD Risk Patterns",
    tag="Data Research",
    status_pill="IEEE-CIS Schema Audit",
)

eda_summary = load_json_report("eda_summary.json")
quality_report = load_json_report("data_quality_report.json")

if not eda_summary:
    st.info(
        "No EDA report found (`artifacts/reports/eda_summary.json`). "
        "Place the IEEE-CIS dataset in `data/raw/` and run `python scripts/prepare_data.py`."
    )
    st.stop()

amt_stats = eda_summary.get("amount_stats", {})
s1, s2, s3 = st.columns([1.0, 1.0, 1.3], gap="medium")
with s1:
    render_hero_stat(
        "Sample Volume & Fraud Rate",
        f"{eda_summary.get('total_transactions', 0):,}",
        meta=f"{eda_summary.get('fraud_count', 0):,} fraud ({eda_summary.get('fraud_percentage', 0):.2f}%)",
        burgundy=True,
    )
with s2:
    render_hero_stat(
        "Raw Merged Columns",
        f"{eda_summary.get('n_columns', 0):,}",
        meta="Transaction + Identity left join",
    )
with s3:
    render_kv_ledger(
        [
            ("Amount Mean / Median", f"${amt_stats.get('mean', 0):,.2f} / ${amt_stats.get('median', 0):,.2f}", "cyan"),
            ("Amount Std / 95th Pct", f"${amt_stats.get('std', 0):,.2f} / ${amt_stats.get('q95', 0):,.2f}", "default"),
            ("Fraud vs Legit Mean", f"${amt_stats.get('fraud_mean', 0):,.2f} vs ${amt_stats.get('legit_mean', 0):,.2f}", "burgundy"),
        ]
    )

top_missing = eda_summary.get("top_missing_columns_pct", {})
prod_data = eda_summary.get("product_cd_breakdown", {})

render_section_title("Missingness Profile & ProductCD Fraud Patterns")
grid_l, grid_r = st.columns([1.25, 1.0], gap="medium")

with grid_l:
    if top_missing:
        miss_df = pd.DataFrame(
            list(top_missing.items()), columns=["Column", "Missing %"]
        ).sort_values("Missing %", ascending=True)
        fig_miss = px.bar(
            miss_df,
            x="Missing %",
            y="Column",
            orientation="h",
            color="Missing %",
            color_continuous_scale=["#06B6D4", "#88294B"],
        )
        st.plotly_chart(
            style_plotly_fig(fig_miss, height=520, title="Top 20 Columns by Missing Value (%)"),
            use_container_width=True,
        )

with grid_r:
    if prod_data:
        prod_df = pd.DataFrame(
            [
                {"ProductCD": k, "Transactions": v["count"], "Fraud Rate (%)": v["fraud_rate"]}
                for k, v in prod_data.items()
            ]
        )
        fig_p2 = px.bar(
            prod_df,
            x="ProductCD",
            y="Fraud Rate (%)",
            color="Fraud Rate (%)",
            color_continuous_scale=["#06B6D4", "#88294B"],
        )
        st.plotly_chart(
            style_plotly_fig(fig_p2, height=250, title="Fraud Rate (%) by ProductCD"),
            use_container_width=True,
        )
        fig_p1 = px.bar(
            prod_df,
            x="ProductCD",
            y="Transactions",
            color_discrete_sequence=["#20D9F2"],
        )
        st.plotly_chart(
            style_plotly_fig(fig_p1, height=250, title="Transaction Volume by ProductCD"),
            use_container_width=True,
        )

if amt_stats:
    render_section_title("Transaction Amount Distribution Moments (USD)")
    render_styled_table(pd.DataFrame([amt_stats]), float_decimals=2)

if quality_report:
    with st.expander("Full Data Quality Report (JSON)"):
        st.json(quality_report)
