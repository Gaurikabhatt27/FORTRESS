"""Page 2: Transaction Investigation & Risk Monitoring Console."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.database.connection import init_db
from src.database.history import PredictionHistory
from src.utils.config import Config
from src.utils.ui_theme import (
    render_kv_ledger,
    render_page_header,
    render_section_title,
    render_styled_table,
    risk_badge_html,
)

st.set_page_config(page_title="Investigation Queue | FORTRESS", page_icon="🔍", layout="wide")
render_page_header(
    "Transaction Investigation Console",
    "Master-Detail Surveillance Queue, Risk-Tier Filtering & Payload Inspection",
    tag="Operations Console",
    status_pill="SQLite Audit Log",
)

cfg = Config()
init_db({"database": cfg.database.to_dict()})
history = PredictionHistory({"database": cfg.database.to_dict()})

if not cfg.database.enabled:
    st.warning("Database persistence is disabled. Enable `database.enabled: true` in `configs/config.yaml` to monitor stored predictions.")
    st.stop()

records = history.get_recent(n=500)
if not records:
    st.info("No transactions have been scored and saved yet. Use **Risk Assessment** or the FastAPI `/predict` endpoint.")
    st.stop()

df = pd.DataFrame([r.to_dict() for r in records])

# Compact Filter Ribbon
with st.container(border=True):
    f1, f2, f3, f4 = st.columns([1.1, 1.1, 1.5, 0.7])
    with f1:
        categories = ["All"] + sorted(df["risk_category"].dropna().unique().tolist())
        selected_cat = st.selectbox("Risk Category", categories)
    with f2:
        statuses = ["All"] + sorted(df["prediction_label"].dropna().unique().tolist())
        selected_status = st.selectbox("Classification", statuses)
    with f3:
        search_id = st.text_input("Search ID / Model", "")

filtered = df.copy()
if selected_cat != "All":
    filtered = filtered[filtered["risk_category"] == selected_cat]
if selected_status != "All":
    filtered = filtered[filtered["prediction_label"] == selected_status]
if search_id.strip():
    q = search_id.strip().lower()
    filtered = filtered[
        filtered["id"].astype(str).str.contains(q)
        | filtered["model_name"].astype(str).str.lower().str.contains(q)
    ]

page_size = 15
total_rows = len(filtered)
total_pages = max(1, (total_rows + page_size - 1) // page_size)
with f4:
    page_num = st.number_input("Page", min_value=1, max_value=total_pages, value=1, step=1)

start = (page_num - 1) * page_size
end = start + page_size

# Master-Detail Investigation Split
master_col, detail_col = st.columns([1.45, 1.0], gap="large")

with master_col:
    render_section_title(f"Investigation Queue ({min(start + 1, total_rows)}–{min(end, total_rows)} of {total_rows})")
    display_cols = [
        "id",
        "model_name",
        "fraud_probability",
        "anomaly_score",
        "risk_score",
        "risk_category",
        "prediction_label",
    ]
    render_styled_table(
        filtered[display_cols].iloc[start:end],
        badge_cols=["risk_category"],
        bar_cols=["risk_score"],
        float_decimals=4,
    )

with detail_col:
    render_section_title("Case Dossier Inspector")
    if not filtered.empty:
        selected_id = st.selectbox("Inspect Record ID", filtered["id"].tolist())
        row = filtered[filtered["id"] == selected_id].iloc[0]

        st.markdown(
            f'<div style="margin-bottom:0.65rem;">{risk_badge_html(str(row["risk_category"]))} '
            f'<span style="color:#94A3B8;font-size:0.78rem;margin-left:8px;">{row["timestamp"]}</span></div>',
            unsafe_allow_html=True,
        )
        anom_str = f"{row['anomaly_score']:.4f}" if pd.notna(row["anomaly_score"]) else "N/A"
        render_kv_ledger(
            [
                ("Model Used", str(row["model_name"]), "cyan"),
                ("Fraud Probability", f"{row['fraud_probability']:.4f}", "default"),
                ("Autoencoder Anomaly", anom_str, "default"),
                ("Hybrid Risk Score", f"{row['risk_score']:.4f}", "burgundy"),
                ("Classification Label", str(row["prediction_label"]), "default"),
            ]
        )
        with st.expander("Transaction Payload (JSON)", expanded=True):
            st.json(row["transaction_data"] or {})
    else:
        st.info("No records match current filters.")
