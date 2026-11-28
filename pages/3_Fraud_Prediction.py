"""Page 3: Dedicated Transaction Risk Assessment Workspace."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.database.connection import init_db
from src.database.history import PredictionHistory
from src.utils.config import Config
from src.utils.ui_theme import (
    get_cached_prediction_service,
    render_kv_ledger,
    render_page_header,
    render_section_title,
    render_styled_table,
    risk_badge_html,
    style_plotly_fig,
)

st.set_page_config(page_title="Risk Assessment | FORTRESS", page_icon="🛡️", layout="wide")
render_page_header(
    "Transaction Risk Assessment Workspace",
    "Real-Time Single-Transaction Scoring & Batch CSV Inference",
    tag="Inference Desk",
    status_pill="448-Feature Pipeline",
)

cfg = Config()
init_db({"database": cfg.database.to_dict()})
history = PredictionHistory({"database": cfg.database.to_dict()})
svc = get_cached_prediction_service()

available_models = svc.get_available_models()
supervised_models = [m for m in available_models if m != "autoencoder"]

if not supervised_models:
    st.error(
        "No trained supervised models are loaded from `artifacts/models/`. "
        "Run `python scripts/prepare_data.py` and `python scripts/train.py` first."
    )
    st.stop()

with st.container(border=True):
    ctrl1, ctrl2, ctrl3 = st.columns([1.8, 1.2, 1.0])
    with ctrl1:
        selected_model = st.selectbox("Primary Supervised Model", supervised_models, index=0)
    with ctrl2:
        st.markdown("<div style='height: 1.7rem;'></div>", unsafe_allow_html=True)
        save_to_db = st.checkbox("Persist prediction to history", value=bool(cfg.database.enabled))
    with ctrl3:
        st.markdown("<div style='height: 1.85rem;color:#94A3B8;font-size:0.8rem;'>"
                    f"Active schema: <strong style='color:#20D9F2;'>{len(svc.get_feature_names())}</strong> features</div>",
                    unsafe_allow_html=True)

tab_single, tab_batch = st.tabs(["Single Transaction Desk", "Batch CSV Inference"])

with tab_single:
    ws_left, ws_right = st.columns([1.15, 1.0], gap="large")

    with ws_left:
        render_section_title("Transaction Feature Vector")
        st.caption(
            "Core interpretable IEEE-CIS fields; unspecified columns from the 448-feature schema "
            "receive training fill values from the saved preprocessor."
        )
        with st.form("single_tx_form"):
            st.markdown("**Amount & Timing**")
            a1, a2, a3 = st.columns(3)
            with a1:
                tx_amt = st.number_input("TransactionAmt (USD)", min_value=0.0, value=125.50, step=10.0)
            with a2:
                tx_dt = st.number_input("TransactionDT (sec)", min_value=0, value=86400, step=3600)
            with a3:
                product_cd = st.selectbox("ProductCD", ["W", "H", "C", "S", "R"])

            st.markdown("**Card & Network**")
            b1, b2, b3 = st.columns(3)
            with b1:
                card1 = st.number_input("card1", min_value=1000, value=9500, step=100)
            with b2:
                card4 = st.selectbox("card4 (Network)", ["visa", "mastercard", "discover", "american express"])
            with b3:
                card6 = st.selectbox("card6 (Type)", ["debit", "credit", "charge card"])

            st.markdown("**Address, Email & Device**")
            d1, d2, d3 = st.columns(3)
            with d1:
                addr1 = st.number_input("addr1", min_value=0, value=315, step=1)
            with d2:
                p_email = st.text_input("P_emaildomain", value="gmail.com")
            with d3:
                device_type = st.selectbox("DeviceType", ["desktop", "mobile"])

            submitted = st.form_submit_button("Run Risk Assessment", type="primary", use_container_width=True)

    with ws_right:
        render_section_title("Live Risk Assessment Terminal")
        if submitted:
            raw_features = {
                "TransactionAmt": float(tx_amt),
                "TransactionDT": int(tx_dt),
                "ProductCD": product_cd,
                "card1": int(card1),
                "card4": card4,
                "card6": card6,
                "addr1": int(addr1),
                "P_emaildomain": p_email,
                "DeviceType": device_type,
            }
            try:
                result = svc.predict(raw_features, model_name=selected_model)
                label = result.prediction_label

                if save_to_db and cfg.database.enabled:
                    history.save_prediction(
                        {
                            "model_name": result.model_used,
                            "fraud_probability": result.fraud_probability,
                            "anomaly_score": result.anomaly_score,
                            "risk_score": result.risk_score,
                            "risk_category": result.risk_category,
                            "prediction_label": label,
                        },
                        transaction_data=raw_features,
                    )

                # Semi-circular Risk Gauge
                fig_gauge = go.Figure(
                    go.Indicator(
                        mode="gauge+number",
                        value=result.risk_score * 100.0,
                        number={"suffix": "%", "font": {"size": 34, "color": "#FFFFFF"}},
                        title={"text": "Hybrid Risk Score (0–100%)", "font": {"size": 13, "color": "#CBD5E1"}},
                        gauge={
                            "axis": {"range": [0, 100], "tickcolor": "#94A3B8"},
                            "bar": {"color": "#20D9F2"},
                            "bgcolor": "#09111F",
                            "bordercolor": "#1E293B",
                            "steps": [
                                {"range": [0, 30], "color": "rgba(16, 185, 129, 0.22)"},
                                {"range": [30, 60], "color": "rgba(245, 158, 11, 0.22)"},
                                {"range": [60, 85], "color": "rgba(249, 115, 22, 0.24)"},
                                {"range": [85, 100], "color": "rgba(136, 41, 75, 0.42)"},
                            ],
                        },
                    )
                )
                st.plotly_chart(style_plotly_fig(fig_gauge, height=230), use_container_width=True)

                st.markdown(
                    f'<div style="margin:0.4rem 0 0.65rem 0;">{risk_badge_html(result.risk_category)} '
                    f'<span style="color:#94A3B8;font-size:0.78rem;margin-left:8px;">Model: {result.model_used}</span></div>',
                    unsafe_allow_html=True,
                )
                anom_val = (
                    f"{result.anomaly_score:.4f}"
                    if result.anomaly_score is not None
                    else f"N/A ({result.anomaly_status})"
                )
                prob_label = (
                    "Calibrated Fraud Probability"
                    if result.calibrated_fraud_probability is not None
                    else "Supervised Fraud Probability"
                )
                ledger_rows = [
                    (prob_label, f"{result.fraud_probability:.4f}", "cyan"),
                    ("Autoencoder Anomaly (Supplementary)", anom_val, "default"),
                    ("Hybrid Risk Score (70:30)", f"{result.risk_score:.4f}", "burgundy"),
                    (f"Classification Label (@{result.operating_threshold:.2f})", label, "default"),
                ]
                if result.raw_fraud_probability is not None and result.calibrated_fraud_probability is not None:
                    ledger_rows.insert(1, ("Raw Supervised Score", f"{result.raw_fraud_probability:.4f}", "default"))
                render_kv_ledger(ledger_rows)
                st.caption(f"Timestamp: `{result.timestamp}` · Decision-support signal only.")
            except Exception as exc:
                st.error(f"Prediction failed: {exc}")
        else:
            st.info(
                "Configure transaction parameters on the left and click **Run Risk Assessment** "
                "to compute supervised fraud probability, autoencoder anomaly score, and calibrated risk tier."
            )

def build_batch_predictions_df(results: list) -> pd.DataFrame:
    """Format PredictionService.predict_batch() outputs for table display and CSV export."""
    return pd.DataFrame(
        [
            {
                "row_index": i,
                "fraud_probability": r.fraud_probability,
                "raw_fraud_probability": r.raw_fraud_probability,
                "prediction_label": r.prediction_label,
                "operating_threshold": r.operating_threshold,
                "is_calibrated": r.calibrated_fraud_probability is not None,
                "anomaly_score": r.anomaly_score,
                "anomaly_status": r.anomaly_status,
                "risk_score": r.risk_score,
                "risk_category": r.risk_category,
                "model_used": r.model_used,
            }
            for i, r in enumerate(results)
        ]
    )


with tab_batch:
    uploaded = st.file_uploader("Upload IEEE-CIS formatted CSV", type=["csv"])
    if uploaded is not None:
        batch_df = pd.read_csv(uploaded)
        st.write(f"Loaded {len(batch_df):,} rows × {batch_df.shape[1]} columns.")
        if st.button("Score Uploaded Batch", type="primary"):
            try:
                results = svc.predict_batch(batch_df, model_name=selected_model)
                out_df = build_batch_predictions_df(results)
                render_styled_table(
                    out_df.head(50),
                    badge_cols=["risk_category"],
                    bar_cols=["risk_score"],
                    float_decimals=4,
                )
                st.download_button(
                    "Download Predictions CSV",
                    data=out_df.to_csv(index=False).encode("utf-8"),
                    file_name="fortress_predictions.csv",
                    mime="text/csv",
                )
            except Exception as exc:
                st.error(f"Batch prediction failed: {exc}")
