"""Page 5: Feature Attribution & Model Interpretation Workspace."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.explainability.shap_explainer import FraudExplainer
from src.utils.config import Config
from src.utils.ui_theme import (
    get_cached_prediction_service,
    render_kv_ledger,
    render_page_header,
    render_styled_table,
    style_plotly_fig,
)

st.set_page_config(page_title="SHAP Attribution | FORTRESS", page_icon="🧠", layout="wide")
render_page_header(
    "Feature Attribution & Interpretability Workspace",
    "Global SHAP Feature Drivers & Per-Transaction Attribution Analysis",
    tag="Explainable AI",
    status_pill="SHAP Attribution",
)

cfg = Config()
svc = get_cached_prediction_service()
processed_dir = cfg.get_data_dir("processed")
explain_dir = cfg.get_artifacts_dir("explainability")

supervised = [m for m in svc.get_available_models() if m != "autoencoder"]
val_path = processed_dir / "X_val.npy"
compact_path = explain_dir / "shap_background_sample.npy"
bg_path = val_path if val_path.exists() else (compact_path if compact_path.exists() else None)

if not supervised or bg_path is None:
    st.info(
        "SHAP explanations require a trained supervised model and a validation background sample "
        "(`data/processed/X_val.npy` or `artifacts/explainability/shap_background_sample.npy`)."
    )
    st.stop()

X_val = np.load(bg_path)
feature_names = None
for fn_candidate in (processed_dir / "feature_names.json", explain_dir / "feature_names.json"):
    if fn_candidate.exists():
        with open(fn_candidate, "r", encoding="utf-8") as fh:
            feature_names = json.load(fh)
        break
if feature_names is None:
    feature_names = svc.get_feature_names() or None

sample_n = min(200, len(X_val))
X_bg = X_val[:sample_n]

top_l, top_r = st.columns([1.2, 1.0], gap="medium")
with top_l:
    selected_model_name = st.selectbox("Supervised Model to Explain", supervised)
    st.caption(
        "Anonymized IEEE-CIS features (`V1`–`V339`, `C1`–`C14`, `D1`–`D15`) retain their original column names. "
        "SHAP values measure model sensitivity, not causal proof."
    )
with top_r:
    render_kv_ledger(
        [
            ("Background Reference Sample", f"{sample_n} validation rows", "cyan"),
            ("Active Feature Space", f"{X_val.shape[1]} features", "default"),
            ("Validation Rows Available", f"{len(X_val):,} rows", "default"),
        ]
    )

model_wrapper = svc._models[selected_model_name]
estimator = getattr(model_wrapper, "model", model_wrapper)

try:
    explainer = FraudExplainer(estimator, X_bg, feature_names=feature_names)
except Exception as exc:
    st.warning(f"SHAP explainer unavailable for `{selected_model_name}`: {exc}")
    st.stop()

tab_global, tab_local = st.tabs(["Global Feature Drivers", "Local Transaction Attribution"])

with tab_global:
    try:
        imp = explainer.get_global_importance()
        imp_df = (
            pd.DataFrame(list(imp.items()), columns=["Feature", "Mean |SHAP|"])
            .sort_values("Mean |SHAP|", ascending=False)
            .head(20)
        )
        g_left, g_right = st.columns([1.4, 1.0], gap="medium")
        with g_left:
            fig = px.bar(
                imp_df.iloc[::-1],
                x="Mean |SHAP|",
                y="Feature",
                orientation="h",
                color="Mean |SHAP|",
                color_continuous_scale=["#11192C", "#06B6D4", "#20D9F2"],
            )
            st.plotly_chart(
                style_plotly_fig(fig, height=520, title=f"Top 20 Global Drivers — {selected_model_name}"),
                use_container_width=True,
            )
        with g_right:
            render_styled_table(imp_df.reset_index(drop=True), float_decimals=5)
    except Exception as exc:
        st.warning(f"Could not compute global SHAP importance: {exc}")

with tab_local:
    row_idx = st.slider("Select Validation Row Index", 0, len(X_val) - 1, 0)
    X_single = X_val[row_idx : row_idx + 1]
    try:
        top_feats = explainer.get_top_features(X_single, n=12)
        contrib_df = pd.DataFrame(top_feats, columns=["Feature", "SHAP Contribution", "Direction"])
        s_left, s_right = st.columns([1.35, 1.0], gap="medium")
        with s_left:
            fig_single = px.bar(
                contrib_df.iloc[::-1],
                x="SHAP Contribution",
                y="Feature",
                color="Direction",
                orientation="h",
                color_discrete_map={
                    "increases risk": "#88294B",
                    "decreases risk": "#06B6D4",
                    "increases fraud risk": "#88294B",
                    "decreases fraud risk": "#06B6D4",
                },
            )
            st.plotly_chart(
                style_plotly_fig(fig_single, height=430, title=f"Local Attribution — Validation Row #{row_idx}"),
                use_container_width=True,
            )
        with s_right:
            render_styled_table(contrib_df, float_decimals=5)
    except Exception as exc:
        st.warning(f"Single-row SHAP explanation failed: {exc}")
