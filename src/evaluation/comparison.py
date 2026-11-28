"""
Model comparison module for fraud detection.

Provides the ``ModelComparison`` class to aggregate metrics from multiple
models and produce side-by-side tables and overlay charts.
"""

import json
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from sklearn.metrics import (
    auc,
    average_precision_score,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)


class ModelComparison:
    """Collect and compare metrics across multiple fraud-detection models.

    Usage::

        mc = ModelComparison()
        mc.add_model("Logistic Regression", y_true, y_pred_lr, y_proba_lr)
        mc.add_model("XGBoost", y_true, y_pred_xgb, y_proba_xgb)
        df = mc.get_comparison_table()
    """

    def __init__(self) -> None:
        self._models: Dict[str, Dict[str, Any]] = {}

    # ------------------------------------------------------------------
    # Data ingestion
    # ------------------------------------------------------------------
    def add_model(
        self,
        name: str,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        y_proba: Optional[np.ndarray] = None,
    ) -> None:
        """Register a model's predictions for comparison.

        Args:
            name: Human-readable model name.
            y_true: Ground truth binary labels.
            y_pred: Predicted binary labels.
            y_proba: Predicted probabilities for the positive class. Optional.
        """
        y_true = np.asarray(y_true, dtype=int)
        y_pred = np.asarray(y_pred, dtype=int)
        y_proba_arr: Optional[np.ndarray] = (
            np.asarray(y_proba, dtype=float) if y_proba is not None else None
        )

        single_class = len(np.unique(y_true)) < 2

        precision = float(precision_score(y_true, y_pred, zero_division=0))
        recall_val = float(recall_score(y_true, y_pred, zero_division=0))
        f1 = float(f1_score(y_true, y_pred, zero_division=0))

        roc_auc_val: Optional[float] = None
        pr_auc_val: Optional[float] = None
        if y_proba_arr is not None and not single_class:
            try:
                roc_auc_val = float(roc_auc_score(y_true, y_proba_arr))
            except ValueError:
                pass
            try:
                pr_auc_val = float(average_precision_score(y_true, y_proba_arr))
            except ValueError:
                pass

        self._models[name] = {
            "y_true": y_true.tolist(),
            "y_pred": y_pred.tolist(),
            "y_proba": y_proba_arr.tolist() if y_proba_arr is not None else None,
            "precision": precision,
            "recall": recall_val,
            "f1": f1,
            "roc_auc": roc_auc_val,
            "pr_auc": pr_auc_val,
        }

    # ------------------------------------------------------------------
    # Comparison table
    # ------------------------------------------------------------------
    def get_comparison_table(self) -> pd.DataFrame:
        """Return a DataFrame comparing all registered models.

        Columns: Model, Precision, Recall, F1, ROC_AUC, PR_AUC.
        """
        rows: List[Dict[str, Any]] = []
        for name, m in self._models.items():
            rows.append(
                {
                    "Model": name,
                    "Precision": m["precision"],
                    "Recall": m["recall"],
                    "F1": m["f1"],
                    "ROC_AUC": m["roc_auc"],
                    "PR_AUC": m["pr_auc"],
                }
            )
        return pd.DataFrame(
            rows,
            columns=["Model", "Precision", "Recall", "F1", "ROC_AUC", "PR_AUC"],
        )

    # ------------------------------------------------------------------
    # Visualisations
    # ------------------------------------------------------------------
    def plot_comparison_chart(self) -> go.Figure:
        """Bar chart comparing key metrics across models.

        Returns:
            Plotly Figure with grouped bars for precision, recall, F1,
            ROC AUC, and PR AUC per model.
        """
        df = self.get_comparison_table()
        metric_cols = ["Precision", "Recall", "F1", "ROC_AUC", "PR_AUC"]

        fig = go.Figure()
        for col in metric_cols:
            fig.add_trace(
                go.Bar(
                    name=col,
                    x=df["Model"],
                    y=df[col].fillna(0),
                    text=df[col].apply(lambda v: f"{v:.4f}" if pd.notna(v) else "N/A"),
                    textposition="auto",
                )
            )

        fig.update_layout(
            barmode="group",
            title="Model Comparison — Key Metrics",
            xaxis_title="Model",
            yaxis_title="Score",
            template="plotly_white",
        )
        return fig

    def plot_roc_comparison(self) -> go.Figure:
        """Overlay ROC curves for all models.

        Returns:
            Plotly Figure with one ROC curve per model.
        """
        fig = go.Figure()

        for name, m in self._models.items():
            if m["y_proba"] is None or m["roc_auc"] is None:
                continue
            y_true = np.array(m["y_true"])
            y_proba = np.array(m["y_proba"])
            if len(np.unique(y_true)) < 2:
                continue
            fpr_vals, tpr_vals, _ = roc_curve(y_true, y_proba)
            roc_auc_val = auc(fpr_vals, tpr_vals)
            fig.add_trace(
                go.Scatter(
                    x=fpr_vals,
                    y=tpr_vals,
                    mode="lines",
                    name=f"{name} (AUC={roc_auc_val:.4f})",
                )
            )

        # Random baseline
        fig.add_trace(
            go.Scatter(
                x=[0, 1], y=[0, 1], mode="lines",
                name="Random Baseline",
                line=dict(dash="dash", color="gray"),
            )
        )

        fig.update_layout(
            title="ROC Curve Comparison",
            xaxis_title="False Positive Rate",
            yaxis_title="True Positive Rate",
            template="plotly_white",
        )
        return fig

    def plot_pr_comparison(self) -> go.Figure:
        """Overlay Precision-Recall curves for all models.

        Returns:
            Plotly Figure with one PR curve per model.
        """
        fig = go.Figure()

        for name, m in self._models.items():
            if m["y_proba"] is None or m["pr_auc"] is None:
                continue
            y_true = np.array(m["y_true"])
            y_proba = np.array(m["y_proba"])
            if len(np.unique(y_true)) < 2:
                continue
            prec_vals, rec_vals, _ = precision_recall_curve(y_true, y_proba)
            ap_val = average_precision_score(y_true, y_proba)
            fig.add_trace(
                go.Scatter(
                    x=rec_vals,
                    y=prec_vals,
                    mode="lines",
                    name=f"{name} (AP={ap_val:.4f})",
                )
            )

        fig.update_layout(
            title="Precision-Recall Curve Comparison",
            xaxis_title="Recall",
            yaxis_title="Precision",
            template="plotly_white",
        )
        return fig

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------
    def save_comparison(self, path: str) -> None:
        """Save the comparison data to a JSON file.

        Args:
            path: File path to write.
        """
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)

        serialisable: Dict[str, Any] = {}
        for name, m in self._models.items():
            serialisable[name] = {
                "y_true": m["y_true"],
                "y_pred": m["y_pred"],
                "y_proba": m["y_proba"],
                "precision": m["precision"],
                "recall": m["recall"],
                "f1": m["f1"],
                "roc_auc": m["roc_auc"],
                "pr_auc": m["pr_auc"],
            }

        with open(out_path, "w", encoding="utf-8") as fh:
            json.dump(serialisable, fh, indent=2)

    @classmethod
    def load_comparison(cls, path: str) -> "ModelComparison":
        """Load a previously saved comparison from JSON.

        Args:
            path: File path to read.

        Returns:
            Populated ``ModelComparison`` instance.
        """
        with open(Path(path), "r", encoding="utf-8") as fh:
            data = json.load(fh)

        mc = cls()
        for name, m in data.items():
            mc._models[name] = {
                "y_true": m["y_true"],
                "y_pred": m["y_pred"],
                "y_proba": m["y_proba"],
                "precision": m["precision"],
                "recall": m["recall"],
                "f1": m["f1"],
                "roc_auc": m.get("roc_auc"),
                "pr_auc": m.get("pr_auc"),
            }
        return mc
