"""
Comprehensive metrics module for fraud detection evaluation.

Provides functions to calculate classification metrics, generate reports,
and create interactive visualizations for model performance analysis.
"""

from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import plotly.figure_factory as ff
import plotly.graph_objects as go
from sklearn.metrics import (
    auc,
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)


def calculate_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_proba: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """Calculate comprehensive classification metrics for fraud detection.

    Args:
        y_true: Ground truth binary labels (0 = legitimate, 1 = fraud).
        y_pred: Predicted binary labels.
        y_proba: Predicted probabilities for the positive class. Optional.

    Returns:
        Dictionary containing precision, recall, f1, roc_auc, pr_auc,
        confusion_matrix, fpr, and fnr.
    """
    y_true = np.asarray(y_true, dtype=int)
    y_pred = np.asarray(y_pred, dtype=int)

    unique_true = np.unique(y_true)
    single_class = len(unique_true) < 2

    # Confusion matrix metrics
    cm_metrics = calculate_confusion_matrix_metrics(y_true, y_pred)

    # Core classification metrics
    precision = cm_metrics["precision"]
    recall = cm_metrics["recall"]
    f1 = (
        2 * precision * recall / (precision + recall)
        if (precision + recall) > 0
        else 0.0
    )

    metrics: Dict[str, Any] = {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "confusion_matrix": cm_metrics["confusion_matrix"],
        "fpr": cm_metrics["fpr"],
        "fnr": cm_metrics["fnr"],
        "tn": cm_metrics["tn"],
        "fp": cm_metrics["fp"],
        "fn": cm_metrics["fn"],
        "tp": cm_metrics["tp"],
    }

    # Probability-based metrics
    if y_proba is not None:
        y_proba = np.asarray(y_proba, dtype=float)
        if single_class:
            metrics["roc_auc"] = float("nan")
            metrics["pr_auc"] = float("nan")
        else:
            try:
                metrics["roc_auc"] = float(roc_auc_score(y_true, y_proba))
            except ValueError:
                metrics["roc_auc"] = float("nan")
            try:
                metrics["pr_auc"] = float(average_precision_score(y_true, y_proba))
            except ValueError:
                metrics["pr_auc"] = float("nan")
    else:
        metrics["roc_auc"] = None
        metrics["pr_auc"] = None

    return metrics


def calculate_confusion_matrix_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> Dict[str, Any]:
    """Calculate confusion-matrix-derived metrics.

    Args:
        y_true: Ground truth binary labels.
        y_pred: Predicted binary labels.

    Returns:
        Dictionary with tn, fp, fn, tp, fpr, fnr, precision, and recall.
        Also includes the raw confusion_matrix as a 2×2 list.
    """
    y_true = np.asarray(y_true, dtype=int)
    y_pred = np.asarray(y_pred, dtype=int)

    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])

    tn, fp, fn, tp = cm.ravel() if cm.size == 4 else (0, 0, 0, 0)
    tn, fp, fn, tp = int(tn), int(fp), int(fn), int(tp)

    # False positive rate: FP / (FP + TN)
    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
    # False negative rate: FN / (FN + TP)
    fnr = fn / (fn + tp) if (fn + tp) > 0 else 0.0
    # Precision: TP / (TP + FP)
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    # Recall: TP / (TP + FN)
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0

    return {
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
        "fpr": float(fpr),
        "fnr": float(fnr),
        "precision": float(precision),
        "recall": float(recall),
        "confusion_matrix": cm.tolist(),
    }


def generate_classification_report(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_proba: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """Generate a comprehensive classification report for fraud detection.

    Combines sklearn's classification_report with additional fraud-specific
    metrics and probability-based scores.

    Args:
        y_true: Ground truth binary labels.
        y_pred: Predicted binary labels.
        y_proba: Predicted probabilities for the positive class. Optional.

    Returns:
        Comprehensive dictionary with per-class and overall metrics.
    """
    y_true = np.asarray(y_true, dtype=int)
    y_pred = np.asarray(y_pred, dtype=int)

    # sklearn classification report as dict
    target_names = ["Legitimate", "Fraud"]
    try:
        sk_report = classification_report(
            y_true,
            y_pred,
            target_names=target_names,
            output_dict=True,
            zero_division=0,
        )
    except ValueError:
        sk_report = {}

    core_metrics = calculate_metrics(y_true, y_pred, y_proba)

    report: Dict[str, Any] = {
        "per_class": sk_report,
        "overall": core_metrics,
        "support": {
            "total": int(len(y_true)),
            "positive": int(np.sum(y_true == 1)),
            "negative": int(np.sum(y_true == 0)),
            "predicted_positive": int(np.sum(y_pred == 1)),
            "predicted_negative": int(np.sum(y_pred == 0)),
        },
    }

    # Class imbalance ratio
    n_pos = int(np.sum(y_true == 1))
    n_neg = int(np.sum(y_true == 0))
    report["class_imbalance_ratio"] = n_neg / n_pos if n_pos > 0 else float("inf")

    return report


def plot_confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> go.Figure:
    """Create an interactive Plotly confusion matrix heatmap.

    Args:
        y_true: Ground truth binary labels.
        y_pred: Predicted binary labels.

    Returns:
        Plotly Figure with annotated confusion matrix heatmap.
    """
    y_true = np.asarray(y_true, dtype=int)
    y_pred = np.asarray(y_pred, dtype=int)

    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    labels = ["Legitimate", "Fraud"]

    # Annotation text with counts and percentages
    total = cm.sum()
    annotations: List[List[str]] = []
    for i in range(2):
        row: List[str] = []
        for j in range(2):
            count = cm[i][j]
            pct = count / total * 100 if total > 0 else 0
            row.append(f"{count}\n({pct:.1f}%)")
        annotations.append(row)

    fig = ff.create_annotated_heatmap(
        z=cm.tolist(),
        x=labels,
        y=labels,
        annotation_text=annotations,
        colorscale="Blues",
        showscale=True,
    )

    fig.update_layout(
        title="Confusion Matrix",
        xaxis_title="Predicted Label",
        yaxis_title="True Label",
        template="plotly_white",
    )
    # Reverse y-axis so that row 0 (Legitimate) is at the top
    fig.update_yaxes(autorange="reversed")

    return fig


def plot_roc_curve(
    y_true: np.ndarray,
    y_proba: np.ndarray,
) -> go.Figure:
    """Create an interactive ROC curve.

    Args:
        y_true: Ground truth binary labels.
        y_proba: Predicted probabilities for the positive class.

    Returns:
        Plotly Figure with ROC curve and AUC annotation.
    """
    y_true = np.asarray(y_true, dtype=int)
    y_proba = np.asarray(y_proba, dtype=float)

    unique_true = np.unique(y_true)
    if len(unique_true) < 2:
        fig = go.Figure()
        fig.add_annotation(
            text="ROC curve requires both positive and negative samples.",
            xref="paper",
            yref="paper",
            x=0.5,
            y=0.5,
            showarrow=False,
            font=dict(size=14),
        )
        fig.update_layout(title="ROC Curve (Insufficient Data)")
        return fig

    fpr_vals, tpr_vals, _ = roc_curve(y_true, y_proba)
    roc_auc_val = auc(fpr_vals, tpr_vals)

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=fpr_vals,
            y=tpr_vals,
            mode="lines",
            name=f"ROC (AUC = {roc_auc_val:.4f})",
            line=dict(color="darkorange", width=2),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=[0, 1],
            y=[0, 1],
            mode="lines",
            name="Random Baseline",
            line=dict(color="gray", width=1, dash="dash"),
        )
    )
    fig.update_layout(
        title=f"ROC Curve (AUC = {roc_auc_val:.4f})",
        xaxis_title="False Positive Rate",
        yaxis_title="True Positive Rate",
        template="plotly_white",
        legend=dict(x=0.6, y=0.1),
    )

    return fig


def plot_precision_recall_curve(
    y_true: np.ndarray,
    y_proba: np.ndarray,
) -> go.Figure:
    """Create an interactive Precision-Recall curve.

    Args:
        y_true: Ground truth binary labels.
        y_proba: Predicted probabilities for the positive class.

    Returns:
        Plotly Figure with Precision-Recall curve and AP annotation.
    """
    y_true = np.asarray(y_true, dtype=int)
    y_proba = np.asarray(y_proba, dtype=float)

    unique_true = np.unique(y_true)
    if len(unique_true) < 2:
        fig = go.Figure()
        fig.add_annotation(
            text="PR curve requires both positive and negative samples.",
            xref="paper",
            yref="paper",
            x=0.5,
            y=0.5,
            showarrow=False,
            font=dict(size=14),
        )
        fig.update_layout(title="Precision-Recall Curve (Insufficient Data)")
        return fig

    precision_vals, recall_vals, _ = precision_recall_curve(y_true, y_proba)
    ap_score = average_precision_score(y_true, y_proba)

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=recall_vals,
            y=precision_vals,
            mode="lines",
            name=f"PR Curve (AP = {ap_score:.4f})",
            line=dict(color="blue", width=2),
        )
    )

    # Baseline: prevalence of positive class
    prevalence = np.mean(y_true)
    fig.add_trace(
        go.Scatter(
            x=[0, 1],
            y=[prevalence, prevalence],
            mode="lines",
            name=f"Baseline (prevalence = {prevalence:.4f})",
            line=dict(color="gray", width=1, dash="dash"),
        )
    )

    fig.update_layout(
        title=f"Precision-Recall Curve (AP = {ap_score:.4f})",
        xaxis_title="Recall",
        yaxis_title="Precision",
        template="plotly_white",
        legend=dict(x=0.1, y=0.1),
    )

    return fig
