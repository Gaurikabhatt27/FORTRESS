"""
Threshold optimization module for fraud detection.

Provides tools to find optimal classification thresholds, evaluate models
at multiple thresholds, visualize trade-offs, and estimate financial impact.
"""

from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import plotly.graph_objects as go
from sklearn.metrics import f1_score, precision_score, recall_score


def find_optimal_threshold(
    y_true: np.ndarray,
    y_proba: np.ndarray,
    metric: str = "f1",
    steps: int = 100,
) -> Tuple[float, float]:
    """Find the classification threshold that maximises the given metric.

    Args:
        y_true: Ground truth binary labels.
        y_proba: Predicted probabilities for the positive class.
        metric: One of ``'f1'``, ``'precision'``, ``'recall'``.
            Defaults to ``'f1'``.
        steps: Number of evenly spaced thresholds to evaluate between 0 and 1.

    Returns:
        Tuple of (optimal_threshold, best_metric_value).
    """
    y_true = np.asarray(y_true, dtype=int)
    y_proba = np.asarray(y_proba, dtype=float)

    metric_funcs = {
        "f1": lambda yt, yp: f1_score(yt, yp, zero_division=0),
        "precision": lambda yt, yp: precision_score(yt, yp, zero_division=0),
        "recall": lambda yt, yp: recall_score(yt, yp, zero_division=0),
    }
    if metric not in metric_funcs:
        raise ValueError(
            f"Unsupported metric '{metric}'. Choose from {list(metric_funcs.keys())}."
        )

    score_fn = metric_funcs[metric]
    thresholds = np.linspace(0.0, 1.0, steps + 1)

    best_threshold = 0.5
    best_score = -1.0

    for t in thresholds:
        y_pred_t = (y_proba >= t).astype(int)
        score = score_fn(y_true, y_pred_t)
        if score > best_score:
            best_score = score
            best_threshold = float(t)

    return best_threshold, float(best_score)


def evaluate_at_thresholds(
    y_true: np.ndarray,
    y_proba: np.ndarray,
    thresholds: List[float],
) -> List[Tuple[float, Dict[str, float]]]:
    """Evaluate classification metrics at each given threshold.

    Args:
        y_true: Ground truth binary labels.
        y_proba: Predicted probabilities for the positive class.
        thresholds: Iterable of threshold values to evaluate.

    Returns:
        List of (threshold, metrics_dict) tuples. Each metrics_dict contains
        precision, recall, f1, and predicted_positive_rate.
    """
    y_true = np.asarray(y_true, dtype=int)
    y_proba = np.asarray(y_proba, dtype=float)

    results: List[Tuple[float, Dict[str, float]]] = []
    for t in thresholds:
        y_pred_t = (y_proba >= t).astype(int)
        n_total = len(y_pred_t)
        metrics: Dict[str, float] = {
            "precision": float(precision_score(y_true, y_pred_t, zero_division=0)),
            "recall": float(recall_score(y_true, y_pred_t, zero_division=0)),
            "f1": float(f1_score(y_true, y_pred_t, zero_division=0)),
            "predicted_positive_rate": float(np.sum(y_pred_t) / n_total) if n_total else 0.0,
        }
        results.append((float(t), metrics))

    return results


def plot_threshold_analysis(
    y_true: np.ndarray,
    y_proba: np.ndarray,
    steps: int = 100,
) -> go.Figure:
    """Plot precision, recall, and F1 as a function of classification threshold.

    Args:
        y_true: Ground truth binary labels.
        y_proba: Predicted probabilities for the positive class.
        steps: Number of threshold steps to evaluate.

    Returns:
        Plotly Figure with precision, recall, and F1 curves against threshold.
    """
    y_true = np.asarray(y_true, dtype=int)
    y_proba = np.asarray(y_proba, dtype=float)

    thresholds = np.linspace(0.0, 1.0, steps + 1).tolist()
    results = evaluate_at_thresholds(y_true, y_proba, thresholds)

    t_vals = [r[0] for r in results]
    precision_vals = [r[1]["precision"] for r in results]
    recall_vals = [r[1]["recall"] for r in results]
    f1_vals = [r[1]["f1"] for r in results]

    # Find optimal F1 threshold
    best_idx = int(np.argmax(f1_vals))
    best_t = t_vals[best_idx]
    best_f1 = f1_vals[best_idx]

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=t_vals, y=precision_vals, mode="lines",
            name="Precision", line=dict(color="blue", width=2),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=t_vals, y=recall_vals, mode="lines",
            name="Recall", line=dict(color="green", width=2),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=t_vals, y=f1_vals, mode="lines",
            name="F1 Score", line=dict(color="red", width=2),
        )
    )
    # Mark optimal threshold
    fig.add_trace(
        go.Scatter(
            x=[best_t], y=[best_f1], mode="markers+text",
            name=f"Optimal (t={best_t:.3f}, F1={best_f1:.4f})",
            marker=dict(size=12, color="red", symbol="star"),
            text=[f"t={best_t:.3f}"],
            textposition="top right",
        )
    )

    fig.update_layout(
        title="Threshold Analysis: Precision / Recall / F1 vs Threshold",
        xaxis_title="Classification Threshold",
        yaxis_title="Metric Value",
        template="plotly_white",
        legend=dict(x=0.6, y=0.95),
    )

    return fig


def estimate_financial_impact(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    avg_fraud_amount: float,
    avg_legitimate_amount: float,
) -> Dict[str, float]:
    """Estimate financial impact of the fraud detection model.

    Calculates estimated savings from detected fraud and costs from false
    positives (blocked legitimate transactions) and missed fraud.

    Args:
        y_true: Ground truth binary labels.
        y_pred: Predicted binary labels.
        avg_fraud_amount: Average monetary amount of a fraudulent transaction.
        avg_legitimate_amount: Average monetary amount of a legitimate transaction.

    Returns:
        Dictionary with estimated savings, costs, and net benefit.
    """
    y_true = np.asarray(y_true, dtype=int)
    y_pred = np.asarray(y_pred, dtype=int)

    tp = int(np.sum((y_true == 1) & (y_pred == 1)))
    fp = int(np.sum((y_true == 0) & (y_pred == 1)))
    fn = int(np.sum((y_true == 1) & (y_pred == 0)))
    tn = int(np.sum((y_true == 0) & (y_pred == 0)))

    # Savings from correctly detected fraud
    fraud_savings = tp * avg_fraud_amount

    # Cost of missed fraud (false negatives)
    missed_fraud_cost = fn * avg_fraud_amount

    # Cost of blocking legitimate transactions (false positives)
    # Modelled as a fraction of transaction value (opportunity + customer friction)
    false_positive_cost = fp * avg_legitimate_amount * 0.05  # 5% friction cost

    # Revenue preserved from correctly approved legitimate transactions
    legitimate_revenue = tn * avg_legitimate_amount

    net_benefit = fraud_savings - missed_fraud_cost - false_positive_cost

    return {
        "true_positives": tp,
        "false_positives": fp,
        "false_negatives": fn,
        "true_negatives": tn,
        "fraud_savings": float(fraud_savings),
        "missed_fraud_cost": float(missed_fraud_cost),
        "false_positive_cost": float(false_positive_cost),
        "legitimate_revenue_preserved": float(legitimate_revenue),
        "net_benefit": float(net_benefit),
        "avg_fraud_amount": float(avg_fraud_amount),
        "avg_legitimate_amount": float(avg_legitimate_amount),
    }
