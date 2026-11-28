"""Model evaluation CLI script for FORTRESS.

Implements an unbiased evaluation protocol:
- Model selection and decision-threshold optimization use ONLY validation data.
- Final performance metrics are computed on the held-out chronological test
  partition using already-selected models, calibration scalers, and thresholds.
- Handles single-class partitions, missing models, and non-finite outputs safely.
"""

from __future__ import annotations

import gc
import json
import sys
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.evaluation.comparison import ModelComparison
from src.evaluation.metrics import calculate_metrics
from src.evaluation.threshold_optimization import find_optimal_threshold
from src.models.autoencoder import AutoencoderTrainer
from src.models.baseline import LogisticRegressionModel
from src.models.random_forest import RandomForestModel
from src.models.xgboost_model import XGBoostModel
from src.risk.risk_engine import RiskEngine
from src.utils.config import Config
from src.utils.helpers import ensure_dir, timer
from src.utils.logging import get_logger

logger = get_logger("fortress.scripts.evaluate")


def _safe_eval(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_score: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """Compute imbalance-aware metrics, handling single-class partitions safely."""
    if len(np.unique(y_true)) < 2:
        logger.warning("Evaluated partition has only one class; AUC metrics unavailable.")
    return calculate_metrics(y_true, y_pred, y_score)


def run_evaluation(
    processed_dir: Path,
    models_dir: Path,
    reports_dir: Path,
) -> Dict[str, Any]:
    """Run validation-based selection/thresholding and final test evaluation."""
    ensure_dir(reports_dir)

    X_val = np.load(processed_dir / "X_val.npy")
    y_val = np.load(processed_dir / "y_val.npy")
    X_test = np.load(processed_dir / "X_test.npy")
    y_test = np.load(processed_dir / "y_test.npy")

    comparison = ModelComparison()
    details: Dict[str, Any] = {
        "partition_summary": {
            "validation": {
                "total_samples": int(len(y_val)),
                "positive_fraud_count": int(np.sum(y_val == 1)),
            },
            "test": {
                "total_samples": int(len(y_test)),
                "positive_fraud_count": int(np.sum(y_test == 1)),
            },
        },
        "models": {},
    }

    sup_models = {
        "logistic_regression": (LogisticRegressionModel, models_dir / "logistic_regression.joblib"),
        "random_forest": (RandomForestModel, models_dir / "random_forest.joblib"),
        "xgboost": (XGBoostModel, models_dir / "xgboost.joblib"),
    }

    best_sup_name: Optional[str] = None
    best_val_pr_auc = -1.0
    best_val_proba: Optional[np.ndarray] = None
    best_test_proba: Optional[np.ndarray] = None

    with timer("Evaluating supervised models (val tuning -> test evaluation)"):
        for name, (cls, path) in sup_models.items():
            if not path.exists():
                logger.info("Skipping missing model artifact: %s", path)
                continue
            try:
                model = cls().load(path)
                val_proba = model.predict_proba(X_val)[:, 1]
                test_proba = model.predict_proba(X_test)[:, 1]
                del model
                gc.collect()
            except Exception as exc:
                logger.exception("Failed evaluating model %s: %s", name, exc)
                continue

            if not (np.all(np.isfinite(val_proba)) and np.all(np.isfinite(test_proba))):
                logger.warning("Non-finite probabilities from %s; skipping.", name)
                continue

            # Optimize threshold on VALIDATION ONLY
            if len(np.unique(y_val)) >= 2:
                opt_thresh, best_val_f1 = find_optimal_threshold(y_val, val_proba, metric="f1")
            else:
                opt_thresh, best_val_f1 = 0.5, 0.0

            val_pred = (val_proba >= opt_thresh).astype(int)
            test_pred = (test_proba >= opt_thresh).astype(int)

            val_metrics = _safe_eval(y_val, val_pred, val_proba)
            test_metrics = _safe_eval(y_test, test_pred, test_proba)

            details["models"][name] = {
                "selected_threshold": float(opt_thresh),
                "validation_f1_at_threshold": float(best_val_f1),
                "validation_metrics": val_metrics,
                "test_metrics": test_metrics,
            }
            comparison.add_model(name, y_test, test_pred, test_proba)

            val_pr_auc = val_metrics.get("pr_auc")
            if val_pr_auc is not None and val_pr_auc > best_val_pr_auc:
                best_val_pr_auc = float(val_pr_auc)
                best_sup_name = name
                best_val_proba = val_proba
                best_test_proba = test_proba
            elif best_sup_name is None:
                best_sup_name = name
                best_val_proba = val_proba
                best_test_proba = test_proba

    details["selected_supervised_model"] = best_sup_name
    details["selection_criterion"] = "validation_pr_auc"

    # Autoencoder evaluation (threshold & normalization already fixed without test labels)
    ae_val_scores: Optional[np.ndarray] = None
    ae_test_scores: Optional[np.ndarray] = None
    ae_path = models_dir / "autoencoder.pt"
    if ae_path.exists():
        with timer("Evaluating autoencoder"):
            ae = AutoencoderTrainer().load(ae_path)
            ae_val_scores = ae.get_anomaly_scores(X_val)
            ae_test_scores = ae.get_anomaly_scores(X_test)
            ae_val_pred = ae.predict(X_val)
            ae_test_pred = ae.predict(X_test)
            ae_thr = ae.threshold
            ae_hist = getattr(ae, "training_history", {})
            del ae
            gc.collect()

            details["models"]["autoencoder"] = {
                "selected_threshold": float(ae_thr) if ae_thr is not None else None,
                "validation_metrics": _safe_eval(y_val, ae_val_pred, ae_val_scores),
                "test_metrics": _safe_eval(y_test, ae_test_pred, ae_test_scores),
                "history": ae_hist,
            }
            comparison.add_model("autoencoder", y_test, ae_test_pred, ae_test_scores)

    # Hybrid RiskEngine evaluation (calibrated on calibration set; threshold tuned on val only)
    risk_path = models_dir / "risk_engine.json"
    if best_val_proba is not None and best_test_proba is not None and risk_path.exists():
        with timer("Evaluating hybrid risk engine"):
            engine = RiskEngine.load(str(risk_path))
            val_ae = ae_val_scores if ae_val_scores is not None else [None] * len(best_val_proba)
            test_ae = ae_test_scores if ae_test_scores is not None else [None] * len(best_test_proba)

            hybrid_val_scores = np.array(
                [engine.calculate_risk_score(float(sp), None if ap is None else float(ap))
                 for sp, ap in zip(best_val_proba, val_ae)],
                dtype=np.float32,
            )
            hybrid_test_scores = np.array(
                [engine.calculate_risk_score(float(sp), None if ap is None else float(ap))
                 for sp, ap in zip(best_test_proba, test_ae)],
                dtype=np.float32,
            )

            if len(np.unique(y_val)) >= 2:
                opt_h_thr, best_h_val_f1 = find_optimal_threshold(y_val, hybrid_val_scores, metric="f1")
            else:
                opt_h_thr, best_h_val_f1 = 0.5, 0.0

            hybrid_val_pred = (hybrid_val_scores >= opt_h_thr).astype(int)
            hybrid_test_pred = (hybrid_test_scores >= opt_h_thr).astype(int)

            details["models"]["hybrid_risk_engine"] = {
                "selected_threshold": float(opt_h_thr),
                "validation_f1_at_threshold": float(best_h_val_f1),
                "base_supervised_model": best_sup_name,
                "uses_autoencoder": ae_test_scores is not None,
                "validation_metrics": _safe_eval(y_val, hybrid_val_pred, hybrid_val_scores),
                "test_metrics": _safe_eval(y_test, hybrid_test_pred, hybrid_test_scores),
            }
            comparison.add_model("hybrid_risk_engine", y_test, hybrid_test_pred, hybrid_test_scores)

    comparison.save_comparison(reports_dir / "model_comparison.json")
    with open(reports_dir / "evaluation_details.json", "w", encoding="utf-8") as fh:
        json.dump(details, fh, indent=2, default=str)

    logger.info("Evaluation complete. Reports saved to %s", reports_dir)
    return details


def main() -> None:
    cfg = Config()
    processed_dir = cfg.get_data_dir("processed")
    models_dir = cfg.get_model_dir()
    reports_dir = cfg.get_reports_dir()

    required = ["X_val.npy", "y_val.npy", "X_test.npy", "y_test.npy"]
    missing = [f for f in required if not (processed_dir / f).exists()]
    if missing:
        print(f"[ERROR] Missing processed evaluation files in {processed_dir}: {missing}. Run prepare_data.py first.")
        sys.exit(1)

    run_evaluation(processed_dir, models_dir, reports_dir)


if __name__ == "__main__":
    main()
