"""Final post-calibration held-out test evaluation for FORTRESS.

Evaluates the already-trained 448-feature supervised models using the saved
v1 calibrators and fixed validation-selected operating thresholds from
``calibration_metadata.json``. No models, calibrators, or thresholds are
fitted or modified on test data.
"""

from __future__ import annotations

import csv
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.data.preprocessing import TransactionPreprocessor
from src.evaluation.metrics import calculate_metrics
from src.models.baseline import LogisticRegressionModel
from src.models.calibration import ProbabilityCalibrator, compute_calibration_metrics
from src.models.random_forest import RandomForestModel
from src.models.xgboost_model import XGBoostModel
from src.utils.config import Config
from src.utils.helpers import ensure_dir, timer
from src.utils.logging import get_logger

logger = get_logger("fortress.scripts.evaluate_calibrated")

_SUPERVISED_MODELS = {
    "logistic_regression": LogisticRegressionModel,
    "random_forest": RandomForestModel,
    "xgboost": XGBoostModel,
}


def run_calibrated_test_evaluation(
    processed_dir: Path,
    models_dir: Path,
    calibration_dir: Path,
    reports_dir: Path,
    preprocessors_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    """Evaluate calibrated models on held-out test data using fixed thresholds."""
    ensure_dir(reports_dir)

    X_test = np.load(processed_dir / "X_test.npy")
    y_test = np.load(processed_dir / "y_test.npy")

    if preprocessors_dir is not None:
        pp_path = preprocessors_dir / "preprocessor.joblib"
        if pp_path.exists():
            pp = TransactionPreprocessor.load(pp_path)
            expected_dim = len(pp.get_feature_names())
            if X_test.shape[1] != expected_dim:
                raise ValueError(
                    f"X_test has {X_test.shape[1]} features, preprocessor expects {expected_dim}"
                )

    meta_path = calibration_dir / "calibration_metadata.json"
    if not meta_path.exists():
        raise FileNotFoundError(f"Missing calibration metadata: {meta_path}")
    with open(meta_path, "r", encoding="utf-8") as fh:
        cal_meta = json.load(fh)

    n_test = int(len(y_test))
    n_fraud = int(np.sum(y_test == 1))
    prevalence = float(n_fraud / n_test) if n_test > 0 else 0.0

    results: Dict[str, Any] = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "calibration_version": cal_meta.get("version", "v1"),
        "test_partition": {
            "total_samples": n_test,
            "positive_fraud_count": n_fraud,
            "fraud_prevalence": round(prevalence, 6),
            "n_features": int(X_test.shape[1]),
        },
        "models": {},
    }

    csv_rows = []
    for name, cls in _SUPERVISED_MODELS.items():
        model_path = models_dir / f"{name}.joblib"
        cal_path = calibration_dir / f"{name}_calibrator.joblib"
        model_meta = cal_meta.get("models", {}).get(name, {})
        if "operating_threshold" not in model_meta:
            raise KeyError(f"Missing fixed operating_threshold for '{name}' in {meta_path}")

        fixed_threshold = float(model_meta["operating_threshold"])
        model = cls().load(model_path)
        calibrator = ProbabilityCalibrator.load(cal_path)

        raw_proba = np.asarray(model.predict_proba(X_test)[:, 1], dtype=np.float64)
        cal_proba = calibrator.predict_proba(raw_proba)
        y_pred = (cal_proba >= fixed_threshold).astype(int)

        clf_metrics = calculate_metrics(y_test, y_pred, cal_proba)
        cal_metrics = compute_calibration_metrics(y_test, cal_proba, n_bins=10)
        raw_cal_metrics = compute_calibration_metrics(y_test, raw_proba, n_bins=10)

        entry = {
            "calibration_method": calibrator.method,
            "operating_threshold": fixed_threshold,
            "test_fraud_prevalence": round(prevalence, 6),
            "mean_predicted_calibrated": cal_metrics["mean_predicted"],
            "mean_predicted_raw": raw_cal_metrics["mean_predicted"],
            "pr_auc": round(float(clf_metrics["pr_auc"]), 6),
            "average_precision": round(float(clf_metrics["pr_auc"]), 6),
            "roc_auc": round(float(clf_metrics["roc_auc"]), 6),
            "precision": round(float(clf_metrics["precision"]), 6),
            "recall": round(float(clf_metrics["recall"]), 6),
            "f1": round(float(clf_metrics["f1"]), 6),
            "fpr": round(float(clf_metrics["fpr"]), 6),
            "confusion_matrix": clf_metrics["confusion_matrix"],
            "brier_score": cal_metrics["brier_score"],
            "log_loss": cal_metrics["log_loss"],
            "ece_10_bins": cal_metrics["ece"],
            "raw_brier_score": raw_cal_metrics["brier_score"],
            "raw_log_loss": raw_cal_metrics["log_loss"],
            "raw_ece_10_bins": raw_cal_metrics["ece"],
            "reliability_bins": cal_metrics["reliability_bins"],
        }
        results["models"][name] = entry

        cm = clf_metrics["confusion_matrix"]
        csv_rows.append(
            {
                "model": name,
                "calibration_method": calibrator.method,
                "operating_threshold": fixed_threshold,
                "test_fraud_prevalence": round(prevalence, 6),
                "mean_predicted_calibrated": cal_metrics["mean_predicted"],
                "mean_predicted_raw": raw_cal_metrics["mean_predicted"],
                "pr_auc": entry["pr_auc"],
                "average_precision": entry["average_precision"],
                "roc_auc": entry["roc_auc"],
                "precision": entry["precision"],
                "recall": entry["recall"],
                "f1": entry["f1"],
                "fpr": entry["fpr"],
                "tn": cm[0][0],
                "fp": cm[0][1],
                "fn": cm[1][0],
                "tp": cm[1][1],
                "brier_score": entry["brier_score"],
                "log_loss": entry["log_loss"],
                "ece_10_bins": entry["ece_10_bins"],
                "raw_brier_score": entry["raw_brier_score"],
                "raw_log_loss": entry["raw_log_loss"],
                "raw_ece_10_bins": entry["raw_ece_10_bins"],
            }
        )

    json_path = reports_dir / "calibrated_test_evaluation.json"
    with open(json_path, "w", encoding="utf-8") as fh:
        json.dump(results, fh, indent=2)

    csv_path = reports_dir / "calibrated_test_evaluation.csv"
    if csv_rows:
        with open(csv_path, "w", encoding="utf-8", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(csv_rows[0].keys()))
            writer.writeheader()
            writer.writerows(csv_rows)

    logger.info("Calibrated test evaluation saved to %s and %s", json_path, csv_path)
    return results


def main() -> None:
    cfg = Config()
    with timer("Post-calibration held-out test evaluation"):
        run_calibrated_test_evaluation(
            processed_dir=cfg.get_data_dir("processed"),
            models_dir=cfg.get_model_dir(),
            calibration_dir=cfg.get_artifacts_dir("calibration") / "v1",
            reports_dir=cfg.get_reports_dir(),
            preprocessors_dir=cfg.get_preprocessors_dir(),
        )


if __name__ == "__main__":
    main()
