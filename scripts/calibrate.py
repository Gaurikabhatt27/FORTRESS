"""Fit and evaluate post-hoc probability calibrators for FORTRESS.

Fits sigmoid (Platt) and isotonic calibrators strictly on the calibration
partition (`cal`), compares them on the validation partition (`val`) using
Brier score, log loss, ECE, and reliability bins, selects the best calibrator
per model on `val`, computes validation-only operating thresholds and FPR
trade-offs, and saves versioned artifacts under `artifacts/calibration/v1/`.
"""

from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.evaluation.threshold_optimization import find_optimal_threshold
from src.models.baseline import LogisticRegressionModel
from src.models.calibration import ProbabilityCalibrator, compute_calibration_metrics
from src.models.random_forest import RandomForestModel
from src.models.xgboost_model import XGBoostModel
from src.utils.config import Config
from src.utils.helpers import ensure_dir
from src.utils.logging import get_logger

logger = get_logger("fortress.scripts.calibrate")

_SUPERVISED = {
    "logistic_regression": LogisticRegressionModel,
    "random_forest": RandomForestModel,
    "xgboost": XGBoostModel,
}


def _fpr_operating_points(
    y_true: np.ndarray, scores: np.ndarray, targets: List[float] | None = None
) -> Dict[str, Dict[str, float]]:
    if targets is None:
        targets = [0.005, 0.01, 0.02, 0.05]
    fpr, _, thr = roc_curve(y_true, scores)
    out: Dict[str, Dict[str, float]] = {}
    n_pos = max(int(np.sum(y_true == 1)), 1)
    for target in targets:
        idx = max(0, min(int(np.searchsorted(fpr, target, side="right")) - 1, len(thr) - 1))
        t_val = float(thr[idx])
        preds = (scores >= t_val).astype(int)
        tp = int(np.sum((preds == 1) & (y_true == 1)))
        fp = int(np.sum((preds == 1) & (y_true == 0)))
        prec = tp / max(tp + fp, 1)
        rec = tp / n_pos
        f1 = 2 * prec * rec / max(prec + rec, 1e-12)
        out[f"fpr_{target*100:.1f}pct"] = {
            "threshold": round(t_val, 6),
            "recall": round(rec, 6),
            "precision": round(prec, 6),
            "f1": round(f1, 6),
        }
    return out


def main() -> None:
    cfg = Config()
    processed_dir = cfg.get_data_dir("processed")
    models_dir = cfg.get_model_dir()
    reports_dir = ensure_dir(cfg.get_reports_dir())
    cal_dir = ensure_dir(cfg.get_artifacts_dir("calibration") / "v1")

    X_cal = np.load(processed_dir / "X_cal.npy")
    y_cal = np.load(processed_dir / "y_cal.npy")
    X_val = np.load(processed_dir / "X_val.npy")
    y_val = np.load(processed_dir / "y_val.npy")

    report: Dict[str, Any] = {
        "version": "v1",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "calibration_samples": int(len(y_cal)),
        "validation_samples": int(len(y_val)),
        "models": {},
    }
    metadata: Dict[str, Any] = {
        "version": "v1",
        "generated_at": report["generated_at"],
        "models": {},
    }

    for name, cls in _SUPERVISED.items():
        model_path = models_dir / f"{name}.joblib"
        if not model_path.exists():
            raise FileNotFoundError(f"Missing model artifact: {model_path}")

        model = cls().load(model_path)
        raw_cal = model.predict_proba(X_cal)[:, 1]
        raw_val = model.predict_proba(X_val)[:, 1]

        raw_val_metrics = compute_calibration_metrics(y_val, raw_val)
        candidates: Dict[str, Dict[str, Any]] = {}
        fitted_calibrators: Dict[str, ProbabilityCalibrator] = {}

        for method in ("sigmoid", "isotonic"):
            calibrator = ProbabilityCalibrator(method=method).fit(y_cal, raw_cal, model_name=name)
            cal_val = calibrator.predict_proba(raw_val)
            m = compute_calibration_metrics(y_val, cal_val)
            m["pr_auc"] = round(float(average_precision_score(y_val, cal_val)), 6)
            m["roc_auc"] = round(float(roc_auc_score(y_val, cal_val)), 6)
            candidates[method] = m
            fitted_calibrators[method] = calibrator

        # Select best method on validation using Brier score (tie-break: log_loss)
        best_method = min(
            ("sigmoid", "isotonic"),
            key=lambda meth: (candidates[meth]["brier_score"], candidates[meth]["log_loss"]),
        )
        best_calibrator = fitted_calibrators[best_method]
        best_cal_val = best_calibrator.predict_proba(raw_val)

        # Validation-only operating threshold on calibrated probabilities (F1-maximizing)
        opt_thr, opt_f1 = find_optimal_threshold(y_val, best_cal_val, metric="f1")
        raw_opt_thr, raw_opt_f1 = find_optimal_threshold(y_val, raw_val, metric="f1")
        fpr_targets = _fpr_operating_points(y_val, best_cal_val)

        cal_path = cal_dir / f"{name}_calibrator.joblib"
        best_calibrator.save(cal_path)

        report["models"][name] = {
            "selected_method": best_method,
            "raw_validation": raw_val_metrics,
            "sigmoid_validation": candidates["sigmoid"],
            "isotonic_validation": candidates["isotonic"],
            "operating_threshold_calibrated": round(float(opt_thr), 6),
            "validation_f1_calibrated": round(float(opt_f1), 6),
            "operating_threshold_raw": round(float(raw_opt_thr), 6),
            "validation_f1_raw": round(float(raw_opt_f1), 6),
            "fpr_operating_points_validation": fpr_targets,
        }
        metadata["models"][name] = {
            "calibrator_path": str(cal_path.relative_to(PROJECT_ROOT)).replace("\\", "/"),
            "method": best_method,
            "operating_threshold": round(float(opt_thr), 6),
            "raw_operating_threshold": round(float(raw_opt_thr), 6),
            "validation_brier_before": raw_val_metrics["brier_score"],
            "validation_brier_after": candidates[best_method]["brier_score"],
            "validation_ece_before": raw_val_metrics["ece"],
            "validation_ece_after": candidates[best_method]["ece"],
        }
        logger.info(
            "[%s] selected=%s | Brier: %.5f -> %.5f | ECE: %.4f -> %.4f | thr=%.4f (F1=%.4f)",
            name,
            best_method,
            raw_val_metrics["brier_score"],
            candidates[best_method]["brier_score"],
            raw_val_metrics["ece"],
            candidates[best_method]["ece"],
            opt_thr,
            opt_f1,
        )

    with open(cal_dir / "calibration_metadata.json", "w", encoding="utf-8") as fh:
        json.dump(metadata, fh, indent=2)
    with open(reports_dir / "calibration_report.json", "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2)
    logger.info("Calibration complete. Metadata -> %s", cal_dir / "calibration_metadata.json")


if __name__ == "__main__":
    main()
