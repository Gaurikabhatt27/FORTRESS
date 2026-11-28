"""Model training CLI script for FORTRESS.

Trains enabled models sequentially (releasing memory between models),
selects the best supervised model using validation PR-AUC (Average Precision),
calibrates autoencoder anomaly normalization/threshold on the calibration
partition, calibrates the RiskEngine on the calibration partition, and saves
all artifacts + selection metadata.
"""

from __future__ import annotations

import gc
import json
import sys
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
from sklearn.metrics import average_precision_score

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.models.autoencoder import AutoencoderTrainer
from src.models.baseline import LogisticRegressionModel
from src.models.random_forest import RandomForestModel
from src.models.training import ModelTrainer
from src.models.xgboost_model import XGBoostModel
from src.risk.risk_engine import RiskEngine
from src.utils.config import Config
from src.utils.helpers import ensure_dir, set_random_seeds, timer
from src.utils.logging import get_logger

logger = get_logger("fortress.scripts.train")

_SUPERVISED_CLASSES = {
    "logistic_regression": LogisticRegressionModel,
    "random_forest": RandomForestModel,
    "xgboost": XGBoostModel,
}


def select_best_supervised_model(
    results: Dict[str, Any],
    X_val: np.ndarray,
    y_val: np.ndarray,
) -> tuple[Optional[str], Dict[str, Optional[float]]]:
    """Select the best succeeded supervised model by validation PR-AUC.

    Loads each succeeded model one at a time and releases it immediately after
    scoring to keep memory usage low.
    """
    val_pr_aucs: Dict[str, Optional[float]] = {}
    best_name: Optional[str] = None
    best_pr_auc = -1.0

    has_two_classes = len(np.unique(y_val)) >= 2
    if not has_two_classes:
        logger.warning("Validation labels contain a single class; PR-AUC cannot be computed.")

    for name, cls in _SUPERVISED_CLASSES.items():
        info = results.get(name, {})
        if info.get("status") != "success" or not info.get("path"):
            val_pr_aucs[name] = None
            continue

        model = cls().load(info["path"])
        try:
            y_proba = model.predict_proba(X_val)[:, 1]
            if not np.all(np.isfinite(y_proba)):
                logger.warning("Model %s produced non-finite probabilities; skipping selection.", name)
                val_pr_aucs[name] = None
            elif has_two_classes:
                pr_auc = float(average_precision_score(y_val, y_proba))
                val_pr_aucs[name] = pr_auc
                logger.info("Validation PR-AUC [%s]: %.6f", name, pr_auc)
                if pr_auc > best_pr_auc:
                    best_pr_auc = pr_auc
                    best_name = name
            else:
                val_pr_aucs[name] = None
                if best_name is None:
                    best_name = name
        finally:
            del model
            gc.collect()

    return best_name, val_pr_aucs


def main() -> None:
    cfg = Config()
    set_random_seeds(int(cfg.project.random_seed))

    processed_dir = cfg.get_data_dir("processed")
    models_dir = ensure_dir(cfg.get_model_dir())
    meta_dir = ensure_dir(cfg.get_artifacts_dir("metadata"))

    required = ["X_train.npy", "y_train.npy", "X_cal.npy", "y_cal.npy", "X_val.npy", "y_val.npy"]
    missing = [f for f in required if not (processed_dir / f).exists()]
    if missing:
        print(
            f"\n[ERROR] Processed data files missing in {processed_dir}: {missing}\n"
            "Run `python scripts/prepare_data.py` first."
        )
        sys.exit(1)

    X_train = np.load(processed_dir / "X_train.npy")
    y_train = np.load(processed_dir / "y_train.npy")
    X_cal = np.load(processed_dir / "X_cal.npy")
    y_cal = np.load(processed_dir / "y_cal.npy")
    X_val = np.load(processed_dir / "X_val.npy")
    y_val = np.load(processed_dir / "y_val.npy")

    feature_names = None
    fn_path = processed_dir / "feature_names.json"
    if fn_path.exists():
        with open(fn_path, "r", encoding="utf-8") as fh:
            feature_names = json.load(fh)

    with timer("Training enabled models sequentially"):
        trainer = ModelTrainer(config=cfg.to_dict(), models_dir=models_dir)
        results = trainer.train_all_models(
            X_train=X_train,
            y_train=y_train,
            X_val=X_val,
            y_val=y_val,
            feature_names=feature_names,
        )

    del X_train, y_train
    gc.collect()

    best_name, val_pr_aucs = select_best_supervised_model(results, X_val, y_val)

    # Calibrate autoencoder normalization & threshold on calibration partition
    ae_scores_cal = None
    ae_info = results.get("autoencoder", {})
    if ae_info.get("status") == "success" and ae_info.get("path"):
        ae = AutoencoderTrainer().load(ae_info["path"])
        ae.fit_normalization(X_cal, y_cal)
        ae.set_threshold(X_cal, y_cal)
        ae.save(ae_info["path"])
        ae_scores_cal = ae.get_anomaly_scores(X_cal)
        del ae
        gc.collect()

    # Calibrate RiskEngine on calibration partition using only the selected supervised model
    if best_name is not None:
        best_path = results[best_name]["path"]
        best_sup = _SUPERVISED_CLASSES[best_name]().load(best_path)
        sup_proba_cal = best_sup.predict_proba(X_cal)[:, 1]
        del best_sup
        gc.collect()

        risk_cfg = {
            "weights": {
                "supervised": float(cfg.risk_engine.supervised_weight),
                "anomaly": float(cfg.risk_engine.anomaly_weight),
            },
            "thresholds": {
                "low": float(cfg.risk_engine.risk_categories.low[1]),
                "moderate": float(cfg.risk_engine.risk_categories.moderate[1]),
                "high": float(cfg.risk_engine.risk_categories.high[1]),
            },
        }
        engine = RiskEngine(risk_cfg)
        engine.calibrate(sup_proba_cal, ae_scores_cal, y_cal)
        risk_path = models_dir / "risk_engine.json"
        engine.save(str(risk_path))
        logger.info("RiskEngine calibrated on calibration partition and saved to %s", risk_path)

    selection_report = {
        "selected_supervised_model": best_name,
        "selection_criterion": "validation_pr_auc (average_precision)",
        "validation_pr_aucs": val_pr_aucs,
        "model_statuses": {k: v.get("status") for k, v in results.items()},
    }
    with open(meta_dir / "model_selection.json", "w", encoding="utf-8") as fh:
        json.dump(selection_report, fh, indent=2)

    logger.info("Training pipeline complete. Selected supervised model: %s", best_name)


if __name__ == "__main__":
    main()
