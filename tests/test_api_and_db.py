"""Tests for SQLite prediction history and FastAPI endpoints."""

from __future__ import annotations

import numpy as np
import pandas as pd

from api.schemas import BatchPredictionInput, TransactionInput
from src.data.preprocessing import TransactionPreprocessor
from src.database.connection import init_db, reset as reset_db
from src.database.history import PredictionHistory
from src.models.baseline import LogisticRegressionModel


def test_database_prediction_history(tmp_path):
    reset_db()
    db_path = tmp_path / "test_fortress.db"
    cfg = {"database": {"enabled": True, "sqlite_path": str(db_path)}}
    init_db(cfg)

    history = PredictionHistory(cfg)
    rec_id = history.save_prediction(
        {
            "model_name": "xgboost",
            "fraud_probability": 0.72,
            "anomaly_score": 0.45,
            "risk_score": 0.639,
            "risk_category": "high",
            "prediction_label": "Fraud",
        },
        transaction_data={"TransactionAmt": 150.0},
    )
    assert rec_id is not None

    recent = history.get_recent(n=10)
    assert len(recent) == 1
    assert recent[0].model_name == "xgboost"

    stats = history.get_statistics()
    assert stats["total_predictions"] == 1
    history.clear_history()
    assert history.get_recent(n=10) == []
    reset_db()


def test_database_disabled_gracefully():
    reset_db()
    cfg = {"database": {"enabled": False}}
    history = PredictionHistory(cfg)
    assert history.save_prediction({"model_name": "x"}) is None
    assert history.get_recent() == []
    reset_db()


def test_fastapi_endpoints_with_mocked_artifacts(tmp_path, monkeypatch):
    # Create minimal real trained preprocessor + LR model in tmp_path
    rng = np.random.default_rng(42)
    df = pd.DataFrame(
        {
            "TransactionID": np.arange(1, 51),
            "isFraud": rng.choice([0, 1], size=50, p=[0.8, 0.2]),
            "TransactionDT": np.arange(50) * 100,
            "TransactionAmt": rng.uniform(10, 200, size=50),
            "ProductCD": rng.choice(["W", "H"], size=50),
        }
    )
    pp = TransactionPreprocessor(val_frac=0.0, test_frac=0.0)
    pp.fit(df)
    X = pp.transform(df)
    y = df["isFraud"].values
    pp_dir = tmp_path / "preprocessors"
    pp_dir.mkdir()
    pp.save(pp_dir / "preprocessor.joblib")

    lr = LogisticRegressionModel({"max_iter": 100})
    lr.train(X, y)
    models_dir = tmp_path / "models"
    models_dir.mkdir()
    lr.save(models_dir / "logistic_regression.joblib")

    import api.main as api_main
    from src.models.prediction import PredictionService

    svc = PredictionService(models_dir=models_dir, preprocessors_dir=pp_dir, primary_model="logistic_regression")
    svc._ensure_loaded()
    monkeypatch.setattr(api_main, "_prediction_service", svc)
    monkeypatch.setattr(api_main, "_history_service", PredictionHistory({"database": {"enabled": False}}))

    r_health = api_main.health_check()
    assert r_health.status == "ok"

    r_models = api_main.list_models()
    assert "logistic_regression" in r_models.available_models

    r_metrics = api_main.get_metrics()
    assert r_metrics.status in {"available", "not_trained"}

    r_pred = api_main.predict_single(
        TransactionInput(
            features={"TransactionAmt": 99.5, "TransactionDT": 500, "ProductCD": "W"},
            save_history=False,
        )
    )
    assert 0.0 <= r_pred.fraud_probability <= 1.0
    assert 0.0 <= r_pred.risk_score <= 1.0

    r_batch = api_main.predict_batch(
        BatchPredictionInput(
            transactions=[
                {"TransactionAmt": 20.0, "TransactionDT": 100, "ProductCD": "W"},
                {"TransactionAmt": 180.0, "TransactionDT": 200, "ProductCD": "H"},
            ],
            save_history=False,
        )
    )
    assert r_batch.count == 2
    assert len(r_batch.predictions) == 2


def test_operating_threshold_consistency_between_service_and_api(tmp_path, monkeypatch):
    import json
    import api.main as api_main
    from src.models.calibration import ProbabilityCalibrator
    from src.models.prediction import PredictionService

    rng = np.random.default_rng(123)
    df = pd.DataFrame(
        {
            "TransactionID": np.arange(1, 61),
            "isFraud": rng.choice([0, 1], size=60, p=[0.75, 0.25]),
            "TransactionDT": np.arange(60) * 100,
            "TransactionAmt": rng.uniform(10, 300, size=60),
            "ProductCD": rng.choice(["W", "H"], size=60),
        }
    )
    pp = TransactionPreprocessor(val_frac=0.0, test_frac=0.0)
    pp.fit(df)
    X = np.asarray(pp.transform(df), dtype=np.float32)
    y = df["isFraud"].values
    pp_dir = tmp_path / "preprocessors"
    pp_dir.mkdir()
    pp.save(pp_dir / "preprocessor.joblib")

    lr = LogisticRegressionModel({"max_iter": 200}).train(X, y)
    models_dir = tmp_path / "models"
    models_dir.mkdir()
    lr.save(models_dir / "logistic_regression.joblib")

    cal_dir = tmp_path / "calibration" / "v1"
    cal_dir.mkdir(parents=True)
    cal = ProbabilityCalibrator(method="sigmoid").fit(y, lr.predict_proba(X)[:, 1], model_name="logistic_regression")
    cal.save(cal_dir / "logistic_regression_calibrator.joblib")
    with open(cal_dir / "calibration_metadata.json", "w", encoding="utf-8") as fh:
        json.dump({"version": "v1", "models": {"logistic_regression": {"operating_threshold": 0.12}}}, fh)

    svc = PredictionService(
        models_dir=models_dir,
        preprocessors_dir=pp_dir,
        primary_model="logistic_regression",
        calibration_dir=cal_dir,
    )
    svc._ensure_loaded()
    monkeypatch.setattr(api_main, "_prediction_service", svc)
    monkeypatch.setattr(api_main, "_history_service", PredictionHistory({"database": {"enabled": False}}))

    tx = {"TransactionAmt": 200.0, "TransactionDT": 500, "ProductCD": "W"}
    svc_res = svc.predict(tx)
    api_res = api_main.predict_single(TransactionInput(features=tx, save_history=False))
    assert api_res.operating_threshold == 0.12
    assert api_res.prediction_label == svc_res.prediction_label
    assert api_res.is_calibrated is True
    assert api_res.raw_fraud_probability == svc_res.raw_fraud_probability


def test_metrics_endpoint_calibrated_report_and_error_handling(tmp_path, monkeypatch):
    import json
    import pytest
    from fastapi import HTTPException
    import api.main as api_main

    reports_dir = tmp_path / "reports"
    reports_dir.mkdir()

    class _FakeCfg:
        def get_reports_dir(self):
            return reports_dir

    monkeypatch.setattr(api_main, "_config", _FakeCfg())

    # 1. Missing report
    res_missing = api_main.get_metrics()
    assert res_missing.status == "not_trained"
    assert res_missing.metrics == {}

    # 2. Malformed JSON report
    report_path = reports_dir / "calibrated_test_evaluation.json"
    report_path.write_text("{not valid json", encoding="utf-8")
    with pytest.raises(HTTPException) as exc_info:
        api_main.get_metrics()
    assert exc_info.value.status_code == 500

    # 3. Valid calibrated report
    sample_report = {
        "calibration_version": "v1",
        "generated_at": "2026-11-28T17:49:28+00:00",
        "test_partition": {
            "total_samples": 59054,
            "positive_fraud_count": 2213,
            "fraud_prevalence": 0.037474,
            "n_features": 448,
        },
        "models": {
            "logistic_regression": {
                "calibration_method": "sigmoid",
                "operating_threshold": 0.20,
                "pr_auc": 0.163297,
                "roc_auc": 0.828996,
                "precision": 0.256435,
                "recall": 0.360145,
                "f1": 0.299568,
                "fpr": 0.040657,
                "brier_score": 0.05054,
                "log_loss": 0.298948,
                "ece_10_bins": 0.02694,
                "confusion_matrix": [[54530, 2311], [1416, 797]],
            },
            "random_forest": {
                "calibration_method": "sigmoid",
                "operating_threshold": 0.29,
                "pr_auc": 0.4769,
                "roc_auc": 0.874382,
                "precision": 0.588798,
                "recall": 0.389516,
                "f1": 0.46886,
                "fpr": 0.010591,
                "brier_score": 0.025591,
                "log_loss": 0.106749,
                "ece_10_bins": 0.003898,
                "confusion_matrix": [[56239, 602], [1351, 862]],
            },
            "xgboost": {
                "calibration_method": "sigmoid",
                "operating_threshold": 0.26,
                "pr_auc": 0.509022,
                "roc_auc": 0.893634,
                "precision": 0.532048,
                "recall": 0.461365,
                "f1": 0.494192,
                "fpr": 0.015798,
                "brier_score": 0.024801,
                "log_loss": 0.101703,
                "ece_10_bins": 0.006686,
                "confusion_matrix": [[55943, 898], [1192, 1021]],
            },
        },
    }
    report_path.write_text(json.dumps(sample_report), encoding="utf-8")
    res_ok = api_main.get_metrics()
    assert res_ok.status == "available"
    assert res_ok.metrics["evaluation_type"] == "calibrated held-out test evaluation"
    assert res_ok.metrics["test_partition"]["total_samples"] == 59054
    assert set(res_ok.metrics["models"].keys()) == {"logistic_regression", "random_forest", "xgboost"}
    assert res_ok.metrics["models"]["xgboost"]["operating_threshold"] == 0.26
    assert res_ok.metrics["models"]["xgboost"]["brier_score"] == 0.024801

