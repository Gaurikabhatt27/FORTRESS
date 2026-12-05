"""Tests for ML models, PyTorch Autoencoder, Evaluation, RiskEngine, and Orchestration."""

from __future__ import annotations

import json
import numpy as np
import pytest

from scripts.evaluate import run_evaluation
from scripts.train import select_best_supervised_model
from src.evaluation.metrics import calculate_metrics
from src.evaluation.threshold_optimization import find_optimal_threshold
from src.models.autoencoder import AutoencoderTrainer
from src.models.baseline import LogisticRegressionModel
from src.models.random_forest import RandomForestModel
from src.models.training import ModelTrainer
from src.models.xgboost_model import XGBoostModel
from src.risk.risk_engine import RiskEngine


@pytest.fixture
def synthetic_arrays():
    rng = np.random.default_rng(42)
    n_train, n_val, n_feat = 200, 80, 12
    X_train = rng.normal(0, 1, size=(n_train, n_feat)).astype(np.float32)
    y_train = rng.choice([0, 1], size=n_train, p=[0.85, 0.15])
    X_train[y_train == 1] += 1.5

    X_val = rng.normal(0, 1, size=(n_val, n_feat)).astype(np.float32)
    y_val = rng.choice([0, 1], size=n_val, p=[0.85, 0.15])
    X_val[y_val == 1] += 1.5
    return X_train, y_train, X_val, y_val


def test_supervised_models_train_predict_save_load(synthetic_arrays, tmp_path):
    X_train, y_train, X_val, y_val = synthetic_arrays

    lr = LogisticRegressionModel({"max_iter": 200})
    lr.train(X_train, y_train)
    lr_proba = lr.predict_proba(X_val)[:, 1]
    assert lr_proba.shape == (len(X_val),)
    assert np.all((lr_proba >= 0.0) & (lr_proba <= 1.0))

    rf = RandomForestModel({"n_estimators": 20, "max_depth": 5, "n_jobs": 1})
    rf.train(X_train, y_train)
    rf_path = tmp_path / "rf.joblib"
    rf.save(rf_path)
    rf2 = RandomForestModel()
    rf2.load(rf_path)
    assert np.allclose(rf.predict_proba(X_val), rf2.predict_proba(X_val))

    xgb = XGBoostModel({"n_estimators": 20, "max_depth": 3, "n_jobs": 1})
    xgb.train(X_train, y_train, X_val=X_val, y_val=y_val)
    xgb_proba = xgb.predict_proba(X_val)[:, 1]
    assert xgb_proba.shape == (len(X_val),)


def test_autoencoder_stable_normalization_and_save_load(synthetic_arrays, tmp_path):
    X_train, y_train, X_val, y_val = synthetic_arrays
    ae = AutoencoderTrainer(
        {
            "encoder_dims": [8, 4],
            "latent_dim": 2,
            "epochs": 3,
            "batch_size": 32,
            "patience": 2,
        }
    )
    ae.train(X_train, y_train, X_val=X_val, y_val=y_val)
    ae.fit_normalization(X_val, y_val)

    # Single sample vs different batch contexts must yield identical anomaly score
    single_score = ae.get_anomaly_scores(X_val[0:1])[0]
    batch_a_score = ae.get_anomaly_scores(X_val[:10])[0]
    batch_b_score = ae.get_anomaly_scores(np.vstack([X_val[0:1], X_train[:15]]))[0]
    assert np.isclose(single_score, batch_a_score, atol=1e-6)
    assert np.isclose(single_score, batch_b_score, atol=1e-6)

    scores = ae.get_anomaly_scores(X_val)
    assert np.all((scores >= 0.0) & (scores <= 1.0))

    # Empty array handling
    assert ae.get_anomaly_scores(np.empty((0, X_val.shape[1]), dtype=np.float32)).size == 0

    # Constant reconstruction errors must not cause NaN or division by zero
    ae._norm_low = 0.5
    ae._norm_high = 0.5
    const_scores = ae.get_anomaly_scores(X_val[:5])
    assert np.all(np.isfinite(const_scores))
    assert np.all(const_scores == 0.0)

    # Restore real calibration bounds and verify save/load preserves exact scores
    ae.fit_normalization(X_val, y_val)
    scores_before = ae.get_anomaly_scores(X_val)
    ae_path = tmp_path / "ae.pt"
    ae.save(ae_path)
    ae2 = AutoencoderTrainer().load(ae_path)
    scores_after = ae2.get_anomaly_scores(X_val)
    assert np.allclose(scores_before, scores_after, atol=1e-6)


def test_metrics_and_threshold_optimization(synthetic_arrays):
    _, _, _, y_val = synthetic_arrays
    rng = np.random.default_rng(7)
    y_proba = np.clip(y_val * 0.6 + rng.uniform(0, 0.4, size=len(y_val)), 0.0, 1.0)
    opt_t, best_f1 = find_optimal_threshold(y_val, y_proba, metric="f1", steps=20)
    assert 0.0 < opt_t < 1.0
    assert 0.0 <= best_f1 <= 1.0

    y_pred = (y_proba >= opt_t).astype(int)
    m = calculate_metrics(y_val, y_pred, y_proba)
    assert "pr_auc" in m
    assert "roc_auc" in m
    assert "fpr" in m


def test_risk_engine_calibration_clipping_and_save_load(tmp_path):
    engine = RiskEngine({"weights": {"supervised": 0.7, "anomaly": 0.3}})
    sup = np.array([0.1, 0.2, 0.5, 0.8])
    anom = np.array([0.1, 0.3, 0.6, 0.9])
    engine.calibrate(sup, anom)

    # Out-of-range inputs must still clip cleanly to [0, 1]
    out_of_range = engine.assess_transaction(1.5, 2.0)
    assert 0.0 <= out_of_range.risk_score <= 1.0

    # Save and load as JSON and verify identical scores & categories
    risk_path = tmp_path / "risk_engine.json"
    engine.save(str(risk_path))
    loaded = RiskEngine.load(str(risk_path))

    for sp, ap in [(0.15, 0.25), (0.75, 0.85), (0.4, None)]:
        orig = engine.assess_transaction(sp, ap)
        rest = loaded.assess_transaction(sp, ap)
        assert np.isclose(orig.risk_score, rest.risk_score, atol=1e-6)
        assert orig.risk_category == rest.risk_category


def test_model_trainer_respects_enabled_and_releases_memory(synthetic_arrays, tmp_path):
    X_train, y_train, X_val, y_val = synthetic_arrays
    cfg = {
        "models": {
            "logistic_regression": {"enabled": True, "max_iter": 100},
            "random_forest": {"enabled": False},
            "xgboost": {"enabled": False},
            "autoencoder": {"enabled": False},
        }
    }
    trainer = ModelTrainer(config=cfg, models_dir=tmp_path / "models")
    results = trainer.train_all_models(X_train, y_train, X_val, y_val)

    assert results["logistic_regression"]["status"] == "success"
    assert "model" not in results["logistic_regression"]  # released from memory
    assert results["random_forest"]["status"] == "disabled"
    assert results["xgboost"]["status"] == "disabled"
    assert results["autoencoder"]["status"] == "disabled"


def test_model_selection_by_val_pr_auc_and_evaluation_protocol(synthetic_arrays, tmp_path):
    X_train, y_train, X_val, y_val = synthetic_arrays
    processed_dir = tmp_path / "processed"
    models_dir = tmp_path / "models"
    reports_dir = tmp_path / "reports"
    processed_dir.mkdir()
    models_dir.mkdir()

    # Split val into val + test for end-to-end check
    mid = len(X_val) // 2
    np.save(processed_dir / "X_val.npy", X_val[:mid])
    np.save(processed_dir / "y_val.npy", y_val[:mid])
    np.save(processed_dir / "X_test.npy", X_val[mid:])
    np.save(processed_dir / "y_test.npy", y_val[mid:])

    lr = LogisticRegressionModel({"max_iter": 100}).train(X_train, y_train)
    lr_path = models_dir / "logistic_regression.joblib"
    lr.save(lr_path)

    rf = RandomForestModel({"n_estimators": 25, "max_depth": 5, "n_jobs": 1}).train(X_train, y_train)
    rf_path = models_dir / "random_forest.joblib"
    rf.save(rf_path)

    results = {
        "logistic_regression": {"status": "success", "path": str(lr_path)},
        "random_forest": {"status": "success", "path": str(rf_path)},
        "xgboost": {"status": "failed", "path": None},  # graceful missing/failed optional model
    }
    best_name, pr_aucs = select_best_supervised_model(results, X_val[:mid], y_val[:mid])
    assert best_name in {"logistic_regression", "random_forest"}
    assert pr_aucs["xgboost"] is None

    # Calibrate and save RiskEngine (without autoencoder -> graceful optional AE)
    best_model = (LogisticRegressionModel if best_name == "logistic_regression" else RandomForestModel)().load(
        results[best_name]["path"]
    )
    engine = RiskEngine()
    engine.calibrate(best_model.predict_proba(X_train)[:, 1], None, y_train)
    engine.save(str(models_dir / "risk_engine.json"))

    details = run_evaluation(processed_dir, models_dir, reports_dir)
    assert details["selected_supervised_model"] == best_name
    assert "test_metrics" in details["models"][best_name]
    assert "validation_metrics" in details["models"][best_name]
    assert details["models"]["hybrid_risk_engine"]["uses_autoencoder"] is False
    assert (reports_dir / "model_comparison.json").exists()
    assert (reports_dir / "evaluation_details.json").exists()


def test_prediction_service_loads_saved_feature_engineer_and_preprocessor(tmp_path):
    import pandas as pd
    from src.data.preprocessing import TransactionPreprocessor
    from src.features.engineering import FeatureEngineer
    from src.models.prediction import PredictionService

    rng = np.random.default_rng(42)
    df = pd.DataFrame(
        {
            "TransactionID": np.arange(1, 61),
            "isFraud": rng.choice([0, 1], size=60, p=[0.85, 0.15]),
            "TransactionDT": np.arange(60) * 3600,
            "TransactionAmt": rng.uniform(10.0, 300.0, size=60),
            "ProductCD": rng.choice(["W", "H"], size=60),
            "card1": rng.integers(1000, 9999, size=60),
            "addr1": rng.choice([100.0, 200.0, np.nan], size=60),
        }
    )

    fe = FeatureEngineer()
    df_fe = fe.fit_transform(df)
    pp = TransactionPreprocessor(val_frac=0.0, test_frac=0.0)
    pp.fit(df_fe)
    X_train = np.asarray(pp.transform(df_fe), dtype=np.float32)
    y_train = df["isFraud"].values

    pp_dir = tmp_path / "preprocessors"
    pp_dir.mkdir()
    fe.save(pp_dir / "feature_engineer.joblib")
    pp.save(pp_dir / "preprocessor.joblib")

    models_dir = tmp_path / "models"
    models_dir.mkdir()
    lr = LogisticRegressionModel({"max_iter": 100}).train(X_train, y_train)
    lr.save(models_dir / "logistic_regression.joblib")

    svc = PredictionService(
        models_dir=models_dir,
        preprocessors_dir=pp_dir,
        primary_model="logistic_regression",
    )
    svc._ensure_loaded()

    assert isinstance(svc._feature_engineer, FeatureEngineer)
    assert isinstance(svc._preprocessor, TransactionPreprocessor)
    assert svc.get_feature_names() == pp.get_feature_names()

    sample_tx = {
        "TransactionAmt": 125.50,
        "TransactionDT": 86400,
        "ProductCD": "W",
        "card1": 5000,
        "addr1": 100.0,
    }
    X_inf = svc._preprocess(pd.DataFrame([sample_tx]))
    assert X_inf.shape == (1, len(pp.get_feature_names()))

    result = svc.predict(sample_tx)
    assert 0.0 <= result.fraud_probability <= 1.0
    assert 0.0 <= result.risk_score <= 1.0
    assert result.model_used == "logistic_regression"


def test_model_comparison_save_load_and_plot(tmp_path):
    from src.evaluation.comparison import ModelComparison

    mc = ModelComparison()
    y_true = np.array([0, 0, 1, 1, 0, 1])
    y_pred = np.array([0, 0, 1, 0, 0, 1])
    y_proba = np.array([0.1, 0.2, 0.8, 0.4, 0.15, 0.9])
    mc.add_model("xgboost", y_true, y_pred, y_proba)

    path = tmp_path / "model_comparison.json"
    mc.save_comparison(str(path))
    loaded = ModelComparison.load_comparison(str(path))
    df = loaded.get_comparison_table()

    assert list(df.columns) == ["Model", "Precision", "Recall", "F1", "ROC_AUC", "PR_AUC"]
    assert df["Model"].tolist() == ["xgboost"]
    fig = loaded.plot_comparison_chart()
    assert len(fig.data) == 5


def test_calibration_artifact_save_load_and_prediction_service(tmp_path):
    import json
    import pandas as pd
    from src.data.preprocessing import TransactionPreprocessor
    from src.models.calibration import ProbabilityCalibrator, compute_calibration_metrics
    from src.models.prediction import PredictionService

    rng = np.random.default_rng(7)
    df = pd.DataFrame(
        {
            "TransactionID": np.arange(1, 81),
            "isFraud": rng.choice([0, 1], size=80, p=[0.8, 0.2]),
            "TransactionDT": np.arange(80) * 1200,
            "TransactionAmt": rng.uniform(5.0, 400.0, size=80),
            "ProductCD": rng.choice(["W", "H"], size=80),
        }
    )
    pp = TransactionPreprocessor(val_frac=0.0, test_frac=0.0)
    pp.fit(df)
    X = np.asarray(pp.transform(df), dtype=np.float32)
    y = df["isFraud"].values

    pp_dir = tmp_path / "preprocessors"
    pp_dir.mkdir()
    pp.save(pp_dir / "preprocessor.joblib")

    models_dir = tmp_path / "models"
    models_dir.mkdir()
    lr = LogisticRegressionModel({"max_iter": 200}).train(X, y)
    lr.save(models_dir / "logistic_regression.joblib")

    raw_probs = lr.predict_proba(X)[:, 1]
    for method in ("sigmoid", "isotonic"):
        cal = ProbabilityCalibrator(method=method).fit(y, raw_probs, model_name="logistic_regression")
        cal_probs = cal.predict_proba(raw_probs)
        assert cal_probs.shape == raw_probs.shape
        assert np.all((cal_probs >= 0.0) & (cal_probs <= 1.0))
        metrics = compute_calibration_metrics(y, cal_probs)
        assert "brier_score" in metrics and "ece" in metrics

    cal_dir = tmp_path / "calibration" / "v1"
    cal_dir.mkdir(parents=True)
    sig = ProbabilityCalibrator(method="sigmoid").fit(y, raw_probs, model_name="logistic_regression")
    sig.save(cal_dir / "logistic_regression_calibrator.joblib")
    # Set operating_threshold=0.05 so calibrated prob triggers Fraud even below 0.5
    with open(cal_dir / "calibration_metadata.json", "w", encoding="utf-8") as fh:
        json.dump({"version": "v1", "models": {"logistic_regression": {"operating_threshold": 0.05}}}, fh)

    svc = PredictionService(
        models_dir=models_dir,
        preprocessors_dir=pp_dir,
        primary_model="logistic_regression",
        calibration_dir=cal_dir,
    )
    res = svc.predict({"TransactionAmt": 150.0, "TransactionDT": 1000, "ProductCD": "W"})
    assert res.raw_fraud_probability is not None
    assert res.calibrated_fraud_probability is not None
    assert res.fraud_probability == res.calibrated_fraud_probability
    assert res.operating_threshold == 0.05
    expected_label = "Fraud" if res.fraud_probability >= 0.05 else "Legitimate"
    assert res.prediction_label == expected_label


def test_prediction_service_schema_mismatch_and_ae_error_status(tmp_path):
    import pandas as pd
    import pytest
    from src.data.preprocessing import TransactionPreprocessor
    from src.models.prediction import PredictionService

    rng = np.random.default_rng(11)
    df = pd.DataFrame(
        {
            "TransactionID": np.arange(1, 41),
            "isFraud": rng.choice([0, 1], size=40, p=[0.8, 0.2]),
            "TransactionDT": np.arange(40) * 600,
            "TransactionAmt": rng.uniform(10.0, 200.0, size=40),
            "ProductCD": rng.choice(["W", "H"], size=40),
        }
    )
    pp = TransactionPreprocessor(val_frac=0.0, test_frac=0.0)
    pp.fit(df)
    pp_dir = tmp_path / "preprocessors"
    pp_dir.mkdir()
    pp.save(pp_dir / "preprocessor.joblib")

    # Train LR on 5 features (mismatch vs 2-feature preprocessor)
    models_dir = tmp_path / "models"
    models_dir.mkdir()
    X_wrong = rng.normal(size=(40, 5)).astype(np.float32)
    y_wrong = rng.choice([0, 1], size=40, p=[0.8, 0.2])
    lr_wrong = LogisticRegressionModel({"max_iter": 100}).train(X_wrong, y_wrong)
    lr_wrong.save(models_dir / "logistic_regression.joblib")

    svc_bad = PredictionService(models_dir=models_dir, preprocessors_dir=pp_dir, primary_model="logistic_regression")
    with pytest.raises(ValueError, match="Feature-schema mismatch"):
        svc_bad._ensure_loaded()

    # Now match feature count (2) and inject failing autoencoder
    X_ok = np.asarray(pp.transform(df), dtype=np.float32)
    lr_ok = LogisticRegressionModel({"max_iter": 100}).train(X_ok, y_wrong)
    lr_ok.save(models_dir / "logistic_regression.joblib")

    svc_ok = PredictionService(models_dir=models_dir, preprocessors_dir=pp_dir, primary_model="logistic_regression")
    svc_ok._ensure_loaded()

    class _BrokenAE:
        def get_anomaly_scores(self, _x):
            raise RuntimeError("boom")

    svc_ok._models["autoencoder"] = _BrokenAE()
    res = svc_ok.predict({"TransactionAmt": 50.0, "TransactionDT": 600, "ProductCD": "W"})
    assert res.anomaly_score is None
    assert res.anomaly_status == "error: RuntimeError"


def test_calibrated_test_evaluation_fixed_thresholds_and_serialization(tmp_path):
    import csv
    import json
    from scripts.evaluate_calibrated import run_calibrated_test_evaluation
    from src.models.calibration import ProbabilityCalibrator

    rng = np.random.default_rng(99)
    n_train, n_test, n_feat = 80, 40, 6
    X_train = rng.normal(size=(n_train, n_feat)).astype(np.float32)
    y_train = (X_train[:, 0] + rng.normal(scale=0.5, size=n_train) > 0.3).astype(np.int64)
    X_test = rng.normal(size=(n_test, n_feat)).astype(np.float32)
    y_test = (X_test[:, 0] + rng.normal(scale=0.5, size=n_test) > 0.3).astype(np.int64)

    processed_dir = tmp_path / "processed"
    processed_dir.mkdir()
    np.save(processed_dir / "X_test.npy", X_test)
    np.save(processed_dir / "y_test.npy", y_test)

    models_dir = tmp_path / "models"
    models_dir.mkdir()
    cal_dir = tmp_path / "calibration" / "v1"
    cal_dir.mkdir(parents=True)
    reports_dir = tmp_path / "reports"

    fixed_thresholds = {
        "logistic_regression": 0.20,
        "random_forest": 0.29,
        "xgboost": 0.26,
    }
    meta = {"version": "v1", "models": {}}
    fit_timestamps = {}

    lr = LogisticRegressionModel({"max_iter": 200}).train(X_train, y_train)
    lr.save(models_dir / "logistic_regression.joblib")
    rf = RandomForestModel({"n_estimators": 10, "max_depth": 4, "n_jobs": 1}).train(X_train, y_train)
    rf.save(models_dir / "random_forest.joblib")
    xgb = XGBoostModel({"n_estimators": 10, "max_depth": 3, "n_jobs": 1}).train(X_train, y_train)
    xgb.save(models_dir / "xgboost.joblib")

    for name, mdl in [("logistic_regression", lr), ("random_forest", rf), ("xgboost", xgb)]:
        cal = ProbabilityCalibrator(method="sigmoid").fit(y_train, mdl.predict_proba(X_train)[:, 1], model_name=name)
        cal_path = cal_dir / f"{name}_calibrator.joblib"
        cal.save(cal_path)
        fit_timestamps[name] = cal.fit_timestamp
        meta["models"][name] = {"operating_threshold": fixed_thresholds[name]}

    with open(cal_dir / "calibration_metadata.json", "w", encoding="utf-8") as fh:
        json.dump(meta, fh)

    results = run_calibrated_test_evaluation(
        processed_dir=processed_dir,
        models_dir=models_dir,
        calibration_dir=cal_dir,
        reports_dir=reports_dir,
    )

    assert (reports_dir / "calibrated_test_evaluation.json").exists()
    assert (reports_dir / "calibrated_test_evaluation.csv").exists()

    for name, expected_thr in fixed_thresholds.items():
        entry = results["models"][name]
        assert entry["operating_threshold"] == expected_thr
        assert entry["calibration_method"] == "sigmoid"
        for key in ("pr_auc", "roc_auc", "precision", "recall", "f1", "fpr", "brier_score", "log_loss", "ece_10_bins", "raw_brier_score", "raw_log_loss"):
            assert key in entry
        # Confirm saved calibrator was not refitted
        reloaded = ProbabilityCalibrator.load(cal_dir / f"{name}_calibrator.joblib")
        assert reloaded.fit_timestamp == fit_timestamps[name]

    with open(reports_dir / "calibrated_test_evaluation.csv", "r", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    assert [r["model"] for r in rows] == ["logistic_regression", "random_forest", "xgboost"]


def test_batch_prediction_csv_export_schema_and_values(tmp_path):
    import ast
    import io
    import json
    from pathlib import Path
    import pandas as pd
    from src.data.preprocessing import TransactionPreprocessor
    from src.models.calibration import ProbabilityCalibrator
    from src.models.prediction import PredictionService

    # Extract build_batch_predictions_df from pages/3_Fraud_Prediction.py without running Streamlit top-level UI
    page_src = Path("pages/3_Fraud_Prediction.py").read_text(encoding="utf-8")
    tree = ast.parse(page_src)
    fn_node = next(
        n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "build_batch_predictions_df"
    )
    ns = {"pd": pd}
    exec(compile(ast.Module(body=[fn_node], type_ignores=[]), "pages/3_Fraud_Prediction.py", "exec"), ns)
    build_batch_predictions_df = ns["build_batch_predictions_df"]

    rng = np.random.default_rng(21)
    df = pd.DataFrame(
        {
            "TransactionID": np.arange(1, 61),
            "isFraud": rng.choice([0, 1], size=60, p=[0.8, 0.2]),
            "TransactionDT": np.arange(60) * 600,
            "TransactionAmt": rng.uniform(10.0, 250.0, size=60),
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

    models_dir = tmp_path / "models"
    models_dir.mkdir()
    lr = LogisticRegressionModel({"max_iter": 200}).train(X, y)
    lr.save(models_dir / "logistic_regression.joblib")

    cal_dir = tmp_path / "calibration" / "v1"
    cal_dir.mkdir(parents=True)
    cal = ProbabilityCalibrator(method="sigmoid").fit(y, lr.predict_proba(X)[:, 1], model_name="logistic_regression")
    cal.save(cal_dir / "logistic_regression_calibrator.joblib")
    with open(cal_dir / "calibration_metadata.json", "w", encoding="utf-8") as fh:
        json.dump({"version": "v1", "models": {"logistic_regression": {"operating_threshold": 0.20}}}, fh)

    svc = PredictionService(
        models_dir=models_dir,
        preprocessors_dir=pp_dir,
        primary_model="logistic_regression",
        calibration_dir=cal_dir,
    )
    batch_in = pd.DataFrame(
        [
            {"TransactionAmt": 50.0, "TransactionDT": 600, "ProductCD": "W"},
            {"TransactionAmt": 220.0, "TransactionDT": 1200, "ProductCD": "H"},
        ]
    )
    results = svc.predict_batch(batch_in)
    out_df = build_batch_predictions_df(results)
    csv_text = out_df.to_csv(index=False)
    parsed = pd.read_csv(io.StringIO(csv_text))

    required_cols = [
        "row_index",
        "fraud_probability",
        "raw_fraud_probability",
        "prediction_label",
        "operating_threshold",
        "is_calibrated",
        "anomaly_score",
        "anomaly_status",
        "risk_score",
        "risk_category",
        "model_used",
    ]
    for col in required_cols:
        assert col in parsed.columns, f"Missing column {col}"

    assert len(parsed) == 2
    assert bool(parsed.loc[0, "is_calibrated"]) is True
    assert float(parsed.loc[0, "operating_threshold"]) == 0.20
    assert parsed.loc[0, "prediction_label"] == results[0].prediction_label
    assert float(parsed.loc[0, "raw_fraud_probability"]) == results[0].raw_fraud_probability
    assert pd.isna(parsed.loc[0, "anomaly_score"])
    assert parsed.loc[0, "anomaly_status"] == "unavailable"


def test_shap_compact_background_and_missing_report_handling():
    import json
    from pathlib import Path
    from src.utils.ui_theme import load_json_report

    # Missing report returns None cleanly without raising
    assert load_json_report("nonexistent_report_xyz.json") is None

    # Compact SHAP background matches 448-feature schema if present
    bg_path = Path("artifacts/explainability/shap_background_sample.npy")
    fn_path = Path("artifacts/explainability/feature_names.json")
    assert bg_path.exists() and fn_path.exists()
    bg = np.load(bg_path)
    fnames = json.loads(fn_path.read_text(encoding="utf-8"))
    assert bg.ndim == 2 and bg.shape[1] == 448
    assert len(fnames) == 448
