"""FastAPI backend service for FORTRESS Fraud Detection & Risk Intelligence."""

from __future__ import annotations

import json
from contextlib import asynccontextmanager
from typing import Any, Dict, Optional

import pandas as pd
from fastapi import FastAPI, HTTPException

from api.schemas import (
    BatchPredictionInput,
    BatchPredictionResponse,
    HealthResponse,
    MetricsResponse,
    ModelsResponse,
    PredictionResponse,
    TransactionInput,
)
from src.database.connection import init_db
from src.database.history import PredictionHistory
from src.models.prediction import PredictionService
from src.utils.config import Config
from src.utils.logging import get_logger

logger = get_logger("fortress.api")

_prediction_service: Optional[PredictionService] = None
_history_service: Optional[PredictionHistory] = None
_config: Optional[Config] = None


def get_prediction_service() -> PredictionService:
    """Return the initialized PredictionService singleton."""
    global _prediction_service, _config
    if _config is None:
        _config = Config()
    if _prediction_service is None:
        _prediction_service = PredictionService(
            models_dir=_config.get_model_dir(),
            preprocessors_dir=_config.get_preprocessors_dir(),
        )
        _prediction_service._ensure_loaded()
    return _prediction_service


def get_history_service() -> PredictionHistory:
    """Return the initialized PredictionHistory singleton."""
    global _history_service, _config
    if _config is None:
        _config = Config()
    if _history_service is None:
        db_cfg = {"database": _config.database.to_dict()}
        init_db(db_cfg)
        _history_service = PredictionHistory(db_cfg)
    return _history_service


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load models, preprocessors, and database on startup."""
    logger.info("Starting FORTRESS API service...")
    svc = get_prediction_service()
    get_history_service()
    logger.info("Loaded models: %s", svc.get_available_models())
    yield
    logger.info("Shutting down FORTRESS API service.")


app = FastAPI(
    title="FORTRESS Fraud Detection API",
    description=(
        "Research & demonstration API for transaction fraud risk scoring "
        "(IEEE-CIS Fraud Detection). Decision-support signals only."
    ),
    version="1.0.0",
    lifespan=lifespan,
)


@app.get("/health", response_model=HealthResponse, tags=["System"])
def health_check() -> HealthResponse:
    """Check API health, loaded models, and database status."""
    cfg = _config or Config()
    svc = get_prediction_service()
    models = svc.get_available_models()
    return HealthResponse(
        status="ok" if models else "degraded",
        models_loaded=models,
        preprocessor_loaded=svc._preprocessor is not None,
        database_enabled=bool(cfg.database.enabled),
        version=str(cfg.project.version),
    )


@app.get("/models", response_model=ModelsResponse, tags=["Models"])
def list_models() -> ModelsResponse:
    """List loaded models and expected feature metadata."""
    svc = get_prediction_service()
    features = svc.get_feature_names()
    return ModelsResponse(
        available_models=svc.get_available_models(),
        primary_model=svc.primary_model_name,
        feature_count=len(features),
        feature_names_sample=features[:25],
    )


@app.get("/metrics", response_model=MetricsResponse, tags=["Evaluation"])
def get_metrics() -> MetricsResponse:
    """Return the calibrated held-out test evaluation metrics."""
    cfg = _config or Config()
    report_path = cfg.get_reports_dir() / "calibrated_test_evaluation.json"
    if not report_path.exists():
        return MetricsResponse(
            status="not_trained",
            metrics={},
            message="No calibrated test evaluation report found. Run scripts/evaluate_calibrated.py first.",
        )
    try:
        with open(report_path, "r", encoding="utf-8") as fh:
            data = json.load(fh)
        if not isinstance(data, dict) or not isinstance(data.get("models"), dict):
            raise ValueError("Malformed calibrated test evaluation report: missing 'models' object.")

        payload: Dict[str, Any] = {
            "evaluation_type": "calibrated held-out test evaluation",
            "calibration_version": data.get("calibration_version", "v1"),
            "generated_at": data.get("generated_at"),
            "test_partition": data.get("test_partition", {}),
            "models": {
                name: {
                    k: v
                    for k, v in m_vals.items()
                    if k != "reliability_bins"
                }
                for name, m_vals in data["models"].items()
            },
        }
        return MetricsResponse(
            status="available",
            metrics=payload,
            message="Calibrated held-out test evaluation",
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Failed to read metrics: {exc}") from exc


def _to_response(res: Any, record_id: Optional[int] = None) -> PredictionResponse:
    op_thr = getattr(res, "operating_threshold", 0.5)
    label = getattr(res, "prediction_label", "Fraud" if res.fraud_probability >= op_thr else "Legitimate")
    return PredictionResponse(
        fraud_probability=res.fraud_probability,
        raw_fraud_probability=getattr(res, "raw_fraud_probability", None),
        is_calibrated=getattr(res, "calibrated_fraud_probability", None) is not None,
        operating_threshold=op_thr,
        anomaly_score=res.anomaly_score,
        anomaly_status=getattr(res, "anomaly_status", "ok"),
        risk_score=res.risk_score,
        risk_category=res.risk_category,
        prediction_label=label,
        model_used=res.model_used,
        timestamp=res.timestamp,
        record_id=record_id,
    )


@app.post("/predict", response_model=PredictionResponse, tags=["Prediction"])
def predict_single(payload: TransactionInput) -> PredictionResponse:
    """Score a single transaction and optionally persist to prediction history."""
    svc = get_prediction_service()
    if not svc.get_available_models():
        raise HTTPException(
            status_code=503,
            detail="No trained models are loaded. Run scripts/train.py first.",
        )

    try:
        result = svc.predict(payload.features, model_name=payload.model_name)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("Prediction failed")
        raise HTTPException(status_code=500, detail=f"Prediction error: {exc}") from exc

    record_id: Optional[int] = None
    if payload.save_history:
        try:
            history = get_history_service()
            record_id = history.save_prediction(
                {
                    "model_name": result.model_used,
                    "fraud_probability": result.fraud_probability,
                    "anomaly_score": result.anomaly_score,
                    "risk_score": result.risk_score,
                    "risk_category": result.risk_category,
                    "prediction_label": result.prediction_label,
                },
                transaction_data=payload.features,
            )
        except Exception:
            logger.exception("Failed to save prediction history (continuing)")

    return _to_response(result, record_id=record_id)


@app.post("/predict/batch", response_model=BatchPredictionResponse, tags=["Prediction"])
def predict_batch(payload: BatchPredictionInput) -> BatchPredictionResponse:
    """Score a batch of transactions."""
    svc = get_prediction_service()
    if not svc.get_available_models():
        raise HTTPException(
            status_code=503,
            detail="No trained models are loaded. Run scripts/train.py first.",
        )

    try:
        df = pd.DataFrame(payload.transactions)
        results = svc.predict_batch(df, model_name=payload.model_name)
    except Exception as exc:
        logger.exception("Batch prediction failed")
        raise HTTPException(status_code=500, detail=f"Batch prediction error: {exc}") from exc

    responses = []
    history = get_history_service() if payload.save_history else None
    for tx, res in zip(payload.transactions, results):
        rec_id: Optional[int] = None
        if history is not None:
            try:
                rec_id = history.save_prediction(
                    {
                        "model_name": res.model_used,
                        "fraud_probability": res.fraud_probability,
                        "anomaly_score": res.anomaly_score,
                        "risk_score": res.risk_score,
                        "risk_category": res.risk_category,
                        "prediction_label": res.prediction_label,
                    },
                    transaction_data=tx,
                )
            except Exception:
                logger.exception("Failed to persist batch record")
        responses.append(_to_response(res, record_id=rec_id))

    return BatchPredictionResponse(count=len(responses), predictions=responses)

