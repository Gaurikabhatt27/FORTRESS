"""Pydantic schemas for the FORTRESS FastAPI service."""

from __future__ import annotations

from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    """Health check response."""

    status: str = Field(..., description="Service health status ('ok' or 'degraded')")
    models_loaded: List[str] = Field(default_factory=list, description="Loaded model names")
    preprocessor_loaded: bool = Field(..., description="Whether preprocessor is loaded")
    database_enabled: bool = Field(..., description="Whether prediction history DB is enabled")
    version: str = Field(default="1.0.0")


class ModelsResponse(BaseModel):
    """Available models and schema metadata."""

    available_models: List[str] = Field(default_factory=list)
    primary_model: str
    feature_count: int = 0
    feature_names_sample: List[str] = Field(default_factory=list)


class MetricsResponse(BaseModel):
    """Saved model evaluation metrics."""

    status: str = Field(..., description="'available' or 'not_trained'")
    metrics: Dict[str, Any] = Field(default_factory=dict)
    message: Optional[str] = None


class TransactionInput(BaseModel):
    """Single transaction prediction request."""

    features: Dict[str, Any] = Field(
        ...,
        description="Transaction feature dictionary (column name -> value)",
        min_length=1,
    )
    model_name: Optional[str] = Field(
        default=None,
        description="Optional model override ('xgboost', 'random_forest', 'logistic_regression')",
    )
    save_history: bool = Field(
        default=True,
        description="Whether to persist this prediction to history if DB is enabled",
    )


class PredictionResponse(BaseModel):
    """Structured prediction response for a single transaction."""

    fraud_probability: float = Field(..., ge=0.0, le=1.0)
    raw_fraud_probability: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    is_calibrated: bool = False
    operating_threshold: float = 0.5
    anomaly_score: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    anomaly_status: str = "ok"
    risk_score: float = Field(..., ge=0.0, le=1.0)
    risk_category: str
    prediction_label: str
    model_used: str
    timestamp: str
    record_id: Optional[int] = None
    disclaimer: str = (
        "Decision-support signal only; not proof of fraud or an automated blocking decision."
    )


class BatchPredictionInput(BaseModel):
    """Batch transaction prediction request."""

    transactions: List[Dict[str, Any]] = Field(..., min_length=1, max_length=1000)
    model_name: Optional[str] = Field(default=None)
    save_history: bool = Field(default=False)


class BatchPredictionResponse(BaseModel):
    """Batch prediction response."""

    count: int
    predictions: List[PredictionResponse]

