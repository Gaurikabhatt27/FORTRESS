"""
Prediction service for FORTRESS fraud detection.

Loads persisted models and preprocessors, and exposes a thread-safe
``predict`` / ``predict_batch`` interface that returns structured
:class:`PredictionResult` objects.
"""

from __future__ import annotations

import logging
import threading
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import numpy as np
import pandas as pd
from numpy.typing import NDArray

logger = logging.getLogger("fortress.models.prediction")

# Default artefact directories
_DEFAULT_MODELS_DIR = Path("artifacts/models")
_DEFAULT_PREPROCESSORS_DIR = Path("artifacts/preprocessors")


# ======================================================================
# Result container
# ======================================================================

@dataclass
class PredictionResult:
    """Structured prediction output for a single transaction.

    Attributes
    ----------
    fraud_probability : float
        Probability of fraud from the primary classifier (0–1).
    anomaly_score : float | None
        Normalised autoencoder anomaly score (0–1), if available.
    risk_score : float
        Combined risk score (weighted blend of probability & anomaly).
    risk_category : str
        Human-readable risk bucket: ``"low"``, ``"medium"``, ``"high"``,
        or ``"critical"``.
    model_used : str
        Name of the primary model that produced the prediction.
    timestamp : str
        ISO-8601 timestamp of the prediction.
    """

    fraud_probability: float
    anomaly_score: Optional[float]
    risk_score: float
    risk_category: str
    model_used: str
    timestamp: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )
    raw_fraud_probability: Optional[float] = None
    calibrated_fraud_probability: Optional[float] = None
    operating_threshold: float = 0.5
    prediction_label: str = "Legitimate"
    anomaly_status: str = "ok"


# ======================================================================
# Service
# ======================================================================

class PredictionService:
    """Thread-safe prediction service backed by persisted models.

    Parameters
    ----------
    models_dir : str | Path, optional
        Directory containing saved model files.
    preprocessors_dir : str | Path, optional
        Directory containing the saved preprocessor pipeline.
    primary_model : str
        Name of the primary classifier to use for ``fraud_probability``.
        One of ``"logistic_regression"``, ``"random_forest"``, ``"xgboost"``.
    """

    # Risk-category thresholds
    _RISK_THRESHOLDS = {
        "critical": 0.85,
        "high": 0.60,
        "medium": 0.30,
    }

    def __init__(
        self,
        models_dir: Optional[Union[str, Path]] = None,
        preprocessors_dir: Optional[Union[str, Path]] = None,
        primary_model: str = "xgboost",
        calibration_dir: Optional[Union[str, Path]] = None,
    ) -> None:
        self.models_dir = Path(models_dir) if models_dir else _DEFAULT_MODELS_DIR
        self.preprocessors_dir = (
            Path(preprocessors_dir)
            if preprocessors_dir
            else _DEFAULT_PREPROCESSORS_DIR
        )
        self.calibration_dir = (
            Path(calibration_dir)
            if calibration_dir
            else self.models_dir.parent / "calibration" / "v1"
        )
        self.primary_model_name = primary_model

        # Thread-safe caches
        self._lock = threading.Lock()
        self._models: Dict[str, Any] = {}
        self._calibrators: Dict[str, Any] = {}
        self._operating_thresholds: Dict[str, float] = {}
        self._preprocessor: Optional[Any] = None
        self._feature_engineer: Optional[Any] = None
        self._risk_engine: Optional[Any] = None
        self._loaded = False

        logger.info(
            "PredictionService created (primary=%s, models_dir=%s)",
            self.primary_model_name,
            self.models_dir,
        )

    # ------------------------------------------------------------------
    # Lazy loading
    # ------------------------------------------------------------------

    def _ensure_loaded(self) -> None:
        """Load models, preprocessors, and calibrators on first use."""
        if self._loaded:
            return
        with self._lock:
            if self._loaded:
                return
            self._load_preprocessor()
            self._load_models()
            self._load_calibrators()
            self._validate_model_schemas()
            self._loaded = True

    def _load_preprocessor(self) -> None:
        """Attempt to load saved feature engineer and preprocessor pipelines."""
        from src.data.preprocessing import TransactionPreprocessor
        from src.features.engineering import FeatureEngineer

        fe_path = self.preprocessors_dir / "feature_engineer.joblib"
        if fe_path.exists():
            try:
                self._feature_engineer = FeatureEngineer.load(fe_path)
                logger.info("FeatureEngineer loaded from %s", fe_path)
            except Exception:
                logger.exception("Failed to load FeatureEngineer from %s", fe_path)

        pp_path = self.preprocessors_dir / "preprocessor.joblib"
        if not pp_path.exists():
            candidates = [
                p for p in self.preprocessors_dir.glob("*.joblib")
                if p.name != "feature_engineer.joblib"
            ]
            pp_path = candidates[0] if candidates else pp_path

        if not pp_path.exists():
            logger.warning(
                "No preprocessor found in %s – raw numeric features will be "
                "passed through.",
                self.preprocessors_dir,
            )
            return
        try:
            self._preprocessor = TransactionPreprocessor.load(pp_path)
            logger.info("Preprocessor loaded from %s", pp_path)
        except Exception:
            logger.exception("Failed to load preprocessor from %s", pp_path)

    def _load_models(self) -> None:
        """Load all available models from the artefacts directory."""
        from src.models.autoencoder import AutoencoderTrainer
        from src.models.baseline import LogisticRegressionModel
        from src.models.random_forest import RandomForestModel
        from src.models.xgboost_model import XGBoostModel

        model_loaders = {
            "logistic_regression": (
                LogisticRegressionModel,
                self.models_dir / "logistic_regression.joblib",
            ),
            "random_forest": (
                RandomForestModel,
                self.models_dir / "random_forest.joblib",
            ),
            "xgboost": (
                XGBoostModel,
                self.models_dir / "xgboost.joblib",
            ),
            "autoencoder": (
                AutoencoderTrainer,
                self.models_dir / "autoencoder.pt",
            ),
        }

        for name, (cls, path) in model_loaders.items():
            if path.exists():
                try:
                    model_instance = cls()
                    model_instance.load(path)
                    self._models[name] = model_instance
                    logger.info("Loaded model: %s from %s", name, path)
                except Exception:
                    logger.exception("Failed to load model %s from %s", name, path)
            else:
                logger.warning("Model file not found: %s", path)

        if self.primary_model_name not in self._models:
            # Fall back to any available classifier
            for fallback in ("xgboost", "random_forest", "logistic_regression"):
                if fallback in self._models:
                    logger.warning(
                        "Primary model '%s' unavailable – falling back to '%s'.",
                        self.primary_model_name,
                        fallback,
                    )
                    self.primary_model_name = fallback
                    break

        risk_path = self.models_dir / "risk_engine.json"
        if risk_path.exists():
            try:
                from src.risk.risk_engine import RiskEngine

                self._risk_engine = RiskEngine.load(str(risk_path))
                logger.info("RiskEngine loaded from %s", risk_path)
            except Exception:
                logger.exception("Failed to load RiskEngine from %s", risk_path)

    def _load_calibrators(self) -> None:
        """Load versioned probability calibrators and operating thresholds if present."""
        import json
        from src.models.calibration import ProbabilityCalibrator

        meta_path = self.calibration_dir / "calibration_metadata.json"
        if not meta_path.exists():
            return
        try:
            with open(meta_path, "r", encoding="utf-8") as fh:
                meta = json.load(fh)
            for name, info in meta.get("models", {}).items():
                if "operating_threshold" in info:
                    self._operating_thresholds[name] = float(info["operating_threshold"])
                cal_file = self.calibration_dir / f"{name}_calibrator.joblib"
                if cal_file.exists():
                    self._calibrators[name] = ProbabilityCalibrator.load(cal_file)
                    logger.info(
                        "Loaded calibrator (%s) for %s (thr=%.4f)",
                        self._calibrators[name].method,
                        name,
                        self._operating_thresholds.get(name, 0.5),
                    )
        except Exception:
            logger.exception("Failed to load calibration artifacts from %s", self.calibration_dir)

    def _validate_model_schemas(self) -> None:
        """Verify that every loaded model matches the preprocessor feature count."""
        if self._preprocessor is None or not hasattr(self._preprocessor, "get_feature_names"):
            return
        expected_features = len(self._preprocessor.get_feature_names())
        if expected_features <= 0:
            return

        mismatches: List[str] = []
        for name, wrapper in self._models.items():
            model_dim: Optional[int] = None
            if name == "autoencoder":
                model_dim = getattr(wrapper, "_input_dim", None)
            else:
                feat_list = getattr(wrapper, "_feature_names", None)
                if feat_list is not None:
                    model_dim = len(feat_list)
                elif getattr(wrapper, "model", None) is not None:
                    model_dim = getattr(wrapper.model, "n_features_in_", None)

            if model_dim is not None and int(model_dim) != expected_features:
                mismatches.append(f"{name} expects {model_dim} features, preprocessor outputs {expected_features}")

        if mismatches:
            detail = "; ".join(mismatches)
            logger.error("Feature-schema compatibility check failed: %s", detail)
            raise ValueError(f"Feature-schema mismatch detected: {detail}")

    # ------------------------------------------------------------------
    # Preprocessing
    # ------------------------------------------------------------------

    def get_available_models(self) -> List[str]:
        """Return list of loaded model names."""
        self._ensure_loaded()
        return list(self._models.keys())

    def get_feature_names(self) -> List[str]:
        """Return the feature names expected by the loaded preprocessor."""
        self._ensure_loaded()
        if self._preprocessor is not None and hasattr(self._preprocessor, "get_feature_names"):
            return list(self._preprocessor.get_feature_names())
        return []

    def _preprocess(self, features: Union[pd.DataFrame, NDArray]) -> NDArray:
        """Apply saved feature engineer & preprocessor, or return numeric array."""
        df = features if isinstance(features, pd.DataFrame) else pd.DataFrame(features)
        if self._feature_engineer is not None:
            df = self._feature_engineer.transform(df)
        if self._preprocessor is not None:
            return np.asarray(self._preprocessor.transform(df), dtype=np.float32)
        return df.select_dtypes(include=[np.number]).fillna(0.0).values.astype(np.float32)

    # ------------------------------------------------------------------
    # Risk scoring
    # ------------------------------------------------------------------

    @staticmethod
    def _compute_risk_score(
        fraud_prob: float, anomaly_score: Optional[float]
    ) -> float:
        """Weighted combination of fraud probability and anomaly score."""
        if anomaly_score is not None:
            return 0.7 * fraud_prob + 0.3 * anomaly_score
        return fraud_prob

    @classmethod
    def _categorise_risk(cls, risk_score: float) -> str:
        for category in ("critical", "high", "medium"):
            if risk_score >= cls._RISK_THRESHOLDS[category]:
                return category
        return "low"

    # ------------------------------------------------------------------
    # Predict single
    # ------------------------------------------------------------------

    def predict(
        self,
        raw_features: Dict[str, Any],
        model_name: Optional[str] = None,
    ) -> PredictionResult:
        """Score a single transaction from a raw feature dictionary.

        Parameters
        ----------
        raw_features : dict
            Mapping of feature-name → value as it arrives from the
            upstream data pipeline or API request.
        model_name : str, optional
            Override the primary model for this request.

        Returns
        -------
        PredictionResult
        """
        self._ensure_loaded()

        df = pd.DataFrame([raw_features])
        X = self._preprocess(df)

        return self._score_single(X[0:1], model_name=model_name)

    def predict_batch(
        self,
        features_df: pd.DataFrame,
        model_name: Optional[str] = None,
    ) -> List[PredictionResult]:
        """Score a batch of transactions.

        Parameters
        ----------
        features_df : DataFrame
            Each row is a transaction; columns are feature names.
        model_name : str, optional
            Override the primary model for this batch.

        Returns
        -------
        list of PredictionResult
        """
        self._ensure_loaded()

        X = self._preprocess(features_df)
        results: List[PredictionResult] = []
        for i in range(X.shape[0]):
            results.append(self._score_single(X[i : i + 1], model_name=model_name))
        return results

    # ------------------------------------------------------------------
    # Internal scoring
    # ------------------------------------------------------------------

    def _score_single(
        self, X: NDArray, model_name: Optional[str] = None
    ) -> PredictionResult:
        """Run all loaded models on a single (1 × n_features) sample."""
        selected_name = model_name or self.primary_model_name
        primary = self._models.get(selected_name)
        if primary is None:
            raise RuntimeError(
                f"No primary model loaded (tried '{selected_name}'). "
                "Ensure trained models exist in the artifacts directory."
            )

        # Raw and calibrated fraud probability from the primary classifier
        proba = primary.predict_proba(X)
        raw_fraud_prob = float(proba[0, 1])
        calibrator = self._calibrators.get(selected_name)
        if calibrator is not None:
            cal_prob = float(calibrator.predict_proba(np.array([raw_fraud_prob]))[0])
            fraud_prob = cal_prob
        else:
            cal_prob = None
            fraud_prob = raw_fraud_prob

        op_threshold = self._operating_thresholds.get(selected_name, 0.5)
        pred_label = "Fraud" if fraud_prob >= op_threshold else "Legitimate"

        # Anomaly score from autoencoder (supplementary signal; explicit error status)
        anomaly_score: Optional[float] = None
        anomaly_status = "unavailable"
        ae: Optional[Any] = self._models.get("autoencoder")
        if ae is not None:
            try:
                scores = ae.get_anomaly_scores(X)
                anomaly_score = float(scores[0])
                anomaly_status = "ok"
            except Exception as exc:
                logger.error(
                    "Autoencoder scoring failed (input shape=%s): %s",
                    X.shape,
                    exc,
                    exc_info=True,
                )
                anomaly_status = f"error: {type(exc).__name__}"

        if self._risk_engine is not None:
            assessment = self._risk_engine.assess_transaction(fraud_prob, anomaly_score)
            risk_score = assessment.risk_score
            risk_category = assessment.risk_category
        else:
            risk_score = self._compute_risk_score(fraud_prob, anomaly_score)
            risk_category = self._categorise_risk(risk_score)

        return PredictionResult(
            fraud_probability=round(fraud_prob, 6),
            anomaly_score=(
                round(anomaly_score, 6) if anomaly_score is not None else None
            ),
            risk_score=round(risk_score, 6),
            risk_category=risk_category,
            model_used=selected_name,
            raw_fraud_probability=round(raw_fraud_prob, 6),
            calibrated_fraud_probability=(
                round(cal_prob, 6) if cal_prob is not None else None
            ),
            operating_threshold=round(float(op_threshold), 6),
            prediction_label=pred_label,
            anomaly_status=anomaly_status,
        )
