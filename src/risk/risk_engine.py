"""
Hybrid risk assessment engine for fraud detection.

Combines supervised model probabilities with optional anomaly-detection
scores into a single calibrated risk score, then classifies transactions
into risk categories.
"""

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
from sklearn.preprocessing import MinMaxScaler


@dataclass
class RiskAssessment:
    """Result of a single-transaction risk assessment."""

    risk_score: float
    risk_category: str
    supervised_component: float
    anomaly_component: Optional[float]
    confidence_note: str


# Default thresholds and weights
_DEFAULT_CONFIG: Dict[str, Any] = {
    "thresholds": {
        "low": 0.3,
        "moderate": 0.6,
        "high": 0.85,
        # Everything above 'high' is 'Critical Risk'
    },
    "weights": {
        "supervised": 0.7,
        "anomaly": 0.3,
    },
}


class RiskEngine:
    """Hybrid risk engine that fuses supervised and anomaly scores.

    Args:
        config: Optional configuration dictionary with ``thresholds`` and
            ``weights`` keys.  Falls back to sensible defaults.
    """

    def __init__(self, config: Optional[Dict[str, Any]] = None) -> None:
        cfg = config if config is not None else {}
        thresholds = cfg.get("thresholds", _DEFAULT_CONFIG["thresholds"])
        weights = cfg.get("weights", _DEFAULT_CONFIG["weights"])

        self._threshold_low: float = float(thresholds.get("low", 0.3))
        self._threshold_moderate: float = float(thresholds.get("moderate", 0.6))
        self._threshold_high: float = float(thresholds.get("high", 0.85))

        w_sup = float(weights.get("supervised", 0.7))
        w_anom = float(weights.get("anomaly", 0.3))
        if w_sup < 0.0 or w_anom < 0.0:
            raise ValueError("RiskEngine weights must be non-negative.")
        total_w = w_sup + w_anom
        if total_w <= 0.0:
            raise ValueError("Sum of RiskEngine weights must be positive.")
        self._w_supervised: float = w_sup / total_w
        self._w_anomaly: float = w_anom / total_w

        # Calibration scalers (fitted during calibrate())
        self._supervised_scaler: Optional[MinMaxScaler] = None
        self._anomaly_scaler: Optional[MinMaxScaler] = None
        self._is_calibrated: bool = False

    # ------------------------------------------------------------------
    # Calibration
    # ------------------------------------------------------------------
    def calibrate(
        self,
        supervised_proba_train: np.ndarray,
        anomaly_scores_train: Optional[np.ndarray] = None,
        y_train: Optional[np.ndarray] = None,
    ) -> None:
        """Fit MinMaxScalers on training scores for normalisation.

        Args:
            supervised_proba_train: Supervised model probabilities on training
                data (1-D array).
            anomaly_scores_train: Anomaly detector scores on training data
                (1-D array). Pass ``None`` to operate without anomaly scores.
            y_train: Ground-truth labels (unused currently; reserved for
                future isotonic-regression calibration).
        """
        sup = np.asarray(supervised_proba_train).reshape(-1, 1)
        self._supervised_scaler = MinMaxScaler()
        self._supervised_scaler.fit(sup)

        if anomaly_scores_train is not None:
            anom = np.asarray(anomaly_scores_train).reshape(-1, 1)
            self._anomaly_scaler = MinMaxScaler()
            self._anomaly_scaler.fit(anom)
        else:
            self._anomaly_scaler = None

        self._is_calibrated = True

    # ------------------------------------------------------------------
    # Scoring
    # ------------------------------------------------------------------
    def calculate_risk_score(
        self,
        supervised_proba: float,
        anomaly_score: Optional[float] = None,
    ) -> float:
        """Calculate a fused risk score in [0, 1].

        If the engine has been calibrated the raw scores are first
        normalised; otherwise they are clipped to [0, 1] directly.

        Args:
            supervised_proba: Probability from the supervised model.
            anomaly_score: Score from the anomaly detector (optional).

        Returns:
            Combined risk score between 0 and 1.
        """
        # Normalise supervised score and clip to [0, 1]
        if self._is_calibrated and self._supervised_scaler is not None:
            sup_norm = float(
                np.clip(
                    self._supervised_scaler.transform([[supervised_proba]])[0, 0],
                    0.0,
                    1.0,
                )
            )
        else:
            sup_norm = float(np.clip(supervised_proba, 0.0, 1.0))

        # Normalise anomaly score and clip to [0, 1]
        if anomaly_score is not None and np.isfinite(anomaly_score):
            if self._is_calibrated and self._anomaly_scaler is not None:
                anom_norm = float(
                    np.clip(
                        self._anomaly_scaler.transform([[anomaly_score]])[0, 0],
                        0.0,
                        1.0,
                    )
                )
            else:
                anom_norm = float(np.clip(anomaly_score, 0.0, 1.0))

            risk = self._w_supervised * sup_norm + self._w_anomaly * anom_norm
        else:
            # No anomaly score → use supervised only
            risk = sup_norm

        return float(np.clip(risk, 0.0, 1.0))

    def get_risk_category(self, risk_score: float) -> str:
        """Map a risk score to a human-readable category.

        Args:
            risk_score: Value between 0 and 1.

        Returns:
            One of ``'Low Risk'``, ``'Moderate Risk'``, ``'High Risk'``,
            or ``'Critical Risk'``.
        """
        if risk_score < self._threshold_low:
            return "Low Risk"
        elif risk_score < self._threshold_moderate:
            return "Moderate Risk"
        elif risk_score < self._threshold_high:
            return "High Risk"
        else:
            return "Critical Risk"

    def assess_transaction(
        self,
        supervised_proba: float,
        anomaly_score: Optional[float] = None,
    ) -> RiskAssessment:
        """Run a full risk assessment on a single transaction.

        Args:
            supervised_proba: Probability from the supervised model.
            anomaly_score: Score from the anomaly detector (optional).

        Returns:
            :class:`RiskAssessment` dataclass with score, category, component
            breakdown, and a confidence note.
        """
        risk_score = self.calculate_risk_score(supervised_proba, anomaly_score)
        risk_category = self.get_risk_category(risk_score)

        # Confidence note
        if not self._is_calibrated:
            confidence = "Scores are uncalibrated — interpret with caution."
        elif anomaly_score is None:
            confidence = (
                "Risk score based on supervised model only "
                "(no anomaly score provided)."
            )
        else:
            confidence = "Risk score computed from calibrated supervised and anomaly components."

        return RiskAssessment(
            risk_score=risk_score,
            risk_category=risk_category,
            supervised_component=supervised_proba,
            anomaly_component=anomaly_score,
            confidence_note=confidence,
        )

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------
    def save(self, path: str) -> None:
        """Serialise the engine state to a JSON file.

        Args:
            path: Destination file path.
        """
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)

        state: Dict[str, Any] = {
            "thresholds": {
                "low": self._threshold_low,
                "moderate": self._threshold_moderate,
                "high": self._threshold_high,
            },
            "weights": {
                "supervised": self._w_supervised,
                "anomaly": self._w_anomaly,
            },
            "is_calibrated": self._is_calibrated,
        }

        # Serialise scaler parameters
        if self._supervised_scaler is not None:
            state["supervised_scaler"] = {
                "data_min": self._supervised_scaler.data_min_.tolist(),
                "data_max": self._supervised_scaler.data_max_.tolist(),
                "scale": self._supervised_scaler.scale_.tolist(),
                "min_": self._supervised_scaler.min_.tolist(),
            }
        if self._anomaly_scaler is not None:
            state["anomaly_scaler"] = {
                "data_min": self._anomaly_scaler.data_min_.tolist(),
                "data_max": self._anomaly_scaler.data_max_.tolist(),
                "scale": self._anomaly_scaler.scale_.tolist(),
                "min_": self._anomaly_scaler.min_.tolist(),
            }

        with open(out_path, "w", encoding="utf-8") as fh:
            json.dump(state, fh, indent=2)

    @classmethod
    def load(cls, path: str) -> "RiskEngine":
        """Load a previously saved engine state from JSON.

        Args:
            path: Source file path.

        Returns:
            Restored :class:`RiskEngine` instance.
        """
        with open(Path(path), "r", encoding="utf-8") as fh:
            state = json.load(fh)

        config = {
            "thresholds": state["thresholds"],
            "weights": state["weights"],
        }
        engine = cls(config)
        engine._is_calibrated = state.get("is_calibrated", False)

        if "supervised_scaler" in state:
            sc = MinMaxScaler()
            sc.data_min_ = np.array(state["supervised_scaler"]["data_min"])
            sc.data_max_ = np.array(state["supervised_scaler"]["data_max"])
            sc.scale_ = np.array(state["supervised_scaler"]["scale"])
            sc.min_ = np.array(state["supervised_scaler"]["min_"])
            sc.data_range_ = sc.data_max_ - sc.data_min_
            sc.n_features_in_ = len(sc.data_min_)
            sc.n_samples_seen_ = 1  # placeholder
            sc.feature_names_in_ = None
            engine._supervised_scaler = sc

        if "anomaly_scaler" in state:
            sc = MinMaxScaler()
            sc.data_min_ = np.array(state["anomaly_scaler"]["data_min"])
            sc.data_max_ = np.array(state["anomaly_scaler"]["data_max"])
            sc.scale_ = np.array(state["anomaly_scaler"]["scale"])
            sc.min_ = np.array(state["anomaly_scaler"]["min_"])
            sc.data_range_ = sc.data_max_ - sc.data_min_
            sc.n_features_in_ = len(sc.data_min_)
            sc.n_samples_seen_ = 1
            sc.feature_names_in_ = None
            engine._anomaly_scaler = sc

        return engine
