"""Post-hoc probability calibration utilities for FORTRESS supervised models.

Fits sigmoid (Platt scaling on log-odds) and isotonic calibrators strictly on
the calibration partition, evaluates calibration quality (Brier score, log loss,
Expected Calibration Error, and reliability bins), and persists versioned
calibrator artifacts separately from base models.
"""

from __future__ import annotations

import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, Union

import joblib
import numpy as np
from numpy.typing import NDArray
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss

logger = logging.getLogger("fortress.models.calibration")

CalibrationMethod = Literal["sigmoid", "isotonic"]


def _to_logits(probs: NDArray[np.floating], eps: float = 1e-6) -> NDArray[np.float64]:
    """Convert probabilities to clipped log-odds for Platt scaling."""
    clipped = np.clip(np.asarray(probs, dtype=np.float64), eps, 1.0 - eps)
    return np.log(clipped / (1.0 - clipped)).reshape(-1, 1)


def compute_calibration_metrics(
    y_true: NDArray[np.integer],
    y_proba: NDArray[np.floating],
    n_bins: int = 10,
) -> Dict[str, Any]:
    """Compute Brier score, log loss, ECE, and reliability diagram bins."""
    y_arr = np.asarray(y_true, dtype=np.int64)
    p_arr = np.clip(np.asarray(y_proba, dtype=np.float64), 1e-7, 1.0 - 1e-7)

    brier = float(brier_score_loss(y_arr, p_arr))
    ll = float(log_loss(y_arr, p_arr))
    mean_pred = float(np.mean(p_arr))
    base_rate = float(np.mean(y_arr))

    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    bins_out: List[Dict[str, Any]] = []
    n_total = len(p_arr)

    for i in range(n_bins):
        lo, hi = float(edges[i]), float(edges[i + 1])
        mask = (p_arr >= lo) & (p_arr < hi if i < n_bins - 1 else p_arr <= hi)
        cnt = int(np.sum(mask))
        if cnt > 0:
            mp = float(np.mean(p_arr[mask]))
            mf = float(np.mean(y_arr[mask]))
            ece += (cnt / max(n_total, 1)) * abs(mp - mf)
            bins_out.append(
                {
                    "bin_lower": round(lo, 2),
                    "bin_upper": round(hi, 2),
                    "count": cnt,
                    "mean_predicted": round(mp, 6),
                    "empirical_fraud_rate": round(mf, 6),
                }
            )

    return {
        "brier_score": round(brier, 6),
        "log_loss": round(ll, 6),
        "ece": round(float(ece), 6),
        "mean_predicted": round(mean_pred, 6),
        "base_rate": round(base_rate, 6),
        "reliability_bins": bins_out,
    }


class ProbabilityCalibrator:
    """Post-hoc probability calibrator for binary fraud classifiers."""

    def __init__(self, method: CalibrationMethod = "isotonic") -> None:
        if method not in ("sigmoid", "isotonic"):
            raise ValueError(f"Unsupported calibration method: {method!r}")
        self.method: CalibrationMethod = method
        self._calibrator: Any = None
        self.is_fitted: bool = False
        self.fit_timestamp: Optional[str] = None
        self.model_name: Optional[str] = None
        self.version: str = "v1"

    def fit(
        self,
        y_cal: NDArray[np.integer],
        raw_proba_cal: NDArray[np.floating],
        model_name: Optional[str] = None,
    ) -> "ProbabilityCalibrator":
        """Fit calibrator on calibration partition labels and raw probabilities."""
        y_arr = np.asarray(y_cal, dtype=np.int64)
        p_arr = np.asarray(raw_proba_cal, dtype=np.float64)

        if self.method == "sigmoid":
            lr = LogisticRegression(C=1e6, solver="lbfgs", max_iter=1000)
            lr.fit(_to_logits(p_arr), y_arr)
            self._calibrator = lr
        else:
            iso = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip")
            iso.fit(p_arr, y_arr)
            self._calibrator = iso

        self.is_fitted = True
        self.model_name = model_name
        self.fit_timestamp = datetime.now(timezone.utc).isoformat()
        return self

    def predict_proba(self, raw_proba: NDArray[np.floating]) -> NDArray[np.float64]:
        """Return calibrated probabilities in [0, 1] from raw probabilities."""
        if not self.is_fitted or self._calibrator is None:
            raise RuntimeError("ProbabilityCalibrator is not fitted.")
        p_arr = np.asarray(raw_proba, dtype=np.float64)
        if self.method == "sigmoid":
            calibrated = self._calibrator.predict_proba(_to_logits(p_arr))[:, 1]
        else:
            calibrated = self._calibrator.predict(p_arr)
        return np.clip(np.asarray(calibrated, dtype=np.float64), 0.0, 1.0)

    def save(self, path: Union[str, Path]) -> Path:
        """Persist calibrator state as a versioned joblib artifact."""
        if not self.is_fitted:
            raise RuntimeError("Cannot save an unfitted ProbabilityCalibrator.")
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "method": self.method,
            "calibrator": self._calibrator,
            "is_fitted": self.is_fitted,
            "fit_timestamp": self.fit_timestamp,
            "model_name": self.model_name,
            "version": self.version,
        }
        joblib.dump(payload, path)
        logger.info("Calibrator (%s) saved to %s", self.method, path)
        return path

    @classmethod
    def load(cls, path: Union[str, Path]) -> "ProbabilityCalibrator":
        """Load a persisted ProbabilityCalibrator."""
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"Calibrator file not found: {path}")
        payload = joblib.load(path)
        obj = cls(method=payload["method"])
        obj._calibrator = payload["calibrator"]
        obj.is_fitted = bool(payload.get("is_fitted", True))
        obj.fit_timestamp = payload.get("fit_timestamp")
        obj.model_name = payload.get("model_name")
        obj.version = payload.get("version", "v1")
        return obj
