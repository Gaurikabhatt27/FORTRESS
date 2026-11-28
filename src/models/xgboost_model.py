"""
XGBoost model for fraud detection.

Wraps ``xgboost.XGBClassifier`` with automatic class-imbalance handling
(``scale_pos_weight``), early stopping, and feature-importance extraction.
"""

from __future__ import annotations

import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import joblib
import numpy as np
from numpy.typing import NDArray

try:
    from xgboost import XGBClassifier
except ImportError as exc:  # pragma: no cover
    raise ImportError(
        "xgboost is required for XGBoostModel. Install it with: pip install xgboost"
    ) from exc

logger = logging.getLogger("fortress.models.xgboost_model")


class XGBoostModel:
    """XGBoost gradient-boosted classifier for binary fraud detection.

    Parameters
    ----------
    config : dict, optional
        Configuration dictionary matching ``models.xgboost`` in
        *config.yaml*::

            n_estimators: 300
            max_depth: 6
            learning_rate: 0.1
            subsample: 0.8
            colsample_bytree: 0.8
            eval_metric: "aucpr"
            early_stopping_rounds: 20
    """

    def __init__(self, config: Optional[Dict[str, Any]] = None) -> None:
        self.config = config or {}

        self.n_estimators: int = int(self.config.get("n_estimators", 300))
        self.max_depth: int = int(self.config.get("max_depth", 6))
        self.learning_rate: float = float(self.config.get("learning_rate", 0.1))
        self.subsample: float = float(self.config.get("subsample", 0.8))
        self.colsample_bytree: float = float(
            self.config.get("colsample_bytree", 0.8)
        )
        self.eval_metric: str = self.config.get("eval_metric", "aucpr")
        self.early_stopping_rounds: int = int(
            self.config.get("early_stopping_rounds", 20)
        )
        self.tree_method: str = str(self.config.get("tree_method", "hist"))
        self.n_jobs: int = int(self.config.get("n_jobs", 4))

        self.model: Optional[XGBClassifier] = None
        self.is_trained: bool = False
        self._train_timestamp: Optional[str] = None
        self._feature_names: Optional[List[str]] = None
        self._best_iteration: Optional[int] = None

        logger.info(
            "XGBoostModel initialised (n_estimators=%d, max_depth=%d, lr=%.4f)",
            self.n_estimators,
            self.max_depth,
            self.learning_rate,
        )

    # ------------------------------------------------------------------
    # Training
    # ------------------------------------------------------------------

    def train(
        self,
        X_train: NDArray[np.floating],
        y_train: NDArray[np.integer],
        X_val: Optional[NDArray[np.floating]] = None,
        y_val: Optional[NDArray[np.integer]] = None,
        feature_names: Optional[List[str]] = None,
    ) -> "XGBoostModel":
        """Fit the XGBoost model with optional early stopping.

        Parameters
        ----------
        X_train, y_train : array-like
            Training data and labels.
        X_val, y_val : array-like, optional
            Validation data for early stopping.  When provided the model
            stops training when the ``eval_metric`` has not improved for
            ``early_stopping_rounds`` consecutive rounds.
        feature_names : list[str], optional
            Human-readable feature names.

        Returns
        -------
        self
        """
        logger.info(
            "Training XGBoost on %d samples, %d features …",
            X_train.shape[0],
            X_train.shape[1],
        )

        # Automatic class-imbalance weight
        n_neg = int(np.sum(y_train == 0))
        n_pos = int(np.sum(y_train == 1))
        scale_pos_weight = n_neg / max(n_pos, 1)
        logger.info(
            "Class distribution – neg: %d, pos: %d → scale_pos_weight: %.2f",
            n_neg,
            n_pos,
            scale_pos_weight,
        )

        self.model = XGBClassifier(
            n_estimators=self.n_estimators,
            max_depth=self.max_depth,
            learning_rate=self.learning_rate,
            subsample=self.subsample,
            colsample_bytree=self.colsample_bytree,
            scale_pos_weight=scale_pos_weight,
            eval_metric=self.eval_metric,
            early_stopping_rounds=(
                self.early_stopping_rounds if X_val is not None else None
            ),
            random_state=42,
            tree_method=self.tree_method,
            verbosity=0,
            n_jobs=self.n_jobs,
        )

        fit_kwargs: Dict[str, Any] = {}
        if X_val is not None and y_val is not None:
            fit_kwargs["eval_set"] = [(X_val, y_val)]
            fit_kwargs["verbose"] = False

        self.model.fit(X_train, y_train, **fit_kwargs)

        self.is_trained = True
        self._train_timestamp = datetime.now(timezone.utc).isoformat()
        self._feature_names = feature_names
        self._best_iteration = getattr(self.model, "best_iteration", None)

        logger.info(
            "Training complete – best_iteration: %s",
            self._best_iteration,
        )
        return self

    # ------------------------------------------------------------------
    # Prediction
    # ------------------------------------------------------------------

    def predict(self, X: NDArray[np.floating]) -> NDArray[np.integer]:
        """Return binary class predictions."""
        self._check_trained()
        return self.model.predict(X)  # type: ignore[union-attr]

    def predict_proba(self, X: NDArray[np.floating]) -> NDArray[np.floating]:
        """Return probability estimates ``[P(legit), P(fraud)]``."""
        self._check_trained()
        return self.model.predict_proba(X)  # type: ignore[union-attr]

    # ------------------------------------------------------------------
    # Feature importance
    # ------------------------------------------------------------------

    def get_feature_importance(
        self,
        importance_type: str = "gain",
        top_n: Optional[int] = None,
    ) -> List[Tuple[str, float]]:
        """Return feature importances sorted descending.

        Parameters
        ----------
        importance_type : str
            One of ``"gain"``, ``"weight"``, ``"cover"``.
        top_n : int, optional
            Limit to the *top_n* most important features.

        Returns
        -------
        list of (feature_name, importance)
        """
        self._check_trained()
        booster = self.model.get_booster()  # type: ignore[union-attr]
        raw: dict = booster.get_score(importance_type=importance_type)

        if self._feature_names:
            # Map xgboost's internal f0, f1, … names to real names
            mapped: Dict[str, float] = {}
            for key, val in raw.items():
                idx = int(key.replace("f", "")) if key.startswith("f") else None
                if idx is not None and idx < len(self._feature_names):
                    mapped[self._feature_names[idx]] = val
                else:
                    mapped[key] = val
            raw = mapped

        ranked = sorted(raw.items(), key=lambda t: t[1], reverse=True)
        if top_n is not None:
            ranked = ranked[:top_n]
        return ranked

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    def save(self, path: Union[str, Path]) -> Path:
        """Save the trained model with joblib."""
        self._check_trained()
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)

        payload = {
            "model": self.model,
            "config": self.config,
            "is_trained": self.is_trained,
            "train_timestamp": self._train_timestamp,
            "feature_names": self._feature_names,
            "best_iteration": self._best_iteration,
        }
        joblib.dump(payload, path)
        logger.info("Model saved to %s", path)
        return path

    def load(self, path: Union[str, Path]) -> "XGBoostModel":
        """Load a previously saved model."""
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"Model file not found: {path}")

        payload: dict = joblib.load(path)
        self.model = payload["model"]
        self.config = payload.get("config", self.config)
        self.is_trained = payload.get("is_trained", True)
        self._train_timestamp = payload.get("train_timestamp")
        self._feature_names = payload.get("feature_names")
        self._best_iteration = payload.get("best_iteration")

        logger.info("Model loaded from %s", path)
        return self

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _check_trained(self) -> None:
        if not self.is_trained or self.model is None:
            raise RuntimeError(
                "Model has not been trained yet. Call train() first."
            )

    def __repr__(self) -> str:
        status = "trained" if self.is_trained else "untrained"
        return (
            f"XGBoostModel(n_estimators={self.n_estimators}, "
            f"max_depth={self.max_depth}, lr={self.learning_rate}, "
            f"status={status})"
        )
