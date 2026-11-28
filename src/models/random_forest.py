"""
Random Forest model for fraud detection.

Wraps sklearn's RandomForestClassifier with a consistent train / predict /
save / load interface and built-in feature-importance extraction.
"""

from __future__ import annotations

import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import joblib
import numpy as np
from numpy.typing import NDArray
from sklearn.ensemble import RandomForestClassifier

logger = logging.getLogger("fortress.models.random_forest")


class RandomForestModel:
    """Random Forest classifier for binary fraud detection.

    Parameters
    ----------
    config : dict, optional
        Configuration dictionary matching ``models.random_forest`` in
        *config.yaml*::

            n_estimators: 200
            max_depth: 15
            class_weight: "balanced"
            n_jobs: -1
            min_samples_leaf: 5
    """

    def __init__(self, config: Optional[Dict[str, Any]] = None) -> None:
        self.config = config or {}

        self.n_estimators: int = int(self.config.get("n_estimators", 200))
        self.max_depth: Optional[int] = (
            int(self.config["max_depth"]) if self.config.get("max_depth") else None
        )
        self.class_weight: Optional[Union[str, dict]] = self.config.get(
            "class_weight", "balanced"
        )
        self.n_jobs: int = int(self.config.get("n_jobs", 4))
        self.min_samples_leaf: int = int(self.config.get("min_samples_leaf", 5))

        self.model: Optional[RandomForestClassifier] = None
        self.is_trained: bool = False
        self._train_timestamp: Optional[str] = None
        self._feature_names: Optional[List[str]] = None

        logger.info(
            "RandomForestModel initialised (n_estimators=%d, max_depth=%s, "
            "min_samples_leaf=%d)",
            self.n_estimators,
            self.max_depth,
            self.min_samples_leaf,
        )

    # ------------------------------------------------------------------
    # Training
    # ------------------------------------------------------------------

    def train(
        self,
        X_train: NDArray[np.floating],
        y_train: NDArray[np.integer],
        feature_names: Optional[List[str]] = None,
    ) -> "RandomForestModel":
        """Fit the random forest on the training data.

        Parameters
        ----------
        X_train : ndarray (n_samples, n_features)
        y_train : ndarray (n_samples,)
        feature_names : list[str], optional

        Returns
        -------
        self
        """
        logger.info(
            "Training RandomForest on %d samples, %d features …",
            X_train.shape[0],
            X_train.shape[1],
        )

        self.model = RandomForestClassifier(
            n_estimators=self.n_estimators,
            max_depth=self.max_depth,
            class_weight=self.class_weight,
            n_jobs=self.n_jobs,
            min_samples_leaf=self.min_samples_leaf,
            random_state=42,
        )

        self.model.fit(X_train, y_train)
        self.is_trained = True
        self._train_timestamp = datetime.now(timezone.utc).isoformat()
        self._feature_names = feature_names

        train_acc = self.model.score(X_train, y_train)
        logger.info("Training complete – train accuracy: %.4f", train_acc)
        return self

    # ------------------------------------------------------------------
    # Prediction
    # ------------------------------------------------------------------

    def predict(self, X: NDArray[np.floating]) -> NDArray[np.integer]:
        """Return binary class predictions.

        Parameters
        ----------
        X : ndarray (n_samples, n_features)

        Returns
        -------
        ndarray (n_samples,)
        """
        self._check_trained()
        return self.model.predict(X)  # type: ignore[union-attr]

    def predict_proba(self, X: NDArray[np.floating]) -> NDArray[np.floating]:
        """Return probability estimates for each class.

        Returns
        -------
        ndarray (n_samples, 2)
            Column 0 → P(legitimate), column 1 → P(fraud).
        """
        self._check_trained()
        return self.model.predict_proba(X)  # type: ignore[union-attr]

    # ------------------------------------------------------------------
    # Feature importance
    # ------------------------------------------------------------------

    def get_feature_importance(
        self, top_n: Optional[int] = None
    ) -> List[Tuple[str, float]]:
        """Return feature importances sorted descending.

        Parameters
        ----------
        top_n : int, optional
            If given, return only the *top_n* most important features.

        Returns
        -------
        list of (feature_name, importance) tuples
        """
        self._check_trained()
        importances = self.model.feature_importances_  # type: ignore[union-attr]

        if self._feature_names and len(self._feature_names) == len(importances):
            names = self._feature_names
        else:
            names = [f"feature_{i}" for i in range(len(importances))]

        ranked = sorted(
            zip(names, importances.tolist()), key=lambda t: t[1], reverse=True
        )
        if top_n is not None:
            ranked = ranked[:top_n]
        return ranked

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    def save(self, path: Union[str, Path]) -> Path:
        """Persist the trained model to disk.

        Parameters
        ----------
        path : str | Path

        Returns
        -------
        Path
        """
        self._check_trained()
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)

        payload = {
            "model": self.model,
            "config": self.config,
            "is_trained": self.is_trained,
            "train_timestamp": self._train_timestamp,
            "feature_names": self._feature_names,
        }
        joblib.dump(payload, path)
        logger.info("Model saved to %s", path)
        return path

    def load(self, path: Union[str, Path]) -> "RandomForestModel":
        """Load a previously saved model.

        Parameters
        ----------
        path : str | Path

        Returns
        -------
        self
        """
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"Model file not found: {path}")

        payload: dict = joblib.load(path)
        self.model = payload["model"]
        self.config = payload.get("config", self.config)
        self.is_trained = payload.get("is_trained", True)
        self._train_timestamp = payload.get("train_timestamp")
        self._feature_names = payload.get("feature_names")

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
            f"RandomForestModel(n_estimators={self.n_estimators}, "
            f"max_depth={self.max_depth}, status={status})"
        )
