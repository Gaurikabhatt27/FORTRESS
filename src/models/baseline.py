"""
Logistic Regression baseline model for fraud detection.

Provides a simple but interpretable baseline using sklearn's LogisticRegression.
Configurable via the config.yaml models.logistic_regression section.
"""

from __future__ import annotations

import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional, Union

import joblib
import numpy as np
from numpy.typing import NDArray
from sklearn.linear_model import LogisticRegression

logger = logging.getLogger("fortress.models.baseline")


class LogisticRegressionModel:
    """Logistic Regression baseline model for binary fraud classification.

    Parameters
    ----------
    config : dict, optional
        Configuration dictionary. Expected keys match the
        ``models.logistic_regression`` section of *config.yaml*::

            max_iter: 1000
            C: 1.0
            class_weight: "balanced"
            solver: "lbfgs"

    Attributes
    ----------
    model : LogisticRegression | None
        The underlying sklearn estimator (``None`` until ``train`` is called).
    is_trained : bool
        Whether the model has been fitted on data.
    """

    def __init__(self, config: Optional[Dict[str, Any]] = None) -> None:
        self.config = config or {}

        # Extract hyperparameters with sensible defaults
        self.max_iter: int = int(self.config.get("max_iter", 1000))
        self.C: float = float(self.config.get("C", 1.0))
        self.class_weight: Optional[Union[str, dict]] = self.config.get(
            "class_weight", "balanced"
        )
        self.solver: str = self.config.get("solver", "lbfgs")

        self.model: Optional[LogisticRegression] = None
        self.is_trained: bool = False
        self._train_timestamp: Optional[str] = None
        self._feature_names: Optional[list[str]] = None

        logger.info(
            "LogisticRegressionModel initialised  "
            "(C=%.4f, max_iter=%d, solver=%s, class_weight=%s)",
            self.C,
            self.max_iter,
            self.solver,
            self.class_weight,
        )

    # ------------------------------------------------------------------
    # Training
    # ------------------------------------------------------------------

    def train(
        self,
        X_train: NDArray[np.floating],
        y_train: NDArray[np.integer],
        feature_names: Optional[list[str]] = None,
    ) -> "LogisticRegressionModel":
        """Fit the logistic regression model.

        Parameters
        ----------
        X_train : ndarray of shape (n_samples, n_features)
            Training feature matrix.
        y_train : ndarray of shape (n_samples,)
            Binary target labels (0 = legitimate, 1 = fraud).
        feature_names : list of str, optional
            Feature names for later interpretation.

        Returns
        -------
        self
        """
        logger.info(
            "Training LogisticRegression on %d samples, %d features …",
            X_train.shape[0],
            X_train.shape[1],
        )

        self.model = LogisticRegression(
            max_iter=self.max_iter,
            C=self.C,
            class_weight=self.class_weight,
            solver=self.solver,
            random_state=42,
        )

        self.model.fit(X_train, y_train)
        self.is_trained = True
        self._train_timestamp = datetime.now(timezone.utc).isoformat()
        self._feature_names = feature_names

        train_acc = self.model.score(X_train, y_train)
        logger.info(
            "Training complete – train accuracy: %.4f, converged in %d iterations.",
            train_acc,
            self.model.n_iter_[0],
        )
        return self

    # ------------------------------------------------------------------
    # Prediction
    # ------------------------------------------------------------------

    def predict(self, X: NDArray[np.floating]) -> NDArray[np.integer]:
        """Return binary class predictions.

        Parameters
        ----------
        X : ndarray of shape (n_samples, n_features)

        Returns
        -------
        ndarray of shape (n_samples,)
            Predicted labels (0 or 1).
        """
        self._check_trained()
        return self.model.predict(X)  # type: ignore[union-attr]

    def predict_proba(self, X: NDArray[np.floating]) -> NDArray[np.floating]:
        """Return class‑probability estimates.

        Parameters
        ----------
        X : ndarray of shape (n_samples, n_features)

        Returns
        -------
        ndarray of shape (n_samples, 2)
            Column 0 = P(legitimate), column 1 = P(fraud).
        """
        self._check_trained()
        return self.model.predict_proba(X)  # type: ignore[union-attr]

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    def save(self, path: Union[str, Path]) -> Path:
        """Persist the trained model to disk using *joblib*.

        Parameters
        ----------
        path : str | Path
            Destination file path (e.g. ``artifacts/models/logistic_regression.joblib``).

        Returns
        -------
        Path
            The resolved path the model was saved to.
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

    def load(self, path: Union[str, Path]) -> "LogisticRegressionModel":
        """Load a previously saved model.

        Parameters
        ----------
        path : str | Path
            Path to a ``.joblib`` file produced by :meth:`save`.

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

    def get_coefficients(self) -> Optional[Dict[str, float]]:
        """Return feature-name → coefficient mapping (if available)."""
        self._check_trained()
        coeffs = self.model.coef_[0]  # type: ignore[union-attr]
        if self._feature_names and len(self._feature_names) == len(coeffs):
            return dict(zip(self._feature_names, coeffs.tolist()))
        return dict(enumerate(coeffs.tolist()))  # type: ignore[arg-type]

    def _check_trained(self) -> None:
        if not self.is_trained or self.model is None:
            raise RuntimeError(
                "Model has not been trained yet. Call train() first."
            )

    def __repr__(self) -> str:
        status = "trained" if self.is_trained else "untrained"
        return (
            f"LogisticRegressionModel(C={self.C}, solver='{self.solver}', "
            f"status={status})"
        )
