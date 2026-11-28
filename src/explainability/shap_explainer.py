"""
SHAP-based explainability module for fraud detection models.

Provides the ``FraudExplainer`` class that wraps SHAP to deliver global
feature importance, per-prediction explanations, and both visual and
human-readable output.
"""

from typing import Any, Dict, List, Optional, Tuple

import matplotlib
import matplotlib.pyplot as plt
import numpy as np

matplotlib.use("Agg")  # non-interactive backend for server environments

try:
    import shap
except ImportError:  # pragma: no cover
    shap = None  # type: ignore[assignment]


class FraudExplainer:
    """Explain fraud-detection model predictions using SHAP values.

    Automatically selects the appropriate SHAP explainer based on the model
    type:

    * **TreeExplainer** — for tree-based models (RandomForest, XGBoost,
      LightGBM, etc.)
    * **LinearExplainer** — for linear models (LogisticRegression, SGD, etc.)
    * **KernelExplainer** — fallback for any other model (uses a
      sampled background dataset for efficiency).

    Args:
        model: A fitted scikit-learn-compatible estimator.
        X_background: Background dataset used by the explainer (a sample
            of 100–500 rows is recommended for efficiency).
        feature_names: List of feature names matching the columns of
            ``X_background``.
    """

    def __init__(
        self,
        model: Any,
        X_background: np.ndarray,
        feature_names: Optional[List[str]] = None,
    ) -> None:
        if shap is None:
            raise ImportError(
                "The 'shap' package is required for FraudExplainer. "
                "Install it with: pip install shap"
            )

        self.model = model
        self.X_background = np.asarray(X_background)
        self.feature_names: List[str] = (
            list(feature_names)
            if feature_names is not None
            else [f"feature_{i}" for i in range(self.X_background.shape[1])]
        )

        self._explainer: Any = None
        self._explainer_type: str = "unknown"
        self._init_explainer()

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------
    def _init_explainer(self) -> None:
        """Select and initialise the best SHAP explainer for the model."""
        model_type = type(self.model).__name__.lower()

        # Tree-based models
        tree_keywords = [
            "randomforest",
            "gradientboosting",
            "xgb",
            "lgbm",
            "lightgbm",
            "catboost",
            "extratrees",
            "decisiontree",
        ]
        linear_keywords = ["logisticregression", "sgd", "linear", "ridge", "lasso"]

        try:
            if any(kw in model_type for kw in tree_keywords):
                self._explainer = shap.TreeExplainer(self.model)
                self._explainer_type = "tree"
            elif any(kw in model_type for kw in linear_keywords):
                self._explainer = shap.LinearExplainer(
                    self.model, self.X_background
                )
                self._explainer_type = "linear"
            else:
                # Fallback: KernelExplainer with a small background sample
                bg = self.X_background
                if bg.shape[0] > 100:
                    indices = np.random.default_rng(42).choice(
                        bg.shape[0], size=100, replace=False
                    )
                    bg = bg[indices]
                bg_summary = shap.kmeans(bg, min(10, bg.shape[0]))

                # Use predict_proba if available, else predict
                predict_fn = (
                    self.model.predict_proba
                    if hasattr(self.model, "predict_proba")
                    else self.model.predict
                )
                self._explainer = shap.KernelExplainer(predict_fn, bg_summary)
                self._explainer_type = "kernel"
        except Exception as exc:  # noqa: BLE001
            raise RuntimeError(
                f"Failed to initialise SHAP explainer for model type "
                f"'{type(self.model).__name__}': {exc}"
            ) from exc

    def _compute_shap_values(self, X: np.ndarray) -> np.ndarray:
        """Compute SHAP values, handling multi-output models.

        Returns a 2-D array of shape (n_samples, n_features) corresponding
        to the positive-class SHAP contributions.
        """
        sv = self._explainer.shap_values(X)

        # For binary classifiers, shap_values may return a list of two arrays
        if isinstance(sv, list):
            sv = sv[1]  # positive-class contributions

        sv = np.asarray(sv)
        if sv.ndim == 1:
            sv = sv.reshape(1, -1)
        return sv

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    def get_global_importance(self) -> Dict[str, float]:
        """Calculate global feature importance via mean |SHAP| values.

        Returns:
            Dictionary mapping feature name → mean absolute SHAP value
            (computed over the background dataset).
        """
        try:
            sv = self._compute_shap_values(self.X_background)
            mean_abs = np.mean(np.abs(sv), axis=0)
            importance = {
                name: float(val)
                for name, val in zip(self.feature_names, mean_abs)
            }
            # Sort descending by importance
            return dict(sorted(importance.items(), key=lambda kv: kv[1], reverse=True))
        except Exception as exc:  # noqa: BLE001
            return {"error": f"Could not compute global importance: {exc}"}

    def explain_prediction(self, X_single: np.ndarray) -> Dict[str, Any]:
        """Explain a single prediction with per-feature SHAP contributions.

        Args:
            X_single: A single sample as a 1-D or 2-D array.

        Returns:
            Dictionary with ``base_value``, ``prediction``, and
            ``feature_contributions`` mapping feature names to SHAP values.
        """
        X_single = np.asarray(X_single)
        if X_single.ndim == 1:
            X_single = X_single.reshape(1, -1)

        try:
            sv = self._compute_shap_values(X_single)[0]

            # Base value
            base_value = self._explainer.expected_value
            if isinstance(base_value, (list, np.ndarray)):
                base_value = base_value[1] if len(base_value) > 1 else base_value[0]

            contributions = {
                name: float(val) for name, val in zip(self.feature_names, sv)
            }

            return {
                "base_value": float(base_value),
                "prediction": float(base_value + sv.sum()),
                "feature_contributions": contributions,
            }
        except Exception as exc:  # noqa: BLE001
            return {"error": f"Could not explain prediction: {exc}"}

    def plot_summary(self, X_sample: np.ndarray) -> plt.Figure:
        """Generate a SHAP summary (beeswarm) plot.

        Args:
            X_sample: Dataset sample (100–500 rows recommended).

        Returns:
            Matplotlib Figure with the SHAP summary plot.
        """
        X_sample = np.asarray(X_sample)
        try:
            sv = self._compute_shap_values(X_sample)
            fig, ax = plt.subplots(figsize=(10, max(6, len(self.feature_names) * 0.3)))
            shap.summary_plot(
                sv,
                X_sample,
                feature_names=self.feature_names,
                show=False,
            )
            plt.tight_layout()
            return plt.gcf()
        except Exception as exc:  # noqa: BLE001
            fig, ax = plt.subplots()
            ax.text(
                0.5, 0.5,
                f"SHAP summary plot failed:\n{exc}",
                ha="center", va="center", fontsize=12, wrap=True,
            )
            ax.set_axis_off()
            return fig

    def plot_force(self, X_single: np.ndarray) -> Any:
        """Generate a SHAP force plot for a single prediction.

        Args:
            X_single: A single sample as a 1-D or 2-D array.

        Returns:
            SHAP force-plot HTML object (can be rendered with
            ``shap.save_html`` or displayed in a notebook).
        """
        X_single = np.asarray(X_single)
        if X_single.ndim == 1:
            X_single = X_single.reshape(1, -1)

        try:
            sv = self._compute_shap_values(X_single)[0]
            base_value = self._explainer.expected_value
            if isinstance(base_value, (list, np.ndarray)):
                base_value = base_value[1] if len(base_value) > 1 else base_value[0]

            force_plot = shap.force_plot(
                float(base_value),
                sv,
                X_single[0],
                feature_names=self.feature_names,
                matplotlib=False,
            )
            return force_plot
        except Exception as exc:  # noqa: BLE001
            # Return a simple matplotlib figure with the error message
            fig, ax = plt.subplots(figsize=(10, 2))
            ax.text(
                0.5, 0.5,
                f"SHAP force plot failed:\n{exc}",
                ha="center", va="center", fontsize=11, wrap=True,
            )
            ax.set_axis_off()
            return fig

    def get_top_features(
        self,
        X_single: np.ndarray,
        n: int = 10,
    ) -> List[Tuple[str, float, str]]:
        """Return the top-N most influential features for a single prediction.

        Args:
            X_single: A single sample.
            n: Number of top features to return.

        Returns:
            List of (feature_name, shap_value, direction) tuples sorted by
            absolute SHAP value. Direction is ``'increases risk'`` or
            ``'decreases risk'``.
        """
        explanation = self.explain_prediction(X_single)
        if "error" in explanation:
            return []

        contributions = explanation["feature_contributions"]
        sorted_features = sorted(
            contributions.items(), key=lambda kv: abs(kv[1]), reverse=True
        )[:n]

        result: List[Tuple[str, float, str]] = []
        for feat, val in sorted_features:
            direction = "increases risk" if val > 0 else "decreases risk"
            result.append((feat, float(val), direction))
        return result

    def generate_text_explanation(
        self,
        X_single: np.ndarray,
        prediction_result: Dict[str, Any],
    ) -> str:
        """Generate a human-readable explanation for a prediction.

        Args:
            X_single: A single transaction sample.
            prediction_result: Dictionary containing at least
                ``fraud_probability`` and ``prediction_label``.

        Returns:
            Multi-line string explaining why the model made its decision.
        """
        prob = prediction_result.get("fraud_probability", None)
        label = prediction_result.get("prediction_label", "Unknown")

        lines: List[str] = [
            "=== Transaction Risk Explanation ===",
            f"Prediction: {label}",
        ]
        if prob is not None:
            lines.append(f"Fraud Probability: {prob:.4f} ({prob * 100:.2f}%)")
        lines.append("")

        top_features = self.get_top_features(X_single, n=10)
        if not top_features:
            lines.append(
                "Unable to compute feature contributions for this transaction."
            )
            return "\n".join(lines)

        lines.append("Key factors influencing this prediction:")
        lines.append("-" * 45)
        for rank, (feat, val, direction) in enumerate(top_features, 1):
            # Note if feature is likely anonymised (V1-V339 pattern)
            anon_note = ""
            if feat.startswith("V") and feat[1:].isdigit():
                anon_note = " [anonymised feature]"
            lines.append(
                f"  {rank}. {feat}{anon_note}: "
                f"SHAP={val:+.4f} → {direction}"
            )
        lines.append("")
        lines.append(
            "Positive SHAP values push the prediction toward fraud; "
            "negative values push toward legitimate."
        )

        return "\n".join(lines)
