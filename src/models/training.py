"""
Training orchestrator for all FORTRESS fraud-detection models.

Provides :class:`ModelTrainer` which trains, saves, and catalogues every
model defined in the project configuration.
"""

from __future__ import annotations

import gc
import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
from numpy.typing import NDArray

from src.models.autoencoder import AutoencoderTrainer
from src.models.baseline import LogisticRegressionModel
from src.models.random_forest import RandomForestModel
from src.models.xgboost_model import XGBoostModel

logger = logging.getLogger("fortress.models.training")

# Default artifact directories (relative to project root)
_DEFAULT_MODELS_DIR = Path("artifacts/models")
_DEFAULT_META_DIR = Path("artifacts/metadata")

# Registry mapping config key → model class
_MODEL_REGISTRY: Dict[str, type] = {
    "logistic_regression": LogisticRegressionModel,
    "random_forest": RandomForestModel,
    "xgboost": XGBoostModel,
    "autoencoder": AutoencoderTrainer,
}


class ModelTrainer:
    """Orchestrates training, saving, and metadata bookkeeping for all models.

    Parameters
    ----------
    config : dict, optional
        Full project config (the ``models`` key is extracted automatically).
    models_dir : str | Path, optional
        Directory to store trained model artefacts.
    """

    def __init__(
        self,
        config: Optional[Dict[str, Any]] = None,
        models_dir: Optional[Path] = None,
    ) -> None:
        self.config = config or {}
        self.models_config: Dict[str, Any] = self.config.get("models", {})
        self.models_dir = Path(models_dir) if models_dir else _DEFAULT_MODELS_DIR
        self.meta_dir = _DEFAULT_META_DIR

        self.models_dir.mkdir(parents=True, exist_ok=True)
        self.meta_dir.mkdir(parents=True, exist_ok=True)

        logger.info("ModelTrainer ready – artifacts → %s", self.models_dir)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def train_all_models(
        self,
        X_train: NDArray[np.floating],
        y_train: NDArray[np.integer],
        X_val: NDArray[np.floating],
        y_val: NDArray[np.integer],
        config: Optional[Dict[str, Any]] = None,
        feature_names: Optional[list[str]] = None,
    ) -> Dict[str, Any]:
        """Train every model listed in the config and save artefacts.

        Parameters
        ----------
        X_train, y_train : array-like
            Training data.
        X_val, y_val : array-like
            Validation data (used for early stopping / threshold).
        config : dict, optional
            Override config for this run.
        feature_names : list[str], optional
            Human-readable feature names.

        Returns
        -------
        dict
            ``{model_name: {model, path, train_info, ...}}``
        """
        effective_config = config or self.config
        models_cfg = effective_config.get("models", self.models_config)

        results: Dict[str, Any] = {}
        for model_name in _MODEL_REGISTRY:
            model_cfg = models_cfg.get(model_name, {})
            # Default to enabled=True if model section is omitted from config
            is_enabled = bool(model_cfg.get("enabled", True))
            if not is_enabled:
                logger.info("Skipping disabled model: %s", model_name)
                results[model_name] = {
                    "status": "disabled",
                    "path": None,
                    "train_info": {"model_name": model_name, "enabled": False},
                }
                continue

            try:
                result = self.train_model(
                    model_name=model_name,
                    X_train=X_train,
                    y_train=y_train,
                    X_val=X_val,
                    y_val=y_val,
                    config=effective_config,
                    feature_names=feature_names,
                )
                # Release fitted model object from memory after saving
                results[model_name] = {
                    "status": result["status"],
                    "path": result["path"],
                    "train_info": result["train_info"],
                }
                del result
                gc.collect()
            except Exception as exc:
                logger.exception("Failed to train model: %s", model_name)
                results[model_name] = {
                    "status": "failed",
                    "path": None,
                    "error": str(exc),
                }

        # Save combined metadata
        self._save_training_metadata(results, effective_config)
        logger.info(
            "Training run finished. Succeeded: %d | Disabled: %d | Failed: %d",
            sum(1 for r in results.values() if r.get("status") == "success"),
            sum(1 for r in results.values() if r.get("status") == "disabled"),
            sum(1 for r in results.values() if r.get("status") == "failed"),
        )
        return results

    def train_model(
        self,
        model_name: str,
        X_train: NDArray[np.floating],
        y_train: NDArray[np.integer],
        X_val: NDArray[np.floating],
        y_val: NDArray[np.integer],
        config: Optional[Dict[str, Any]] = None,
        feature_names: Optional[list[str]] = None,
    ) -> Dict[str, Any]:
        """Train a single model by name.

        Parameters
        ----------
        model_name : str
            Key in ``_MODEL_REGISTRY`` (e.g. ``"xgboost"``).
        X_train, y_train, X_val, y_val : array-like
        config : dict, optional
        feature_names : list[str], optional

        Returns
        -------
        dict
            Contains ``model``, ``path``, ``status``, and ``train_info``.
        """
        if model_name not in _MODEL_REGISTRY:
            raise ValueError(
                f"Unknown model: {model_name}. "
                f"Available: {list(_MODEL_REGISTRY.keys())}"
            )

        effective_config = config or self.config
        model_cfg = effective_config.get("models", {}).get(model_name, {})

        logger.info("=" * 60)
        logger.info("Training model: %s", model_name)
        logger.info("=" * 60)

        cls = _MODEL_REGISTRY[model_name]
        start_time = datetime.now(timezone.utc)

        if model_name == "autoencoder":
            trained_model = cls(config=model_cfg)
            trained_model.train(X_train, y_train, X_val, y_val)
            save_path = self.models_dir / "autoencoder.pt"
        else:
            trained_model = cls(config=model_cfg)
            # XGBoost supports eval_set for early stopping
            if model_name == "xgboost":
                trained_model.train(
                    X_train, y_train, X_val, y_val, feature_names=feature_names
                )
            else:
                trained_model.train(X_train, y_train, feature_names=feature_names)
            save_path = self.models_dir / f"{model_name}.joblib"

        # Save
        trained_model.save(save_path)
        end_time = datetime.now(timezone.utc)

        train_info = {
            "model_name": model_name,
            "config_used": model_cfg,
            "train_samples": int(X_train.shape[0]),
            "val_samples": int(X_val.shape[0]),
            "n_features": int(X_train.shape[1]),
            "start_time": start_time.isoformat(),
            "end_time": end_time.isoformat(),
            "duration_seconds": (end_time - start_time).total_seconds(),
        }

        logger.info(
            "Model %s trained in %.1f s → %s",
            model_name,
            train_info["duration_seconds"],
            save_path,
        )

        return {
            "model": trained_model,
            "path": str(save_path),
            "status": "success",
            "train_info": train_info,
        }

    # ------------------------------------------------------------------
    # Metadata
    # ------------------------------------------------------------------

    def _save_training_metadata(
        self, results: Dict[str, Any], config: Dict[str, Any]
    ) -> Path:
        """Write a JSON metadata file summarising the training run."""
        timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        meta_path = self.meta_dir / f"training_run_{timestamp}.json"

        meta: Dict[str, Any] = {
            "timestamp": timestamp,
            "models": {},
            "config_snapshot": config.get("models", {}),
        }

        for name, result in results.items():
            info = result.get("train_info", {})
            meta["models"][name] = {
                "status": result.get("status", "unknown"),
                "path": result.get("path"),
                **{k: v for k, v in info.items() if k != "model_name"},
            }

        meta_path.parent.mkdir(parents=True, exist_ok=True)
        with open(meta_path, "w", encoding="utf-8") as fh:
            json.dump(meta, fh, indent=2, default=str)

        logger.info("Training metadata saved to %s", meta_path)
        return meta_path
