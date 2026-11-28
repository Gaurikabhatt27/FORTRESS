"""
PyTorch Autoencoder for anomaly-based fraud detection.

The autoencoder is trained on *legitimate* transactions only. During
inference, reconstruction error serves as an anomaly score — fraudulent
transactions tend to produce higher reconstruction error because the
model never learned to reconstruct them.

Runs on **CPU** only.
"""

from __future__ import annotations

import logging
from copy import deepcopy
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
from numpy.typing import NDArray

try:
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader, TensorDataset
except ImportError as exc:  # pragma: no cover
    raise ImportError(
        "PyTorch is required for the autoencoder. "
        "Install it with: pip install torch"
    ) from exc

logger = logging.getLogger("fortress.models.autoencoder")

DEVICE = torch.device("cpu")


# ======================================================================
# Neural network
# ======================================================================

class FraudAutoencoder(nn.Module):
    """Symmetric encoder-decoder network.

    Parameters
    ----------
    input_dim : int
        Number of input features.
    encoder_layers : list[int]
        Hidden-layer sizes for the encoder. The decoder mirrors them.
    dropout : float
        Dropout probability applied after each hidden layer (0 = none).
    """

    def __init__(
        self,
        input_dim: int,
        encoder_layers: Optional[List[int]] = None,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        if encoder_layers is None:
            encoder_layers = [64, 32, 16]

        # ---- Encoder ---------------------------------------------------
        enc_modules: list[nn.Module] = []
        prev = input_dim
        for size in encoder_layers:
            enc_modules.append(nn.Linear(prev, size))
            enc_modules.append(nn.ReLU(inplace=True))
            if dropout > 0:
                enc_modules.append(nn.Dropout(p=dropout))
            prev = size
        self.encoder = nn.Sequential(*enc_modules)

        # ---- Decoder (mirror) ------------------------------------------
        dec_layers = list(reversed(encoder_layers[:-1])) + [input_dim]
        dec_modules: list[nn.Module] = []
        prev = encoder_layers[-1]
        for idx, size in enumerate(dec_layers):
            dec_modules.append(nn.Linear(prev, size))
            if idx < len(dec_layers) - 1:
                dec_modules.append(nn.ReLU(inplace=True))
                if dropout > 0:
                    dec_modules.append(nn.Dropout(p=dropout))
            # Last layer: no activation (linear reconstruction)
            prev = size
        self.decoder = nn.Sequential(*dec_modules)

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # noqa: D401
        """Forward pass: encode → decode."""
        encoded = self.encoder(x)
        decoded = self.decoder(encoded)
        return decoded


# ======================================================================
# Trainer / inference wrapper
# ======================================================================

class AutoencoderTrainer:
    """Handles training, scoring, and persistence for :class:`FraudAutoencoder`.

    Parameters
    ----------
    config : dict, optional
        Configuration dictionary (``models.autoencoder`` section)::

            encoder_layers: [64, 32, 16]
            dropout: 0.2
            learning_rate: 0.001
            batch_size: 256
            epochs: 50
            patience: 5
    """

    def __init__(self, config: Optional[Dict[str, Any]] = None) -> None:
        self.config = config or {}

        self.encoder_layers: List[int] = (
            self.config.get("encoder_layers")
            or self.config.get("encoder_dims")
            or [64, 32, 16]
        )
        self.dropout: float = float(self.config.get("dropout", 0.2))
        self.learning_rate: float = float(self.config.get("learning_rate", 1e-3))
        self.batch_size: int = int(self.config.get("batch_size", 256))
        self.epochs: int = int(self.config.get("epochs", 50))
        self.patience: int = int(self.config.get("patience", 5))

        self.model: Optional[FraudAutoencoder] = None
        self.threshold: Optional[float] = None
        self._norm_low: Optional[float] = None
        self._norm_high: Optional[float] = None
        self.is_trained: bool = False
        self._train_timestamp: Optional[str] = None
        self._input_dim: Optional[int] = None
        self._history: Dict[str, List[float]] = {"train_loss": [], "val_loss": []}

        logger.info(
            "AutoencoderTrainer initialised (layers=%s, lr=%.5f, "
            "batch=%d, epochs=%d, patience=%d)",
            self.encoder_layers,
            self.learning_rate,
            self.batch_size,
            self.epochs,
            self.patience,
        )

    # ------------------------------------------------------------------
    # Tensor helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _to_tensor(arr: NDArray) -> torch.Tensor:
        """Safely convert a numpy array to a float32 CPU tensor, replacing NaN with 0."""
        arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0).astype(
            np.float32
        )
        return torch.from_numpy(arr).to(DEVICE)

    @staticmethod
    def _make_loader(
        X: NDArray, batch_size: int, shuffle: bool = True
    ) -> DataLoader:
        tensor = AutoencoderTrainer._to_tensor(X)
        dataset = TensorDataset(tensor)
        return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle)

    # ------------------------------------------------------------------
    # Training
    # ------------------------------------------------------------------

    def train(
        self,
        X_train: NDArray[np.floating],
        y_train: NDArray[np.integer],
        X_val: Optional[NDArray[np.floating]] = None,
        y_val: Optional[NDArray[np.integer]] = None,
    ) -> "AutoencoderTrainer":
        """Train the autoencoder on **legitimate transactions only**.

        Fraudulent samples (``y == 1``) are removed from the training set
        automatically. If validation data is provided, it is used for
        early stopping and (optionally) threshold selection.

        Parameters
        ----------
        X_train, y_train : array-like
            Full training set (both classes).
        X_val, y_val : array-like, optional
            Validation set (both classes). Used for early stopping.

        Returns
        -------
        self
        """
        # Filter to legitimate only for training
        legit_mask = y_train == 0
        X_legit = X_train[legit_mask]
        logger.info(
            "Autoencoder training – using %d legitimate samples "
            "(dropped %d fraud samples).",
            X_legit.shape[0],
            int(np.sum(~legit_mask)),
        )

        self._input_dim = X_legit.shape[1]
        self.model = FraudAutoencoder(
            input_dim=self._input_dim,
            encoder_layers=self.encoder_layers,
            dropout=self.dropout,
        ).to(DEVICE)

        criterion = nn.MSELoss()
        optimizer = torch.optim.Adam(
            self.model.parameters(), lr=self.learning_rate
        )

        train_loader = self._make_loader(X_legit, self.batch_size, shuffle=True)

        # Validation loader (legitimate only for loss, full for threshold)
        val_loader: Optional[DataLoader] = None
        if X_val is not None:
            val_legit_mask = y_val == 0
            X_val_legit = X_val[val_legit_mask]
            if len(X_val_legit) > 0:
                val_loader = self._make_loader(
                    X_val_legit, self.batch_size, shuffle=False
                )

        best_val_loss = float("inf")
        best_state: Optional[dict] = None
        epochs_no_improve = 0
        self._history = {"train_loss": [], "val_loss": []}

        for epoch in range(1, self.epochs + 1):
            # --- Train ---
            self.model.train()
            epoch_loss = 0.0
            n_batches = 0
            for (batch_x,) in train_loader:
                optimizer.zero_grad()
                reconstructed = self.model(batch_x)
                loss = criterion(reconstructed, batch_x)
                loss.backward()
                optimizer.step()
                epoch_loss += loss.item()
                n_batches += 1
            avg_train_loss = epoch_loss / max(n_batches, 1)
            self._history["train_loss"].append(avg_train_loss)

            # --- Validate ---
            avg_val_loss = float("nan")
            if val_loader is not None:
                self.model.eval()
                val_total = 0.0
                val_n = 0
                with torch.no_grad():
                    for (batch_x,) in val_loader:
                        recon = self.model(batch_x)
                        val_total += criterion(recon, batch_x).item()
                        val_n += 1
                avg_val_loss = val_total / max(val_n, 1)
            self._history["val_loss"].append(avg_val_loss)

            if epoch % 5 == 0 or epoch == 1:
                logger.info(
                    "Epoch %3d/%d  train_loss=%.6f  val_loss=%.6f",
                    epoch,
                    self.epochs,
                    avg_train_loss,
                    avg_val_loss,
                )

            # --- Early stopping ---
            check_loss = avg_val_loss if val_loader is not None else avg_train_loss
            if check_loss < best_val_loss:
                best_val_loss = check_loss
                best_state = deepcopy(self.model.state_dict())
                epochs_no_improve = 0
            else:
                epochs_no_improve += 1
                if epochs_no_improve >= self.patience:
                    logger.info(
                        "Early stopping triggered at epoch %d (patience=%d).",
                        epoch,
                        self.patience,
                    )
                    break

        # Restore best weights
        if best_state is not None:
            self.model.load_state_dict(best_state)

        self.is_trained = True
        self._train_timestamp = datetime.now(timezone.utc).isoformat()

        # Fit fallback normalization on legitimate training samples;
        # calibration partition should override via fit_normalization(X_cal, y_cal).
        self.fit_normalization(X_legit)

        # Set threshold if validation/calibration data with both classes is available
        if X_val is not None and y_val is not None and np.sum(y_val == 1) > 0:
            self.set_threshold(X_val, y_val)

        logger.info(
            "Autoencoder training complete – final best loss: %.6f, "
            "threshold: %s",
            best_val_loss,
            self.threshold,
        )
        return self

    # ------------------------------------------------------------------
    # Scoring
    # ------------------------------------------------------------------

    def get_reconstruction_error(self, X: NDArray) -> NDArray[np.floating]:
        """Compute per-sample mean-squared reconstruction error.

        Parameters
        ----------
        X : ndarray (n_samples, n_features)

        Returns
        -------
        ndarray (n_samples,)
            MSE reconstruction error for each sample.
        """
        self._check_trained()
        arr = np.asarray(X)
        if arr.size == 0 or arr.shape[0] == 0:
            return np.array([], dtype=np.float32)
        self.model.eval()  # type: ignore[union-attr]
        tensor = self._to_tensor(arr)
        with torch.no_grad():
            recon = self.model(tensor)  # type: ignore[misc]
        mse = torch.mean((tensor - recon) ** 2, dim=1)
        errors = mse.cpu().numpy()
        return np.nan_to_num(errors, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)

    def fit_normalization(
        self,
        X_cal: NDArray[np.floating],
        y_cal: Optional[NDArray[np.integer]] = None,
        low_percentile: float = 5.0,
        high_percentile: float = 99.0,
    ) -> Tuple[float, float]:
        """Fit stable percentile-based normalization bounds on calibration data.

        Uses legitimate calibration samples (``y_cal == 0``) when labels are
        provided so the reference scale reflects normal transaction errors.
        """
        self._check_trained()
        if y_cal is not None:
            legit_mask = np.asarray(y_cal) == 0
            X_ref = X_cal[legit_mask] if np.any(legit_mask) else X_cal
        else:
            X_ref = X_cal

        errors = self.get_reconstruction_error(X_ref)
        if errors.size == 0:
            self._norm_low = 0.0
            self._norm_high = 1.0
        else:
            self._norm_low = float(np.percentile(errors, low_percentile))
            self._norm_high = float(np.percentile(errors, high_percentile))

        logger.info(
            "Autoencoder normalization fitted (low=%.6f, high=%.6f)",
            self._norm_low,
            self._norm_high,
        )
        return self._norm_low, self._norm_high

    def get_anomaly_scores(self, X: NDArray) -> NDArray[np.floating]:
        """Return stably normalised anomaly scores in [0, 1].

        Uses the fixed percentile bounds fitted on calibration data so that
        each transaction receives the same score regardless of batch context.
        """
        errors = self.get_reconstruction_error(X)
        if errors.size == 0:
            return errors

        if self._norm_low is None or self._norm_high is None:
            # Fallback if called before fit_normalization
            low = float(np.min(errors))
            high = float(np.max(errors))
        else:
            low = self._norm_low
            high = self._norm_high

        denom = high - low
        if not np.isfinite(denom) or denom < 1e-10:
            return np.zeros_like(errors, dtype=np.float32)

        scaled = (errors - low) / denom
        scaled = np.nan_to_num(scaled, nan=0.0, posinf=1.0, neginf=0.0)
        return np.clip(scaled, 0.0, 1.0).astype(np.float32)

    # ------------------------------------------------------------------
    # Threshold selection
    # ------------------------------------------------------------------

    def set_threshold(
        self,
        X_val: NDArray[np.floating],
        y_val: NDArray[np.integer],
    ) -> float:
        """Find an optimal anomaly threshold using validation data.

        The threshold is chosen to maximise the F1 score on the
        validation set, trying percentiles of the reconstruction-error
        distribution of *legitimate* samples.

        Parameters
        ----------
        X_val : ndarray
        y_val : ndarray  (must contain both classes)

        Returns
        -------
        float
            The chosen threshold.
        """
        errors = self.get_reconstruction_error(X_val)
        if errors.size == 0:
            self.threshold = 0.0
            return self.threshold

        y_arr = np.asarray(y_val)
        if len(np.unique(y_arr)) < 2:
            legit_errors = errors[y_arr == 0] if np.any(y_arr == 0) else errors
            pct = float(self.config.get("anomaly_threshold_percentile", 95))
            self.threshold = float(np.percentile(legit_errors, pct))
            logger.info("Single-class calibration data; threshold set to %.6f (p%.0f)", self.threshold, pct)
            return self.threshold

        best_f1 = -1.0
        best_thr = float(np.percentile(errors, 95))

        # Try a range of candidate thresholds
        candidates = np.percentile(errors, np.arange(80, 100, 0.5))
        for thr in candidates:
            preds = (errors > thr).astype(int)
            tp = int(np.sum((preds == 1) & (y_val == 1)))
            fp = int(np.sum((preds == 1) & (y_val == 0)))
            fn = int(np.sum((preds == 0) & (y_val == 1)))
            precision = tp / max(tp + fp, 1)
            recall = tp / max(tp + fn, 1)
            f1 = (
                2 * precision * recall / max(precision + recall, 1e-10)
            )
            if f1 > best_f1:
                best_f1 = f1
                best_thr = float(thr)

        self.threshold = best_thr
        logger.info(
            "Threshold set to %.6f (validation F1=%.4f)", best_thr, best_f1
        )
        return best_thr

    # ------------------------------------------------------------------
    # Prediction
    # ------------------------------------------------------------------

    def predict(self, X: NDArray[np.floating]) -> NDArray[np.integer]:
        """Binary predictions based on reconstruction-error threshold.

        Returns
        -------
        ndarray (n_samples,)
            1 = predicted fraud, 0 = predicted legitimate.
        """
        if self.threshold is None:
            raise RuntimeError(
                "Threshold has not been set. Call set_threshold() or train "
                "with validation data first."
            )
        errors = self.get_reconstruction_error(X)
        return (errors > self.threshold).astype(np.int64)

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    def save(self, path: Union[str, Path]) -> Path:
        """Save model state, threshold, and config to disk.

        Parameters
        ----------
        path : str | Path
            Destination file (e.g. ``artifacts/models/autoencoder.pt``).

        Returns
        -------
        Path
        """
        self._check_trained()
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)

        payload = {
            "model_state_dict": self.model.state_dict(),  # type: ignore[union-attr]
            "config": self.config,
            "input_dim": self._input_dim,
            "encoder_layers": self.encoder_layers,
            "dropout": self.dropout,
            "threshold": self.threshold,
            "norm_low": self._norm_low,
            "norm_high": self._norm_high,
            "train_timestamp": self._train_timestamp,
            "history": self._history,
        }
        torch.save(payload, path)
        logger.info("Autoencoder saved to %s", path)
        return path

    def load(self, path: Union[str, Path]) -> "AutoencoderTrainer":
        """Load a previously saved autoencoder.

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

        payload = torch.load(path, map_location=DEVICE, weights_only=False)

        self._input_dim = payload["input_dim"]
        self.encoder_layers = payload.get("encoder_layers", self.encoder_layers)
        self.dropout = payload.get("dropout", self.dropout)
        self.config = payload.get("config", self.config)
        self.threshold = payload.get("threshold")
        self._norm_low = payload.get("norm_low")
        self._norm_high = payload.get("norm_high")
        self._train_timestamp = payload.get("train_timestamp")
        self._history = payload.get("history", {"train_loss": [], "val_loss": []})

        self.model = FraudAutoencoder(
            input_dim=self._input_dim,
            encoder_layers=self.encoder_layers,
            dropout=self.dropout,
        ).to(DEVICE)
        self.model.load_state_dict(payload["model_state_dict"])
        self.model.eval()
        self.is_trained = True

        logger.info("Autoencoder loaded from %s", path)
        return self

    # ------------------------------------------------------------------
    # Properties & helpers
    # ------------------------------------------------------------------

    @property
    def training_history(self) -> Dict[str, List[float]]:
        """Return per-epoch training and validation losses."""
        return self._history

    def _check_trained(self) -> None:
        if not self.is_trained or self.model is None:
            raise RuntimeError(
                "Model has not been trained yet. Call train() first."
            )

    def __repr__(self) -> str:
        status = "trained" if self.is_trained else "untrained"
        return (
            f"AutoencoderTrainer(layers={self.encoder_layers}, "
            f"threshold={self.threshold}, status={status})"
        )
