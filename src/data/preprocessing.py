"""
Preprocessing pipeline for the IEEE-CIS Fraud Detection dataset.

This module provides a comprehensive preprocessing pipeline that handles:
- Automatic numeric/categorical column identification
- Missing value imputation (median for numeric, mode for categorical)
- High-cardinality categorical grouping
- Label encoding for categoricals
- Standard scaling for numerics
- Removal of columns with excessive missing values
- Time-based train/validation/test splitting
- Save/load of fitted preprocessor state for reproducible inference

Usage:
    preprocessor = TransactionPreprocessor()
    X_train, X_val, y_train, y_val, feature_names = preprocessor.fit_transform(df)
    preprocessor.save("models/preprocessor.joblib")

    preprocessor2 = TransactionPreprocessor.load("models/preprocessor.joblib")
    X_new = preprocessor2.transform(df_new)
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import joblib
import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder, StandardScaler

logger = logging.getLogger(__name__)


class TransactionPreprocessor:
    """End-to-end preprocessor for IEEE-CIS transaction data.

    Handles column identification, imputation, encoding, scaling,
    and time-based splitting in a fit/transform API compatible with
    scikit-learn pipeline patterns.

    Parameters
    ----------
    missing_numeric_strategy : str
        Strategy for imputing numeric missing values.
        One of ``'median'``, ``'mean'``, ``'zero'``.  Default ``'median'``.
    missing_categorical_strategy : str
        Strategy for imputing categorical missing values.
        One of ``'mode'``, ``'missing'``.  Default ``'mode'``.
    high_cardinality_threshold : int
        Categoricals with more unique values than this are capped;
        rare categories are grouped as ``'OTHER'``.  Default ``50``.
    missing_threshold : float
        Columns with a missing-value fraction above this are dropped.
        Default ``0.95``.
    val_frac : float
        Fraction of data for the validation split.  Default ``0.15``.
    test_frac : float
        Fraction of data for the test split.  Default ``0.15``.
    target_col : str
        Name of the target column.  Default ``'isFraud'``.
    id_col : str
        Name of the ID column (preserved but not used as a feature).
        Default ``'TransactionID'``.
    time_col : str
        Name of the timestamp column used for time-based splitting.
        Default ``'TransactionDT'``.
    """

    # Columns that must never appear in feature matrices
    _RESERVED_COLS = {"isFraud", "TransactionID"}

    def __init__(
        self,
        missing_numeric_strategy: str = "median",
        missing_categorical_strategy: str = "mode",
        high_cardinality_threshold: int = 50,
        missing_threshold: float = 0.95,
        val_frac: float = 0.15,
        test_frac: float = 0.15,
        target_col: str = "isFraud",
        id_col: str = "TransactionID",
        time_col: str = "TransactionDT",
    ) -> None:
        # --- config ---
        self.missing_numeric_strategy = missing_numeric_strategy
        self.missing_categorical_strategy = missing_categorical_strategy
        self.high_cardinality_threshold = high_cardinality_threshold
        self.missing_threshold = missing_threshold
        self.val_frac = val_frac
        self.test_frac = test_frac
        self.target_col = target_col
        self.id_col = id_col
        self.time_col = time_col

        # --- fitted state (populated by fit) ---
        self._is_fitted: bool = False
        self.numeric_cols_: List[str] = []
        self.categorical_cols_: List[str] = []
        self.dropped_cols_: List[str] = []
        self.feature_names_: List[str] = []

        # Imputation values
        self.numeric_fill_values_: Dict[str, float] = {}
        self.categorical_fill_values_: Dict[str, str] = {}

        # High-cardinality: set of allowed values per column
        self.allowed_categories_: Dict[str, set] = {}

        # Encoders
        self.label_encoders_: Dict[str, LabelEncoder] = {}
        self.scaler_: Optional[StandardScaler] = None

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def fit(self, df: pd.DataFrame) -> "TransactionPreprocessor":
        """Learn preprocessing parameters from training data.

        Parameters
        ----------
        df : pd.DataFrame
            Raw training dataframe (must contain target and ID columns).

        Returns
        -------
        TransactionPreprocessor
            ``self``, for method chaining.
        """
        df = df.copy()
        logger.info("Fitting preprocessor on %d rows, %d columns", len(df), len(df.columns))

        # 1. Identify columns to drop (>threshold missing)
        missing_fracs = df.isnull().mean()
        self.dropped_cols_ = missing_fracs[missing_fracs > self.missing_threshold].index.tolist()
        logger.info("Dropping %d columns with >%.0f%% missing", len(self.dropped_cols_), self.missing_threshold * 100)

        # Build the working column list (exclude reserved + dropped)
        exclude = set(self.dropped_cols_) | self._RESERVED_COLS | {self.time_col}
        working_cols = [c for c in df.columns if c not in exclude]

        # 2. Identify numeric vs categorical
        self.numeric_cols_ = []
        self.categorical_cols_ = []
        for col in working_cols:
            if pd.api.types.is_numeric_dtype(df[col]):
                self.numeric_cols_.append(col)
            else:
                self.categorical_cols_.append(col)
        logger.info("Numeric features: %d, Categorical features: %d", len(self.numeric_cols_), len(self.categorical_cols_))

        # 3. Compute fill values for numeric columns
        for col in self.numeric_cols_:
            if self.missing_numeric_strategy == "median":
                self.numeric_fill_values_[col] = float(df[col].median())
            elif self.missing_numeric_strategy == "mean":
                self.numeric_fill_values_[col] = float(df[col].mean())
            elif self.missing_numeric_strategy == "zero":
                self.numeric_fill_values_[col] = 0.0
            else:
                raise ValueError(f"Unknown numeric strategy: {self.missing_numeric_strategy}")

        # 4. Compute fill values for categorical columns
        for col in self.categorical_cols_:
            if self.missing_categorical_strategy == "mode":
                mode_vals = df[col].mode()
                self.categorical_fill_values_[col] = str(mode_vals.iloc[0]) if len(mode_vals) > 0 else "MISSING"
            elif self.missing_categorical_strategy == "missing":
                self.categorical_fill_values_[col] = "MISSING"
            else:
                raise ValueError(f"Unknown categorical strategy: {self.missing_categorical_strategy}")

        # 5. High-cardinality capping – learn allowed values
        for col in self.categorical_cols_:
            filled = df[col].fillna(self.categorical_fill_values_[col]).astype(str)
            nunique = filled.nunique()
            if nunique > self.high_cardinality_threshold:
                # Keep the top-N most frequent values; rest → OTHER
                top_values = filled.value_counts().head(self.high_cardinality_threshold).index.tolist()
                self.allowed_categories_[col] = set(top_values)
                logger.info("Column '%s': capping %d categories to top %d", col, nunique, self.high_cardinality_threshold)
            else:
                self.allowed_categories_[col] = set(filled.unique())

        # 6. Build label encoders on (capped) training values
        for col in self.categorical_cols_:
            filled = df[col].fillna(self.categorical_fill_values_[col]).astype(str)
            allowed = self.allowed_categories_[col]
            capped = filled.apply(lambda x: x if x in allowed else "OTHER")
            le = LabelEncoder()
            # Fit on all possible labels including OTHER
            all_labels = sorted(allowed | {"OTHER"})
            le.fit(all_labels)
            self.label_encoders_[col] = le

        # 7. Fit scaler on imputed numeric columns
        df_num = df[self.numeric_cols_].copy()
        for col in self.numeric_cols_:
            df_num[col] = df_num[col].fillna(self.numeric_fill_values_[col])
        self.scaler_ = StandardScaler()
        self.scaler_.fit(df_num)

        # 8. Build feature name list (numeric first, then encoded categoricals)
        self.feature_names_ = list(self.numeric_cols_) + list(self.categorical_cols_)

        self._is_fitted = True
        logger.info("Preprocessor fitted. Total features: %d", len(self.feature_names_))
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Apply learned preprocessing to a dataframe.

        Parameters
        ----------
        df : pd.DataFrame
            Raw dataframe to transform.

        Returns
        -------
        pd.DataFrame
            Transformed feature matrix (no target, no ID, no time column).
        """
        self._check_fitted()

        # --- Numeric ---
        result_parts: List[pd.DataFrame] = []

        if self.numeric_cols_:
            num_data: Dict[str, Any] = {}
            for col in self.numeric_cols_:
                fill_val = self.numeric_fill_values_[col]
                if col in df.columns:
                    num_data[col] = df[col].fillna(fill_val)
                else:
                    # Column absent at inference – fill with training fill value
                    num_data[col] = fill_val

            num_df = pd.DataFrame(num_data, index=df.index)
            scaled = self.scaler_.transform(num_df)  # type: ignore[union-attr]
            num_scaled = pd.DataFrame(scaled, columns=self.numeric_cols_, index=df.index)
            result_parts.append(num_scaled)

        # --- Categorical ---
        if self.categorical_cols_:
            cat_data: Dict[str, pd.Series] = {}
            for col in self.categorical_cols_:
                fill_val = self.categorical_fill_values_[col]
                if col in df.columns:
                    filled = df[col].fillna(fill_val).astype(str)
                else:
                    filled = pd.Series(fill_val, index=df.index, dtype=object).astype(str)

                allowed = self.allowed_categories_[col]
                le = self.label_encoders_[col]
                class_to_code = {cls_val: int(idx) for idx, cls_val in enumerate(le.classes_)}
                other_code = class_to_code.get("OTHER", 0)
                allowed_mapping = {
                    val: class_to_code[val]
                    for val in allowed
                    if val in class_to_code
                }
                cat_data[col] = filled.map(allowed_mapping).fillna(other_code).astype(np.int64)

            cat_df = pd.DataFrame(cat_data, index=df.index)
            result_parts.append(cat_df)

        result = pd.concat(result_parts, axis=1)
        # Ensure column order matches feature_names_
        result = result[self.feature_names_]
        return result

    def fit_transform(
        self,
        df: pd.DataFrame,
    ) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series, List[str]]:
        """Fit the preprocessor and return train/val splits.

        The data is split chronologically using ``TransactionDT`` so that
        no future information leaks into training.

        Parameters
        ----------
        df : pd.DataFrame
            Full raw dataset with target, ID, and time columns.

        Returns
        -------
        X_train : pd.DataFrame
        X_val : pd.DataFrame
        y_train : pd.Series
        y_val : pd.Series
        feature_names : list[str]
        """
        if self.target_col not in df.columns:
            raise ValueError(f"Target column '{self.target_col}' not found in dataframe")
        if self.time_col not in df.columns:
            raise ValueError(f"Time column '{self.time_col}' not found in dataframe")

        # Sort by time for chronological split
        df = df.sort_values(self.time_col).reset_index(drop=True)

        n = len(df)
        train_end = int(n * (1.0 - self.val_frac - self.test_frac))
        val_end = int(n * (1.0 - self.test_frac))

        df_train = df.iloc[:train_end].copy()
        df_val = df.iloc[train_end:val_end].copy()
        # df_test = df.iloc[val_end:].copy()  # available but not returned

        logger.info(
            "Time-based split: train=%d, val=%d, test=%d",
            train_end,
            val_end - train_end,
            n - val_end,
        )

        # Fit only on training data
        self.fit(df_train)

        # Extract targets
        y_train = df_train[self.target_col].copy()
        y_val = df_val[self.target_col].copy()

        # Transform
        X_train = self.transform(df_train)
        X_val = self.transform(df_val)

        return X_train, X_val, y_train, y_val, self.get_feature_names()

    def get_feature_names(self) -> List[str]:
        """Return the ordered list of output feature names.

        Returns
        -------
        list[str]
            Feature names after preprocessing (numeric + encoded categorical).

        Raises
        ------
        RuntimeError
            If the preprocessor has not been fitted yet.
        """
        self._check_fitted()
        return list(self.feature_names_)

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    def save(self, path: Union[str, Path]) -> Path:
        """Persist the fitted preprocessor to disk.

        Parameters
        ----------
        path : str or Path
            Destination file path (e.g. ``'models/preprocessor.joblib'``).

        Returns
        -------
        Path
            The resolved path that was written.
        """
        self._check_fitted()
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self.__dict__, path)
        logger.info("Preprocessor saved to %s", path)
        return path

    @classmethod
    def load(cls, path: Union[str, Path]) -> "TransactionPreprocessor":
        """Load a previously saved preprocessor.

        Parameters
        ----------
        path : str or Path
            Path to the saved ``.joblib`` file.

        Returns
        -------
        TransactionPreprocessor
            Restored preprocessor ready for ``transform()``.

        Raises
        ------
        FileNotFoundError
            If the file does not exist.
        """
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"Preprocessor file not found: {path}")
        state: Dict[str, Any] = joblib.load(path)
        obj = cls.__new__(cls)
        obj.__dict__.update(state)
        logger.info("Preprocessor loaded from %s", path)
        return obj

    # ------------------------------------------------------------------
    # Time-based split utility (standalone)
    # ------------------------------------------------------------------

    def time_split(
        self,
        df: pd.DataFrame,
    ) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """Split a dataframe chronologically into train / val / test.

        Parameters
        ----------
        df : pd.DataFrame
            Must contain ``self.time_col``.

        Returns
        -------
        df_train, df_val, df_test : tuple of pd.DataFrame
        """
        if self.time_col not in df.columns:
            raise ValueError(f"Time column '{self.time_col}' not in dataframe")

        df = df.sort_values(self.time_col).reset_index(drop=True)
        n = len(df)
        train_end = int(n * (1.0 - self.val_frac - self.test_frac))
        val_end = int(n * (1.0 - self.test_frac))

        return df.iloc[:train_end].copy(), df.iloc[train_end:val_end].copy(), df.iloc[val_end:].copy()

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------

    def _check_fitted(self) -> None:
        """Raise if the preprocessor has not been fitted."""
        if not self._is_fitted:
            raise RuntimeError(
                "TransactionPreprocessor has not been fitted. Call fit() or fit_transform() first."
            )

    def __repr__(self) -> str:
        status = "fitted" if self._is_fitted else "unfitted"
        n_feats = len(self.feature_names_) if self._is_fitted else "?"
        return f"TransactionPreprocessor(status={status}, features={n_feats})"
