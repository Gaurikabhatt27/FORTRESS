"""
Feature engineering pipeline for the IEEE-CIS Fraud Detection dataset.

Generates domain-informed features from raw transaction data:
- Log-transformed transaction amounts
- Relative daily and weekly cyclical features from elapsed TransactionDT seconds
- Missingness indicators for high-null D-columns
- Amount-based signals (decimal part, round-amount flag, bins)
- Email-domain signals (free-email indicator)
- Card–address interaction terms
- Save/load for reproducible inference

All features are derived without using the target variable or future
information, making them safe for training and inference.

Usage:
    fe = FeatureEngineer()
    X_train = fe.fit_transform(X_train_raw)
    X_val = fe.transform(X_val_raw)
    fe.save("models/feature_engineer.joblib")
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple, Union

import joblib
import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

# Domains commonly associated with free / consumer email providers
_FREE_EMAIL_DOMAINS: Set[str] = {
    "gmail.com",
    "gmail",
    "yahoo.com",
    "yahoo",
    "hotmail.com",
    "hotmail",
    "outlook.com",
    "outlook",
    "aol.com",
    "aol",
    "icloud.com",
    "mail.com",
    "ymail.com",
    "protonmail.com",
    "live.com",
    "msn.com",
    "comcast.net",
    "cox.net",
    "att.net",
    "sbcglobal.net",
    "verizon.net",
    "me.com",
    "mac.com",
}

# Amount bin edges (USD) used for bucketing transaction amounts
_AMOUNT_BIN_EDGES: List[float] = [0, 10, 25, 50, 100, 200, 500, 1000, 5000, float("inf")]
_AMOUNT_BIN_LABELS: List[str] = [
    "0-10",
    "10-25",
    "25-50",
    "50-100",
    "100-200",
    "200-500",
    "500-1k",
    "1k-5k",
    "5k+",
]


class FeatureEngineer:
    """Domain-specific feature engineering for IEEE-CIS transaction data.

    The pipeline creates new features that capture fraud-relevant patterns
    in transaction timing, amounts, email domains, and card–address
    combinations.  All computations are deterministic and do not leak
    future or target information.

    Parameters
    ----------
    d_columns : list[str] or None
        D-column names for which missingness indicators are created.
        Default: ``D1`` through ``D15``.
    amount_col : str
        Column with the transaction amount.  Default ``'TransactionAmt'``.
    time_col : str
        Column with the elapsed-seconds timestamp.  Default ``'TransactionDT'``.
    p_email_col : str
        Purchaser email-domain column.  Default ``'P_emaildomain'``.
    r_email_col : str
        Recipient email-domain column.  Default ``'R_emaildomain'``.
    card1_col : str
        First card identifier column.  Default ``'card1'``.
    addr1_col : str
        First address identifier column.  Default ``'addr1'``.
    """

    _SECONDS_PER_HOUR: int = 3600
    _SECONDS_PER_DAY: int = 86400
    _SECONDS_PER_WEEK: int = 604800

    def __init__(
        self,
        d_columns: Optional[List[str]] = None,
        amount_col: str = "TransactionAmt",
        time_col: str = "TransactionDT",
        p_email_col: str = "P_emaildomain",
        r_email_col: str = "R_emaildomain",
        card1_col: str = "card1",
        addr1_col: str = "addr1",
    ) -> None:
        self.d_columns = d_columns or [f"D{i}" for i in range(1, 16)]
        self.amount_col = amount_col
        self.time_col = time_col
        self.p_email_col = p_email_col
        self.r_email_col = r_email_col
        self.card1_col = card1_col
        self.addr1_col = addr1_col

        # --- fitted state ---
        self._is_fitted: bool = False
        self.new_feature_names_: List[str] = []

        # Columns that actually existed in the training data
        self._d_columns_present_: List[str] = []
        self._has_p_email_: bool = False
        self._has_r_email_: bool = False
        self._has_card1_addr1_: bool = False

        # Amount bin edges (stored for reproducibility)
        self._amount_bin_edges: List[float] = list(_AMOUNT_BIN_EDGES)
        self._amount_bin_labels: List[str] = list(_AMOUNT_BIN_LABELS)

        # Stable card1_addr1 mapping learned in fit()
        self._card1_addr1_mapping_: Dict[str, int] = {}
        self._card1_addr1_unknown_code_: int = -1

    @staticmethod
    def _format_id_series(series: pd.Series) -> pd.Series:
        """Convert an identifier series to canonical string tokens, handling NaNs."""
        def _fmt(val: Any) -> str:
            if pd.isna(val):
                return "-999"
            if isinstance(val, (float, np.floating)) and float(val).is_integer():
                return str(int(val))
            return str(val).strip()

        return series.map(_fmt)

    def _build_card1_addr1_pairs(self, df: pd.DataFrame) -> pd.Series:
        """Build canonical ``card1_addr1`` string keys from DataFrame columns."""
        c1 = (
            self._format_id_series(df[self.card1_col])
            if self.card1_col in df.columns
            else pd.Series("-999", index=df.index)
        )
        a1 = (
            self._format_id_series(df[self.addr1_col])
            if self.addr1_col in df.columns
            else pd.Series("-999", index=df.index)
        )
        return c1 + "_" + a1

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def fit(self, df: pd.DataFrame) -> "FeatureEngineer":
        """Learn which source columns are present and register new features.

        No statistics from the data are memorised (all transforms are
        deterministic), but ``fit`` records which columns exist so that
        ``transform`` can skip features whose inputs are absent.

        Parameters
        ----------
        df : pd.DataFrame
            Training data (*before* preprocessing / encoding).

        Returns
        -------
        FeatureEngineer
            ``self``, for method chaining.
        """
        logger.info("Fitting FeatureEngineer on %d rows", len(df))

        self.new_feature_names_ = []

        # --- Determine which D-columns are present ---
        self._d_columns_present_ = [c for c in self.d_columns if c in df.columns]

        # --- Check availability of email & card/addr columns ---
        self._has_p_email_ = self.p_email_col in df.columns
        self._has_r_email_ = self.r_email_col in df.columns
        self._has_card1_addr1_ = (self.card1_col in df.columns) and (self.addr1_col in df.columns)

        # --- Register names ---
        # Amount features
        if self.amount_col in df.columns:
            self.new_feature_names_.extend([
                "TransactionAmt_log",
                "TransactionAmt_decimal",
                "TransactionAmt_is_round",
                "TransactionAmt_bin",
            ])

        # Time features (relative elapsed-time cycles; no calendar origin assumed)
        if self.time_col in df.columns:
            self.new_feature_names_.extend([
                "dt_rel_day_sin",
                "dt_rel_day_cos",
                "dt_rel_week_sin",
                "dt_rel_week_cos",
            ])

        # Missingness indicators
        for col in self._d_columns_present_:
            self.new_feature_names_.append(f"{col}_missing")

        # Email features
        if self._has_p_email_:
            self.new_feature_names_.append("P_email_is_free")
        if self._has_r_email_:
            self.new_feature_names_.append("R_email_is_free")

        # Card-address interaction: learn stable mapping from training data only
        if self._has_card1_addr1_:
            pairs = self._build_card1_addr1_pairs(df)
            unique_pairs = sorted(pairs.unique().tolist())
            self._card1_addr1_mapping_ = {pair: idx for idx, pair in enumerate(unique_pairs)}
            self.new_feature_names_.append("card1_addr1")

        self._is_fitted = True
        logger.info("FeatureEngineer fitted. %d new features registered.", len(self.new_feature_names_))
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Create engineered features and append them to the dataframe.

        Parameters
        ----------
        df : pd.DataFrame
            Raw data to enrich (not modified in-place).

        Returns
        -------
        pd.DataFrame
            Copy of ``df`` with new feature columns appended.
        """
        self._check_fitted()
        df = df.copy()

        # 1. Log-transform TransactionAmt
        #    Rationale: Transaction amounts are right-skewed; a log transform
        #    compresses the tail and helps tree and linear models alike.
        if self.amount_col in df.columns:
            df["TransactionAmt_log"] = np.log1p(df[self.amount_col].clip(lower=0))

            # 2. Decimal part of amount
            #    Rationale: Unusual decimal portions (e.g. $1.23 vs $100.00) can
            #    signal automated or test transactions.
            df["TransactionAmt_decimal"] = df[self.amount_col] - np.floor(df[self.amount_col])

            # 3. Round-amount indicator
            #    Rationale: Fraudulent transactions often use round dollar amounts
            #    (no cents).
            cents = np.round(df[self.amount_col] * 100).astype(np.int64) % 100
            df["TransactionAmt_is_round"] = (cents == 0).astype(np.int8)

            # 4. Amount bins
            #    Rationale: Non-linear amount ranges capture different risk profiles
            #    (micro-transactions, mid-range, high-value).
            df["TransactionAmt_bin"] = pd.cut(
                df[self.amount_col],
                bins=self._amount_bin_edges,
                labels=self._amount_bin_labels,
                right=False,
                include_lowest=True,
            ).cat.codes.astype(np.int8)

        # 5. Relative elapsed-time cyclical features from TransactionDT
        #    TransactionDT is elapsed seconds from an unspecified reference origin.
        #    We encode relative 24-hour (86400s) and 7-day (604800s) periodicities
        #    using sine/cosine without claiming actual calendar weekdays or clock hours.
        if self.time_col in df.columns:
            dt = df[self.time_col].astype(np.float64)
            day_phase = 2.0 * np.pi * (dt % self._SECONDS_PER_DAY) / self._SECONDS_PER_DAY
            week_phase = 2.0 * np.pi * (dt % self._SECONDS_PER_WEEK) / self._SECONDS_PER_WEEK
            df["dt_rel_day_sin"] = np.sin(day_phase).astype(np.float32)
            df["dt_rel_day_cos"] = np.cos(day_phase).astype(np.float32)
            df["dt_rel_week_sin"] = np.sin(week_phase).astype(np.float32)
            df["dt_rel_week_cos"] = np.cos(week_phase).astype(np.float32)

        # 6. Missingness indicators for D1–D15
        #    Rationale: The D-columns have high null rates; *whether* they are
        #    missing is itself a fraud signal (data may be absent because the
        #    identity or device check was not performed).
        for col in self._d_columns_present_:
            if col in df.columns:
                df[f"{col}_missing"] = df[col].isnull().astype(np.int8)
            else:
                df[f"{col}_missing"] = np.int8(1)

        # 7. Free-email indicator for purchaser email domain
        #    Rationale: Transactions from free-email providers (Gmail, Yahoo, …)
        #    have different fraud rates than corporate domains.
        if self._has_p_email_ and self.p_email_col in df.columns:
            df["P_email_is_free"] = (
                df[self.p_email_col]
                .fillna("")
                .astype(str)
                .str.lower()
                .str.strip()
                .isin(_FREE_EMAIL_DOMAINS)
                .astype(np.int8)
            )

        # 8. Free-email indicator for recipient email domain
        if self._has_r_email_ and self.r_email_col in df.columns:
            df["R_email_is_free"] = (
                df[self.r_email_col]
                .fillna("")
                .astype(str)
                .str.lower()
                .str.strip()
                .isin(_FREE_EMAIL_DOMAINS)
                .astype(np.int8)
            )

        # 9. Card1–Addr1 interaction (using stable mapping fitted on training data)
        #    Unseen combinations receive explicit unknown code (-1).
        if self._has_card1_addr1_:
            pairs = self._build_card1_addr1_pairs(df)
            df["card1_addr1"] = (
                pairs.map(self._card1_addr1_mapping_)
                .fillna(self._card1_addr1_unknown_code_)
                .astype(np.int32)
            )

        return df

    def fit_transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Convenience: fit on ``df`` and return the transformed copy.

        Parameters
        ----------
        df : pd.DataFrame
            Training data.

        Returns
        -------
        pd.DataFrame
            ``df`` with new features appended.
        """
        return self.fit(df).transform(df)

    def get_new_feature_names(self) -> List[str]:
        """Return the names of all features created by this pipeline.

        Returns
        -------
        list[str]
            Ordered list of engineered feature names.

        Raises
        ------
        RuntimeError
            If the engineer has not been fitted yet.
        """
        self._check_fitted()
        return list(self.new_feature_names_)

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    def save(self, path: Union[str, Path]) -> Path:
        """Persist the fitted feature engineer to disk.

        Parameters
        ----------
        path : str or Path
            Destination file path (e.g. ``'models/feature_engineer.joblib'``).

        Returns
        -------
        Path
            The resolved path that was written.
        """
        self._check_fitted()
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self.__dict__, path)
        logger.info("FeatureEngineer saved to %s", path)
        return path

    @classmethod
    def load(cls, path: Union[str, Path]) -> "FeatureEngineer":
        """Load a previously saved feature engineer.

        Parameters
        ----------
        path : str or Path
            Path to the saved ``.joblib`` file.

        Returns
        -------
        FeatureEngineer
            Restored engineer ready for ``transform()``.

        Raises
        ------
        FileNotFoundError
            If the file does not exist.
        """
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"FeatureEngineer file not found: {path}")
        state: Dict[str, Any] = joblib.load(path)
        obj = cls.__new__(cls)
        obj.__dict__.update(state)
        logger.info("FeatureEngineer loaded from %s", path)
        return obj

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------

    def _check_fitted(self) -> None:
        """Raise if the engineer has not been fitted."""
        if not self._is_fitted:
            raise RuntimeError(
                "FeatureEngineer has not been fitted. Call fit() or fit_transform() first."
            )

    def __repr__(self) -> str:
        status = "fitted" if self._is_fitted else "unfitted"
        n_feats = len(self.new_feature_names_) if self._is_fitted else "?"
        return f"FeatureEngineer(status={status}, new_features={n_feats})"
