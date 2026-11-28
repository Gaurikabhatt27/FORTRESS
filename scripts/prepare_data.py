"""Data preparation CLI script for FORTRESS.

Loads raw IEEE-CIS data, validates schema/quality, performs a chronological
four-way split (70% train / 10% calibration / 10% validation / 10% test),
fits FeatureEngineer and TransactionPreprocessor ONLY on training data,
and saves processed float32 arrays + EDA summary reports.
"""

from __future__ import annotations

import argparse
import gc
import json
import sys
from pathlib import Path
from typing import Tuple

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.data.ingestion import load_data
from src.data.preprocessing import TransactionPreprocessor
from src.data.validation import validate_data, validate_files
from src.features.engineering import FeatureEngineer
from src.utils.config import Config
from src.utils.helpers import ensure_dir, set_random_seeds, timer
from src.utils.logging import get_logger

logger = get_logger("fortress.scripts.prepare_data")


def _build_eda_summary(df: pd.DataFrame) -> dict:
    """Compute real EDA summary statistics from the loaded training dataframe."""
    total = int(len(df))
    fraud_count = int(df["isFraud"].sum()) if "isFraud" in df.columns else 0
    legit_count = total - fraud_count
    fraud_pct = round(100.0 * fraud_count / total, 4) if total > 0 else 0.0

    amt_stats = {}
    if "TransactionAmt" in df.columns:
        amt = df["TransactionAmt"].dropna()
        amt_stats = {
            "mean": float(amt.mean()),
            "median": float(amt.median()),
            "std": float(amt.std()),
            "min": float(amt.min()),
            "max": float(amt.max()),
            "q95": float(amt.quantile(0.95)),
        }
        if "isFraud" in df.columns:
            amt_stats["fraud_mean"] = float(df.loc[df["isFraud"] == 1, "TransactionAmt"].mean())
            amt_stats["legit_mean"] = float(df.loc[df["isFraud"] == 0, "TransactionAmt"].mean())

    missing_pct = (df.isnull().mean() * 100.0).sort_values(ascending=False)
    top_missing = {str(k): round(float(v), 2) for k, v in missing_pct.head(20).items()}

    product_fraud = {}
    if "ProductCD" in df.columns and "isFraud" in df.columns:
        grp = df.groupby("ProductCD")["isFraud"].agg(["count", "mean"])
        product_fraud = {
            str(idx): {"count": int(row["count"]), "fraud_rate": round(float(row["mean"]) * 100, 3)}
            for idx, row in grp.iterrows()
        }

    return {
        "total_transactions": total,
        "fraud_count": fraud_count,
        "legitimate_count": legit_count,
        "fraud_percentage": fraud_pct,
        "n_columns": int(df.shape[1]),
        "amount_stats": amt_stats,
        "top_missing_columns_pct": top_missing,
        "product_cd_breakdown": product_fraud,
    }


def split_chronological_4way(
    df: pd.DataFrame,
    train_frac: float = 0.70,
    cal_frac: float = 0.10,
    val_frac: float = 0.10,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Sort by TransactionDT ascending and split chronologically into 4 partitions.

    Partitions:
        1. Training   (70%): fit models and autoencoder
        2. Calibration (10%): fit score normalization and autoencoder threshold
        3. Validation  (10%): compare models, select best model, tune thresholds
        4. Test        (10%): final unbiased evaluation
    """
    if abs((train_frac + cal_frac + val_frac) - 0.90) > 1e-6 and (train_frac + cal_frac + val_frac) >= 1.0:
        raise ValueError("train_frac + cal_frac + val_frac must be < 1.0 to leave room for test split.")

    if "TransactionDT" in df.columns:
        df = df.sort_values("TransactionDT", kind="mergesort").reset_index(drop=True)

    n = len(df)
    idx_train_end = int(n * train_frac)
    idx_cal_end = idx_train_end + int(n * cal_frac)
    idx_val_end = idx_cal_end + int(n * val_frac)

    train_df = df.iloc[:idx_train_end]
    cal_df = df.iloc[idx_train_end:idx_cal_end]
    val_df = df.iloc[idx_cal_end:idx_val_end]
    test_df = df.iloc[idx_val_end:]
    return train_df, cal_df, val_df, test_df


def main(sample_size: int | None = None) -> None:
    cfg = Config()
    set_random_seeds(int(cfg.project.random_seed))

    raw_dir = cfg.get_data_dir("raw")
    processed_dir = ensure_dir(cfg.get_data_dir("processed"))
    preproc_dir = ensure_dir(cfg.get_preprocessors_dir())
    reports_dir = ensure_dir(cfg.get_reports_dir())

    file_report = validate_files(raw_dir)
    if not file_report.is_valid:
        logger.error("Missing required dataset files in %s: %s", raw_dir, file_report.missing_files)
        print(
            f"\n[ERROR] Required IEEE-CIS files missing in {raw_dir}.\n"
            f"Missing: {file_report.missing_files}\n"
            "See data/README.md for download and placement instructions."
        )
        sys.exit(1)

    with timer("Data loading & validation"):
        df = load_data(cfg, sample_size=sample_size)
        val_report = validate_data(df)
        with open(reports_dir / "data_quality_report.json", "w", encoding="utf-8") as fh:
            json.dump(val_report.to_dict() if hasattr(val_report, "to_dict") else vars(val_report), fh, indent=2, default=str)

        eda_summary = _build_eda_summary(df)
        with open(reports_dir / "eda_summary.json", "w", encoding="utf-8") as fh:
            json.dump(eda_summary, fh, indent=2)
        del val_report, eda_summary

    with timer("Chronological 4-way split, feature engineering & preprocessing"):
        train_frac = float(cfg.preprocessing.get("train_size", 0.70))
        cal_frac = float(cfg.preprocessing.get("cal_size", 0.10))
        val_frac = float(cfg.preprocessing.get("val_size", 0.10))
        train_df, cal_df, val_df, test_df = split_chronological_4way(
            df, train_frac=train_frac, cal_frac=cal_frac, val_frac=val_frac
        )
        del df
        gc.collect()

        fe = FeatureEngineer()
        train_fe = fe.fit_transform(train_df)
        del train_df
        cal_fe = fe.transform(cal_df)
        del cal_df
        val_fe = fe.transform(val_df)
        del val_df
        test_fe = fe.transform(test_df)
        del test_df
        gc.collect()
        fe.save(preproc_dir / "feature_engineer.joblib")
        del fe

        pp = TransactionPreprocessor(
            missing_numeric_strategy=str(cfg.preprocessing.numeric_impute_strategy),
            missing_categorical_strategy=str(cfg.preprocessing.categorical_impute_strategy),
            high_cardinality_threshold=int(cfg.preprocessing.max_categorical_cardinality),
            val_frac=0.0,
            test_frac=0.0,
        )
        pp.fit(train_fe)
        feature_names = pp.get_feature_names()
        pp.save(preproc_dir / "preprocessor.joblib")

        partitions = [
            ("train", train_fe),
            ("cal", cal_fe),
            ("val", val_fe),
            ("test", test_fe),
        ]
        del train_fe, cal_fe, val_fe, test_fe
        shapes = {}
        while partitions:
            name, part_df = partitions.pop(0)
            X_part = np.nan_to_num(
                np.asarray(pp.transform(part_df), dtype=np.float32),
                nan=0.0,
                posinf=0.0,
                neginf=0.0,
            )
            y_part = part_df["isFraud"].values.astype(np.int64)
            del part_df
            if X_part.shape[1] != len(feature_names):
                raise RuntimeError(
                    f"Feature count mismatch in {name}: {X_part.shape[1]} != {len(feature_names)}"
                )
            np.save(processed_dir / f"X_{name}.npy", X_part)
            np.save(processed_dir / f"y_{name}.npy", y_part)
            shapes[name] = X_part.shape
            del X_part, y_part
            gc.collect()

        with open(processed_dir / "feature_names.json", "w", encoding="utf-8") as fh:
            json.dump(feature_names, fh)

    logger.info(
        "Data preparation complete: %s, features=%d",
        ", ".join(f"{k}={v}" for k, v in shapes.items()),
        len(feature_names),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Prepare IEEE-CIS data for FORTRESS")
    parser.add_argument("--sample-size", type=int, default=None, help="Optional row limit")
    args = parser.parse_args()
    main(sample_size=args.sample_size)
