"""Tests for data ingestion, validation, feature engineering, preprocessing, and splitting."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from scripts.prepare_data import split_chronological_4way
from src.data.ingestion import load_data
from src.data.preprocessing import TransactionPreprocessor
from src.data.validation import validate_data, validate_files
from src.features.engineering import FeatureEngineer
from src.utils.config import Config


def _make_synthetic_ieee_df(n: int = 120, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    return pd.DataFrame(
        {
            "TransactionID": np.arange(1000, 1000 + n),
            "isFraud": rng.choice([0, 1], size=n, p=[0.9, 0.1]),
            "TransactionDT": np.sort(rng.integers(86400, 86400 * 10, size=n)),
            "TransactionAmt": np.round(rng.uniform(5.0, 500.0, size=n), 2),
            "ProductCD": rng.choice(["W", "H", "C", "S"], size=n),
            "card1": rng.integers(1000, 9999, size=n),
            "card4": rng.choice(["visa", "mastercard"], size=n),
            "addr1": rng.choice([100.0, 200.0, np.nan], size=n),
            "P_emaildomain": rng.choice(["gmail.com", "yahoo.com", "corp.org", None], size=n),
            "D1": rng.choice([0.0, 5.0, np.nan], size=n),
            "V1": rng.normal(0, 1, size=n),
        }
    )


def _write_synthetic_csvs(raw_dir, n_txn: int = 20, n_id: int = 20):
    raw_dir.mkdir(parents=True, exist_ok=True)
    txn = _make_synthetic_ieee_df(n=n_txn)
    txn.to_csv(raw_dir / "train_transaction.csv", index=False)
    # Include IDs beyond n_txn to test filtering
    id_df = pd.DataFrame(
        {
            "TransactionID": np.arange(1000, 1000 + n_id),
            "DeviceType": ["desktop"] * n_id,
        }
    )
    id_df.to_csv(raw_dir / "train_identity.csv", index=False)


def test_load_data_sample_size_override_and_config_fallback(tmp_path, monkeypatch):
    _write_synthetic_csvs(tmp_path / "raw", n_txn=25, n_id=40)
    cfg = Config(reload=True)
    monkeypatch.setattr(cfg, "get_data_dir", lambda kind="raw": tmp_path / kind)
    # Config fallback: dev_mode=True, dev_sample_size=12
    monkeypatch.setitem(cfg._data["data"], "dev_mode", True)
    monkeypatch.setitem(cfg._data["data"], "dev_sample_size", 12)

    df_cfg = load_data(cfg)
    assert len(df_cfg) == 12

    # Explicit override takes precedence over config
    df_override = load_data(cfg, sample_size=5)
    assert len(df_override) == 5

    # Full-data behavior when effective_sample_size is None
    monkeypatch.setitem(cfg._data["data"], "dev_mode", False)
    monkeypatch.setitem(cfg._data["data"], "sample_size", None)
    df_full = load_data(cfg)
    assert len(df_full) == 25

    Config(reload=True)


def test_validate_files_missing_dir(tmp_path):
    report = validate_files(tmp_path)
    assert not report.is_valid
    assert "train_transaction.csv" in report.missing_files


def test_validate_data_passes_on_valid_df():
    df = _make_synthetic_ieee_df(60)
    report = validate_data(df)
    assert report.is_valid
    assert report.n_rows == 60
    assert report.duplicate_rows == 0


def test_validate_data_catches_bad_target():
    df = _make_synthetic_ieee_df(20)
    df.loc[0, "isFraud"] = 99
    report = validate_data(df)
    assert not report.is_valid


def test_feature_engineer_no_target_leakage():
    df = _make_synthetic_ieee_df(100)
    train_df = df.iloc[:70].copy()
    val_df = df.iloc[70:].copy()

    fe = FeatureEngineer()
    train_fe = fe.fit_transform(train_df)
    val_fe = fe.transform(val_df)

    assert "TransactionAmt_log" in train_fe.columns
    assert "TransactionAmt_log" in val_fe.columns
    assert len(val_fe) == 30


def test_card1_addr1_stable_mapping_and_unknown_handling(tmp_path):
    train_df = pd.DataFrame(
        {
            "card1": [1001, 1002, 1001, np.nan],
            "addr1": [200.0, 300.0, np.nan, 400.0],
        }
    )
    val_df = pd.DataFrame(
        {
            "card1": [1002, 1001, 9999],
            "addr1": [300.0, 200.0, 888.0],
        }
    )

    fe = FeatureEngineer()
    train_out = fe.fit_transform(train_df)
    mapping_snapshot = dict(fe._card1_addr1_mapping_)

    val_out_1 = fe.transform(val_df)
    val_out_2 = fe.transform(val_df)

    # Validation data does not modify the learned mapping
    assert fe._card1_addr1_mapping_ == mapping_snapshot

    # Same combination gets identical code in train and val
    assert val_out_1.loc[0, "card1_addr1"] == train_out.loc[1, "card1_addr1"]
    assert val_out_1.loc[1, "card1_addr1"] == train_out.loc[0, "card1_addr1"]

    # Unseen combination gets explicit unknown code (-1)
    assert val_out_1.loc[2, "card1_addr1"] == -1

    # Repeated transforms produce identical codes
    assert val_out_1["card1_addr1"].tolist() == val_out_2["card1_addr1"].tolist()

    # Save/load preserves mapping and unknown code
    fe_path = tmp_path / "fe.joblib"
    fe.save(fe_path)
    fe_loaded = FeatureEngineer.load(fe_path)
    val_out_loaded = fe_loaded.transform(val_df)
    assert val_out_loaded["card1_addr1"].tolist() == val_out_1["card1_addr1"].tolist()


def test_transaction_dt_relative_cycles_deterministic():
    df = pd.DataFrame({"TransactionDT": [0, 21600, 86400, 604800]})
    fe = FeatureEngineer()
    out1 = fe.fit_transform(df)
    out2 = fe.transform(df)

    for col in ("dt_rel_day_sin", "dt_rel_day_cos", "dt_rel_week_sin", "dt_rel_week_cos"):
        assert col in out1.columns
        assert np.allclose(out1[col].values, out2[col].values)

    # 0 and 86400 have identical relative daily phase
    assert np.isclose(out1.loc[0, "dt_rel_day_sin"], out1.loc[2, "dt_rel_day_sin"], atol=1e-6)
    assert np.isclose(out1.loc[0, "dt_rel_day_cos"], out1.loc[2, "dt_rel_day_cos"], atol=1e-6)
    # 0 and 604800 have identical relative weekly phase
    assert np.isclose(out1.loc[0, "dt_rel_week_sin"], out1.loc[3, "dt_rel_week_sin"], atol=1e-6)


def test_chronological_split_and_excluded_columns():
    df = _make_synthetic_ieee_df(100)
    # Shuffle rows first to prove split_chronological_4way sorts by TransactionDT
    df_shuffled = df.sample(frac=1.0, random_state=7).reset_index(drop=True)
    train_df, cal_df, val_df, test_df = split_chronological_4way(
        df_shuffled, train_frac=0.70, cal_frac=0.10, val_frac=0.10
    )

    assert len(train_df) == 70
    assert len(cal_df) == 10
    assert len(val_df) == 10
    assert len(test_df) == 10

    # Strict chronological ordering and zero ID overlap
    assert train_df["TransactionDT"].max() <= cal_df["TransactionDT"].min()
    assert cal_df["TransactionDT"].max() <= val_df["TransactionDT"].min()
    assert val_df["TransactionDT"].max() <= test_df["TransactionDT"].min()
    id_sets = [set(p["TransactionID"]) for p in (train_df, cal_df, val_df, test_df)]
    assert sum(len(s) for s in id_sets) == 100

    fe = FeatureEngineer()
    train_fe = fe.fit_transform(train_df)
    cal_fe = fe.transform(cal_df)
    val_fe = fe.transform(val_df)
    test_fe = fe.transform(test_df)

    pp = TransactionPreprocessor(val_frac=0.0, test_frac=0.0)
    pp.fit(train_fe)
    feat_names = pp.get_feature_names()

    assert "isFraud" not in feat_names
    assert "TransactionID" not in feat_names

    for part_fe, expected_rows in ((train_fe, 70), (cal_fe, 10), (val_fe, 10), (test_fe, 10)):
        X_part = np.asarray(pp.transform(part_fe), dtype=np.float32)
        assert X_part.shape == (expected_rows, len(feat_names))
        assert X_part.dtype == np.float32
        assert np.all(np.isfinite(X_part))
