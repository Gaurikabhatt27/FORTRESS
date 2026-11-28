"""
FORTRESS Data Ingestion Module
================================

Handles loading the IEEE-CIS Fraud Detection dataset from ``data/raw/``,
including left-joining transaction and identity tables on ``TransactionID``.

Supports:

* Configurable sample sizes (full dataset vs. dev mode)
* File-existence validation with clear error messages
* Chunked reading for memory efficiency
* Schema inspection without full data load
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Iterator, Optional

import pandas as pd

from src.utils.config import Config
from src.utils.logging import get_logger
from src.utils.helpers import timer, get_memory_usage

logger = get_logger(__name__)


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _resolve_path(config: Config, filename: str) -> Path:
    """Return the absolute path for a data file inside ``data/raw/``."""
    return config.get_data_dir("raw") / filename


def _validate_file(path: Path) -> None:
    """Raise FileNotFoundError with a helpful message if *path* is missing."""
    if not path.exists():
        raise FileNotFoundError(
            f"Data file not found: {path}\n"
            f"  → Make sure the IEEE-CIS dataset is extracted into "
            f"{path.parent}/"
        )


def _read_csv(
    path: Path,
    nrows: Optional[int] = None,
    usecols: Optional[list[str]] = None,
) -> pd.DataFrame:
    """Read a CSV file with standard FORTRESS settings.

    Parameters
    ----------
    path : Path
        Absolute path to the CSV.
    nrows : int, optional
        Maximum rows to read (``None`` → all rows).
    usecols : list[str], optional
        Subset of columns to read.

    Returns
    -------
    pd.DataFrame
    """
    kwargs: Dict[str, Any] = {
        "filepath_or_buffer": path,
        "low_memory": False,
    }
    if nrows is not None:
        kwargs["nrows"] = nrows
    if usecols is not None:
        kwargs["usecols"] = usecols

    logger.info("Reading %s (nrows=%s)", path.name, nrows)
    df = pd.read_csv(**kwargs)
    logger.info("  → Loaded %s rows × %s cols", f"{len(df):,}", df.shape[1])
    return df


def _read_csv_chunked(
    path: Path,
    chunksize: int = 50_000,
    nrows: Optional[int] = None,
) -> Iterator[pd.DataFrame]:
    """Yield chunks from a large CSV for memory-efficient processing.

    Parameters
    ----------
    path : Path
        Path to the CSV file.
    chunksize : int
        Number of rows per chunk.
    nrows : int, optional
        Total maximum rows to read across all chunks.

    Yields
    ------
    pd.DataFrame
        One chunk at a time.
    """
    _validate_file(path)
    rows_read = 0
    for chunk in pd.read_csv(path, chunksize=chunksize, low_memory=False):
        if nrows is not None:
            remaining = nrows - rows_read
            if remaining <= 0:
                break
            if len(chunk) > remaining:
                chunk = chunk.iloc[:remaining]
        rows_read += len(chunk)
        yield chunk


def _merge_tables(
    transaction_df: pd.DataFrame,
    identity_df: Optional[pd.DataFrame],
) -> pd.DataFrame:
    """Left-join transaction and identity tables on ``TransactionID``.

    Parameters
    ----------
    transaction_df : pd.DataFrame
        Transaction data (required).
    identity_df : pd.DataFrame, optional
        Identity data.  If ``None``, the transaction data is returned as-is.

    Returns
    -------
    pd.DataFrame
        Merged DataFrame.
    """
    if identity_df is None or identity_df.empty:
        logger.info("No identity data — returning transaction table only")
        return transaction_df

    logger.info(
        "Merging transaction (%s rows) with identity (%s rows) on TransactionID",
        f"{len(transaction_df):,}",
        f"{len(identity_df):,}",
    )
    merged = transaction_df.merge(identity_df, on="TransactionID", how="left")
    logger.info("  → Merged shape: %s rows × %s cols", f"{len(merged):,}", merged.shape[1])
    return merged


def _read_matching_identity(
    id_path: Path,
    transaction_ids: pd.Series,
    chunksize: int = 50_000,
) -> Optional[pd.DataFrame]:
    """Read identity CSV and keep only rows matching *transaction_ids*."""
    selected_ids = set(transaction_ids.dropna().tolist())
    if not selected_ids:
        return None
    matched_chunks = [
        chunk[chunk["TransactionID"].isin(selected_ids)]
        for chunk in _read_csv_chunked(id_path, chunksize=chunksize)
    ]
    matched_chunks = [c for c in matched_chunks if not c.empty]
    if not matched_chunks:
        return None
    return pd.concat(matched_chunks, ignore_index=True)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def load_data(
    config: Optional[Config] = None,
    sample_size: Optional[int] = None,
) -> pd.DataFrame:
    """Load and merge the **training** IEEE-CIS Fraud Detection dataset.

    Steps:
    1. Resolve file paths from config
    2. Validate that files exist
    3. Read ``train_transaction.csv`` (and optionally ``train_identity.csv``)
    4. Left-join on ``TransactionID``

    Parameters
    ----------
    config : Config, optional
        FORTRESS configuration object.  If ``None``, ``Config()`` is used.
    sample_size : int, optional
        Explicit number of transaction rows to load.  When provided, takes
        precedence over ``config.effective_sample_size``.  When omitted
        (``None``), ``config.effective_sample_size`` is used (which loads the
        full dataset if it is also ``None``).

    Returns
    -------
    pd.DataFrame
        Merged training DataFrame with all transaction + identity columns.

    Raises
    ------
    FileNotFoundError
        If the transaction CSV is missing.
    """
    if config is None:
        config = Config()

    effective_size = config.effective_sample_size if sample_size is None else sample_size

    with timer("Data ingestion (train)"):
        # --- Transaction (required) ---
        txn_path = _resolve_path(config, config.data.transaction_file)
        _validate_file(txn_path)
        txn_df = _read_csv(txn_path, nrows=effective_size)

        # --- Identity (optional, filtered to selected TransactionIDs) ---
        id_path = _resolve_path(config, config.data.identity_file)
        id_df: Optional[pd.DataFrame] = None
        if id_path.exists():
            id_df = _read_matching_identity(id_path, txn_df["TransactionID"])
        else:
            logger.warning("Identity file not found — continuing without it: %s", id_path)

        # --- Merge ---
        merged = _merge_tables(txn_df, id_df)

        mem = get_memory_usage()
        logger.info("Memory after ingestion: %s", mem)

    return merged


def load_test_data(
    config: Optional[Config] = None,
    sample_size: Optional[int] = None,
) -> pd.DataFrame:
    """Load and merge the **test** (competition) IEEE-CIS dataset.

    Identical pipeline to :func:`load_data` but reads
    ``test_transaction.csv`` and ``test_identity.csv``.

    Parameters
    ----------
    config : Config, optional
        FORTRESS configuration object.
    sample_size : int, optional
        Explicit number of transaction rows to load (overrides config).

    Returns
    -------
    pd.DataFrame
        Merged test DataFrame.

    Raises
    ------
    FileNotFoundError
        If the test transaction CSV is missing.
    """
    if config is None:
        config = Config()

    effective_size = config.effective_sample_size if sample_size is None else sample_size

    with timer("Data ingestion (test)"):
        txn_path = _resolve_path(config, config.data.test_transaction_file)
        _validate_file(txn_path)
        txn_df = _read_csv(txn_path, nrows=effective_size)

        id_path = _resolve_path(config, config.data.test_identity_file)
        id_df: Optional[pd.DataFrame] = None
        if id_path.exists():
            id_df = _read_matching_identity(id_path, txn_df["TransactionID"])
        else:
            logger.warning("Test identity file not found — continuing without it: %s", id_path)

        merged = _merge_tables(txn_df, id_df)

    return merged


def load_data_chunked(
    config: Optional[Config] = None,
    chunksize: int = 50_000,
) -> Iterator[pd.DataFrame]:
    """Yield merged train data in chunks for memory-constrained environments.

    Each chunk of the transaction CSV is left-joined with the **full**
    identity table (identity is usually small enough to fit in memory).

    Parameters
    ----------
    config : Config, optional
        FORTRESS configuration object.
    chunksize : int
        Rows per transaction chunk.

    Yields
    ------
    pd.DataFrame
        One merged chunk at a time.
    """
    if config is None:
        config = Config()

    sample_size = config.effective_sample_size
    txn_path = _resolve_path(config, config.data.transaction_file)
    _validate_file(txn_path)

    # Load identity once (small table)
    id_path = _resolve_path(config, config.data.identity_file)
    id_df: Optional[pd.DataFrame] = None
    if id_path.exists():
        id_df = _read_csv(id_path)

    for chunk in _read_csv_chunked(txn_path, chunksize=chunksize, nrows=sample_size):
        yield _merge_tables(chunk, id_df)


def get_data_info(config: Optional[Config] = None) -> Dict[str, Any]:
    """Return schema info for the dataset **without** loading all rows.

    Reads only the header row plus a small sample to infer dtypes and
    column names.

    Parameters
    ----------
    config : Config, optional
        FORTRESS configuration object.

    Returns
    -------
    dict
        Dictionary with keys:

        * ``transaction_columns`` – list of column names
        * ``identity_columns`` – list of column names (or ``None``)
        * ``transaction_dtypes`` – dtype mapping
        * ``identity_dtypes`` – dtype mapping (or ``None``)
        * ``transaction_file`` – resolved path string
        * ``identity_file`` – resolved path string
        * ``files_present`` – dict of filename → bool
    """
    if config is None:
        config = Config()

    txn_path = _resolve_path(config, config.data.transaction_file)
    id_path = _resolve_path(config, config.data.identity_file)

    info: Dict[str, Any] = {
        "transaction_file": str(txn_path),
        "identity_file": str(id_path),
        "files_present": {
            txn_path.name: txn_path.exists(),
            id_path.name: id_path.exists(),
        },
    }

    # Read a tiny sample to infer schema
    sample_rows = 5
    if txn_path.exists():
        sample = pd.read_csv(txn_path, nrows=sample_rows, low_memory=False)
        info["transaction_columns"] = list(sample.columns)
        info["transaction_dtypes"] = {col: str(dt) for col, dt in sample.dtypes.items()}
        info["transaction_sample_rows"] = sample_rows
    else:
        info["transaction_columns"] = None
        info["transaction_dtypes"] = None

    if id_path.exists():
        sample = pd.read_csv(id_path, nrows=sample_rows, low_memory=False)
        info["identity_columns"] = list(sample.columns)
        info["identity_dtypes"] = {col: str(dt) for col, dt in sample.dtypes.items()}
    else:
        info["identity_columns"] = None
        info["identity_dtypes"] = None

    return info
