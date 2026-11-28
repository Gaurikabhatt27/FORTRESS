"""
FORTRESS Data Validation Module
=================================

Validates loaded DataFrames and raw data files against expectations for the
IEEE-CIS Fraud Detection dataset.  Returns structured reports as dataclasses.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from src.utils.config import Config
from src.utils.logging import get_logger
from src.utils.helpers import format_number, safe_divide

logger = get_logger(__name__)


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

REQUIRED_COLUMNS: List[str] = [
    "TransactionID",
    "isFraud",
    "TransactionDT",
    "TransactionAmt",
]

EXPECTED_TARGET_VALUES = {0, 1}

EXPECTED_FILES: List[str] = [
    "train_transaction.csv",
    "train_identity.csv",
]


# ---------------------------------------------------------------------------
# Report dataclasses
# ---------------------------------------------------------------------------

@dataclass
class ColumnIssue:
    """Single issue found with a column."""
    column: str
    issue_type: str          # e.g. "missing", "wrong_dtype", "unexpected_values"
    message: str
    severity: str = "warning"  # "info", "warning", "error"


@dataclass
class DataValidationReport:
    """Full validation report for a loaded DataFrame.

    Attributes
    ----------
    is_valid : bool
        ``True`` if no *errors* were found (warnings are OK).
    n_rows : int
        Number of rows in the DataFrame.
    n_cols : int
        Number of columns.
    missing_required_columns : list[str]
        Required columns not found in the DataFrame.
    dtype_issues : list[ColumnIssue]
        Columns whose dtype does not match expectations.
    missing_value_report : dict[str, float]
        Column → percentage of missing values (only cols with > 0 %).
    duplicate_rows : int
        Number of fully-duplicated rows.
    duplicate_transaction_ids : int
        Number of duplicated ``TransactionID`` values (0 if column absent).
    target_value_report : dict[str, Any] | None
        Distribution and validity info for ``isFraud`` column.
    class_distribution : dict[int, int] | None
        Count of each ``isFraud`` class label.
    issues : list[ColumnIssue]
        All individual issues collected during validation.
    """
    is_valid: bool = True
    n_rows: int = 0
    n_cols: int = 0
    missing_required_columns: List[str] = field(default_factory=list)
    dtype_issues: List[ColumnIssue] = field(default_factory=list)
    missing_value_report: Dict[str, float] = field(default_factory=dict)
    duplicate_rows: int = 0
    duplicate_transaction_ids: int = 0
    target_value_report: Optional[Dict[str, Any]] = None
    class_distribution: Optional[Dict[int, int]] = None
    issues: List[ColumnIssue] = field(default_factory=list)

    # -- helpers ------------------------------------------------------------

    def _add_issue(self, issue: ColumnIssue) -> None:
        self.issues.append(issue)
        if issue.severity == "error":
            self.is_valid = False

    def summary(self) -> str:
        """Return a human-readable summary string."""
        lines = [
            "═" * 60,
            "  DATA VALIDATION REPORT",
            "═" * 60,
            f"  Shape        : {format_number(self.n_rows)} rows × {self.n_cols} cols",
            f"  Valid        : {'✓ YES' if self.is_valid else '✗ NO'}",
            f"  Issues       : {len(self.issues)} "
            f"({sum(1 for i in self.issues if i.severity == 'error')} errors, "
            f"{sum(1 for i in self.issues if i.severity == 'warning')} warnings)",
            f"  Duplicates   : {format_number(self.duplicate_rows)} rows, "
            f"{format_number(self.duplicate_transaction_ids)} TransactionIDs",
        ]

        if self.missing_required_columns:
            lines.append(f"  Missing cols : {', '.join(self.missing_required_columns)}")

        if self.class_distribution:
            lines.append("  Class dist   :")
            total = sum(self.class_distribution.values())
            for label, count in sorted(self.class_distribution.items()):
                pct = safe_divide(count, total) * 100
                lines.append(f"    {label}: {format_number(count)} ({pct:.2f}%)")

        # Top-10 missing columns
        if self.missing_value_report:
            lines.append("  Top missing  :")
            sorted_missing = sorted(
                self.missing_value_report.items(), key=lambda x: x[1], reverse=True
            )
            for col, pct in sorted_missing[:10]:
                lines.append(f"    {col}: {pct:.2f}%")
            if len(sorted_missing) > 10:
                lines.append(f"    ... and {len(sorted_missing) - 10} more")

        lines.append("═" * 60)
        return "\n".join(lines)


@dataclass
class FileValidationReport:
    """Report about the raw data files on disk.

    Attributes
    ----------
    data_dir : str
        Directory that was scanned.
    files_found : dict[str, bool]
        Expected filename → whether it exists.
    file_sizes : dict[str, str]
        Filename → human-readable size (only for existing files).
    is_valid : bool
        True if all required files are present.
    issues : list[str]
        Any issues found.
    """
    data_dir: str = ""
    files_found: Dict[str, bool] = field(default_factory=dict)
    file_sizes: Dict[str, str] = field(default_factory=dict)
    is_valid: bool = True
    issues: List[str] = field(default_factory=list)

    @property
    def missing_files(self) -> List[str]:
        """Return filenames that were expected but not found."""
        return [fname for fname, found in self.files_found.items() if not found]

    def summary(self) -> str:
        """Return a human-readable summary string."""
        lines = [
            "═" * 60,
            "  FILE VALIDATION REPORT",
            "═" * 60,
            f"  Data dir : {self.data_dir}",
            f"  Valid    : {'✓ YES' if self.is_valid else '✗ NO'}",
            "  Files    :",
        ]
        for fname, found in self.files_found.items():
            status = "✓" if found else "✗ MISSING"
            size_str = f" ({self.file_sizes[fname]})" if fname in self.file_sizes else ""
            lines.append(f"    {fname}: {status}{size_str}")

        if self.issues:
            lines.append("  Issues   :")
            for issue in self.issues:
                lines.append(f"    - {issue}")

        lines.append("═" * 60)
        return "\n".join(lines)


# ---------------------------------------------------------------------------
# Validation functions
# ---------------------------------------------------------------------------

def validate_data(df: pd.DataFrame) -> DataValidationReport:
    """Validate a loaded DataFrame against FORTRESS expectations.

    Checks performed:

    1. Required columns exist
    2. Data types are reasonable
    3. Missing-value percentages per column
    4. Duplicate rows and duplicate ``TransactionID`` values
    5. ``isFraud`` target values are in {0, 1}
    6. Class distribution

    Parameters
    ----------
    df : pd.DataFrame
        The DataFrame to validate (typically output of ``load_data()``).

    Returns
    -------
    DataValidationReport
        Structured report with all findings.
    """
    report = DataValidationReport(n_rows=len(df), n_cols=df.shape[1])
    logger.info("Validating DataFrame: %s rows × %s cols", f"{len(df):,}", df.shape[1])

    # 1. Required columns
    _check_required_columns(df, report)

    # 2. Data-type checks
    _check_dtypes(df, report)

    # 3. Missing values
    _check_missing_values(df, report)

    # 4. Duplicates
    _check_duplicates(df, report)

    # 5 & 6. Target column
    _check_target(df, report)

    status = "PASSED" if report.is_valid else "FAILED"
    logger.info("Validation %s — %d issues found", status, len(report.issues))
    return report


def _check_required_columns(df: pd.DataFrame, report: DataValidationReport) -> None:
    """Check that all required columns are present."""
    for col in REQUIRED_COLUMNS:
        if col not in df.columns:
            report.missing_required_columns.append(col)
            report._add_issue(ColumnIssue(
                column=col,
                issue_type="missing_column",
                message=f"Required column '{col}' is not present in the DataFrame",
                severity="error",
            ))
        else:
            logger.debug("Required column found: %s", col)


def _check_dtypes(df: pd.DataFrame, report: DataValidationReport) -> None:
    """Check that key columns have expected data types."""
    expected_numeric = ["TransactionDT", "TransactionAmt", "TransactionID"]
    for col in expected_numeric:
        if col in df.columns and not pd.api.types.is_numeric_dtype(df[col]):
            issue = ColumnIssue(
                column=col,
                issue_type="wrong_dtype",
                message=(
                    f"Column '{col}' expected numeric but found {df[col].dtype}"
                ),
                severity="warning",
            )
            report.dtype_issues.append(issue)
            report._add_issue(issue)

    if "isFraud" in df.columns and not pd.api.types.is_integer_dtype(df["isFraud"]):
        issue = ColumnIssue(
            column="isFraud",
            issue_type="wrong_dtype",
            message=f"Target column 'isFraud' expected int but found {df['isFraud'].dtype}",
            severity="warning",
        )
        report.dtype_issues.append(issue)
        report._add_issue(issue)


def _check_missing_values(df: pd.DataFrame, report: DataValidationReport) -> None:
    """Compute missing-value percentages for every column."""
    total = len(df)
    if total == 0:
        return

    missing_counts = df.isnull().sum()
    for col in df.columns:
        pct = safe_divide(missing_counts[col], total) * 100
        if pct > 0:
            report.missing_value_report[col] = round(pct, 4)
            # Flag columns with > 90 % missing
            if pct > 90:
                report._add_issue(ColumnIssue(
                    column=col,
                    issue_type="high_missing",
                    message=f"Column '{col}' has {pct:.1f}% missing values",
                    severity="warning",
                ))

    n_with_missing = len(report.missing_value_report)
    logger.info(
        "Missing values: %d / %d columns have missing data",
        n_with_missing,
        df.shape[1],
    )


def _check_duplicates(df: pd.DataFrame, report: DataValidationReport) -> None:
    """Check for fully-duplicated rows and duplicate TransactionIDs."""
    report.duplicate_rows = int(df.duplicated().sum())
    if report.duplicate_rows > 0:
        report._add_issue(ColumnIssue(
            column="*",
            issue_type="duplicate_rows",
            message=f"Found {format_number(report.duplicate_rows)} fully duplicated rows",
            severity="warning",
        ))

    if "TransactionID" in df.columns:
        report.duplicate_transaction_ids = int(df["TransactionID"].duplicated().sum())
        if report.duplicate_transaction_ids > 0:
            report._add_issue(ColumnIssue(
                column="TransactionID",
                issue_type="duplicate_ids",
                message=(
                    f"Found {format_number(report.duplicate_transaction_ids)} "
                    f"duplicate TransactionID values"
                ),
                severity="error",
            ))


def _check_target(df: pd.DataFrame, report: DataValidationReport) -> None:
    """Validate the ``isFraud`` target column."""
    if "isFraud" not in df.columns:
        report.target_value_report = {"present": False}
        return

    target = df["isFraud"]
    unique_vals = set(target.dropna().unique())
    n_missing = int(target.isnull().sum())

    report.target_value_report = {
        "present": True,
        "unique_values": sorted(unique_vals),
        "n_missing": n_missing,
        "valid_values": unique_vals.issubset(EXPECTED_TARGET_VALUES),
    }

    # Class distribution
    dist = target.value_counts().to_dict()
    report.class_distribution = {int(k): int(v) for k, v in dist.items()}

    # Unexpected values
    unexpected = unique_vals - EXPECTED_TARGET_VALUES
    if unexpected:
        report._add_issue(ColumnIssue(
            column="isFraud",
            issue_type="unexpected_values",
            message=(
                f"Target column 'isFraud' contains unexpected values: {unexpected}. "
                f"Expected only {EXPECTED_TARGET_VALUES}."
            ),
            severity="error",
        ))

    if n_missing > 0:
        report._add_issue(ColumnIssue(
            column="isFraud",
            issue_type="missing",
            message=f"Target column 'isFraud' has {format_number(n_missing)} missing values",
            severity="error",
        ))

    # Log class balance
    if report.class_distribution:
        total = sum(report.class_distribution.values())
        for label, count in sorted(report.class_distribution.items()):
            pct = safe_divide(count, total) * 100
            logger.info("  Class %d: %s (%.2f%%)", label, format_number(count), pct)


# ---------------------------------------------------------------------------
# File validation
# ---------------------------------------------------------------------------

def _human_readable_size(size_bytes: int) -> str:
    """Convert bytes to a human-readable string."""
    for unit in ("B", "KB", "MB", "GB"):
        if abs(size_bytes) < 1024:
            return f"{size_bytes:.1f} {unit}"
        size_bytes /= 1024.0
    return f"{size_bytes:.1f} TB"


def validate_files(
    data_dir: Optional[Path | str] = None,
    config: Optional[Config] = None,
) -> FileValidationReport:
    """Validate that expected raw data files exist on disk.

    Parameters
    ----------
    data_dir : Path | str, optional
        Directory to scan.  Defaults to the config's ``data.raw_dir``.
    config : Config, optional
        FORTRESS configuration object.

    Returns
    -------
    FileValidationReport
        Structured report about file presence and sizes.
    """
    if config is None:
        config = Config()

    if data_dir is None:
        data_dir = config.get_data_dir("raw")
    else:
        data_dir = Path(data_dir)

    report = FileValidationReport(data_dir=str(data_dir))
    logger.info("Validating data files in: %s", data_dir)

    if not data_dir.exists():
        report.is_valid = False
        report.issues.append(f"Data directory does not exist: {data_dir}")
        logger.error("Data directory does not exist: %s", data_dir)
        return report

    # Check expected files
    expected = EXPECTED_FILES.copy()
    # Also check test files if config lists them
    try:
        expected.append(config.data.test_transaction_file)
        expected.append(config.data.test_identity_file)
    except AttributeError:
        pass

    for fname in expected:
        fpath = data_dir / fname
        exists = fpath.exists()
        report.files_found[fname] = exists

        if exists:
            size = fpath.stat().st_size
            report.file_sizes[fname] = _human_readable_size(size)
            logger.info("  ✓ %s (%s)", fname, report.file_sizes[fname])
        else:
            # Only the training transaction file is truly required
            if fname == "train_transaction.csv":
                report.is_valid = False
                report.issues.append(f"Required file missing: {fname}")
                logger.error("  ✗ MISSING (required): %s", fname)
            else:
                report.issues.append(f"Optional file missing: {fname}")
                logger.warning("  ✗ Missing (optional): %s", fname)

    return report
