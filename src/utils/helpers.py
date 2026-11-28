"""
FORTRESS Helper Utilities
==========================

General-purpose helper functions used across the project:

* Seed setting (numpy, random, torch)
* Memory usage reporting
* Timer context manager for profiling
* Number formatting
* Safe division
* Directory creation
"""

from __future__ import annotations

import os
import random
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Generator, Optional, Union

import numpy as np

from src.utils.logging import get_logger

logger = get_logger(__name__)


# ---------------------------------------------------------------------------
# Random seeds
# ---------------------------------------------------------------------------

def set_random_seeds(seed: int = 42) -> None:
    """Set random seeds for reproducibility across libraries.

    Sets seeds for:
    * ``random`` (stdlib)
    * ``numpy``
    * ``torch`` (if installed, including CUDA)

    Parameters
    ----------
    seed : int
        The seed value to use everywhere.
    """
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)

    try:
        import torch
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
        logger.debug("PyTorch seeds set to %d", seed)
    except ImportError:
        logger.debug("PyTorch not installed — skipping torch seed")

    logger.info("Random seeds set to %d", seed)


# ---------------------------------------------------------------------------
# Memory usage
# ---------------------------------------------------------------------------

def get_memory_usage() -> dict[str, float]:
    """Return current process memory usage in MB.

    Uses ``psutil`` if available, otherwise falls back to
    ``resource`` (Unix) or a basic ``os``-level estimate.

    Returns
    -------
    dict[str, float]
        Dictionary with keys like ``rss_mb``, ``vms_mb``, and optionally
        ``percent``.
    """
    try:
        import psutil
        proc = psutil.Process(os.getpid())
        mem = proc.memory_info()
        return {
            "rss_mb": round(mem.rss / (1024 ** 2), 2),
            "vms_mb": round(mem.vms / (1024 ** 2), 2),
            "percent": round(proc.memory_percent(), 2),
        }
    except ImportError:
        pass

    # Fallback for Unix
    try:
        import resource
        usage = resource.getrusage(resource.RUSAGE_SELF)
        # maxrss is in KB on Linux, bytes on macOS
        import platform
        divisor = 1024 if platform.system() == "Linux" else (1024 * 1024)
        return {"rss_mb": round(usage.ru_maxrss / divisor, 2)}
    except ImportError:
        pass

    return {"rss_mb": -1.0}  # unable to determine


# ---------------------------------------------------------------------------
# Timer context manager
# ---------------------------------------------------------------------------

@contextmanager
def timer(label: str = "Block") -> Generator[None, None, None]:
    """Context manager that logs elapsed wall-clock time.

    Usage::

        with timer("Feature engineering"):
            build_features(df)

    Parameters
    ----------
    label : str
        A human-readable label printed in the timing message.
    """
    start = time.perf_counter()
    logger.info("[TIMER] %s — started", label)
    try:
        yield
    finally:
        elapsed = time.perf_counter() - start
        if elapsed >= 60:
            mins, secs = divmod(elapsed, 60)
            logger.info("[TIMER] %s — finished in %dm %.2fs", label, int(mins), secs)
        else:
            logger.info("[TIMER] %s — finished in %.4fs", label, elapsed)


# ---------------------------------------------------------------------------
# Number formatting
# ---------------------------------------------------------------------------

def format_number(
    value: Union[int, float],
    decimals: int = 2,
    comma_sep: bool = True,
    prefix: str = "",
    suffix: str = "",
    as_percent: bool = False,
) -> str:
    """Format a number for human-readable display.

    Parameters
    ----------
    value : int | float
        The numeric value.
    decimals : int
        Decimal places (ignored for integers when *as_percent* is False).
    comma_sep : bool
        Whether to use comma separators for thousands.
    prefix : str
        String to prepend (e.g. ``"$"``).
    suffix : str
        String to append (e.g. ``" txns"``).
    as_percent : bool
        If True, multiply by 100 and append ``%``.

    Returns
    -------
    str
        The formatted string.
    """
    if as_percent:
        value = value * 100
        suffix = "%" + suffix

    if isinstance(value, int) and not as_percent:
        formatted = f"{value:,}" if comma_sep else str(value)
    else:
        formatted = f"{value:,.{decimals}f}" if comma_sep else f"{value:.{decimals}f}"

    return f"{prefix}{formatted}{suffix}"


# ---------------------------------------------------------------------------
# Safe division
# ---------------------------------------------------------------------------

def safe_divide(
    numerator: float,
    denominator: float,
    default: float = 0.0,
) -> float:
    """Divide two numbers, returning *default* when denominator is zero.

    Parameters
    ----------
    numerator : float
        The numerator.
    denominator : float
        The denominator.
    default : float
        Value returned when *denominator* is zero or NaN.

    Returns
    -------
    float
        The quotient, or *default*.
    """
    try:
        if denominator == 0 or np.isnan(denominator):
            return default
        result = numerator / denominator
        return default if np.isnan(result) or np.isinf(result) else result
    except (TypeError, ValueError):
        return default


# ---------------------------------------------------------------------------
# Directory creation
# ---------------------------------------------------------------------------

def ensure_dir(path: Union[str, Path]) -> Path:
    """Create a directory (and parents) if it does not exist.

    Parameters
    ----------
    path : str | Path
        Directory path to ensure.

    Returns
    -------
    Path
        The resolved ``Path`` object.
    """
    p = Path(path).resolve()
    p.mkdir(parents=True, exist_ok=True)
    logger.debug("Ensured directory exists: %s", p)
    return p
