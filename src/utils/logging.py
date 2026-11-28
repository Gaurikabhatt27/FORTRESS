"""
FORTRESS Logging Module
========================

Structured logging setup with consistent formatting, configurable levels,
and optional file output.

The module-level logger is named ``fortress_logger`` to avoid conflicts with
the Python standard-library ``logging`` module.

Usage::

    from src.utils.logging import get_logger
    logger = get_logger(__name__)
    logger.info("Pipeline started")
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path
from typing import Optional


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

_ROOT_LOGGER_NAME = "fortress_logger"

_DEFAULT_FMT = (
    "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"
)
_DEFAULT_DATE_FMT = "%Y-%m-%d %H:%M:%S"

_CONFIGURED: bool = False


# ---------------------------------------------------------------------------
# Setup helper
# ---------------------------------------------------------------------------

def setup_logging(
    level: int | str = logging.INFO,
    log_file: Optional[Path | str] = None,
    fmt: str = _DEFAULT_FMT,
    date_fmt: str = _DEFAULT_DATE_FMT,
) -> logging.Logger:
    """Configure the FORTRESS root logger.

    Call this once at application startup.  Subsequent calls are safe and
    update the existing handlers.

    Parameters
    ----------
    level : int | str
        Logging level (e.g. ``logging.DEBUG``, ``"INFO"``).
    log_file : Path | str, optional
        If provided, also log to this file.
    fmt : str
        Log message format string.
    date_fmt : str
        Date/time format for ``%(asctime)s``.

    Returns
    -------
    logging.Logger
        The configured ``fortress_logger`` root logger.
    """
    global _CONFIGURED

    if isinstance(level, str):
        level = getattr(logging, level.upper(), logging.INFO)

    root = logging.getLogger(_ROOT_LOGGER_NAME)
    root.setLevel(level)

    formatter = logging.Formatter(fmt, datefmt=date_fmt)

    # ----- Console handler ------------------------------------------------
    if not any(isinstance(h, logging.StreamHandler) and h.stream is sys.stdout
               for h in root.handlers):
        console = logging.StreamHandler(sys.stdout)
        console.setLevel(level)
        console.setFormatter(formatter)
        root.addHandler(console)
    else:
        # Update existing console handler level / formatter
        for h in root.handlers:
            if isinstance(h, logging.StreamHandler) and h.stream is sys.stdout:
                h.setLevel(level)
                h.setFormatter(formatter)

    # ----- File handler (optional) ----------------------------------------
    if log_file is not None:
        log_path = Path(log_file)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        # Avoid duplicating file handlers for the same path
        existing_paths = {
            h.baseFilename
            for h in root.handlers
            if isinstance(h, logging.FileHandler)
        }
        if str(log_path.resolve()) not in existing_paths:
            fh = logging.FileHandler(log_path, encoding="utf-8")
            fh.setLevel(level)
            fh.setFormatter(formatter)
            root.addHandler(fh)

    _CONFIGURED = True
    return root


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def get_logger(name: str) -> logging.Logger:
    """Return a child logger under the FORTRESS root logger.

    If ``setup_logging()`` has not been called yet, a default console-only
    configuration at INFO level is applied automatically.

    Parameters
    ----------
    name : str
        Logger name — typically ``__name__`` of the calling module.

    Returns
    -------
    logging.Logger
        A configured logger instance.
    """
    if not _CONFIGURED:
        setup_logging()

    # Nest under the root so handlers propagate
    return logging.getLogger(f"{_ROOT_LOGGER_NAME}.{name}")
