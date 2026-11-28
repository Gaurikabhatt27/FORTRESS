"""
Database connection management for FORTRESS.

Provides SQLAlchemy engine and session creation, with configurable SQLite
(default) or any URL specified via config or the ``DATABASE_URL`` environment
variable.  The database can also be disabled entirely through config.
"""

import os
from pathlib import Path
from typing import Any, Dict, Optional

from sqlalchemy import create_engine
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session, declarative_base, sessionmaker

# Shared declarative base used by all ORM models in the project.
Base = declarative_base()

# Module-level singletons (populated by ``init_db``).
_engine: Optional[Engine] = None
_SessionFactory: Optional[sessionmaker] = None  # type: ignore[type-arg]
_db_disabled: bool = False


def get_engine(config: Optional[Dict[str, Any]] = None) -> Optional[Engine]:
    """Create or return the singleton SQLAlchemy engine.

    Resolution order for the connection URL:

    1. ``config["database"]["url"]`` if provided.
    2. The ``DATABASE_URL`` environment variable.
    3. A local SQLite file at ``config["database"]["sqlite_path"]``, defaulting
       to ``./data/fortress.db``.

    If the database is disabled via ``config["database"]["enabled"] == False``,
    this function returns ``None``.

    Args:
        config: Application configuration dictionary (optional).

    Returns:
        A SQLAlchemy :class:`Engine`, or ``None`` if the database is disabled.
    """
    global _engine, _db_disabled

    if _engine is not None:
        return _engine

    cfg: Dict[str, Any] = {}
    if config is not None:
        cfg = config.get("database", config)

    # Check if database is disabled
    if not cfg.get("enabled", True):
        _db_disabled = True
        return None

    # Determine connection URL
    url: Optional[str] = cfg.get("url")
    if url is None:
        url = os.environ.get("DATABASE_URL")
    if url is None:
        sqlite_path = cfg.get("sqlite_path", "./data/fortress.db")
        db_path = Path(sqlite_path)
        db_path.parent.mkdir(parents=True, exist_ok=True)
        url = f"sqlite:///{db_path.resolve().as_posix()}"

    _engine = create_engine(url, echo=False, future=True)
    return _engine


def get_session(config: Optional[Dict[str, Any]] = None) -> Optional[Session]:
    """Return a new SQLAlchemy session.

    Calls :func:`get_engine` with the provided config if the session factory
    has not been initialised yet.

    Args:
        config: Application configuration dictionary (optional).

    Returns:
        A new :class:`Session`, or ``None`` if the database is disabled.
    """
    global _SessionFactory

    if _db_disabled:
        return None

    if _SessionFactory is None:
        engine = get_engine(config)
        if engine is None:
            return None
        _SessionFactory = sessionmaker(bind=engine, expire_on_commit=False)

    return _SessionFactory()


def init_db(config: Optional[Dict[str, Any]] = None) -> None:
    """Create all ORM tables in the database.

    Safe to call repeatedly — existing tables are not modified.

    Args:
        config: Application configuration dictionary (optional).
    """
    engine = get_engine(config)
    if engine is None:
        return
    # Import models so they register with Base.metadata before create_all.
    from src.database import history as _history  # noqa: F401

    Base.metadata.create_all(engine)


def reset() -> None:
    """Reset module-level singletons.

    Useful for testing or when the configuration changes at runtime.
    """
    global _engine, _SessionFactory, _db_disabled
    if _engine is not None:
        _engine.dispose()
    _engine = None
    _SessionFactory = None
    _db_disabled = False
