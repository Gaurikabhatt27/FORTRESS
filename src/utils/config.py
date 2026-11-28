"""
FORTRESS Configuration Loader
==============================

Singleton configuration class that loads settings from configs/config.yaml
with environment variable overrides and dot-notation access.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Dict, Optional

import yaml

try:
    from dotenv import load_dotenv
except ImportError:
    load_dotenv = None  # python-dotenv is optional


# ---------------------------------------------------------------------------
# Project root discovery
# ---------------------------------------------------------------------------

def _find_project_root() -> Path:
    """Walk up from this file until we find configs/config.yaml."""
    current = Path(__file__).resolve().parent
    for _ in range(10):
        if (current / "configs" / "config.yaml").exists():
            return current
        current = current.parent
    raise FileNotFoundError(
        "Could not locate project root (no configs/config.yaml found "
        f"above {Path(__file__).resolve()})"
    )


PROJECT_ROOT: Path = _find_project_root()


# ---------------------------------------------------------------------------
# Environment variable overrides
# ---------------------------------------------------------------------------

_ENV_OVERRIDES: Dict[str, tuple[str, type]] = {
    # ENV_VAR_NAME -> (yaml_dot_path, cast_type)
    "DEV_MODE":           ("data.dev_mode", bool),
    "DATABASE_ENABLED":   ("database.enabled", bool),
    "DATABASE_URL":       ("database.sqlite_path", str),
    "MLFLOW_ENABLED":     ("mlflow.enabled", bool),
    "MLFLOW_TRACKING_URI": ("mlflow.tracking_uri", str),
    "API_HOST":           ("api.host", str),
    "API_PORT":           ("api.port", int),
    "SAMPLE_SIZE":        ("data.sample_size", int),
    "RANDOM_SEED":        ("project.random_seed", int),
}


def _cast_env(value: str, target_type: type) -> Any:
    """Cast a string environment variable to *target_type*."""
    if target_type is bool:
        return value.strip().lower() in ("1", "true", "yes", "on")
    if target_type is int:
        return int(value)
    if target_type is float:
        return float(value)
    return value


def _set_nested(data: dict, dot_path: str, value: Any) -> None:
    """Set a value in a nested dict using a dot-separated key path."""
    keys = dot_path.split(".")
    for key in keys[:-1]:
        data = data.setdefault(key, {})
    data[keys[-1]] = value


# ---------------------------------------------------------------------------
# DotDict – recursive dot-notation wrapper
# ---------------------------------------------------------------------------

class DotDict:
    """A thin wrapper around a dict that provides attribute-style access.

    Supports nested dicts, iteration, ``in`` checks, ``len()``, and
    ``dict()`` conversion.
    """

    def __init__(self, data: Dict[str, Any]) -> None:
        self._data = data

    # -- attribute access ---------------------------------------------------
    def __getattr__(self, name: str) -> Any:
        try:
            value = self._data[name]
        except KeyError:
            raise AttributeError(
                f"Config has no attribute '{name}'"
            ) from None
        if isinstance(value, dict):
            return DotDict(value)
        return value

    def __getitem__(self, key: str) -> Any:
        return self.__getattr__(key)

    def __contains__(self, key: str) -> bool:
        return key in self._data

    def __iter__(self):
        return iter(self._data)

    def __len__(self) -> int:
        return len(self._data)

    def __repr__(self) -> str:
        return f"DotDict({self._data!r})"

    # -- helpers ------------------------------------------------------------
    def get(self, key: str, default: Any = None) -> Any:
        """Dict-style ``get`` with a default."""
        try:
            return self.__getattr__(key)
        except AttributeError:
            return default

    def to_dict(self) -> Dict[str, Any]:
        """Return a plain dict copy (recursive)."""
        out: Dict[str, Any] = {}
        for k, v in self._data.items():
            out[k] = v.copy() if isinstance(v, dict) else v
        return out

    def keys(self):
        return self._data.keys()

    def values(self):
        return self._data.values()

    def items(self):
        return self._data.items()


# ---------------------------------------------------------------------------
# Config singleton
# ---------------------------------------------------------------------------

class Config(DotDict):
    """Project-wide configuration singleton.

    Usage::

        from src.utils.config import Config
        cfg = Config()          # first call loads; subsequent calls reuse
        print(cfg.project.name)
        print(cfg.data.raw_dir)
    """

    _instance: Optional["Config"] = None
    _loaded: bool = False

    def __new__(cls, config_path: Optional[Path] = None, reload: bool = False) -> "Config":
        if cls._instance is None or reload:
            instance = super().__new__(cls)
            instance._loaded = False
            cls._instance = instance
        return cls._instance

    def __init__(self, config_path: Optional[Path] = None, reload: bool = False) -> None:
        if self._loaded and not reload:
            return

        # 1. Load .env if python-dotenv is available
        env_file = PROJECT_ROOT / ".env"
        if load_dotenv is not None and env_file.exists():
            load_dotenv(env_file)

        # 2. Load YAML
        path = config_path or (PROJECT_ROOT / "configs" / "config.yaml")
        if not path.exists():
            raise FileNotFoundError(f"Configuration file not found: {path}")

        with open(path, "r", encoding="utf-8") as fh:
            data: Dict[str, Any] = yaml.safe_load(fh) or {}

        # 3. Apply env-var overrides
        for env_var, (dot_path, cast_type) in _ENV_OVERRIDES.items():
            env_val = os.environ.get(env_var)
            if env_val is not None:
                _set_nested(data, dot_path, _cast_env(env_val, cast_type))

        super().__init__(data)
        self._loaded = True

    # -- convenience path helpers ------------------------------------------

    @property
    def project_root(self) -> Path:
        """Absolute path to the project root directory."""
        return PROJECT_ROOT

    def get_data_dir(self, kind: str = "raw") -> Path:
        """Return the absolute path to data/raw or data/processed.

        Parameters
        ----------
        kind : str
            ``"raw"`` or ``"processed"``.
        """
        if kind == "raw":
            return PROJECT_ROOT / self._data.get("data", {}).get("raw_dir", "data/raw")
        if kind == "processed":
            return PROJECT_ROOT / self._data.get("data", {}).get("processed_dir", "data/processed")
        raise ValueError(f"Unknown data kind: {kind!r}  (use 'raw' or 'processed')")

    def get_artifacts_dir(self, sub: Optional[str] = None) -> Path:
        """Return the artifacts directory, optionally with a subdirectory.

        Parameters
        ----------
        sub : str, optional
            Subdirectory under ``artifacts/`` (e.g. ``"models"``, ``"reports"``).
        """
        base = PROJECT_ROOT / "artifacts"
        return base / sub if sub else base

    def get_model_dir(self) -> Path:
        """Shortcut for ``get_artifacts_dir("models")``."""
        return self.get_artifacts_dir("models")

    def get_reports_dir(self) -> Path:
        """Shortcut for ``get_artifacts_dir("reports")``."""
        return self.get_artifacts_dir("reports")

    def get_preprocessors_dir(self) -> Path:
        """Shortcut for ``get_artifacts_dir("preprocessors")``."""
        return self.get_artifacts_dir("preprocessors")

    @property
    def is_dev_mode(self) -> bool:
        """Whether the project is running in development / sample mode."""
        return bool(self._data.get("data", {}).get("dev_mode", False))

    @property
    def effective_sample_size(self) -> Optional[int]:
        """Return the sample size to use — dev size in dev mode, else full."""
        data_cfg = self._data.get("data", {})
        if data_cfg.get("dev_mode", False):
            return data_cfg.get("dev_sample_size")
        return data_cfg.get("sample_size")  # may be None → full dataset
