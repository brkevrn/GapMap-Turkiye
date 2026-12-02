"""Load the YAML configuration and resolve paths relative to the repo root."""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = REPO_ROOT / "configs" / "config.yaml"

DATA_PATH_KEYS = ("raw", "interim", "processed", "external")


def _resolve(value: str | Path, base: Path = REPO_ROOT) -> Path:
    p = Path(value)
    return p if p.is_absolute() else (base / p)


def load_config(path: str | Path | None = None) -> dict[str, Any]:
    """Return the config dict with absolute Path objects under `paths:`.

    Supports optional environment overrides:
    - GAPMAP_CONFIG: path to an alternate YAML config file
    - GAPMAP_DATA_DIR: overrides root directory for raw/interim/processed/external
    - GAPMAP_MODELS_DIR: overrides paths['models']
    """
    env_cfg = os.getenv("GAPMAP_CONFIG")
    cfg_path = _resolve(path) if path is not None else (_resolve(env_cfg) if env_cfg else DEFAULT_CONFIG)
    with open(cfg_path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    raw_paths = dict(cfg.get("paths", {}))
    resolved = {k: _resolve(v) for k, v in raw_paths.items()}

    data_override = os.getenv("GAPMAP_DATA_DIR")
    if data_override:
        data_root = _resolve(data_override)
        for key in DATA_PATH_KEYS:
            resolved[key] = data_root / key
        if "boundary" in raw_paths:
            resolved["boundary"] = data_root / "external" / Path(raw_paths["boundary"]).name
        if "provinces" in raw_paths:
            resolved["provinces"] = data_root / "external" / Path(raw_paths["provinces"]).name

    models_override = os.getenv("GAPMAP_MODELS_DIR")
    if models_override:
        resolved["models"] = _resolve(models_override)
    elif "models" not in resolved:
        resolved["models"] = REPO_ROOT / "models"

    cfg["paths"] = resolved
    return cfg
