"""YAML configuration loading and merging."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml


def deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    """Recursively merge override into a copy of base."""
    result = dict(base)
    for key, value in override.items():
        if key in result and isinstance(result[key], dict) and isinstance(value, dict):
            result[key] = deep_merge(result[key], value)
        else:
            result[key] = value
    return result


def load_config(
    path: str | Path | None = None,
    overrides: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """
    Load default.yaml, optionally merge another YAML, then apply dict overrides.

    Parameters
    ----------
    path:
        Optional extra YAML (e.g. experiment.yaml) merged on top of defaults.
    overrides:
        Optional in-memory overrides applied last.
    """
    root = Path(__file__).resolve().parents[2]
    default_path = root / "config" / "default.yaml"
    with open(default_path, encoding="utf-8") as f:
        cfg: dict[str, Any] = yaml.safe_load(f) or {}

    if path is not None:
        extra = Path(path)
        if not extra.is_absolute():
            extra = root / extra
        with open(extra, encoding="utf-8") as f:
            cfg = deep_merge(cfg, yaml.safe_load(f) or {})

    if overrides:
        cfg = deep_merge(cfg, overrides)
    return cfg
