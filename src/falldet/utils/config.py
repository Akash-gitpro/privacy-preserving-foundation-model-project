"""YAML config loading with ``key.sub=value`` command-line overrides."""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import yaml


def load_config(path: str | Path, overrides: list[str] | None = None) -> dict[str, Any]:
    """Load a YAML file and apply overrides such as ``train.lr=1e-4``."""
    with open(path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}
    for item in overrides or []:
        key, _, raw = item.partition("=")
        if not _:
            raise ValueError(f"Override must look like key=value, got {item!r}")
        set_by_path(cfg, key, yaml.safe_load(raw))
    return cfg


def set_by_path(cfg: dict[str, Any], dotted: str, value: Any) -> None:
    node = cfg
    *parents, leaf = dotted.split(".")
    for p in parents:
        node = node.setdefault(p, {})
    node[leaf] = value


def merged(base: dict[str, Any], extra: dict[str, Any]) -> dict[str, Any]:
    """Deep-merge ``extra`` into a copy of ``base``."""
    out = copy.deepcopy(base)
    for k, v in extra.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = merged(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


DEFAULT_BASE = Path(__file__).resolve().parents[3] / "configs" / "train_urfall.yaml"


def load_experiment_config(path: str | Path, overrides: list[str] | None = None, base: str | Path | None = DEFAULT_BASE) -> dict[str, Any]:
    """Load ``path`` on top of the base training config, then apply overrides.

    Small experiment files (``configs/train_all.yaml``) only list what differs
    from ``configs/train_urfall.yaml``.
    """
    cfg = load_config(path)
    if base is not None and Path(base).resolve() != Path(path).resolve() and Path(base).exists():
        cfg = merged(load_config(base), cfg)
    for item in overrides or []:
        key, _, raw = item.partition("=")
        set_by_path(cfg, key, yaml.safe_load(raw))
    return cfg
