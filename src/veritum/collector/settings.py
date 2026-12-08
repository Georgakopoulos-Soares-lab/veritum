"""Collector settings (`configs/collector.yaml`), conflict rules (`configs/conflicts.yaml`) and
cancer-type names (`configs/cancer_type_names.yaml`)."""

from __future__ import annotations

from functools import cache
from pathlib import Path
from typing import Any

import yaml

from veritum import paths

CONFIGS = paths.REPO_ROOT / "configs"


def _load(path: Path) -> dict[str, Any]:
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if not isinstance(data, dict):
        raise ValueError(f"{path} must hold a mapping")
    return data


@cache
def collector() -> dict[str, Any]:
    return _load(CONFIGS / "collector.yaml")


@cache
def conflict_config() -> dict[str, Any]:
    return _load(CONFIGS / "conflicts.yaml")


@cache
def cancer_type_names() -> dict[str, Any]:
    return _load(CONFIGS / "cancer_type_names.yaml")


def timeout_s(tool: str) -> float:
    limits = collector()["timeouts_s"]
    return float(limits.get(tool, limits["default"]))
