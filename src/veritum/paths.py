"""Where VERITUM reads data and writes its cache and runs.

VERITUM reads its own copy of the data in `data/` (gitignored; docs/data.md). The folder is set in
`configs/paths.yaml` (`data_dir`, relative to the repo root) and can be overridden with the
environment variable `VERITUM_DATA_DIR`. The folder must be named `data`: the manifest check
(`ToolContext.data_sha`) looks files up as `data/raw/<source>/<file>`. VERITUM never writes outside
this repo (`veritum.guard`), so a data folder set elsewhere is only read.

The tool cache (`cache/tools.sqlite`) and run logs (`runs/`) are anchored to this repo's root,
so running from another working directory never writes anywhere else.
"""

from __future__ import annotations

import os
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
PATHS_CONFIG = REPO_ROOT / "configs" / "paths.yaml"
ENV_DATA_DIR = "VERITUM_DATA_DIR"
DATA_DIR_NAME = "data"
CACHE_PATH = REPO_ROOT / "cache" / "tools.sqlite"
RUNS_DIR = REPO_ROOT / "runs"


class PathsError(ValueError):
    """The data folder setting is missing or invalid."""


def _resolve(value: str | Path) -> Path:
    path = Path(value).expanduser()
    return (path if path.is_absolute() else REPO_ROOT / path).resolve()


def data_dir(config: Path = PATHS_CONFIG) -> Path:
    """The data folder: `$VERITUM_DATA_DIR` if set, else `data_dir` in configs/paths.yaml.
    Relative paths are resolved against the repo root."""
    value: str | None = os.environ.get(ENV_DATA_DIR) or None
    if value is None:
        if not config.exists():
            raise PathsError(f"{config} is missing and {ENV_DATA_DIR} is not set")
        settings = yaml.safe_load(config.read_text(encoding="utf-8")) or {}
        value = settings.get("data_dir")
        if not value:
            raise PathsError(f"{config} has no data_dir")
    path = _resolve(value)
    if path.name != DATA_DIR_NAME:
        raise PathsError(
            f"data folder {path} must be named {DATA_DIR_NAME!r} (the manifest check uses it)"
        )
    return path


def cache_path() -> Path:
    """VERITUM's own tool cache (see docs/provenance.md)."""
    return CACHE_PATH


def runs_dir() -> Path:
    """VERITUM's run logs."""
    return RUNS_DIR
