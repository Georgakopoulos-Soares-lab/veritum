"""Data folder from configs/paths.yaml (or $VERITUM_DATA_DIR); VERITUM's own cache and runs."""

from __future__ import annotations

from pathlib import Path

import pytest

from veritum import paths
from veritum.tools.base import ToolContext


@pytest.fixture(autouse=True)
def _no_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(paths.ENV_DATA_DIR, raising=False)


def test_committed_config_points_to_the_local_data_folder() -> None:
    data = paths.data_dir()
    assert data == (paths.REPO_ROOT / "data").resolve()
    assert paths.REPO_ROOT.resolve() in data.parents  # VERITUM's own copy


def test_relative_config_resolves_against_the_repo_root(tmp_path: Path) -> None:
    config = tmp_path / "paths.yaml"
    config.write_text("data_dir: ../elsewhere/data\n")
    assert paths.data_dir(config) == (paths.REPO_ROOT / ".." / "elsewhere" / "data").resolve()


def test_env_var_overrides_the_config(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(paths.ENV_DATA_DIR, str(tmp_path / "data"))
    assert paths.data_dir() == (tmp_path / "data").resolve()


def test_folder_must_be_named_data(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(paths.ENV_DATA_DIR, str(tmp_path / "downloads"))
    with pytest.raises(paths.PathsError, match="must be named 'data'"):
        paths.data_dir()


def test_missing_or_empty_config(tmp_path: Path) -> None:
    with pytest.raises(paths.PathsError, match="is missing"):
        paths.data_dir(tmp_path / "absent.yaml")
    empty = tmp_path / "paths.yaml"
    empty.write_text("{}\n")
    with pytest.raises(paths.PathsError, match="has no data_dir"):
        paths.data_dir(empty)


def test_tool_context_defaults(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(paths.ENV_DATA_DIR, str(tmp_path / "data"))
    ctx = ToolContext()
    assert ctx.data_dir == (tmp_path / "data").resolve()
    assert ctx.cache_path == paths.REPO_ROOT / "cache" / "tools.sqlite"
    assert ctx.runs_dir == paths.REPO_ROOT / "runs"
    sibling = (paths.REPO_ROOT / ".." / "other-project").resolve()
    assert sibling not in ctx.cache_path.resolve().parents  # never a sibling project's cache
