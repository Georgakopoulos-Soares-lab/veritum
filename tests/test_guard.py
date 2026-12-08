"""Write guard: VERITUM refuses to write outside its repo folder (veritum/guard.py).

Refused writes never touch the disk, so the probe paths outside the repo are never created.
"""

from __future__ import annotations

import os
import shutil
import sqlite3
import uuid
from collections.abc import Callable, Iterator
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from veritum import guard, paths
from veritum.tools.base import ToolContext


@pytest.fixture
def outside() -> Iterator[Path]:
    """A path next to the repo (outside it and outside the temp folder); never created."""
    probe = paths.REPO_ROOT.parent / f"veritum-guard-probe-{uuid.uuid4().hex[:8]}"
    if guard.allowed(probe):  # e.g. a checkout inside the temp folder
        pytest.skip("the repo's parent folder is inside an allowed folder")
    yield probe
    assert not probe.exists(), f"the guard let {probe} be created"


def test_installed_on_import() -> None:
    assert guard.installed()


def test_allowed_folders(tmp_path: Path, outside: Path) -> None:
    assert guard.allowed(paths.REPO_ROOT / "data" / "processed" / "x.parquet")
    assert guard.allowed(paths.REPO_ROOT / "cache" / "tools.sqlite")
    assert guard.allowed(tmp_path / "x.json")
    assert guard.allowed("/dev/null")
    assert not guard.allowed(outside / "x.json")
    assert not guard.allowed(paths.REPO_ROOT / ".." / "other-project" / "data" / "x")


def test_symlinks_are_resolved(tmp_path: Path, outside: Path) -> None:
    link = tmp_path / "link"
    link.symlink_to(outside, target_is_directory=True)  # target need not exist
    assert not guard.allowed(link / "x.parquet")


WRITES: dict[str, Callable[[Path], object]] = {
    "open": lambda p: open(p, "w"),  # noqa: SIM115
    "open append": lambda p: open(p, "a"),  # noqa: SIM115
    "os.open": lambda p: os.open(p, os.O_WRONLY | os.O_CREAT),
    "write_text": lambda p: p.write_text("x"),
    "touch": lambda p: p.touch(),
    "mkdir": lambda p: p.mkdir(parents=True),
    "to_csv": lambda p: pd.DataFrame({"a": [1]}).to_csv(p),
    "to_parquet": lambda p: pd.DataFrame({"a": [1]}).to_parquet(p),
    "write_table": lambda p: pq.write_table(pa.table({"a": [1]}), p),
    "ParquetWriter": lambda p: pq.ParquetWriter(p, pa.schema([("a", pa.int64())])),
    "sqlite3": lambda p: sqlite3.connect(p),
    "rmtree": lambda p: shutil.rmtree(p),
}


@pytest.mark.parametrize("name", WRITES)
def test_writes_outside_are_refused(name: str, outside: Path) -> None:
    with pytest.raises(guard.WriteRefusedError, match="outside its repo folder"):
        WRITES[name](outside)


def test_moves_and_copies_into_outside_are_refused(tmp_path: Path, outside: Path) -> None:
    src = tmp_path / "a.txt"
    src.write_text("x")
    for move in (os.replace, os.rename, shutil.move, shutil.copyfile, shutil.copy2):
        with pytest.raises(guard.WriteRefusedError):
            move(src, outside)
    assert src.read_text() == "x"


def test_writes_inside_are_allowed(tmp_path: Path) -> None:
    (tmp_path / "d").mkdir()
    pd.DataFrame({"a": [1]}).to_parquet(tmp_path / "d" / "a.parquet")
    pq.write_table(pa.table({"a": [1]}), tmp_path / "b.parquet")
    with sqlite3.connect(tmp_path / "c.sqlite") as con:
        con.execute("create table t (a)")
    os.replace(tmp_path / "b.parquet", tmp_path / "d" / "b.parquet")
    shutil.rmtree(tmp_path / "d")
    sqlite3.connect(":memory:").close()


def test_reading_outside_is_allowed() -> None:
    assert Path(os.__file__).read_text(encoding="utf-8")  # the standard library
    assert guard.allowed(paths.REPO_ROOT)  # the repo root itself


def test_read_only_sqlite_uri_is_allowed(tmp_path: Path) -> None:
    db = tmp_path / "x.sqlite"
    sqlite3.connect(db).close()
    sqlite3.connect(f"file:{db}?mode=ro", uri=True).close()


def test_data_folder_outside_the_repo_is_read_only(
    outside: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """With VERITUM_DATA_DIR pointing elsewhere, a tool that builds a derived file there is
    refused instead of writing into that folder."""
    monkeypatch.setenv(paths.ENV_DATA_DIR, str(outside / "data"))
    ctx = ToolContext(cache_path=None, runs_dir=None)
    assert ctx.data_dir == (outside / "data").resolve()
    out = ctx.processed("knowledge/derived.parquet")
    with pytest.raises(guard.WriteRefusedError):
        out.parent.mkdir(parents=True, exist_ok=True)
    with pytest.raises(guard.WriteRefusedError):
        pd.DataFrame({"a": [1]}).to_parquet(out)


def test_check_write_message(outside: Path) -> None:
    with pytest.raises(guard.WriteRefusedError, match=r"outside its repo folder: .*\(allowed: "):
        guard.check_write(outside / "x")
    guard.check_write(paths.REPO_ROOT / "runs" / "x")  # no error
