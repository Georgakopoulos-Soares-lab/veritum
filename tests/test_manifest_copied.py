"""data/manifest.yaml: download entries (`files`) and copied files without one (`copied`)."""

from __future__ import annotations

import datetime as dt
from pathlib import Path

import pytest
from pydantic import ValidationError

from veritum.ingest.manifest import (
    CopiedEntry,
    Manifest,
    ManifestEntry,
    load_manifest,
    save_manifest,
)
from veritum.tools.base import ToolContext, ToolError

NOW = dt.datetime(2026, 11, 22, 12, tzinfo=dt.UTC)
DOWNLOAD = ManifestEntry(
    source="intogen",
    url="https://example.org/IntOGen-Drivers-20240920.zip",
    local_path="data/raw/intogen/IntOGen-Drivers-20240920.zip",
    bytes=3,
    sha256="a" * 64,
    downloaded_at=NOW,
    licence="CC0",
    notes="",
)
COPIED = CopiedEntry(
    local_path="data/processed/t2/expression_pairs.parquet",
    bytes=5,
    sha256="b" * 64,
    copied_from="other-project/data/processed/t2/expression_pairs.parquet",
    source_modified_at=NOW,
    copied_at=NOW,
)


def test_round_trip(tmp_path: Path) -> None:
    path = tmp_path / "data" / "manifest.yaml"
    save_manifest(Manifest(files=[DOWNLOAD], copied=[COPIED]), path)
    loaded = load_manifest(path)
    assert loaded.files == [DOWNLOAD]
    assert loaded.copied == [COPIED]


def test_old_manifest_without_copied_section_loads(tmp_path: Path) -> None:
    path = tmp_path / "manifest.yaml"
    save_manifest(Manifest(files=[DOWNLOAD]), path)
    text = path.read_text().replace("copied: []\n", "")
    path.write_text(text)
    assert load_manifest(path).copied == []


def test_copied_entry_forbids_unknown_fields() -> None:
    with pytest.raises(ValidationError):
        CopiedEntry.model_validate({**COPIED.model_dump(), "url": "x"})


def test_data_sha_reads_only_download_entries(tmp_path: Path) -> None:
    data = tmp_path / "data"
    raw_copied = COPIED.model_copy(update={"local_path": "data/raw/civic/x.tsv"})
    save_manifest(Manifest(files=[DOWNLOAD], copied=[raw_copied]), data / "manifest.yaml")
    ctx = ToolContext(data_dir=data, cache_path=None, runs_dir=None)
    assert ctx.data_sha("intogen", "IntOGen-Drivers-20240920.zip") == "a" * 64
    with pytest.raises(ToolError, match="not in the manifest"):
        ctx.data_sha("civic", "x.tsv")
