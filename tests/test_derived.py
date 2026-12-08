"""Files tools build in the data folder on a cache miss are recorded in data/manifest.yaml
(`derived`; veritum/derived.py). Also the cDNA helper used by the LitVar2 filter."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import pandas as pd
import pytest

from veritum import derived
from veritum.calibration import consequence
from veritum.ingest.manifest import Manifest, load_manifest, save_manifest, sha256_file
from veritum.tools.base import ToolContext, run_tool


@pytest.fixture
def ctx(tmp_path: Path) -> ToolContext:
    data = tmp_path / "data"
    save_manifest(Manifest(), data / "manifest.yaml")
    return ToolContext(data_dir=data, cache_path=tmp_path / "cache.sqlite", runs_dir=None)


def _builds(ctx: ToolContext, elsewhere: Path | None = None) -> dict[str, Any]:
    out = ctx.processed("derived/table.parquet")
    out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"a": [1, 2]}).to_parquet(out)
    tmp = ctx.processed("derived/summary.json.tmp")
    tmp.write_text(json.dumps({"n": 2}))
    os.replace(tmp, ctx.processed("derived/summary.json"))  # atomic write: only the result
    if elsewhere is not None:
        elsewhere.write_text("not data")
    return {"status": "found", "evidence": []}


def test_files_built_on_a_cache_miss_are_recorded(ctx: ToolContext, tmp_path: Path) -> None:
    run_tool(ctx, "test_builder", "test_builder/7", {"x": 1}, lambda: _builds(ctx, tmp_path / "o"))
    entries = {d.local_path: d for d in load_manifest(ctx.data_dir / "manifest.yaml").derived}
    assert sorted(entries) == [
        "data/processed/derived/summary.json",
        "data/processed/derived/table.parquet",
    ]
    table = entries["data/processed/derived/table.parquet"]
    assert (table.tool, table.tool_version) == ("test_builder", "test_builder/7")
    assert table.sha256 == sha256_file(ctx.processed("derived/table.parquet"))
    assert table.bytes == ctx.processed("derived/table.parquet").stat().st_size
    # a cache hit builds nothing and records nothing new
    run_tool(ctx, "test_builder", "test_builder/7", {"x": 1}, lambda: pytest.fail("computed"))
    assert len(load_manifest(ctx.data_dir / "manifest.yaml").derived) == 2


def test_rebuilt_file_replaces_its_entry(ctx: ToolContext) -> None:
    run_tool(ctx, "test_builder", "v1", {"x": 1}, lambda: _builds(ctx))
    run_tool(ctx, "test_builder", "v2", {"x": 2}, lambda: _builds(ctx))
    derived_entries = load_manifest(ctx.data_dir / "manifest.yaml").derived
    assert len(derived_entries) == 2 and {d.tool_version for d in derived_entries} == {"v2"}


def test_nested_calls_are_attributed_to_the_inner_tool(ctx: ToolContext) -> None:
    def outer() -> dict[str, Any]:
        run_tool(ctx, "inner_tool", "inner/1", {"y": 1}, lambda: _builds(ctx))
        return {"status": "found", "evidence": []}

    run_tool(ctx, "outer_tool", "outer/1", {"z": 1}, outer)
    tools = {d.tool for d in load_manifest(ctx.data_dir / "manifest.yaml").derived}
    assert tools == {"inner_tool"}


def test_nothing_is_recorded_outside_a_tool_call(ctx: ToolContext) -> None:
    _builds(ctx)
    assert load_manifest(ctx.data_dir / "manifest.yaml").derived == []
    with derived.recording() as written:
        ctx.processed("x.txt").write_text("x")
    assert written and derived.record(ctx.data_dir, "t", "t/1", written) == ["data/processed/x.txt"]


@pytest.mark.parametrize(
    ("strand", "pos", "ref", "alt", "expected"),
    [
        ("+", 102, "C", "T", "c.3C>T"),
        ("+", 201, "A", "G", "c.6A>G"),
        ("-", 201, "A", "G", "c.2T>C"),
    ],
)
def test_cdna_change(
    monkeypatch: pytest.MonkeyPatch, strand: str, pos: int, ref: str, alt: str, expected: str
) -> None:
    cds = pd.DataFrame(
        {"chrom": ["chr1", "chr1"], "start": [100, 200], "end": [103, 202], "strand": [strand] * 2,
         "gene_name": ["G"] * 2, "gene_id": ["E1"] * 2}
    )  # fmt: skip
    monkeypatch.setattr(consequence.gencode, "cds_table", lambda _ctx: cds)
    ctx = ToolContext(cache_path=None, runs_dir=None)
    assert consequence.cdna_change(ctx, "G", "chr1", pos, ref, alt) == expected
    assert consequence.cdna_change(ctx, "G", "chr1", 150, "A", "G") is None  # intron
    assert consequence.cdna_change(ctx, "G", "chr2", pos, ref, alt) is None
    assert consequence.cdna_change(ctx, "G", "chr1", pos, "AT", "A") is None
    assert consequence.cdna_change(ctx, "NOPE", "chr1", pos, ref, alt) is None
