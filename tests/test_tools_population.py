"""`gnomad_lookup` on a synthetic extract."""

from __future__ import annotations

import asyncio
import gzip
from pathlib import Path
from typing import Any

import pytest

from veritum.ingest import gnomad
from veritum.schemas.evidence import ToolCall
from veritum.tools import population
from veritum.tools.base import ToolContext
from veritum.tools.knowledge_batch import BatchVariant
from veritum.tools.variants import VariantQuery


@pytest.fixture
def ctx(tmp_path: Path) -> ToolContext:
    path = gnomad.extract_path(tmp_path, "chr7")
    path.parent.mkdir(parents=True)
    rows = [
        ["chr7", "100", "A", "G", "PASS", "30", "100000", "0.0003", "0.02", "nfe", "0.015"],
        ["chr7", "200", "C", "T", "AC0", "1", "100000", "0.00001", "0.0002", "afr", ""],
    ]
    with gzip.open(path, "wt", encoding="utf-8") as fh:
        fh.write("\t".join(gnomad.COLUMNS) + "\n")
        fh.writelines("\t".join(r) + "\n" for r in rows)
    regions = path.with_name(path.name.replace(".tsv.gz", ".regions.tsv"))
    regions.write_text("gene\tchrom\tstart\tend\nGENEA\tchr7\t50\t250\n", encoding="utf-8")
    population._load.cache_clear()
    return ToolContext(data_dir=tmp_path, cache_path=None, runs_dir=tmp_path / "runs", run_id="r")


def q(pos: int, ref: str = "A", alt: str = "G") -> VariantQuery:
    return VariantQuery(chrom="chr7", pos=pos, ref=ref, alt=alt, gene="GENEA")


def test_lookup_statuses(ctx: ToolContext) -> None:
    found = population.lookup(ctx, q(100))
    assert found["status"] == "found" and found["af_grpmax"] == 0.02 and found["filter"] == "PASS"
    assert found["grpmax"] == "nfe" and found["evidence"][0]["source"] == "gnomAD"
    assert found["sop_af_grpmax_thresholds"] == {"SBS1": 0.01, "SBVS1": 0.05}
    assert population.lookup(ctx, q(150))["status"] == "not_found"  # in the regions, absent
    assert population.lookup(ctx, q(900))["status"] == "not_covered"  # outside the regions
    indel = population.lookup(ctx, q(100, "AT", "A"))
    assert indel["status"] == "not_covered" and "single-nucleotide" in indel["reason"]
    other = population.lookup(ctx, VariantQuery(chrom="chr1", pos=5, ref="A", alt="G"))
    assert other["status"] == "not_covered"


def test_batch_logs_one_call_per_variant(ctx: ToolContext) -> None:
    out = population.gnomad_batch(
        ctx,
        [
            BatchVariant(id="v1", **q(100).model_dump()),
            BatchVariant(id="v2", **q(150).model_dump()),
        ],
    )
    rows = {r["id"]: r for r in out["results"]}
    assert rows["v1"]["status"] == "found" and rows["v1"]["af_grpmax"] == 0.02
    assert rows["v1"]["above_sop_sbs1"] is True
    assert rows["v2"]["status"] == "not_found" and "floor" in rows["v2"]["reason"]
    assert ctx.run_log is not None
    lines = ctx.run_log.read_text(encoding="utf-8").split("\n")
    logged = [ToolCall.model_validate_json(x) for x in lines if x]
    assert [c.tool for c in logged] == ["gnomad_lookup", "gnomad_lookup"]
    assert {c.id for c in logged} == {rows["v1"]["tool_call_id"], rows["v2"]["tool_call_id"]}
    assert logged[0].freezable == "static" and logged[0].inputs == {"variant": q(100).model_dump()}
    with pytest.raises(ValueError):
        population.gnomad_batch(ctx, [])


def test_frozen_lookup_at_a_t1_cutoff(ctx: ToolContext) -> None:
    import datetime as dt
    from dataclasses import replace

    frozen = replace(ctx, as_of=dt.date(2026, 7, 6))
    res = population.gnomad_lookup(frozen, q(100))
    assert res.call.as_of == dt.date(2026, 7, 6) and res.call.released_after_cutoff is False


def test_server_registers_it(ctx: ToolContext) -> None:
    """Always registered (no on/off switch)."""
    from mcp import Client

    from veritum.tools.server import build_server

    async def run() -> tuple[list[str], Any]:
        async with Client(build_server(ctx)) as client:
            names = [t.name for t in (await client.list_tools()).tools]
            v = {"id": "v1", **q(100).model_dump()}
            res = await client.call_tool("gnomad_lookup", {"variants": [v]})
            return names, res

    names, res = asyncio.run(run())
    assert "gnomad_lookup" in names and "outcome_test" not in names
    assert not res.is_error and res.structured_content["results"][0]["status"] == "found"
