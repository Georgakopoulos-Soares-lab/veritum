import datetime as dt
import json
import math
from pathlib import Path
from typing import Any

import pytest

from veritum.ingest.sources import SOURCES_BY_NAME
from veritum.schemas.evidence import ToolCall
from veritum.tools.base import ToolContext, ToolError, check_outputs, evidence_draft, run_tool
from veritum.tools.snapshots import (
    Snapshot,
    SnapshotError,
    parse_snapshots,
    select_snapshot,
    snapshots,
)
from veritum.tools.variants import (
    VariantQuery,
    normalise_protein_change,
    parse_missense,
    position_key,
    vcf_to_maf,
)


def _ctx(tmp_path: Path) -> ToolContext:
    return ToolContext(
        data_dir=tmp_path / "data",
        cache_path=tmp_path / "cache" / "tools.sqlite",
        runs_dir=tmp_path / "runs",
        run_id="run1",
    )


def _found() -> dict[str, Any]:
    return {
        "status": "found",
        "value": 1,
        "evidence": [evidence_draft("ClinVar", "123", "known", "synthetic record", value="x")],
    }


def test_run_tool_logs_caches_and_builds_evidence(tmp_path: Path) -> None:
    ctx = _ctx(tmp_path)
    calls = []

    def compute() -> dict[str, Any]:
        calls.append(1)
        return _found()

    first = run_tool(ctx, "demo", "demo/1+sha256:abc", {"x": 1}, compute)
    assert first.status == "found" and not first.cached
    assert first.call.inputs_hash == ToolCall.hash_inputs({"x": 1})
    assert first.call.finished_at >= first.call.started_at
    assert [e.tool_call_id for e in first.evidence] == [first.call.id]
    assert first.evidence[0].source_record_id == "123"

    second = run_tool(ctx, "demo", "demo/1+sha256:abc", {"x": 1}, compute)
    assert second.cached and calls == [1]  # served from the sqlite cache
    assert second.call.id != first.call.id
    assert second.outputs["cache"]["original_call_id"] == first.call.id
    assert second.evidence[0].tool_call_id == second.call.id
    assert second.outputs["value"] == 1

    # A new data version never reuses the old cache entry.
    third = run_tool(ctx, "demo", "demo/1+sha256:def", {"x": 1}, compute)
    assert not third.cached and calls == [1, 1]

    log = (tmp_path / "runs" / "run1" / "tool_calls.jsonl").read_text().splitlines()
    assert len(log) == 3
    assert ToolCall.model_validate_json(log[1]).id == second.call.id
    assert (tmp_path / "cache" / "tools.sqlite").is_file()


def test_run_tool_without_cache_or_log(tmp_path: Path) -> None:
    ctx = ToolContext(data_dir=tmp_path, cache_path=None, runs_dir=None)
    result = run_tool(ctx, "demo", "v", {}, _found)
    assert not result.cached and ctx.run_log is None


@pytest.mark.parametrize(
    ("outputs", "message"),
    [
        ({"value": 1}, "status"),
        ({"status": "maybe"}, "status"),
        ({"status": "found", "value": math.nan}, "JSON"),
        ({"status": "found", "value": dt.date(2024, 1, 1)}, "JSON"),
        ({"status": "not_found", "evidence": [{"x": 1}]}, "evidence"),
        ({"status": "not_found", "class": "benign"}, "benign"),
        ({"status": "not_covered", "reason": "gene is not a driver"}, "not a driver"),
    ],
)
def test_check_outputs_rejects(outputs: dict[str, Any], message: str) -> None:
    with pytest.raises(ToolError, match=message):
        check_outputs(outputs)


def test_evidence_draft_validates() -> None:
    with pytest.raises(ValueError, match="model_version"):
        evidence_draft("AlphaMissense", "x", "predicted", "no model version")


def test_vcf_to_maf() -> None:
    assert vcf_to_maf(100, "A", "G") == (100, "A", "G")
    assert vcf_to_maf(110, "CAG", "C") == (111, "AG", "-")  # deletion
    assert vcf_to_maf(120, "T", "TCC") == (120, "-", "CC")  # insertion after 120
    assert vcf_to_maf(50, "ACGT", "ATTT") == (51, "CG", "TT")  # MNV with shared ends
    assert vcf_to_maf(10, "AT", "GT") == (10, "A", "G")


def test_protein_changes_and_variant_query() -> None:
    assert normalise_protein_change("p.Val600Glu") == "V600E"
    assert normalise_protein_change("p.V600E") == "V600E"
    assert normalise_protein_change("p.Arg213Ter") == "R213*"
    assert normalise_protein_change("p.?") is None and normalise_protein_change("") is None
    assert parse_missense("V600E") == ("V", 600, "E")
    assert parse_missense("E746_A750del") is None
    v = VariantQuery(chrom="chr7", pos=140753336, ref="A", alt="T", protein_change="p.Val600Glu")
    assert v.protein_change == "V600E" and v.is_snv and v.key == position_key("chr7", 140753336)
    assert not VariantQuery(chrom="chr1", pos=5, ref="AG", alt="-").is_snv
    with pytest.raises(ValueError):
        VariantQuery(chrom="7", pos=1, ref="A", alt="T")
    with pytest.raises(ValueError):
        VariantQuery(chrom="chr7", pos=1, ref="A", alt="T", extra=1)  # type: ignore[call-arg]


def test_snapshot_selection() -> None:
    config = {
        "clinvar": [
            {"date": dt.date(2024, 1, 7), "release": "20240107"},
            {"date": "2025-01-06", "release": "20250106"},
            {"date": "2026-11-01", "release": "current"},
        ],
        "civic": [{"date": "2024-01-01", "release": "01-Jan-2024"}],
    }
    snaps = parse_snapshots(config)
    pick = lambda when: select_snapshot("clinvar", when, snaps).release  # noqa: E731
    assert pick(None) == "current"
    assert pick("2024-01-07") == "20240107"  # on the date
    assert pick("2024-12-31") == "20240107"
    assert pick(dt.date(2025, 6, 1)) == "20250106"
    assert pick("2030-01-01") == "current"
    with pytest.raises(SnapshotError, match="before the earliest clinvar snapshot"):
        pick("2024-01-06")
    with pytest.raises(SnapshotError, match="increasing"):
        parse_snapshots({**config, "civic": [{"date": "2025-01-01", "release": "a"}] * 2})


def test_packaged_snapshots_and_download_registry() -> None:
    snaps = snapshots()
    assert [s.release for s in snaps["clinvar"]][-1] == "current"
    # The T1 label nightly (2026-11-19) and, after it, the label-only fresh-count nightly.
    civic = {s.release: s for s in snaps["civic"]}
    assert civic["nightly"].label_only and civic["nightly-2026-11-21"].label_only
    assert snaps["civic"][-1].label_only
    clinvar = Snapshot("clinvar", dt.date(2024, 1, 7), "20240107")
    assert clinvar.files() == {
        "archive/clinvar_20240107.vcf.gz": "https://ftp.ncbi.nlm.nih.gov/pub/clinvar/vcf_GRCh38/"
        "archive_2.0/2024/clinvar_20240107.vcf.gz"
    }
    # Every configured snapshot file is a registered download (so it lands in the manifest).
    for source in ("clinvar", "civic"):
        registered = {f.filename: f.url for f in SOURCES_BY_NAME[source].files}
        for snap in snaps[source]:
            for path, url in snap.files().items():
                assert registered[path] == url
    assert json.dumps([s.label for s in snaps["civic"]])


def test_clock_stepping_back_does_not_break_the_call(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import datetime as dt

    from veritum.tools import base

    times = iter(
        [
            dt.datetime(2026, 11, 15, 12, 0, 5, tzinfo=dt.UTC),
            dt.datetime(2026, 11, 15, 12, 0, 1, tzinfo=dt.UTC),
        ]
    )

    class StepBack(dt.datetime):
        @classmethod
        def now(cls, tz: dt.tzinfo | None = None) -> dt.datetime:  # type: ignore[override]
            return next(times)

    monkeypatch.setattr(base.dt, "datetime", StepBack)
    ctx = base.ToolContext(data_dir=tmp_path, cache_path=None, runs_dir=None, run_id="t")
    result = base.run_tool(ctx, "t", "t/1", {"x": 1}, lambda: {"status": "not_found"})
    assert result.call.finished_at == result.call.started_at
