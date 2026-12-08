"""gene_burden v1 on synthetic data (fake Atlas client, synthetic calls and segments)."""

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
from test_tools_avi import FakeClient

from veritum.ingest.copynumber import SegmentIndex
from veritum.schemas.evidence import EvidenceReport, GeneBurden
from veritum.tools import avi
from veritum.tools import burden as gb
from veritum.tools.base import ToolContext, ToolResult, run_tool


def test_burden_window() -> None:
    # + strand gene: body 1,000,000-1,050,000, TSS at the start
    assert gb.burden_window(1_000_000, 1_050_000, 1_000_000, 100_000) == (900_000, 1_100_000)
    # long gene: body extends past TSS + window
    assert gb.burden_window(1_000_000, 1_500_000, 1_000_000, 100_000) == (900_000, 1_500_000)
    # - strand gene: TSS at the end
    assert gb.burden_window(1_000_000, 1_050_000, 1_050_000, 100_000) == (950_000, 1_150_000)


def test_excess_over_null_and_summary() -> None:
    assert gb.excess_over_null([]) == 0.0
    assert gb.excess_over_null([0.5, 0.5]) == 0.0
    assert gb.excess_over_null([0.99, 0.9, 0.2]) == pytest.approx(0.99 + 0.9 + 0.2 - 1.5)
    s = gb.summarise([0.99, None, 0.2, None])
    assert s["n_hits"] == 2 and s["n_not_covered"] == 2
    assert s["max_avi_percentile"] == 0.99
    assert s["aggregate_score"] == pytest.approx(0.19)
    assert s["aggregation_method"] == "avi_percentile_excess_v1"
    assert gb.summarise([None])["max_avi_percentile"] is None


@pytest.mark.parametrize(
    "vclass,promoter,expected",
    [
        ("Missense_Mutation", False, "coding"),
        ("Frame_Shift_Del", True, "coding"),
        ("Splice_Site", False, "splice"),
        ("3'UTR", False, "utr"),
        ("5'Flank", True, "promoter"),
        ("Intron", True, "promoter"),
        ("Intron", False, "intronic"),
        ("IGR", False, "intergenic"),
        ("RNA", False, "other"),
    ],
)
def test_region_type(vclass: str, promoter: bool, expected: str) -> None:
    assert gb.region_type(vclass, promoter) == expected


GENES = pd.DataFrame(
    {
        "gene_id": ["ENSG01", "ENSG02"],
        "gene_name": ["TSG1", "OTHER"],
        "chrom": ["chr1", "chr2"],
        "start": [1_000_000, 5_000_000],
        "end": [1_050_000, 5_010_000],
        "tss": [1_000_000, 5_010_000],
    }
)
CALLS = pd.DataFrame(
    {
        "Donor_ID": ["D1"] * 6,
        "chrom_38": ["chr1", "chr1", "chr1", "chr1", "chr1", "chr2"],
        "start_38": [899_999, 950_000, 1_000_100, 1_020_000, 1_120_000, 1_020_000],
        "end_38": [899_999, 950_000, 1_000_100, 1_020_000, 1_120_000, 1_020_000],
        "ref_38": ["A", "C", "G", "T", "A", "G"],
        "alt_38": ["G", "T", "A", "-", "C", "A"],
        "Variant_Classification": [
            "IGR",
            "5'Flank",
            "Missense_Mutation",
            "Frame_Shift_Del",
            "IGR",
            "IGR",
        ],
    }
)
# in window [900,000, 1,100,000] on chr1: 950,000 (scored), 1,000,100 (scored), 1,020,000 (indel)
AVI_SCORES = {"chr1:950000:C>T": (0.2, 0.3), "chr1:1000100:G>A": (1.5, 0.995)}


def _role(ctx: ToolContext) -> Any:
    def lookup(symbol: str) -> ToolResult:
        found = symbol == "TSG1"
        outputs = (
            {"status": "found", "gene": symbol, "role": "LoF", "evidence": []}
            if found
            else {
                "status": "not_found",
                "gene": symbol,
                "reason": "not in compendium",
                "evidence": [],
            }
        )
        return run_tool(ctx, "intogen_driver", "test", {"gene": symbol}, lambda: outputs)

    return lookup


@pytest.fixture
def ctx(tmp_path: Path) -> ToolContext:
    return ToolContext(
        data_dir=tmp_path, cache_path=tmp_path / "c.sqlite", runs_dir=tmp_path / "runs"
    )


@pytest.fixture
def data(ctx: ToolContext) -> gb.BurdenData:
    segments = SegmentIndex(
        pd.DataFrame(
            {
                "donor_id": ["D1"],
                "chrom_38": ["chr1"],
                "start_38": [1],
                "end_38": [2_000_000],
                "total_cn": [1.0],
            }
        )
    )
    return gb.BurdenData(
        genes=GENES,
        calls=gb.FrameCalls(CALLS),
        segments=segments,
        in_promoter=lambda chrom, s, e: (s >= 999_000) & (s <= 1_000_500),
        role_lookup=_role(ctx),
        version="test",
    )


def _backend() -> avi.AtlasBackend:
    return avi.AtlasBackend(client=FakeClient(AVI_SCORES), sleep=lambda s: None)


def test_gene_burden_v1(ctx: ToolContext, data: gb.BurdenData) -> None:
    res = gb.gene_burden(ctx, "D1", "TSG1", data, avi_backend=_backend())
    out = res.outputs
    assert out["status"] == "found" and out["gene_id"] == "ENSG01"
    assert out["region"] == {"chrom": "chr1", "start": 900_000, "end": 1_100_000}
    assert [c["variant"] for c in out["components"]] == [
        "chr1:950000:C>T",
        "chr1:1000100:G>A",
        "chr1:1020000:T>",
    ]
    assert [c["region_type"] for c in out["components"]] == ["other", "coding", "coding"]
    assert (out["n_hits"], out["n_not_covered"]) == (2, 1)
    p1, p2 = 0.3, 0.995
    assert out["aggregate_score"] == pytest.approx(p1 + p2 - 1.0, abs=1e-6)
    assert out["max_avi_percentile"] == pytest.approx(p2, abs=1e-6)
    assert out["aggregation_method"] == "avi_percentile_excess_v1"
    assert out["copy_number"] == 1.0 and out["cn_join"] == "segment_overlap"
    assert out["intogen_role"] == "LoF" and out["role"] == "tumour_suppressor"
    assert out["show_score_in_reports"] is False
    assert res.call.call.tool_version == "gene_burden/1+avi_score/1+atlas_api+test"


def test_gene_burden_by_ensembl_id_matches_symbol(ctx: ToolContext, data: gb.BurdenData) -> None:
    a = gb.gene_burden(ctx, "D1", "TSG1", data, avi_backend=_backend()).outputs
    b = gb.gene_burden(ctx, "D1", "ENSG01.3", data, avi_backend=_backend()).outputs
    assert a["aggregate_score"] == b["aggregate_score"] and a["gene_id"] == b["gene_id"]


def test_gene_burden_to_model(ctx: ToolContext, data: gb.BurdenData) -> None:
    res = gb.gene_burden(ctx, "D1", "TSG1", data, avi_backend=_backend())
    model = res.to_model()
    assert isinstance(model, GeneBurden)
    variants = [c for c in model.components if c.element != "copy_number"]
    assert len(variants) == 2  # the MAF indel cannot be a schema Variant
    assert all(c.impact_basis == "predicted" for c in variants)
    [cn_comp] = [c for c in model.components if c.element == "copy_number"]
    assert cn_comp.tool_call_id == res.call.call.id and model.copy_number == 1.0
    assert model.aggregate_tool_call_id == res.call.call.id
    assert model.aggregation_method == "avi_percentile_excess_v1"
    assert model.role == "tumour_suppressor" and model.role_tool_call_id == res.role.call.id  # type: ignore[union-attr]
    assert "1 indel(s) not listed" in model.reason
    # every cited call is among the burden's tool results, so a report validates
    calls = [r.call for r in res.tool_results()]
    report = EvidenceReport.model_validate(
        {
            "report_id": "r",
            "schema_version": "0.4.0",
            "question_template": "explain_variant",
            "sample_id": "D1",
            "cohort": "PCAWG",
            "cancer_type": "OV",
            "created_at": "2026-11-15T00:00:00Z",
            "records": [],
            "outcome_analyses": [],
            "gene_burden": [model.model_dump()],
            "tool_calls": [c.model_dump() for c in calls],
        }
    )
    assert report.gene_burden[0].gene == "TSG1"


def test_gene_burden_no_hits_and_no_role(ctx: ToolContext, data: gb.BurdenData) -> None:
    res = gb.gene_burden(ctx, "D1", "OTHER", data, avi_backend=_backend())
    out = res.outputs
    # chr2 call at 1,020,000 is outside OTHER's window [4,910,000, 5,110,000]
    assert (out["n_hits"], out["n_not_covered"], out["aggregate_score"]) == (0, 0, 0.0)
    assert out["copy_number"] is None and out["cn_join"] == "none"
    assert out["role"] is None
    assert res.to_model() is None  # nothing to list


def test_gene_burden_not_covered_outside_pcawg(ctx: ToolContext, data: gb.BurdenData) -> None:
    res = gb.gene_burden(ctx, "TCGA-AA-0001-01", "TSG1", data, avi_backend=_backend())
    assert res.outputs["status"] == "not_covered" and res.components == []
    with pytest.raises(Exception, match="not_covered"):
        res.to_model()


@pytest.mark.parametrize("gene", ["C20orf194", "ENSG00000999999"])
def test_gene_burden_not_covered_without_v46_gene(
    ctx: ToolContext, data: gb.BurdenData, gene: str
) -> None:
    """A gene with no GENCODE v46 basic entry is not_covered with a reason (no
    exception)."""
    res = gb.gene_burden(ctx, "D1", gene, data, avi_backend=_backend())
    out = res.outputs
    assert out["status"] == "not_covered" and res.components == []
    assert "not a GENCODE v46 basic gene" in out["reason"] and gene in out["reason"]


def test_gene_burden_not_covered_for_ambiguous_symbol(
    ctx: ToolContext, data: gb.BurdenData
) -> None:
    dup = pd.concat([data.genes, data.genes.iloc[[0]].assign(gene_id="ENSG09")])
    data2 = gb.BurdenData(dup, data.calls, data.segments, data.in_promoter, data.role_lookup)
    res = gb.gene_burden(ctx, "D1", str(data.genes.iloc[0]["gene_name"]), data2)
    assert res.outputs["status"] == "not_covered"
    assert "Ensembl gene ID" in res.outputs["reason"]


def test_gene_row_errors() -> None:
    with pytest.raises(Exception, match="not a GENCODE v46"):
        gb.gene_row(GENES, "NOPE")
    dup = pd.concat([GENES, GENES.iloc[[0]].assign(gene_id="ENSG09")])
    with pytest.raises(Exception, match="Ensembl gene ID"):
        gb.gene_row(dup, "TSG1")


def test_window_call_table() -> None:
    pairs = pd.DataFrame({"donor_id": ["D1", "D1"], "gene_id": ["ENSG01", "MISSING"]})
    table = gb.window_call_table(pairs, GENES, CALLS)
    assert list(table["start_38"]) == [950_000, 1_000_100, 1_020_000]
    assert set(table["gene_id"]) == {"ENSG01"}


def test_burden_table_and_report(ctx: ToolContext, data: gb.BurdenData) -> None:
    pairs = pd.DataFrame(
        {
            "donor_id": ["D1", "D1", "D1"],
            "gene_id": ["ENSG01", "ENSG02", "OLD"],
            "gene_name": ["TSG1", "OTHER", "OLDNAME"],
            "pair_type": ["outlier", "matched_non_outlier", "outlier"],
            "zscore": [-4.2, 0.3, 3.5],
        }
    )
    table = gb.burden_table(ctx, pairs, data, avi_backend=_backend(), log=lambda m: None)
    assert list(table.columns) == gb.TABLE_COLUMNS
    first = table.iloc[0]
    assert first["expression_z"] == -4.2 and bool(first["is_tsg"]) is True
    assert first["n_hits"] == 2 and first["aggregate_score"] == pytest.approx(0.295, abs=1e-6)
    assert (
        np.isnan(table.iloc[2]["aggregate_score"])
        and "not in GENCODE v46" in table.iloc[2]["reason"]
    )
    report = gb.table_report(table)
    assert report["pairs"] == 3 and report["pairs_with_burden"] == 2
    assert report["pairs_with_hits"] == 1 and report["pairs_tsg"] == 1
    assert report["scored_hits"] == 2 and report["not_covered_calls"] == 1
