"""GENCODE parsing and the boundary / promoter / UTR queries (synthetic GTF)."""

from pathlib import Path

import numpy as np
import pytest
from knowledge_data import make_knowledge_ctx

from veritum.tools import gencode
from veritum.tools.base import IndexMissingError, ToolContext
from veritum.tools.gencode import IntervalSet, exon_boundaries, promoter_intervals


@pytest.fixture(scope="module")
def ctx(tmp_path_factory: pytest.TempPathFactory) -> ToolContext:
    ctx = make_knowledge_ctx(tmp_path_factory.mktemp("gencode"))
    gencode.build_tables(ctx)
    return ctx


def test_parse_tables(ctx: ToolContext) -> None:
    counts = gencode.build_tables(ctx)  # second call reads the existing tables
    assert counts == {"genes": 3, "transcripts": 3, "exons": 6, "utrs": 3}
    genes = gencode.load_annotation(ctx).genes.set_index("gene_name")
    assert genes.loc["GENEA", "tss"] == 1000
    assert genes.loc["GENEB", "tss"] == 30000
    assert genes.loc["GENEA", "gene_id"] == "ENSG00000000001"  # version stripped


def test_exon_boundaries_skip_transcript_ends(ctx: ToolContext) -> None:
    import pandas as pd

    exons = pd.read_parquet(gencode.tables_dir(ctx) / "exons.parquet")
    bounds = exon_boundaries(exons)
    assert bounds.loc[bounds["chrom"] == "chr1", "pos"].tolist() == [
        1200,
        2000,
        2100,
        4800,
        20500,
        29500,
    ]
    assert bounds.loc[bounds["chrom"] == "chr2"].empty  # single exon: no splice boundary


def test_boundary_distance(ctx: ToolContext) -> None:
    ann = gencode.load_annotation(ctx)
    start = np.array([1200, 1210, 1180, 1500, 2095, 40000])
    end = np.array([1200, 1210, 1180, 1500, 2105, 40000])
    assert ann.boundary_distance("chr1", start, end).tolist() == [0, 10, 20, 300, 0, 10500]
    assert ann.boundary_distance("chr2", np.array([5500]), np.array([5500]))[0] > 10**9
    assert ann.nearest_boundary_gene("chr1", 29490, 29490) == "GENEB"


def test_promoters_are_strand_aware(ctx: ToolContext) -> None:
    ann = gencode.load_annotation(ctx)
    # GENEA (+, TSS 1000): 1..1500; GENEB (-, TSS 30000): 29500..32000
    q = np.array([1, 1500, 1501, 29499, 29500, 32000, 32001])
    assert ann.in_promoter("chr1", q, q).tolist() == [True, True, False, False, True, True, False]
    assert ann.promoters["chr1"].labels(31000, 31000) == ["GENEB"]
    assert ann.in_utr("chr1", np.array([1040, 1060]), np.array([1040, 1060])).tolist() == [
        True,
        False,
    ]


def test_interval_set_overlaps_nested_intervals() -> None:
    iv = IntervalSet.build([10, 12, 100], [1000, 20, 110], ["long", "short", "far"])
    q = np.array([15, 500, 105, 2000])
    assert iv.overlaps(q, q).tolist() == [True, True, True, False]
    assert iv.labels(15, 15) == ["long", "short"]


def test_promoter_intervals_clip_at_1() -> None:
    import pandas as pd

    tx = pd.DataFrame(
        {
            "chrom": ["chr1", "chr1"],
            "tss": [100, 5000],
            "strand": ["+", "-"],
            "gene_name": ["A", "B"],
        }
    )
    iv = promoter_intervals(tx)
    assert iv[["start", "end"]].values.tolist() == [[1, 600], [4500, 7000]]


def test_missing_tables_raise(tmp_path: Path) -> None:
    with pytest.raises(IndexMissingError):
        gencode._load(tmp_path)
