"""Copy number by coordinates: segment lifting and gene overlap (synthetic chain and segments)."""

import io
import tarfile
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from veritum.ingest import copynumber as cn


class FakeTarget:
    """chain[chrom][pos] -> hits, from (start, end, chrom38, offset, strand) blocks."""

    def __init__(self, blocks: list[tuple[int, int, str, int, str]]) -> None:
        self.blocks = blocks

    def __getitem__(self, pos: int) -> list[tuple[str, int, str]]:
        for start, end, chrom, offset, strand in self.blocks:
            if start <= pos <= end:
                lifted = pos + offset if strand == "+" else offset - pos
                return [(chrom, lifted, strand)]
        return []


class FakeChain:
    def __init__(self, targets: dict[str, FakeTarget]) -> None:
        self.targets = targets

    def __getitem__(self, chrom: str) -> FakeTarget:
        return self.targets.get(chrom, FakeTarget([]))


def test_lift_segment_ok_and_gap_ends() -> None:
    chain = FakeChain({"chr1": FakeTarget([(1_500, 100_000, "chr1", 1_000, "+")])})
    # start 1,000 does not lift; the first liftable base searching inwards is 2,000 (1 kb steps)
    out = cn.lift_segment(chain, "1", 1_000, 50_000)
    assert out == {"lift_status": "ok", "chrom_38": "chr1", "start_38": 3_000, "end_38": 51_000}
    assert cn.lift_segment(chain, "2", 1, 10)["lift_status"] == "unmapped"


def test_lift_segment_minus_strand_and_split() -> None:
    minus = FakeChain({"chr1": FakeTarget([(1, 100_000, "chr1", 200_000, "-")])})
    out = cn.lift_segment(minus, "1", 1_000, 2_000)
    assert (out["start_38"], out["end_38"]) == (198_000, 199_000)
    split = FakeChain(
        {"chr1": FakeTarget([(1, 50_000, "chr1", 0, "+"), (50_001, 100_000, "chr5", 0, "+")])}
    )
    assert cn.lift_segment(split, "1", 1, 100_000)["lift_status"] == "split"


def test_lift_pieces_splits_a_rearranged_segment() -> None:
    chain = FakeChain(
        {
            "chr1": FakeTarget(
                [(1, 50_000, "chr1", 0, "+"), (50_001, 100_000, "chr5", 7_000_000, "+")]
            )
        }
    )
    pieces = cn.lift_pieces(chain, "1", 1, 100_000, min_step=1_000, points=100)
    assert [p[0] for p in pieces] == ["chr1", "chr5"]
    assert pieces[0][1] == 1 and pieces[0][2] >= 49_000
    assert pieces[1][2] == 7_100_000


def test_lift_segments_marks_pieces() -> None:
    chain = FakeChain(
        {"chr1": FakeTarget([(1, 50_000, "chr1", 0, "+"), (50_001, 100_000, "chr5", 0, "+")])}
    )
    seg = pd.DataFrame(
        {
            "aliquot": ["a", "a"],
            "chromosome": ["1", "1"],
            "start": [1, 1],
            "end": [40_000, 100_000],
            "total_cn": [2, 3],
        }
    )
    out = cn.lift_segments(seg, chain)
    assert list(out["lift_status"]) == ["ok", "ok_piece", "ok_piece"]
    assert list(out["total_cn"]) == [2, 3, 3]


def test_read_segments_filters_aliquots(tmp_path: Path) -> None:
    path = tmp_path / "seg.tar.gz"
    text = "chromosome\tstart\tend\ttotal_cn\tmajor_cn\tminor_cn\tstar\n1\t1\t100\t2\t1\t1\t3\n"
    with tarfile.open(path, "w:gz") as tar:
        for name in (
            "keep.consensus.20170119.somatic.cna.txt",
            "drop.consensus.20170119.somatic.cna.txt",
        ):
            data = text.encode()
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
    seg = cn.read_segments(path, {"keep"})
    assert list(seg["aliquot"]) == ["keep"] and seg["chromosome"].iloc[0] == "1"
    assert cn.read_segments(path, set()).empty


@pytest.fixture
def index() -> cn.SegmentIndex:
    seg = pd.DataFrame(
        {
            "donor_id": ["D1", "D1", "D1", "D2"],
            "chrom_38": ["chr1", "chr1", "chr2", "chr1"],
            "start_38": [1, 1_001, 1, 1],
            "end_38": [1_000, 5_000, 9_000, 9_000],
            "total_cn": [1.0, 3.0, np.nan, 2.0],
        }
    )
    return cn.SegmentIndex(seg)


def test_gene_copy_number_takes_largest_overlap(index: cn.SegmentIndex) -> None:
    out = index.gene_copy_number("D1", "chr1", 800, 2_000)  # 201 bp CN1, 1,000 bp CN3
    assert out["copy_number"] == 3.0 and out["cn_join"] == "segment_overlap"
    assert out["cn_segments"] == 2 and out["cn_covered"] == pytest.approx(1.0)
    assert index.gene_copy_number("D1", "chr1", 6_000, 7_000)["cn_join"] == "none"
    assert index.gene_copy_number("D3", "chr1", 1, 10)["copy_number"] is None
    nan = index.gene_copy_number("D1", "chr2", 10, 20)
    assert nan["copy_number"] is None and nan["cn_join"] == "none" and nan["cn_segments"] == 1


def test_pairs_copy_number_by_gene_body(index: cn.SegmentIndex) -> None:
    genes = pd.DataFrame(
        {
            "gene_id": ["G1", "G2"],
            "chrom": ["chr1", "chr1"],
            "start": [100, 1_500],
            "end": [200, 1_600],
        }
    )
    pairs = pd.DataFrame(
        {"donor_id": ["D1", "D1", "D2", "D1"], "gene_id": ["G1", "G2", "G2", "OLD"]}
    )
    out = cn.pairs_copy_number(pairs, genes, index)
    assert list(out["copy_number"].fillna(-1)) == [1.0, 3.0, 2.0, -1]
    assert list(out["cn_join"]) == ["segment_overlap"] * 3 + ["none"]


def test_load_segments_keeps_ok_and_pieces(tmp_path: Path) -> None:
    (tmp_path / "processed").mkdir()
    seg: dict[str, Any] = {
        "donor_id": ["D1"] * 3,
        "lift_status": ["ok", "ok_piece", "split"],
        "chrom_38": ["chr1", "chr1", None],
        "start_38": [1, 10, None],
        "end_38": [5, 20, None],
        "total_cn": [2, 2, 2],
    }
    pd.DataFrame(seg).to_parquet(tmp_path / "processed" / cn.OUT, index=False)
    assert len(cn.load_segments(tmp_path)) == 2
    with pytest.raises(FileNotFoundError):
        cn.load_segments(tmp_path / "nowhere")


def test_copy_number_report() -> None:
    from veritum.ingest.t2 import copy_number_report

    pairs = pd.DataFrame(
        {
            "gene_id": ["G1", "G2", "OLD", "G1"],
            "pair_type": ["outlier", "outlier", "outlier", "matched_non_outlier"],
            "copy_number": [2.0, np.nan, np.nan, 3.0],
            "copy_number_by_symbol": [2.0, np.nan, np.nan, 4.0],
            "cn_join": ["segment_overlap", "none", "none", "segment_overlap"],
        }
    )
    genes = pd.DataFrame({"gene_id": ["G1", "G2"]})
    r = copy_number_report(pairs, genes)
    assert r["outlier"] == {
        "pairs": 3,
        "missing_by_symbol": 2,
        "missing": 2,
        "pairs_gene_in_v46": 2,
        "missing_gene_in_v46": 1,
    }
    assert r["both_joins"] == 2 and r["both_joins_equal"] == 1
    assert r["cn_join"] == {"segment_overlap": 2, "none": 2}
