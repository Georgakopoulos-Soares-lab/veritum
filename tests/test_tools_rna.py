"""measured_rna: what PCAWG RNA measured for a donor at one variant, from small
synthetic T2 tables, RNA metadata and a PSI-deviation matrix (no real data)."""

from __future__ import annotations

import gzip
from pathlib import Path
from typing import Any

import pandas as pd
import pytest

from veritum.tools import rna
from veritum.tools.base import ToolContext
from veritum.tools.variants import VariantQuery

DONOR, OTHER = "DO1", "DO9"
CALL = {"chrom_38": "chr3", "start_38": 100, "end_38": 100, "ref_38": "A", "alt_38": "T"}
SPLICE = VariantQuery(chrom="chr3", pos=100, ref="A", alt="T", gene="GENEA")
TRUNC = VariantQuery(chrom="chr1", pos=500, ref="C", alt="A", gene="GENEB")
NOTHING = VariantQuery(chrom="chr2", pos=7, ref="G", alt="A")


class _Annotation:
    genes = pd.DataFrame(
        {
            "gene_id": ["ENSG01.3", "ENSG02.1"],
            "gene_name": ["GENEA", "LNC"],
            "gene_type": ["protein_coding", "lncRNA"],
            "chrom": ["chr3", "chr3"],
        }
    )

    def nearest_boundary_gene(self, chrom: str, start: int, end: int) -> str:
        return "GENEA"


def _gz(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wt") as fh:
        fh.write(text)


@pytest.fixture
def ctx(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> ToolContext:
    data = tmp_path / "data"
    t2 = data / "processed" / "t2"
    t2.mkdir(parents=True)
    pd.DataFrame(
        [{"Donor_ID": DONOR, **CALL, "pair_type": "outlier", "gene_id": "ENSG01",
          "gene_name": "GENEA", "zscore": -3.4, "copy_number": 1.0, "tss_distance": -500}]
    ).to_parquet(t2 / "expression.parquet")  # fmt: skip
    pd.DataFrame(
        [{"donor_id": DONOR, "gene_id": "ENSG01", "fpkm_uq": 2.5, "fpkm_decile": 7}]
    ).to_parquet(t2 / "expression_pairs.parquet")
    pd.DataFrame(
        [{"Donor_ID": DONOR, "chrom_38": "chr1", "start_38": 500, "end_38": 500, "ref_38": "C",
          "alt_38": "A", "gene_id": "ENSG05", "gene_name": "GENEB",
          "Variant_Classification": "Nonsense_Mutation", "rna_seq_aliquot_id": "a1",
          "ase_phased": 0.07, "ht1_count": 16, "ht2_count": 227, "mean_cn_ratio": 0.5,
          "padj_cc": 5e-48}]
    ).to_parquet(t2 / "truncating.parquet")  # fmt: skip
    pd.DataFrame(
        [{"Donor_ID": DONOR, **CALL, "boundary_distance": 2, "in_maf_splice_site": True},
         {"Donor_ID": OTHER, **CALL, "boundary_distance": 2, "in_maf_splice_site": True}]
    ).to_parquet(t2 / "splicing.parquet")  # fmt: skip
    # 12 tumor aliquots of one histology; DO1's aliquot is a1 with the largest value
    aliquots = [f"a{i}" for i in range(1, 13)]
    values = [9.0] + [float(i) for i in range(1, 12)]
    raw = data / "raw" / "pcawg" / "transcriptome"
    _gz(
        data / "raw" / rna.PSI,
        "gene_id\t" + "\t".join(aliquots) + "\nENSG01.3\t" + "\t".join(map(str, values)) + "\n",
    )
    meta = "aliquot_id\tis_tumour\ticgc_donor_id\thistology_abbreviation\n" + "".join(
        f"{a}\tyes\t{DONOR if a == 'a1' else f'DX{a}'}\tPanc-AdenoCA\n" for a in aliquots
    )
    _gz(data / "raw" / rna.RNA_METADATA, meta)
    _gz(data / "raw" / rna.ALIQUOT_INCLUDE, "".join(f"{a}\n" for a in aliquots))
    assert raw.is_dir()
    monkeypatch.setattr(rna.gencode, "load_annotation", lambda _ctx: _Annotation())
    monkeypatch.setattr(rna.gencode, "data_version", lambda _ctx: "gencode-test")
    for f in (rna._t2, rna._psi_genes, rna._psi_header, rna._tumor_aliquots):
        f.cache_clear()
    return ToolContext(data_dir=data, cache_path=tmp_path / "cache.sqlite", runs_dir=None)


def test_expression_and_splicing(ctx: ToolContext) -> None:
    result = rna.measured_rna(ctx, DONOR, SPLICE)
    o: dict[str, Any] = result.outputs
    assert result.status == "found"
    (e,) = o["expression"]
    assert (e["gene_name"], e["zscore"], e["fpkm_decile"], e["copy_number"]) == (
        "GENEA",
        -3.4,
        7,
        1.0,
    )
    (s,) = o["splicing"]
    assert s["gene_id"] == "ENSG01" and s["n_histology_values"] == 12
    assert s["psi_deviation"] == 9.0 and s["outcome"] == "not_outlier"  # p95 of 1..11, 9 = 10.45
    assert {i.evidence_type for i in result.evidence} == {"measured"}
    assert result.call.tool_version.startswith("measured_rna/1+t2:")
    assert rna.measured_rna(ctx, DONOR, SPLICE).cached


def test_ase(ctx: ToolContext) -> None:
    (a,) = rna.measured_rna(ctx, DONOR, TRUNC).outputs["ase"]
    assert (a["gene_name"], a["ase_phased"], a["padj_cc"]) == ("GENEB", 0.07, 5e-48)


def test_statuses(ctx: ToolContext) -> None:
    assert rna.measured_rna(ctx, DONOR, NOTHING).status == "not_found"
    assert rna.measured_rna(ctx, "DO404", SPLICE).status == "not_covered"  # no RNA in T2
    assert rna.measured_rna(ctx, "TCGA-AA-0000-01", SPLICE).status == "not_covered"


def test_splicing_without_an_aliquot_has_no_outcome(ctx: ToolContext) -> None:
    out = rna.measured_rna(ctx, OTHER, SPLICE).outputs  # DO9: in T2, no RNA aliquot listed
    assert out["status"] == "not_found"
    assert out["splicing"][0]["outcome"] is None
