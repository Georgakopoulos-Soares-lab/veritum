"""Measured RNA of a PCAWG donor at one variant. Evidence type: measured.

`measured_rna(donor_id, variant)` serves what the PCAWG open-tier RNA measured for the same
donor at the genes the variant can touch, from the T2 tables in VERITUM's data copy
(`data/processed/t2/`, built by `veritum data build-t2`):

- **expression**: the variant is a noncoding call within 100 kb of a gene's TSS in
  `expression.parquet`; for each such gene, the donor's expression z-score in the PCAWG
  expression-outlier table (outlier |z| >= 3, or a matched non-outlier), FPKM-UQ and its decile
  (`expression_pairs.parquet`), and the gene's copy number;
- **allele-specific expression (ASE)**: the variant is a truncating call in `truncating.parquet`
  (genes with an ASE result for the donor): phased alt-allele share, haplotype counts,
  copy-number ratio and the copy-number-corrected adjusted p value;
- **splicing**: the variant is within 20 bp of a GENCODE v46 exon boundary (or a MAF
  `Splice_Site` call) in `splicing.parquet`; the gene is that of the nearest exon boundary
  (protein-coding only), and the outcome is the donor's PSI deviation for the gene in the PCAWG
  open-tier table `alternative_splicing/merge_graphs_all_events_C2.psi_dev_histo_per_gene_func`,
  compared with the 95th percentile of that gene among tumor RNA aliquots of the same histology
  on the QC include list (at least 10 values; the T2 A1 rule).

The T2 tables cover the 388 PCAWG donors with open WGS and RNA in seven histologies. Statuses:
found = at least one measurement for this variant; not_found = the donor is covered but no T2
set links this variant to a measurement; not_covered = not a PCAWG donor, or no open RNA for it
in the T2 tables. Measured values are reported as data: no direction, no label.
"""

from __future__ import annotations

import gzip
from functools import cache
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from veritum.tools import gencode
from veritum.tools.base import ToolContext, ToolResult, evidence_draft, run_tool
from veritum.tools.prefilter import table_version
from veritum.tools.variants import VariantQuery

TOOL = "measured_rna"
CODE_VERSION = "1"
T2 = "t2"
TABLES = (
    "expression.parquet",
    "expression_pairs.parquet",
    "truncating.parquet",
    "splicing.parquet",
)
RNA = "pcawg/transcriptome"
PSI = f"{RNA}/alternative_splicing/merge_graphs_all_events_C2.psi_dev_histo_per_gene_func.tsv.gz"
RNA_METADATA = f"{RNA}/metadata/rnaseq.extended.metadata.aliquot_id.V4.tsv.gz"
ALIQUOT_INCLUDE = f"{RNA}/qc/aliquot_include_list.tsv.gz"
SPLICE_PERCENTILE = 95.0
SPLICE_MIN_VALUES = 10
SOURCE = "PCAWG RNA-seq (open tier)"


def _key(frame: pd.DataFrame, donor: str, variant: VariantQuery, donor_col: str) -> pd.Series:
    return (
        (frame[donor_col] == donor)
        & (frame["chrom_38"] == variant.chrom)
        & (frame["start_38"] == variant.pos)
        & (frame["ref_38"] == variant.ref)
        & (frame["alt_38"] == variant.alt)
    )


def _num(value: Any) -> float | None:
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    return None if np.isnan(out) else out


@cache
def _t2(data_dir: Path, name: str) -> pd.DataFrame:
    return pd.read_parquet(data_dir / "processed" / T2 / name)


def t2_donors(ctx: ToolContext) -> set[str]:
    """Donors of the T2 sets (every T2 donor has calls in the splicing set)."""
    return set(_t2(ctx.data_dir, "splicing.parquet")["Donor_ID"])


def data_version(ctx: ToolContext) -> str:
    """Content hashes of the T2 tables (manifest `copied` entries; else size and mtime)."""
    parts = []
    for name in TABLES:
        local = f"{ctx.data_dir.name}/processed/{T2}/{name}"
        entry = next((e for e in ctx.manifest.copied if e.local_path == local), None)
        path = ctx.processed(f"{T2}/{name}")
        parts.append(entry.sha256[:12] if entry else table_version(path))
    return "t2:" + ".".join(parts)


# --------------------------------------------------------------------------- expression, ASE


def expression(ctx: ToolContext, donor: str, variant: VariantQuery) -> list[dict[str, Any]]:
    calls = _t2(ctx.data_dir, "expression.parquet")
    rows = calls[_key(calls, donor, variant, "Donor_ID")]
    if rows.empty:
        return []
    pairs = _t2(ctx.data_dir, "expression_pairs.parquet")
    pairs = pairs[pairs["donor_id"] == donor].set_index("gene_id")
    out = []
    for r in rows.sort_values(["gene_id"]).itertuples():
        pair = pairs.loc[r.gene_id] if r.gene_id in pairs.index else None
        if isinstance(pair, pd.DataFrame):
            pair = pair.iloc[0]
        out.append(
            {
                "gene_id": str(r.gene_id),
                "gene_name": str(r.gene_name),
                "tss_distance": int(r.tss_distance),
                "pair_type": str(r.pair_type),
                "zscore": _num(r.zscore),
                "copy_number": _num(r.copy_number),
                "fpkm_uq": None if pair is None else _num(pair["fpkm_uq"]),
                "fpkm_decile": None if pair is None else int(pair["fpkm_decile"]),
            }
        )
    return out


def ase(ctx: ToolContext, donor: str, variant: VariantQuery) -> list[dict[str, Any]]:
    calls = _t2(ctx.data_dir, "truncating.parquet")
    rows = calls[_key(calls, donor, variant, "Donor_ID")]
    return [
        {
            "gene_id": str(r.gene_id),
            "gene_name": str(r.gene_name),
            "variant_classification": str(r.Variant_Classification),
            "rna_seq_aliquot_id": str(r.rna_seq_aliquot_id),
            "ase_phased": _num(r.ase_phased),
            "ht1_count": int(r.ht1_count),
            "ht2_count": int(r.ht2_count),
            "mean_cn_ratio": _num(r.mean_cn_ratio),
            "padj_cc": _num(r.padj_cc),
        }
        for r in rows.sort_values(["gene_id"]).itertuples()
    ]


# --------------------------------------------------------------------------- splicing


@cache
def _psi_genes(data_dir: Path) -> dict[str, int]:
    """Unversioned gene ID -> row index of the PSI-deviation matrix."""
    with gzip.open(data_dir / "raw" / PSI, "rt") as fh:
        next(fh)
        return {line.split("\t", 1)[0].split(".")[0]: i for i, line in enumerate(fh)}


@cache
def _psi_header(data_dir: Path) -> list[str]:
    with gzip.open(data_dir / "raw" / PSI, "rt") as fh:
        return fh.readline().rstrip("\n").split("\t")[1:]


def _psi_row(data_dir: Path, index: int) -> np.ndarray:
    with gzip.open(data_dir / "raw" / PSI, "rt") as fh:
        next(fh)
        for i, line in enumerate(fh):
            if i == index:
                values = line.rstrip("\n").split("\t")[1:]
                return np.array(
                    [float(v) if v not in ("", "NA", "nan") else np.nan for v in values]
                )
    raise KeyError(index)


@cache
def _tumor_aliquots(data_dir: Path) -> pd.DataFrame:
    """Tumor RNA aliquots on the QC include list: aliquot_id, donor, histology."""
    meta = pd.read_csv(data_dir / "raw" / RNA_METADATA, sep="\t", dtype=str)
    include = set(pd.read_csv(data_dir / "raw" / ALIQUOT_INCLUDE, sep="\t", header=None)[0])
    meta = meta[(meta["is_tumour"] == "yes") & meta["aliquot_id"].isin(include)]
    return meta[["aliquot_id", "icgc_donor_id", "histology_abbreviation"]].sort_values(
        "aliquot_id", ignore_index=True
    )


def splicing(ctx: ToolContext, donor: str, variant: VariantQuery) -> list[dict[str, Any]]:
    calls = _t2(ctx.data_dir, "splicing.parquet")
    rows = calls[_key(calls, donor, variant, "Donor_ID")]
    if rows.empty:
        return []
    row = rows.iloc[0]
    annotation = gencode.load_annotation(ctx)
    gene_name = annotation.nearest_boundary_gene(variant.chrom, variant.pos, int(row["end_38"]))
    genes = annotation.genes
    hit = genes[(genes["gene_name"] == gene_name) & (genes["chrom"] == variant.chrom)]
    base: dict[str, Any] = {
        "gene_name": gene_name,
        "boundary_distance": int(row["boundary_distance"]),
        "in_maf_splice_site": bool(row["in_maf_splice_site"]),
    }
    if hit.empty or str(hit.iloc[0]["gene_type"]) != "protein_coding":
        return [
            base | {"outcome": None, "note": "nearest exon boundary gene is not protein-coding"}
        ]
    gene_id = str(hit.iloc[0]["gene_id"]).split(".")[0]
    base["gene_id"] = gene_id
    aliquots = _tumor_aliquots(ctx.data_dir)
    mine = aliquots[aliquots["icgc_donor_id"] == donor]
    index = _psi_genes(ctx.data_dir).get(gene_id)
    if mine.empty or index is None:
        why = "no tumor RNA aliquot on the QC list" if mine.empty else "gene not in the table"
        return [base | {"outcome": None, "note": why}]
    aliquot, histology = (
        str(mine.iloc[0]["aliquot_id"]),
        str(mine.iloc[0]["histology_abbreviation"]),
    )
    header = _psi_header(ctx.data_dir)
    values = pd.Series(_psi_row(ctx.data_dir, index), index=header)
    same = aliquots[aliquots["histology_abbreviation"] == histology]["aliquot_id"]
    cohort = values.reindex(same).dropna()
    value = _num(values.get(aliquot))
    out = base | {
        "rna_seq_aliquot_id": aliquot,
        "histology": histology,
        "psi_deviation": value,
        "n_histology_values": len(cohort),
    }
    if value is None or len(cohort) < SPLICE_MIN_VALUES:
        why = "no value for the donor" if value is None else "fewer than 10 values in histology"
        return [out | {"outcome": None, "note": why}]
    p95 = float(np.percentile(cohort.to_numpy(), SPLICE_PERCENTILE))
    return [out | {"p95_histology": p95, "outcome": "outlier" if value >= p95 else "not_outlier"}]


# --------------------------------------------------------------------------- the tool


def _evidence(found: dict[str, list[dict[str, Any]]], donor: str) -> list[dict[str, Any]]:
    items = []
    for e in found["expression"]:
        items.append(
            evidence_draft(
                "PCAWG",
                f"{donor}:{e['gene_id']}:expression",
                "measured",
                f"Measured expression of {e['gene_name']} in {donor}: z = {e['zscore']:+.2f} "
                f"({e['pair_type'].replace('_', ' ')}), copy number {e['copy_number']}",
                value=e["zscore"],
                unit="expression z-score (PCAWG expression-outlier table)",
            )
        )
    for a in found["ase"]:
        items.append(
            evidence_draft(
                "PCAWG",
                f"{donor}:{a['gene_id']}:ase",
                "measured",
                f"Measured allele-specific expression of {a['gene_name']} in {donor}: phased "
                f"share {a['ase_phased']}, adjusted p {a['padj_cc']}",
                value=a["ase_phased"],
                unit="phased allele share (ASE)",
            )
        )
    for s in found["splicing"]:
        if s.get("outcome") is None:
            continue
        items.append(
            evidence_draft(
                "PCAWG",
                f"{donor}:{s['gene_id']}:splicing",
                "measured",
                f"Measured splicing of {s['gene_name']} in {donor}: PSI deviation "
                f"{s['psi_deviation']:.3g} vs histology 95th percentile {s['p95_histology']:.3g}",
                value=s["psi_deviation"],
                unit="PSI deviation from the histotype mean (per gene)",
            )
        )
    return items


def measure(ctx: ToolContext, donor: str, variant: VariantQuery) -> dict[str, Any]:
    base: dict[str, Any] = {"donor_id": donor, "variant": variant.label()}
    if not donor.startswith("DO"):
        return base | {
            "status": "not_covered",
            "reason": "measured RNA is served for PCAWG donors (DO...) only",
            "evidence": [],
        }
    if donor not in t2_donors(ctx):
        return base | {
            "status": "not_covered",
            "reason": "no open-tier RNA for this donor in the T2 tables (388 PCAWG donors with "
            "open WGS and RNA in seven histologies)",
            "evidence": [],
        }
    found = {
        "expression": expression(ctx, donor, variant),
        "ase": ase(ctx, donor, variant),
        "splicing": splicing(ctx, donor, variant),
    }
    if not any(found.values()):
        return base | {
            "status": "not_found",
            "reason": "no T2 set links this variant to an RNA measurement of the donor "
            "(expression: noncoding call within 100 kb of a TSS; splicing: within 20 bp of an "
            "exon boundary; ASE: truncating call)",
            "evidence": [],
        }
    evidence = _evidence(found, donor)
    return (
        base
        | found
        | {"status": "found" if evidence else "not_found", "evidence": evidence}
        | (
            {}
            if evidence
            else {"reason": "the linked RNA measurements have no usable value for this donor"}
        )
    )


def measured_rna(ctx: ToolContext, donor_id: str, variant: VariantQuery) -> ToolResult:
    """What PCAWG RNA measured for this donor at the genes the variant can touch (logged and
    cached)."""
    inputs = {"donor_id": donor_id, "variant": variant.model_dump()}
    version = f"{TOOL}/{CODE_VERSION}+{data_version(ctx)}+{gencode.data_version(ctx)}"
    return run_tool(ctx, TOOL, version, inputs, lambda: measure(ctx, donor_id, variant))
