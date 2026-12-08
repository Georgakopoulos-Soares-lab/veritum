"""Noncoding prefilter: which of one sample's noncoding calls are worth scoring live.

Cheap annotation only (GENCODE v46 basic + IntOGen), no model. A call qualifies if it is in
at least one category; categories rank in this order:

1. splice_region: within 20 bp of an exon boundary (an exon base next to an intron);
2. promoter: -2 kb to +500 bp of a basic transcript's TSS (strand-aware);
3. utr: inside a GENCODE UTR feature;
4. driver_tss_100kb: within 100 kb of the TSS of an IntOGen driver for the cancer type.

Sort key (deterministic): best category, then number of categories (more first), then
distance to the nearest driver TSS (closer first; none last), then chromosome and position.
Only calls with liftover_status `ok` are considered. Noncoding = the MAF classes in NONCODING
(UTR, intron, flank, intergenic, RNA genes, splice site / region).
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow.dataset as ds

from veritum.tools import gencode, intogen
from veritum.tools.base import ToolContext, ToolError, ToolResult, run_tool
from veritum.tools.variants import CHROM_INDEX

TOOL = "noncoding_shortlist"
CODE_VERSION = "1"
SPLICE_WINDOW = 20
DRIVER_WINDOW = 100_000
CATEGORIES = ("splice_region", "promoter", "utr", "driver_tss_100kb")
NONCODING = (
    "3'UTR",
    "5'UTR",
    "3'Flank",
    "5'Flank",
    "Intron",
    "IGR",
    "RNA",
    "lincRNA",
    "De_novo_Start_InFrame",
    "De_novo_Start_OutOfFrame",
    "Splice_Region",
    "Splice_Site",
)
# Mutation tables a sample id can come from: (table, sample column, how ids look).
SAMPLE_TABLES = {
    "pcawg": ("pcawg_mutations", "Donor_ID"),  # DO1234
    "tcga": ("tcga_mutations", "sample_id"),  # TCGA-XX-XXXX-01
}
CALL_COLUMNS = {
    "pcawg": ["Hugo_Symbol", "Variant_Classification", "Variant_Type"],
    "tcga": ["Hugo_Symbol", "Variant_Classification", "Variant_Type"],
}
LIFT = ["chrom_38", "start_38", "end_38", "ref_38", "alt_38", "liftover_status"]


def table_for_sample(sample_id: str) -> str:
    if sample_id.startswith("DO"):
        return "pcawg"
    if sample_id.startswith("TCGA-"):
        return "tcga"
    raise ToolError(f"sample id {sample_id!r} is neither a PCAWG donor (DO...) nor TCGA (TCGA-...)")


def table_version(path: Path) -> str:
    """Fingerprint of a processed table (size and modification time)."""
    stat = path.stat()
    text = f"{path.name}:{stat.st_size}:{stat.st_mtime_ns}"
    return hashlib.sha256(text.encode()).hexdigest()[:12]


def sample_calls(ctx: ToolContext, sample_id: str) -> pd.DataFrame:
    system = table_for_sample(sample_id)
    table, column = SAMPLE_TABLES[system]
    path = ctx.processed(f"{table}.parquet")
    data = ds.dataset(path).to_table(
        filter=ds.field(column) == sample_id, columns=[*CALL_COLUMNS[system], *LIFT]
    )
    return data.to_pandas()


def noncoding(calls: pd.DataFrame) -> pd.DataFrame:
    keep = calls["Variant_Classification"].isin(NONCODING) & (calls["liftover_status"] == "ok")
    return calls[keep].reset_index(drop=True)


def driver_tss(annotation: gencode.Annotation, drivers: set[str]) -> pd.DataFrame:
    genes = annotation.genes
    return genes[genes["gene_name"].isin(drivers)][["gene_name", "chrom", "tss"]]


def annotate(
    calls: pd.DataFrame, annotation: gencode.Annotation, drivers: pd.DataFrame
) -> pd.DataFrame:
    """Add category flags, splice distance and nearest driver (within 100 kb) to calls with
    GRCh38 columns chrom_38 / start_38 / end_38."""
    out = calls.copy()
    n = len(out)
    out["splice_distance"] = pd.array([pd.NA] * n, dtype="Int64")
    for flag in CATEGORIES:
        out[flag] = False
    out["driver_gene"] = pd.Series([None] * n, dtype=object)
    out["driver_distance"] = pd.array([pd.NA] * n, dtype="Int64")
    for chrom, idx in out.groupby("chrom_38", sort=False).groups.items():
        sub = out.loc[idx]
        start = sub["start_38"].to_numpy(np.int64)
        end = sub["end_38"].to_numpy(np.int64)
        dist = annotation.boundary_distance(str(chrom), start, end)
        out.loc[idx, "splice_distance"] = np.minimum(dist, np.iinfo(np.int32).max)
        out.loc[idx, "splice_region"] = dist <= SPLICE_WINDOW
        out.loc[idx, "promoter"] = annotation.in_promoter(str(chrom), start, end)
        out.loc[idx, "utr"] = annotation.in_utr(str(chrom), start, end)
        d = drivers[drivers["chrom"] == chrom]
        if d.empty:
            continue
        tss = d["tss"].to_numpy(np.int64)
        gaps = np.abs(start[:, None] - tss[None, :])
        best = gaps.argmin(axis=1)
        best_gap = gaps[np.arange(len(start)), best]
        near = best_gap <= DRIVER_WINDOW
        out.loc[idx, "driver_tss_100kb"] = near
        names = d["gene_name"].to_numpy(object)[best]
        out.loc[idx[near], "driver_gene"] = names[near]
        out.loc[idx[near], "driver_distance"] = best_gap[near]
    return out


def rank(annotated: pd.DataFrame) -> pd.DataFrame:
    flags = annotated[list(CATEGORIES)].to_numpy(bool)
    hit = flags.any(axis=1)
    df = annotated[hit].copy()
    flags = flags[hit]
    df["best_category"] = flags.argmax(axis=1)
    df["n_categories"] = flags.sum(axis=1)
    df["_driver"] = df["driver_distance"].fillna(np.iinfo(np.int64).max).astype("int64")
    df["_chrom"] = df["chrom_38"].map(CHROM_INDEX)
    df = df.sort_values(
        ["best_category", "n_categories", "_driver", "_chrom", "start_38"],
        ascending=[True, False, True, True, True],
        kind="mergesort",
    )
    return df.drop(columns=["_driver", "_chrom"]).reset_index(drop=True)


def reason(row: Any, annotation: gencode.Annotation) -> str:
    parts = []
    chrom, start, end = str(row.chrom_38), int(row.start_38), int(row.end_38)
    if row.splice_region:
        gene = annotation.nearest_boundary_gene(chrom, start, end)
        parts.append(f"{row.splice_distance} bp from an exon boundary of {gene}")
    if row.promoter:
        genes = annotation.promoters[chrom].labels(start, end)
        parts.append(f"promoter of {', '.join(genes[:5])}")
    if row.utr:
        genes = annotation.utrs[chrom].labels(start, end)
        parts.append(f"UTR of {', '.join(genes[:5])}")
    if row.driver_tss_100kb:
        parts.append(f"{row.driver_distance} bp from the TSS of driver {row.driver_gene}")
    return "; ".join(parts)


def shortlist(
    ctx: ToolContext, sample_id: str, cancer_type: str, max_variants: int
) -> dict[str, Any]:
    annotation = gencode.load_annotation(ctx)
    calls = sample_calls(ctx, sample_id)
    base: dict[str, Any] = {"sample_id": sample_id, "cancer_type": cancer_type}
    if calls.empty:
        return {
            **base,
            "status": "not_found",
            "reason": "no calls for this sample in the mutation tables",
            "evidence": [],
        }
    nc = noncoding(calls)
    table = intogen.load(ctx)
    resolved = intogen.resolve_cancer_type(cancer_type, set(table["CANCER_TYPE"]))
    driver_names = set(table.loc[table["CANCER_TYPE"].isin(resolved.intogen_types), "SYMBOL"])
    ranked = rank(annotate(nc, annotation, driver_tss(annotation, driver_names)))
    top = ranked.head(max_variants)
    variants = [
        {
            "rank": i + 1,
            "chrom": str(r.chrom_38),
            "pos": int(r.start_38),
            "ref": str(r.ref_38),
            "alt": str(r.alt_38),
            "gene": None if pd.isna(r.Hugo_Symbol) else str(r.Hugo_Symbol),
            "variant_classification": str(r.Variant_Classification),
            "categories": [c for c in CATEGORIES if bool(getattr(r, c))],
            "reason": reason(r, annotation),
        }
        for i, r in enumerate(top.itertuples())
    ]
    counts = {c: int(ranked[c].sum()) for c in CATEGORIES}
    return {
        **base,
        "status": "found" if variants else "not_found",
        "intogen_cancer_types": resolved.intogen_types,
        "n_drivers": len(driver_names),
        "n_calls": len(calls),
        "n_noncoding_ok": len(nc),
        "n_qualifying": len(ranked),
        "category_counts": counts,
        "variants": variants,
        **({} if variants else {"reason": "no noncoding call in any prefilter category"}),
        "evidence": [],
    }


def noncoding_shortlist(
    ctx: ToolContext, sample_id: str, cancer_type: str, max_variants: int = 50
) -> ToolResult:
    """Up to `max_variants` of a sample's noncoding calls, ranked for live AlphaGenome scoring."""
    system = table_for_sample(sample_id)
    table_path = ctx.processed(f"{SAMPLE_TABLES[system][0]}.parquet")
    version = (
        f"{TOOL}/{CODE_VERSION}+{gencode.data_version(ctx)}"
        f"+{ctx.data_version(intogen.SOURCE, intogen.RAW)}+table:{table_version(table_path)}"
    )
    return run_tool(
        ctx,
        TOOL,
        version,
        {"sample_id": sample_id, "cancer_type": cancer_type, "max_variants": max_variants},
        lambda: shortlist(ctx, sample_id, cancer_type, max_variants),
        extra_sources=[system],  # the sample's cohort table (time-freeze)
    )
