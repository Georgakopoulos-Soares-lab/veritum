"""Protein changes for lookups that need them (Cancer Hotspots, CIViC fallback).

TCGA (MC3) and MSK-CHORD carry `HGVSp_Short`. The PCAWG MAF has no protein change: for PCAWG
missense SNVs we take AlphaMissense's `protein_variant` at the same GRCh38 position and allele
(its canonical transcript); other PCAWG calls get none.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd
import pyarrow.parquet as pq

from veritum.tools import alphamissense
from veritum.tools.base import ToolContext
from veritum.tools.index import KEY
from veritum.tools.variants import CHROM_INDEX, VariantQuery

CODING = (
    "Missense_Mutation",
    "Nonsense_Mutation",
    "Nonstop_Mutation",
    "Frame_Shift_Del",
    "Frame_Shift_Ins",
    "In_Frame_Del",
    "In_Frame_Ins",
    "Splice_Site",
    "Translation_Start_Site",
    "Silent",
)
LIFTED = ("ok", "ref_mismatch")


def with_protein_change(ctx: ToolContext, variant: VariantQuery) -> VariantQuery:
    """Fill `protein_change` from AlphaMissense for a missense SNV that has none."""
    if variant.protein_change or not variant.is_snv:
        return variant
    for row in alphamissense.lookup_rows(ctx, variant.chrom, variant.pos):
        if row["REF"] == variant.ref and row["ALT"] == variant.alt:
            return variant.model_copy(update={"protein_change": row["protein_variant"]})
    return variant


def pcawg_protein_changes(ctx: ToolContext, out: Path) -> pd.DataFrame:
    """PCAWG missense SNVs with an AlphaMissense protein change; written to `out`."""
    calls = pd.read_parquet(
        ctx.processed("pcawg_mutations.parquet"),
        columns=[
            "Tumor_Sample_Barcode",
            "Hugo_Symbol",
            "chrom_38",
            "start_38",
            "ref_38",
            "alt_38",
            "liftover_status",
        ],
        filters=[
            ("Variant_Classification", "==", "Missense_Mutation"),
            ("Variant_Type", "==", "SNP"),
        ],
    )
    calls = calls[
        calls["liftover_status"].isin(LIFTED) & calls["chrom_38"].isin(CHROM_INDEX)
    ].copy()
    calls[KEY] = [
        (CHROM_INDEX[c] << 32) + int(p)
        for c, p in zip(calls["chrom_38"], calls["start_38"], strict=True)
    ]
    am_path = alphamissense.index_path(ctx)
    parts = []
    for _, group in calls.groupby("chrom_38"):
        lo, hi = int(group[KEY].min()), int(group[KEY].max())
        am = pq.read_table(
            am_path,
            columns=[KEY, "REF", "ALT", "protein_variant", "transcript_id"],
            filters=[(KEY, ">=", lo), (KEY, "<=", hi)],
        ).to_pandas()
        parts.append(
            group.merge(
                am,
                left_on=[KEY, "ref_38", "alt_38"],
                right_on=[KEY, "REF", "ALT"],
                how="inner",
            )
        )
    result = pd.concat(parts, ignore_index=True).drop(columns=["REF", "ALT", KEY])
    result = result.rename(
        columns={"protein_variant": "protein_change", "transcript_id": "am_transcript_id"}
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    result.to_parquet(out, index=False)
    return result


def coverage(ctx: ToolContext, pcawg_with_protein: int) -> list[dict[str, Any]]:
    """Coding calls per table and how many have a protein change."""
    rows = []
    for table, column in (
        ("tcga_mutations", "HGVSp_Short"),
        ("msk_chord_mutations", "HGVSp_Short"),
        ("pcawg_mutations", None),
    ):
        path = ctx.processed(f"{table}.parquet")
        names = pq.read_schema(path).names
        cols = ["Variant_Classification"] + ([column] if column and column in names else [])
        df = pd.read_parquet(path, columns=cols, filters=[("Variant_Classification", "in", CODING)])
        if column and column in names:
            values = df[column].fillna("")
            has = int((values.str.startswith("p.") & (values != "p.=")).sum())
            how = column
        else:
            has, how = pcawg_with_protein, "AlphaMissense protein_variant (missense SNVs only)"
        missense = int((df["Variant_Classification"] == "Missense_Mutation").sum())
        rows.append(
            {
                "table": table,
                "coding_calls": len(df),
                "missense_calls": missense,
                "with_protein_change": has,
                "source": how,
            }
        )
    return rows
