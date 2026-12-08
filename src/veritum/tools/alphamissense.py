"""AlphaMissense precomputed scores (hg38, canonical transcripts). Evidence type: predicted."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.csv as pacsv

from veritum.ingest.lift import AM_COLUMNS
from veritum.tools.base import ToolContext, ToolResult, evidence_draft, run_tool
from veritum.tools.index import KEY, build_sorted_index, open_index
from veritum.tools.variants import CHROM_INDEX, VariantQuery

TOOL = "alphamissense_score"
CODE_VERSION = "1"
SOURCE, RAW = "alphamissense", "AlphaMissense_hg38.tsv.gz"
# AlphaMissense classes and their labels in our outputs.
CLASSES = {"likely_benign": "benign", "ambiguous": "ambiguous", "likely_pathogenic": "pathogenic"}


def index_path(ctx: ToolContext) -> Path:
    return ctx.processed(f"knowledge/alphamissense_hg38.{ctx.data_sha(SOURCE, RAW)[:12]}.parquet")


def model_version(ctx: ToolContext) -> str:
    return f"AlphaMissense (Cheng et al. 2023), hg38 file sha256:{ctx.data_sha(SOURCE, RAW)[:12]}"


def _am_tables(path: Path) -> Iterator[pa.Table]:
    reader = pacsv.open_csv(
        path,
        read_options=pacsv.ReadOptions(skip_rows=4, column_names=AM_COLUMNS, block_size=1 << 26),
        parse_options=pacsv.ParseOptions(delimiter="\t"),
        convert_options=pacsv.ConvertOptions(
            column_types={"POS": pa.int64(), "am_pathogenicity": pa.float64()},
            include_columns=[c for c in AM_COLUMNS if c != "genome"],
        ),
    )
    for batch in reader:
        table = pa.Table.from_batches([batch])
        chrom = np.array([CHROM_INDEX[c] for c in table["CHROM"].to_pylist()], dtype=np.int64)
        key = (chrom << 32) + table["POS"].to_numpy()
        yield table.append_column(KEY, pa.array(key, pa.int64()))


def build_index(ctx: ToolContext) -> tuple[Path, int]:
    out = index_path(ctx)
    out.parent.mkdir(parents=True, exist_ok=True)
    return out, build_sorted_index(_am_tables(ctx.raw(SOURCE, RAW)), out)


def lookup_rows(ctx: ToolContext, chrom: str, pos: int) -> list[dict[str, Any]]:
    """All AlphaMissense rows (any alt) at a GRCh38 position."""
    table = open_index(index_path(ctx)).lookup((CHROM_INDEX[chrom] << 32) + pos)
    rows: list[dict[str, Any]] = table.drop_columns([KEY]).to_pylist()
    return rows


def lookup_region(ctx: ToolContext, chrom: str, start: int, end: int) -> pa.Table:
    """AlphaMissense rows (all alts) at GRCh38 positions start..end."""
    base = CHROM_INDEX[chrom] << 32
    return open_index(index_path(ctx)).lookup_range(base + start, base + end).drop_columns([KEY])


def score(ctx: ToolContext, variant: VariantQuery) -> dict[str, Any]:
    """Outputs for one variant (the computation behind `alphamissense_score`)."""
    base: dict[str, Any] = {"query": variant.label()}
    if not variant.is_snv:
        return {
            **base,
            "status": "not_covered",
            "reason": "AlphaMissense scores single-nucleotide missense changes only",
            "evidence": [],
        }
    rows = lookup_rows(ctx, variant.chrom, variant.pos)
    match = [r for r in rows if r["REF"] == variant.ref and r["ALT"] == variant.alt]
    if not match:
        reason = (
            "no AlphaMissense score at this position (not a missense change on a scored "
            "canonical transcript)"
            if not rows
            else (
                f"AlphaMissense has this position with reference {rows[0]['REF']}, "
                f"not {variant.ref}"
                if all(r["REF"] != variant.ref for r in rows)
                else "this alternate allele is not a missense change on the scored transcript"
            )
        )
        return {**base, "status": "not_covered", "reason": reason, "evidence": []}
    row = match[0]
    cls = CLASSES[row["am_class"]]
    mv = model_version(ctx)
    return {
        **base,
        "status": "found",
        "score": row["am_pathogenicity"],
        "class": cls,
        "transcript_id": row["transcript_id"],
        "uniprot_id": row["uniprot_id"],
        "protein_variant": row["protein_variant"],
        "evidence": [
            evidence_draft(
                "AlphaMissense",
                f"{row['uniprot_id']}:{row['protein_variant']}",
                "predicted",
                f"AlphaMissense {row['protein_variant']} ({row['transcript_id']}): "
                f"{row['am_pathogenicity']:.3f}, {cls}",
                value=row["am_pathogenicity"],
                unit="AlphaMissense pathogenicity (0-1)",
                model_version=mv,
            )
        ],
    }


def alphamissense_score(ctx: ToolContext, variant: VariantQuery) -> ToolResult:
    version = f"{TOOL}/{CODE_VERSION}+{ctx.data_version(SOURCE, RAW)}"
    return run_tool(
        ctx,
        TOOL,
        version,
        {"variant": variant.model_dump()},
        lambda: score(ctx, variant),
        model_version=model_version(ctx),
    )
