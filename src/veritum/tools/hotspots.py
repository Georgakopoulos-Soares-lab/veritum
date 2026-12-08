"""Cancer Hotspots v2 (single-residue and in-frame indel hotspots). Evidence type: known.

Read from the published `hotspots_v2.xls` (every row there is a retained hotspot, q < 0.1).
The sheet's `inOncokb` column is never read (OncoKB is not an allowed source).
"""

from __future__ import annotations

import re
import warnings
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

import pandas as pd

from veritum.tools.base import ToolContext, ToolResult, evidence_draft, run_tool
from veritum.tools.variants import normalise_protein_change, parse_missense

TOOL = "hotspot_lookup"
CODE_VERSION = "1"
SOURCE, RAW = "cancer_hotspots", "hotspots_v2.xls"
SNV_COLUMNS = [
    "Hugo_Symbol",
    "Amino_Acid_Position",
    "Reference_Amino_Acid",
    "Variant_Amino_Acid",
    "Mutation_Count",
    "qvalue",
    "Total_Samples",
]
INDEL_COLUMNS = [
    "Hugo_Symbol",
    "Amino_Acid_Position",
    "Variant_Amino_Acid",
    "Mutation_Count",
    "qvalue",
]
INDEL = re.compile(r"^[A-Z*](\d+)(?:_[A-Z*](\d+))?(del|ins|dup|delins)[A-Z*]*$")


@dataclass(frozen=True)
class Hotspots:
    snv: pd.DataFrame
    indel: pd.DataFrame


@lru_cache(maxsize=2)
def _load(path: Path) -> Hotspots:
    with warnings.catch_warnings():  # pandas prefers calamine; xlrd is our approved reader
        warnings.simplefilter("ignore")
        snv = pd.read_excel(path, sheet_name="SNV-hotspots", dtype=str, engine="xlrd")
        indel = pd.read_excel(path, sheet_name="INDEL-hotspots", dtype=str, engine="xlrd")
    snv = snv[SNV_COLUMNS]
    indel = indel[INDEL_COLUMNS].copy()
    span = indel["Amino_Acid_Position"].str.split("-", expand=True)
    indel["start"] = span[0].astype(int)
    indel["end"] = (span[1] if span.shape[1] > 1 else span[0]).fillna(span[0]).astype(int)
    return Hotspots(snv, indel)


def load(ctx: ToolContext) -> Hotspots:
    return _load(ctx.raw(SOURCE, RAW))


def _counts(cell: str) -> dict[str, int]:
    """`E:833` or `K546del:5|...` -> {allele: count}."""
    out: dict[str, int] = {}
    for part in str(cell).split("|"):
        allele, _, count = part.rpartition(":")
        if allele:
            out[allele] = int(count)
    return out


def lookup(ctx: ToolContext, gene: str, protein_change: str | None) -> dict[str, Any]:
    """Outputs for one gene + protein change (the computation behind `hotspot_lookup`)."""
    change = normalise_protein_change(protein_change)
    base: dict[str, Any] = {"gene": gene, "protein_change": change}
    hs = load(ctx)
    missense = parse_missense(change)
    if missense is not None and missense[0] != missense[2]:
        ref_aa, pos, alt_aa = missense
        rows = hs.snv[(hs.snv["Hugo_Symbol"] == gene) & (hs.snv["Amino_Acid_Position"] == str(pos))]
        if rows.empty:
            return {
                **base,
                "status": "not_found",
                "reason": f"{gene} residue {pos} is not among the Cancer Hotspots v2 hotspots",
                "evidence": [],
            }
        first = rows.iloc[0]
        ref_seen = str(first["Reference_Amino_Acid"]).split(":")[0]
        alts: dict[str, int] = {}
        for cell in rows["Variant_Amino_Acid"]:
            alts.update(_counts(cell))
        residue = f"{ref_seen}{pos}"
        result = {
            **base,
            "status": "found",
            "hotspot_type": "single residue",
            "residue": residue,
            "reference_matches": ref_seen == ref_aa,
            "qvalue": float(rows["qvalue"].astype(float).min()),
            "residue_mutation_count": int(first["Mutation_Count"]),
            "cohort_samples": int(first["Total_Samples"]),
            "alt_alleles": alts,
            "query_alt_count": alts.get(alt_aa, 0),
        }
        description = (
            f"Cancer Hotspots v2: {gene} {residue} is a hotspot (q = {result['qvalue']:.2g}, "
            f"{result['residue_mutation_count']} mutations; {alt_aa}: {result['query_alt_count']})"
        )
        result["evidence"] = [
            evidence_draft(
                "CancerHotspots", f"{gene}:{residue}", "known", description, value=result["qvalue"]
            )
        ]
        return result
    indel = INDEL.match(change or "")
    if indel is not None:
        start = int(indel.group(1))
        end = int(indel.group(2) or start)
        rows = hs.indel[
            (hs.indel["Hugo_Symbol"] == gene)
            & (hs.indel["start"] <= end)
            & (hs.indel["end"] >= start)
        ]
        if rows.empty:
            return {
                **base,
                "status": "not_found",
                "reason": (
                    f"no Cancer Hotspots v2 in-frame indel hotspot overlaps {gene} {start}-{end}"
                ),
                "evidence": [],
            }
        spots = [
            {
                "residues": r["Amino_Acid_Position"],
                "qvalue": float(r["qvalue"]),
                "mutation_count": int(r["Mutation_Count"]),
                "variants": _counts(r["Variant_Amino_Acid"]),
            }
            for r in rows.to_dict("records")
        ]
        evidence = [
            evidence_draft(
                "CancerHotspots",
                f"{gene}:{s['residues']}",
                "known",
                f"Cancer Hotspots v2: in-frame indel hotspot {gene} {s['residues']} "
                f"(q = {s['qvalue']:.2g}, {s['mutation_count']} mutations)",
                value=s["qvalue"],
            )
            for s in spots
        ]
        return {
            **base,
            "status": "found",
            "hotspot_type": "in-frame indel",
            "indel_hotspots": spots,
            "evidence": evidence,
        }
    return {
        **base,
        "status": "not_covered",
        "reason": "Cancer Hotspots v2 covers amino-acid substitutions and in-frame indels only"
        if change
        else "no protein change given",
        "evidence": [],
    }


def hotspot_lookup(ctx: ToolContext, gene: str, protein_change: str | None) -> ToolResult:
    version = f"{TOOL}/{CODE_VERSION}+{ctx.data_version(SOURCE, RAW)}"
    inputs = {"gene": gene, "protein_change": protein_change}
    return run_tool(ctx, TOOL, version, inputs, lambda: lookup(ctx, gene, protein_change))
