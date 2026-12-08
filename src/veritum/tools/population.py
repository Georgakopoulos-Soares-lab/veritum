"""`gnomad_lookup`: gnomAD v4.1 exome allele frequencies of a variant (v1.1).

Reads the project's gnomAD v4.1 exome extract (`ingest/gnomad.py`; data/raw/gnomad/extracts):
SNVs with AF_grpmax ≥ 0.01% in the coding segments of the 640 cancer genes, allele-frequency
fields only (AF, AF_grpmax, grpmax, fafmax_faf95_max, AC, AN, FILTER). gnomAD v4.1 is a frozen
release (2024-04-19), older than every T1 cut-off: freezable `static`.

Statuses:
- found: the SNV is in the extract (any FILTER; the FILTER is returned);
- not_found: an SNV inside the extract's regions that is not in it — absent from gnomAD
  exomes or rarer than the extract's floor (the two cannot be told apart);
- not_covered: not a single-nucleotide change (the extract holds SNVs only), or outside the
  extract's regions.

Evidence type: known (a population database record, not a prediction or an assay of the
variant's function). A frequency is not an impact: it never sets an impact score. Under the
SOP, AF_grpmax above 1% (SBS1) / 5% (SBVS1) is evidence against oncogenicity.
"""

from __future__ import annotations

import bisect
from collections.abc import Sequence
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

from veritum.ingest import gnomad
from veritum.tools.base import ToolContext, ToolResult, evidence_draft, run_tool
from veritum.tools.knowledge_batch import BatchVariant
from veritum.tools.variants import VariantQuery

TOOL = "gnomad_lookup"
CODE_VERSION = "2"  # 2: the SOP benign thresholds in every output (dev check, 2026-11-21)
SOURCE = "gnomad"
FLOOR = 1e-4  # the extract keeps SNVs with AF_grpmax >= 0.01%
MAX_VARIANTS = 50
# The SOP's benign population-frequency thresholds on AF_grpmax (SBS1 > 1%, SBVS1 > 5%), in
# every output so that an agent quoting them cites a tool output that states them.
SOP_BENIGN_THRESHOLDS = {"SBS1": 0.01, "SBVS1": 0.05}
FIELDS = ("af", "af_grpmax", "grpmax", "fafmax_faf95_max", "ac", "an", "filter")


@dataclass(frozen=True)
class Extract:
    rows: dict[tuple[int, str, str], dict[str, Any]]
    starts: tuple[int, ...]
    reach: tuple[int, ...]  # the furthest end among the regions starting at or before each

    def covered(self, pos: int) -> bool:
        k = bisect.bisect_right(self.starts, pos) - 1
        return k >= 0 and pos <= self.reach[k]


@lru_cache(maxsize=4)
def _load(path: Path, regions: Path) -> Extract:
    rows = {}
    for r in gnomad.read_extract(path):
        rows[(int(r["pos"]), str(r["ref"]), str(r["alt"]))] = {  # type: ignore[call-overload]
            "af": r.get("AF"),
            "af_grpmax": r.get("AF_grpmax"),
            "grpmax": r.get("grpmax"),
            "fafmax_faf95_max": r.get("fafmax_faf95_max"),
            "ac": r.get("AC"),
            "an": r.get("AN"),
            "filter": r.get("filter"),
        }
    spans = []
    with regions.open(encoding="utf-8") as fh:
        header = fh.readline().rstrip("\n").split("\t")
        i, j = header.index("start"), header.index("end")
        for line in fh:
            parts = line.rstrip("\n").split("\t")
            spans.append((int(parts[i]), int(parts[j])))
    spans.sort()
    reach, far = [], 0
    for _, end in spans:
        far = max(far, end)
        reach.append(far)
    return Extract(rows, tuple(s for s, _ in spans), tuple(reach))


def extract_rel(chrom: str) -> str:
    return gnomad.extract_path(Path("data"), chrom).name


def lookup(ctx: ToolContext, variant: VariantQuery) -> dict[str, Any]:
    base: dict[str, Any] = {
        "release": gnomad.RELEASE,
        "floor_af_grpmax": FLOOR,
        "sop_af_grpmax_thresholds": dict(SOP_BENIGN_THRESHOLDS),
    }
    ref, alt = variant.ref, variant.alt
    if len(ref) != 1 or len(alt) != 1 or "-" in (ref, alt):
        return {
            **base,
            "status": "not_covered",
            "reason": "not a single-nucleotide change (the gnomAD extract holds SNVs only)",
            "evidence": [],
        }
    path = gnomad.extract_path(ctx.data_dir, variant.chrom)
    regions = path.with_name(path.name.replace(".tsv.gz", ".regions.tsv"))
    if not path.is_file() or not regions.is_file():
        return {
            **base,
            "status": "not_covered",
            "reason": f"no gnomAD extract for {variant.chrom}",
            "evidence": [],
        }
    ext = _load(path, regions)
    row = ext.rows.get((variant.pos, ref, alt))
    if row is None:
        if not ext.covered(variant.pos):
            return {
                **base,
                "status": "not_covered",
                "reason": "outside the gnomAD extract's regions (cancer-gene coding segments)",
                "evidence": [],
            }
        return {
            **base,
            "status": "not_found",
            "reason": "not in gnomAD v4.1 exomes at or above the extract's AF_grpmax floor "
            "(absent, or rarer than the floor)",
            "evidence": [],
        }
    key = f"{variant.chrom}-{variant.pos}-{ref}-{alt}"
    afg = row["af_grpmax"]
    return {
        **base,
        "status": "found",
        **row,
        "evidence": [
            evidence_draft(
                "gnomAD",
                key,
                "known",
                f"gnomAD v{gnomad.RELEASE} exomes {key}: AF_grpmax {afg} ({row['grpmax']}), "
                f"AF {row['af']}, FILTER {row['filter']}",
                value=afg,
                unit="allele frequency (AF_grpmax)",
            )
        ],
    }


def gnomad_lookup(ctx: ToolContext, variant: VariantQuery) -> ToolResult:
    """One variant's gnomAD v4.1 exome frequencies, logged and cached."""
    rel = f"extracts/{extract_rel(variant.chrom)}"
    try:
        data = ctx.data_version(SOURCE, rel)
    except Exception:  # noqa: BLE001 (no extract for this chromosome: not_covered below)
        data = "none"
    version = f"{TOOL}/{CODE_VERSION}+{data}"
    return run_tool(
        ctx, TOOL, version, {"variant": variant.model_dump()}, lambda: lookup(ctx, variant)
    )


def compact(result: ToolResult, vid: str | None) -> dict[str, Any]:
    out: dict[str, Any] = {"id": vid, "tool_call_id": result.call.id, "status": result.status}
    o = result.outputs
    if result.status == "found":
        out.update({k: o.get(k) for k in FIELDS})
        afg = o.get("af_grpmax")
        if isinstance(afg, int | float):
            out["above_sop_sbs1"] = afg > SOP_BENIGN_THRESHOLDS["SBS1"]
    elif o.get("reason"):
        out["reason"] = o["reason"]
    return out


def gnomad_batch(ctx: ToolContext, variants: Sequence[BatchVariant]) -> dict[str, Any]:
    """`gnomad_lookup` for up to 50 variants; each variant's lookup is logged as its own
    ToolCall (cite its tool_call_id). Returns the compact per-variant results."""
    if not variants:
        raise ValueError("gnomad_lookup needs at least one variant")
    if len(variants) > MAX_VARIANTS:
        raise ValueError(f"gnomad_lookup takes at most {MAX_VARIANTS} variants per call")
    return {
        "note": "Cite each variant's tool_call_id. AF_grpmax above the SOP benign thresholds "
        "(each output's sop_af_grpmax_thresholds: SBS1, SBVS1) is evidence against oncogenicity. "
        "not_found and not_covered are not evidence either way.",
        "results": [compact(gnomad_lookup(ctx, v.query()), v.id) for v in variants],
    }
