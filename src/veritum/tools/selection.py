"""`selection.level` of one variant in one sample (decision 4).

All from tools, thresholds from tools/selection.yaml:
- strong: a Cancer Hotspots residue (or in-frame indel) hit, or a CIViC (Oncogenic evidence,
  Supports) / ClinVar (oncogenicity Oncogenic / Likely oncogenic) assertion as of the run's
  `as_of`, or background p < strong_p in a gene IntOGen lists as a driver for this cancer type;
- moderate: p < moderate_p, or an IntOGen driver gene with this variant above the impact
  threshold: a driver for this cancer type when the type maps to IntOGen, a driver in any cancer
  type only when it does not;
- weak: p < weak_p;
  (the p-value levels apply to a variant that is one of the counted high-impact hits, or to an
  indel; an SNV below the impact threshold gets none_beyond_background from the background);
- none_beyond_background: otherwise, with `background_expected` filled;
- insufficient: no background (too few mutations for either model) and no criterion above.
The gene is the MAF symbol when GENCODE v46 has it, else the single canonical CDS at the
variant's position (`gene_basis`: symbol | position); with neither, the call is not_covered
(to_selection gives insufficient).
p is the background test of the variant's class (SNV: high-impact SNVs under model (b), else
(a); indel: the indel test). Levels under each model are reported so the two can be compared.
Impact is never changed: this module only reads it.
"""

from __future__ import annotations

import datetime as dt
from typing import Any

from veritum.schemas.evidence import Selection
from veritum.tools import gencode, reference
from veritum.tools.background import (
    AtlasRegion,
    coding_region,
    default_atlas,
    gene_table,
    impact_of,
    resolve_gene,
    selection_background,
)
from veritum.tools.base import ToolContext, ToolError, ToolResult, run_tool
from veritum.tools.civic import civic_lookup
from veritum.tools.clinvar import clinvar_lookup
from veritum.tools.context import cohort_of, settings, settings_hash
from veritum.tools.hotspots import hotspot_lookup
from veritum.tools.intogen import intogen_driver
from veritum.tools.variants import VariantQuery

TOOL = "selection_level"
CODE_VERSION = "4"
ONCOGENIC = ("oncogenic", "likely oncogenic")


def level_from(p: float | None, driver_here: bool) -> str | None:
    """Level from a background p-value alone (None if no background)."""
    if p is None:
        return None
    lv = settings()["levels"]
    if p < lv["strong_p"] and driver_here:
        return "strong"
    if p < lv["moderate_p"]:
        return "moderate"
    if p < lv["weak_p"]:
        return "weak"
    return "none_beyond_background"


ORDER = ("insufficient", "none_beyond_background", "weak", "moderate", "strong")


def combine(curated: list[str], driver_for_moderate: bool, high: bool, p_level: str | None) -> str:
    if curated:
        return "strong"
    floor = "moderate" if driver_for_moderate and high else None
    levels = [x for x in (p_level, floor) if x]
    return max(levels, key=ORDER.index) if levels else "insufficient"


def _clinvar_oncogenic(result: ToolResult) -> bool:
    if result.status != "found":
        return False
    for rec in result.outputs.get("records", []):
        onc = (rec.get("oncogenicity") or {}).get("classification") or ""
        if onc.strip().lower() in ONCOGENIC:
            return True
    return False


def _civic_oncogenic(result: ToolResult) -> bool:
    if result.status != "found":
        return False
    return any(
        i.get("evidence_type") == "Oncogenic" and i.get("evidence_direction") == "Supports"
        for i in result.outputs.get("items", [])
    )


def compute(
    ctx: ToolContext, sample_id: str, variant: VariantQuery, cancer_type: str | None, atlas: Any
) -> dict[str, Any]:
    if not variant.gene:
        raise ToolError("selection_level needs the variant's gene")
    calls: dict[str, str] = {}
    # The MAF symbol when GENCODE v46 has it; else (older HGNC names, e.g. GPR98) the single v46
    # canonical CDS at the variant's position. Cancer Hotspots keeps the MAF symbol.
    gene, gene_basis = resolve_gene(ctx, variant.gene, variant.chrom, variant.pos)
    if gene is None:
        return {
            "status": "not_covered",
            "sample_id": sample_id,
            "variant": variant.label(),
            "gene": variant.gene,
            "gene_basis": None,
            "reason": f"{variant.gene} is not a GENCODE v46 canonical protein-coding gene and the "
            "position lies in no single canonical CDS, so there is no background for it",
            "evidence": [],
        }
    bg = selection_background(ctx, sample_id, gene, atlas=atlas)
    calls["selection_background"] = bg.call.id
    hs = hotspot_lookup(ctx, variant.gene, variant.protein_change)
    calls["hotspot_lookup"] = hs.call.id
    cv = clinvar_lookup(ctx, variant)
    calls["clinvar_lookup"] = cv.call.id
    ci = civic_lookup(ctx, variant)
    calls["civic_lookup"] = ci.call.id
    region = coding_region(ctx, gene)
    ig = intogen_driver(ctx, region.gene_name, cancer_type)
    calls["intogen_driver"] = ig.call.id
    driver_any = ig.status == "found" and bool(ig.outputs.get("is_driver"))
    driver_here = driver_any and bool(ig.outputs.get("driver_in_cancer_type"))
    # Does the cancer type map to IntOGen cohorts? (IntOGen's own resolution of the type.)
    type_mapped = bool((ig.outputs.get("cancer_type") or {}).get("intogen_types"))
    driver_for_moderate = driver_here if type_mapped else driver_any
    intogen_basis = "this cancer type" if type_mapped else "any cancer type (type not in IntOGen)"
    curated = [
        name
        for name, ok in (
            ("Cancer Hotspots hotspot", hs.status == "found"),
            ("ClinVar oncogenic", _clinvar_oncogenic(cv)),
            ("CIViC oncogenic evidence", _civic_oncogenic(ci)),
        )
        if ok
    ]
    impact: dict[str, Any] | None = None
    if variant.is_snv and bg.status == "found":
        impact = impact_of(gene_table(ctx, region, "coding", atlas), variant.pos, variant.alt)
    high = bool(impact and impact["high"])
    out_bg = bg.outputs
    levels: dict[str, str | None] = {}
    expected_used: float | None = None
    model_used: str | None = None
    if bg.status == "found":
        if variant.is_snv:
            for m in ("a", "b"):
                info = out_bg[f"model_{m}"]
                levels[m] = (
                    level_from(info.get("p"), driver_here) if info.get("available") else None
                )
            model_used = out_bg["model_used"]
            p = out_bg[f"model_{model_used}"]["p"] if model_used else None
            expected_used = out_bg.get("background_expected")
        else:
            model_used = "indel" if out_bg.get("model_used") else None
            p = out_bg["indel"]["p"] if model_used else None
            expected_used = out_bg["indel"]["expected"] if model_used else None
            levels["indel"] = level_from(p, driver_here) if model_used else None
    else:
        p = None
    p_level = level_from(p, driver_here)
    below = variant.is_snv and impact is not None and not high
    if below and p_level is not None:
        # The background test counts high-impact hits; a variant below the threshold is not
        # one of them, so the gene-level excess says nothing about it.
        p_level = "none_beyond_background"
        levels = {m: (None if lv is None else "none_beyond_background") for m, lv in levels.items()}
    level = combine(curated, driver_for_moderate, high, p_level)
    if curated:
        reason = f"strong: {', '.join(curated)}"
    elif level == "insufficient":
        reason = (
            "no background (too few mutations for either model) and no hotspot, curated or "
            "IntOGen criterion"
        )
    else:
        bits = []
        if below:
            bits.append("variant below the impact threshold, so not one of the counted hits")
        observed = out_bg["observed"] if variant.is_snv else out_bg["indel"]["observed"]
        if p is not None:
            bits.append(
                f"observed {observed} vs expected {expected_used:.3g} (model {model_used}), "
                f"p {p:.2g}"
            )
        if driver_for_moderate and high:
            bits.append(f"IntOGen driver gene ({intogen_basis}) with a high-impact hit")
        reason = f"{level}: " + "; ".join(bits)
    return {
        "status": "found",
        "sample_id": sample_id,
        "variant": variant.label(),
        "gene": variant.gene,
        "gene_v46": region.gene_name,
        "gene_basis": gene_basis,
        "cancer_type": cancer_type,
        "level": level,
        "background_expected": expected_used,
        "p": p,
        "model_used": model_used,
        "levels_by_model": levels,
        "curated": curated,
        "intogen_driver": driver_any,
        "intogen_driver_in_cancer_type": driver_here,
        "intogen_basis_for_moderate": intogen_basis,
        "variant_impact": impact,
        "reason": reason[:300],
        "tool_call_ids": calls,
        "evidence": [],
    }


def selection_level(
    ctx: ToolContext,
    sample_id: str,
    variant: VariantQuery,
    cancer_type: str | None = None,
    atlas: Any = default_atlas,
) -> ToolResult:
    """Selection level of a variant in a sample, judged against its background (decision 4)."""
    cohort = cohort_of(sample_id)
    version = (
        f"{TOOL}/{CODE_VERSION}+{reference.data_version(ctx)}+{gencode.data_version(ctx)}"
        f"+settings:{settings_hash()}"
    )
    snapshot = ctx.as_of
    return run_tool(
        ctx,
        TOOL,
        version,
        {"sample_id": sample_id, "variant": variant.model_dump(), "cancer_type": cancer_type},
        lambda: compute(ctx, sample_id, variant, cancer_type, atlas),
        snapshot_date=snapshot or dt.datetime.now(dt.UTC).date(),
        extra_sources=[cohort, *(["tcga_msi"] if cohort == "tcga" else [])],
    )


def to_selection(result: ToolResult) -> Selection:
    """The schema's Selection from a selection_level result (not_covered -> insufficient)."""
    out = result.outputs
    if out["status"] != "found":
        return Selection(
            level="insufficient",
            background_expected=None,
            tool_call_id=result.call.id,
            reason=str(out["reason"])[:300],
        )
    return Selection(
        level=out["level"],
        background_expected=out["background_expected"],
        tool_call_id=result.call.id,
        reason=out["reason"],
    )


__all__ = ["AtlasRegion", "selection_level", "to_selection"]
