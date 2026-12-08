"""Therapy section of the evidence collector.

`therapy_section` writes therapy evidence lines and not-covered entries for one variant:

- CIViC: every accepted Predictive item of the pinned release that `civic_lookup` matches (the
  exact variant, or a CIViC variant for its residue, exon or mutation type, and every
  molecular profile containing one), with its `match_level`. Significance -> direction:
  Sensitivity/Response -> `sensitivity`; Resistance and Reduced Sensitivity -> `resistance`,
  when the item Supports it. Items that Do Not Support, Adverse Response items and complex
  profiles that need another alteration too ("A AND B") are shown with direction
  `not_assessed` and say why.
- FDA labels: every oncology label indication `fda_label_lookup` matches: `sensitivity` for an
  indication covering the variant, `not_indicated` for a wild-type requirement or a limitation.

Every line carries `therapies` (normalized names, combinations as one sorted " + " entry;
`tools.drugs`) and `cancer_type_match` (`collector.disease_map`). Texts are written by
`collector.templates`. No LLM is called. The collector renumbers the lines (docs/collector.md).
"""

from __future__ import annotations

import datetime as dt
from typing import Any

from veritum.collector import disease_map, templates
from veritum.collector.recorder import Recorder
from veritum.collector.sections import record_date
from veritum.schemas.report import Direction, EvidenceLine, MatchLevel, NotCovered
from veritum.tools import civic, drugs, fda_labels
from veritum.tools.base import ToolContext
from veritum.tools.variants import VariantQuery

CIVIC_SOURCE = "CIViC"
FDA_SOURCE = fda_labels.SOURCE_NAME


def civic_direction(item: dict[str, Any]) -> tuple[Direction, str | None]:
    """Direction of a Predictive item, and the note that explains a `not_assessed`."""
    significance = str(item.get("significance") or "")
    supports = item.get("evidence_direction") == "Supports"
    profile = str(item.get("molecular_profile") or "")
    if " AND " in profile:
        return "not_assessed", (
            "complex molecular profile: applies only together with the other alterations named"
        )
    if not supports:
        return "not_assessed", "the item does not support this significance"
    if significance == "Sensitivity/Response":
        return "sensitivity", None
    if significance in ("Resistance", "Reduced Sensitivity"):
        return "resistance", None
    return "not_assessed", f"significance {significance or 'not given'} is not drug response"


def _civic_lines(
    rec: Recorder, variant: VariantQuery, cancer_type: str
) -> list[tuple[str, str, Any, dt.date, Direction, Any, str, list[str], MatchLevel]]:
    res = rec.run(
        "civic_lookup",
        CIVIC_SOURCE,
        {"variant": variant.model_dump(), "cancer_type": cancer_type},
        lambda: civic.civic_lookup(rec.ctx, variant),
    )
    if res is None:
        return []
    if res.status != "found":
        rec.status("CIViC (therapy items)", res)
        return []
    snap = res.outputs.get("snapshot") or {}
    items = [
        i
        for i in res.outputs.get("items") or []
        if isinstance(i, dict) and i.get("evidence_type") == "Predictive"
    ]
    if not items:
        rec.mark("CIViC (therapy items)", res.call, "not_found")
        return []
    out = []
    for item in items:
        direction, note = civic_direction(item)
        therapies = drugs.civic_therapies(
            item.get("therapies") or [], item.get("therapy_interaction_type")
        )
        level: MatchLevel = item.get("match_level") or "exact"
        match = disease_map.match_disease_name(item.get("disease"), cancer_type)
        if match == "other" and disease_map.doid_of_name(item.get("disease")) is None:
            unmapped = "disease not in the disease map (kept as other)"
            note = f"{note}; {unmapped}" if note else unmapped
        out.append(
            (
                CIVIC_SOURCE,
                f"EID{item.get('evidence_id')}",
                res.call,
                record_date(res.call),
                direction,
                match,
                templates.civic_therapy(item, snap, therapies, note),
                therapies,
                level,
            )
        )
    return out


def _fda_lines(
    rec: Recorder, variant: VariantQuery, cancer_type: str
) -> list[tuple[str, str, Any, dt.date, Direction, Any, str, list[str], MatchLevel]]:
    gene, change = variant.gene, variant.protein_change
    res = rec.run(
        fda_labels.TOOL,
        FDA_SOURCE,
        {"gene": gene, "protein_change": change, "cancer_type": cancer_type},
        lambda: fda_labels.fda_label_lookup(rec.ctx, gene, change, cancer_type),
    )
    if res is None or not rec.status(FDA_SOURCE, res):
        return []
    late = bool(res.call.released_after_cutoff)
    out = []
    for m in res.outputs.get("matches") or []:
        direction: Direction = "sensitivity" if m["direction"] == "sensitivity" else "not_indicated"
        out.append(
            (
                FDA_SOURCE,
                f"{m['set_id']}:v{m['version']}",
                res.call,
                dt.date.fromisoformat(m["effective_date"]),
                direction,
                m["cancer_type_match"],
                templates.fda_label(m, late),
                list(m["therapies"]),
                m["match_level"],
            )
        )
    return out


def therapy_section(
    ctx: ToolContext,
    variant: VariantQuery,
    cancer_type: str,
    sample_id: str | None = None,
    as_of: dt.date | None = None,
) -> tuple[list[EvidenceLine], list[NotCovered]]:
    """Therapy lines (CIViC Predictive items, FDA label indications) and not-covered entries
    for one variant. `sample_id` is not used (therapy evidence is about the variant and the
    cancer type); `as_of` is applied through `ctx` (the collector sets ctx.as_of)."""
    del sample_id, as_of  # kept for the collector's interface
    rec = Recorder(ctx)
    ct = cancer_type.upper()
    rows = _civic_lines(rec, variant, ct) + _fda_lines(rec, variant, ct)
    lines = [
        EvidenceLine(
            line_id=f"L{k:02d}",
            section="therapy",
            source=source,
            source_record_id=record_id,
            tool_call_id=call.id,
            record_date=date,
            direction=direction,
            cancer_type_match=match,
            text=text,
            therapies=therapies or None,
            match_level=level,
        )
        for k, (source, record_id, call, date, direction, match, text, therapies, level) in (
            enumerate(rows, 1)
        )
    ]
    return lines, rec.not_covered
