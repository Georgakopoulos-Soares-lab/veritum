"""Batched knowledge lookups: ClinVar, CIViC, Cancer Hotspots and IntOGen for many
variants in one call, with compact results.

The knowledge agent made ~200 single lookups per 50-variant case in early multi-agent runs (60% of
the multi arm's cost). `knowledge_batch` runs the same tested lookups for each variant
(`clinvar_lookup`, `civic_lookup`, `hotspot_lookup`, `intogen_driver` once per gene; with a
`sample_id` also `selection_level`); **each underlying lookup is logged as its own ToolCall**, with
its own id, evidence items and cache entry, so the agent cites those ids exactly as before. The
batch call itself is logged too (tool `knowledge_batch`): its outputs are the compact per-variant
view with the ids, and it carries no evidence of its own. It is never cached (a cached batch would
point at the ids of another run); its lookups are.

Compact view per lookup: the tool_call_id, the status and the fields the agent needs to judge
known impact (hotspot residue, type, q-value and counts; ClinVar classification, oncogenicity,
somatic impact, review status; CIViC item counts by type and level with the top items,
oncogenic and functional items first; IntOGen driver status here and its role; the selection
level and background). Anything else is one `tool_output_page(<lookup id>, 1)` away. The
batch result goes through the run's size cap and paging like every tool result.

A lookup that fails (an error or a time-freeze refusal) is recorded in its slot as status
`error` with the message; the other lookups go on.
"""

from __future__ import annotations

import dataclasses
import datetime as dt
from collections import Counter
from collections.abc import Callable, Sequence
from functools import partial
from typing import Any

from pydantic import ConfigDict, Field

from veritum.tools.base import ToolContext, ToolError, ToolResult, run_tool
from veritum.tools.civic import civic_lookup
from veritum.tools.clinvar import clinvar_lookup
from veritum.tools.hotspots import hotspot_lookup
from veritum.tools.intogen import intogen_driver
from veritum.tools.selection import selection_level
from veritum.tools.snapshots import SnapshotError
from veritum.tools.timefreeze import FreezeError
from veritum.tools.variants import VariantQuery

TOOL = "knowledge_batch"
CODE_VERSION = "1"
MAX_VARIANTS = 50
RECOMMENDED_VARIANTS = 10  # per call: ~6k tokens with real tool_call_ids, under the 8k cap
CIVIC_TOP = 3
CLINVAR_RECORDS = 2
INTOGEN_TYPES = 6
REASON_CHARS = 160
# CIViC items shown first: the types that state a variant's effect (known impact).
CIVIC_TYPE_ORDER = ("Oncogenic", "Functional", "Predisposing", "Diagnostic", "Prognostic")
_LEVELS = {level: i for i, level in enumerate("ABCDE")}


class BatchVariant(VariantQuery):
    """A variant of the batch: a VariantQuery plus the caller's id (e.g. v3), echoed back."""

    model_config = ConfigDict(extra="forbid")

    id: str | None = Field(default=None, description="Your id for the variant (e.g. v3)")

    def query(self) -> VariantQuery:
        return VariantQuery(**self.model_dump(exclude={"id"}))


# --------------------------------------------------------------------------- compact views


def _base(result: ToolResult) -> dict[str, Any]:
    out: dict[str, Any] = {"tool_call_id": result.call.id, "status": result.status}
    reason = result.outputs.get("reason")
    if result.status in ("not_covered", "timeout") and reason:
        out["reason"] = str(reason)[:REASON_CHARS]
    return out


def compact_hotspot(result: ToolResult) -> dict[str, Any]:
    out = _base(result)
    if result.status == "found":
        o = result.outputs
        for key in (
            "residue",
            "hotspot_type",
            "qvalue",
            "residue_mutation_count",
            "query_alt_count",
            "reference_matches",
        ):
            if key in o:
                out[key] = o[key]
    return out


def compact_clinvar(result: ToolResult) -> dict[str, Any]:
    out = _base(result)
    if result.status == "found":
        records = result.outputs.get("records") or []
        out["n_records"] = len(records)
        shown = []
        for r in records[:CLINVAR_RECORDS]:
            germline = r.get("germline")
            if isinstance(germline, dict):
                germline = {
                    k: germline.get(k) for k in ("classification", "review_status", "stars")
                }
            shown.append(
                {
                    "variation_id": r.get("variation_id"),
                    "germline": germline,
                    "oncogenicity": r.get("oncogenicity"),
                    "somatic_clinical_impact": r.get("somatic_clinical_impact"),
                }
            )
        out["records"] = shown
    return out


def _civic_order(item: dict[str, Any]) -> tuple[int, int, int]:
    etype = str(item.get("evidence_type") or "")
    t = CIVIC_TYPE_ORDER.index(etype) if etype in CIVIC_TYPE_ORDER else len(CIVIC_TYPE_ORDER)
    level = _LEVELS.get(str(item.get("evidence_level") or ""), len(_LEVELS))
    eid = str(item.get("evidence_id") or "")
    return t, level, int(eid) if eid.isdigit() else 0


def compact_civic(result: ToolResult) -> dict[str, Any]:
    out = _base(result)
    if result.status == "found":
        items = [i for i in result.outputs.get("items") or [] if isinstance(i, dict)]
        out["n_items"] = len(items)
        out["by_type"] = dict(Counter(str(i.get("evidence_type")) for i in items))
        out["by_level"] = dict(sorted(Counter(str(i.get("evidence_level")) for i in items).items()))
        out["top_items"] = [
            {
                "evidence_id": f"EID{i.get('evidence_id')}",
                "level": i.get("evidence_level"),
                "type": i.get("evidence_type"),
                "direction": i.get("evidence_direction"),
                "significance": i.get("significance"),
                "disease": i.get("disease"),
                "molecular_profile": i.get("molecular_profile"),
            }
            for i in sorted(items, key=_civic_order)[:CIVIC_TOP]
        ]
    return out


def compact_intogen(result: ToolResult) -> dict[str, Any]:
    out = _base(result)
    if result.status == "found":
        o = result.outputs
        out |= {
            "is_driver_gene": o.get("is_driver"),
            "driver_in_cancer_type": o.get("driver_in_cancer_type"),
            "role": o.get("role"),
            "n_cohorts": o.get("n_cohorts"),
            "driver_cancer_types": list(o.get("driver_cancer_types") or [])[:INTOGEN_TYPES],
        }
    return out


def compact_selection(result: ToolResult) -> dict[str, Any]:
    out = _base(result)
    o = result.outputs
    if result.status == "found":
        out |= {
            "level": o.get("level"),
            "background_expected": o.get("background_expected"),
            "p": o.get("p"),
            "reason": str(o.get("reason") or "")[:REASON_CHARS],
        }
    return out


# --------------------------------------------------------------------------- the tool


def _slot(
    run: Callable[[], ToolResult], view: Callable[[ToolResult], dict[str, Any]]
) -> tuple[dict[str, Any], ToolResult | None]:
    """One lookup's compact view, or status `error` with the message (the batch goes on)."""
    try:
        result = run()
    except (ToolError, SnapshotError, FreezeError, ValueError) as exc:
        return {"status": "error", "error": str(exc)[:REASON_CHARS]}, None
    return view(result), result


def _snapshot_date(result: ToolResult | None) -> dt.date | None:
    snap = (result.outputs.get("snapshot") or {}) if result is not None else {}
    date = snap.get("date") if isinstance(snap, dict) else None
    return dt.date.fromisoformat(str(date)) if date else None


def knowledge_batch(
    ctx: ToolContext,
    variants: Sequence[BatchVariant],
    cancer_type: str | None = None,
    sample_id: str | None = None,
    as_of: dt.date | str | None = None,
) -> ToolResult:
    """Hotspot, ClinVar, CIViC and IntOGen (once per gene) for each variant, plus
    selection_level when `sample_id` is given; each lookup logged as its own ToolCall."""
    if not variants:
        raise ToolError("knowledge_batch needs at least one variant")
    if len(variants) > MAX_VARIANTS:
        raise ToolError(f"knowledge_batch takes at most {MAX_VARIANTS} variants per call")
    intogen_by_gene: dict[str, tuple[dict[str, Any], ToolResult | None]] = {}
    rows: list[dict[str, Any]] = []
    snapshots: list[dt.date] = []
    for v in variants:
        q = v.query()
        row: dict[str, Any] = {
            "id": v.id,
            "gene": q.gene,
            "protein_change": q.protein_change,
        }
        if q.gene:
            row["hotspot"], _ = _slot(
                partial(hotspot_lookup, ctx, q.gene, q.protein_change), compact_hotspot
            )
        else:
            row["hotspot"] = {"status": "error", "error": "no gene given"}
        row["clinvar"], cv = _slot(partial(clinvar_lookup, ctx, q, as_of), compact_clinvar)
        row["civic"], ci = _slot(partial(civic_lookup, ctx, q, as_of), compact_civic)
        snapshots += [d for d in (_snapshot_date(cv), _snapshot_date(ci)) if d is not None]
        if q.gene:
            if q.gene not in intogen_by_gene:
                intogen_by_gene[q.gene] = _slot(
                    partial(intogen_driver, ctx, q.gene, cancer_type), compact_intogen
                )
            row["intogen"] = intogen_by_gene[q.gene][0]
        else:
            row["intogen"] = {"status": "error", "error": "no gene given"}
        if sample_id:
            row["selection"], _ = _slot(
                partial(selection_level, ctx, sample_id, q, cancer_type), compact_selection
            )
        rows.append(row)
    if not snapshots:
        raise ToolError("knowledge_batch: no ClinVar or CIViC lookup answered")
    inputs = {
        "variants": [v.model_dump() for v in variants],
        "cancer_type": cancer_type,
        "sample_id": sample_id,
        "as_of": None if as_of is None else str(as_of),
    }

    def compute() -> dict[str, Any]:
        return {
            "status": "found",
            "n_variants": len(rows),
            "cancer_type": cancer_type,
            "sample_id": sample_id,
            "note": (
                "Each lookup is logged as its own tool call: cite its tool_call_id (not this "
                "batch's). Full output of a lookup: tool_output_page(<its tool_call_id>, 1)."
            ),
            "variants": rows,
        }

    uncached = dataclasses.replace(ctx, cache_path=None)
    version = f"{TOOL}/{CODE_VERSION}"
    return run_tool(uncached, TOOL, version, inputs, compute, snapshot_date=max(snapshots))


def lookup_ids(outputs: dict[str, Any]) -> list[str]:
    """The tool_call_ids of every lookup a batch result lists (for tests and audits)."""
    ids: list[str] = []
    for row in outputs.get("variants") or []:
        for key in ("hotspot", "clinvar", "civic", "intogen", "selection"):
            slot = row.get(key)
            if isinstance(slot, dict) and slot.get("tool_call_id"):
                ids.append(str(slot["tool_call_id"]))
    return list(dict.fromkeys(ids))
