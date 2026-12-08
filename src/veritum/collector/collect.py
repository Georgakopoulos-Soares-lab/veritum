"""The evidence collector: one variant in, one VariantReport (schema v1) out.

The same tools run in the same order for every variant (sections.GROUPS); code writes every
line; line IDs follow the section order, then the source record ID, so two runs give the same
IDs. `summary` and `verdicts` stay empty (the summarizer fills them) and no LLM is called.
"""

from __future__ import annotations

import dataclasses
import datetime as dt
import time
from collections import Counter
from dataclasses import dataclass, field

from veritum.collector import sections
from veritum.collector.conflicts import find_conflicts
from veritum.collector.recorder import Recorder, with_timeout
from veritum.collector.sections import Draft, Inputs
from veritum.collector.settings import timeout_s
from veritum.collector.therapy import therapy_section
from veritum.schemas.evidence import ToolCall, Variant
from veritum.schemas.report import EvidenceLine, Query, VariantReport
from veritum.tools import reference
from veritum.tools.base import ToolContext, new_run_id
from veritum.tools.variants import VariantQuery

BUILDERS = (
    sections.known_and_germline,  # known + germline
    sections.predicted,
    sections.measured,
    sections.population_section,
    sections.tumor_context_section,
    sections.literature_section,
)


@dataclass
class Collected:
    report: VariantReport
    seconds: float
    uncached: Counter[str] = field(default_factory=Counter)  # tool -> calls that computed


def report_id(inp: Inputs, v: Variant) -> str:
    """Deterministic: the VCF-style variant, cancer type, sample and as_of."""
    parts = [f"{v.chrom}-{v.pos}-{v.ref}-{v.alt}", inp.cancer_type]
    if inp.sample_id:
        parts.append(inp.sample_id)
    if inp.as_of:
        parts.append(f"asof{inp.as_of.isoformat()}")
    return "VR-" + "_".join(parts)


def _logged_calls(ctx: ToolContext, ids: set[str]) -> list[ToolCall]:
    """Calls of this run cited by lines built outside the collector (read from the run log)."""
    if not ids or ctx.run_log is None or not ctx.run_log.is_file():
        return []
    found = []
    with ctx.run_log.open(encoding="utf-8") as fh:
        for line in fh:
            if any(i in line for i in ids):
                call = ToolCall.model_validate_json(line)
                if call.id in ids:
                    found.append(call)
    return found


def _therapy(rec: Recorder, inp: Inputs) -> tuple[list[Draft], list[ToolCall]]:
    """The therapy section, with the run's calls its lines cite."""
    try:
        lines, not_covered = with_timeout(
            lambda: therapy_section(
                rec.ctx, inp.variant, inp.cancer_type, inp.sample_id, inp.as_of
            ),
            timeout_s("therapy_section"),
        )
    except Exception as exc:  # noqa: BLE001 (a failing section becomes a not-covered entry)
        rec.skip("therapy_section", "therapy", {"variant": inp.variant.model_dump()},
                 f"{type(exc).__name__}: {exc}"[:500])  # fmt: skip
        rec.not_covered[-1] = rec.not_covered[-1].model_copy(update={"reason": "error"})
        return [], []
    rec.not_covered += not_covered
    drafts = [
        Draft(
            "therapy",
            line.source,
            line.source_record_id,
            None,
            line.record_date,
            line.direction,
            line.cancer_type_match,
            line.text,
            strength=line.strength,
            quote=line.quote,
            cited_id=line.tool_call_id,
            therapies=line.therapies,
            match_level=line.match_level,
        )
        for line in lines
    ]
    known = {c.id for c in rec.calls}
    cited = {d.cited_id for d in drafts if d.cited_id} | {n.tool_call_id for n in not_covered}
    return drafts, _logged_calls(rec.ctx, cited - known)


def query_of(v: VariantQuery, protein_change: str | None = None) -> Query:
    """The query block: the variant as given (MAF-style), its gene and protein change."""
    return Query(
        chrom=v.chrom,
        pos=v.pos,
        ref=v.ref,
        alt=v.alt,
        gene=v.gene,
        protein_change=protein_change if protein_change is not None else v.protein_change,
    )


def report_variant(ctx: ToolContext, v: VariantQuery) -> Variant:
    """The report's VCF-style variant: MAF-style indels (`-`) get the reference anchor base."""
    if v.alt == "-":  # deletion: anchor is the base before the deleted bases
        anchor = reference.load_reference(ctx).fetch(v.chrom, v.pos - 1, v.pos - 1).upper()
        return Variant(chrom=v.chrom, pos=v.pos - 1, ref=anchor + v.ref, alt=anchor)
    if v.ref == "-":  # insertion: pos is the base before the inserted sequence
        anchor = reference.load_reference(ctx).fetch(v.chrom, v.pos, v.pos).upper()
        return Variant(chrom=v.chrom, pos=v.pos, ref=anchor, alt=anchor + v.alt)
    return Variant(chrom=v.chrom, pos=v.pos, ref=v.ref, alt=v.alt)


def assign_ids(drafts: list[Draft]) -> list[tuple[str, Draft]]:
    """Line IDs in the fixed order: section order, then source record ID (then source, text)."""
    ordered = sorted(drafts, key=Draft.sort_key)
    width = max(2, len(str(len(ordered))))
    return [(f"L{i:0{width}d}", d) for i, d in enumerate(ordered, 1)]


def to_line(line_id: str, d: Draft) -> EvidenceLine:
    return EvidenceLine(
        line_id=line_id,
        section=d.section,
        source=d.source,
        source_record_id=d.source_record_id,
        tool_call_id=d.tool_call_id,
        quote=d.quote,
        record_date=d.record_date,
        direction=d.direction,
        strength=d.strength,
        cancer_type_match=d.cancer_type_match,
        text=d.text,
        therapies=d.therapies,
        match_level=d.match_level,
    )


def collect(
    variant: VariantQuery,
    cancer_type: str,
    sample_id: str | None = None,
    as_of: dt.date | None = None,
    ctx: ToolContext | None = None,
    query: Query | None = None,
    hgvsc: str | None = None,
) -> Collected:
    """All evidence for one variant, as a validated VariantReport. `query` is the input as
    given (default: built from `variant`, whose protein change is normalized); `hgvsc` is the
    MAF's cDNA change when known (used by the literature section)."""
    started = time.monotonic()
    base = ctx or ToolContext()
    ctx = dataclasses.replace(base, as_of=as_of, run_id=base.run_id if ctx else new_run_id())
    inp = Inputs(variant, cancer_type.upper(), sample_id, as_of, hgvsc)
    rec = Recorder(ctx)
    drafts: list[Draft] = []
    for build in BUILDERS:
        drafts += build(rec, inp)
    therapy, therapy_calls = _therapy(rec, inp)
    drafts += therapy
    numbered = assign_ids(drafts)
    vcf = report_variant(ctx, variant)
    calls = list({c.id: c for c in [*rec.calls, *therapy_calls]}.values())
    report = VariantReport(
        report_id=report_id(inp, vcf),
        query=query or query_of(variant),
        variant=vcf,
        sample_id=sample_id,
        cancer_type=inp.cancer_type,
        as_of=as_of,
        lines=[to_line(lid, d) for lid, d in numbered],
        not_covered=rec.not_covered,
        conflicts=find_conflicts(numbered),
        tool_calls=calls,
        models=[],
        created_at=dt.datetime.now(dt.UTC),
    )
    return Collected(report, time.monotonic() - started, Counter(rec.uncached))
