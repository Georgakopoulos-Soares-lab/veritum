"""Post hoc, exploratory: arm 9, "agent selects, code writes".

1. Selection (LLM agent): arm 2's model, settings, tool server and tools, turn cap and size cap
   with paging (`tools_agent.arm2_server`, `api_loop`), with the selector prompt
   (`selector_prompts`): the agent returns records as (tool_call_id, source, source_record_id).
2. Writing (code): each selected record is rendered by the collector's own section builders
   (`collector.sections`, `collector.therapy`), unchanged, run on a `ReplayRecorder` that answers
   each tool request with the agent's logged call instead of running the tool. So the lines have
   arm 4's form (section, source record ID, cited tool call, cancer-type match, match level) and
   arm 4's IDs, ordering and conflict rules (`collect.assign_ids`, `conflicts.find_conflicts`).
   A selection is dropped, and counted, when its call is not logged, its tool has no collector
   renderer, or its record is not in the cited call's output. A selected record that the
   renderer cannot write from the agent's calls (for example a prediction without the agent's
   score_calibration call, or literature without the LitVar2 -> passages -> verify chain the
   collector's literature renderer reads) is a renderer gap, counted by source, never patched.
3. Summary and checks: the frozen summary pipeline (`system_arms.run_summary_arm`): arm 9 with the
   verifier (as arm 5) and arm 9a, the first summary without it (as arm 3, from arm 9's cached
   summarizer answer). 9a is saved as arm number 10 (`ARM_FIRST`).

Nothing here changes arms 1-8, the collector, the summary pipeline or the scorer.
"""

from __future__ import annotations

import dataclasses
import json
import re
import time
from collections import Counter
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from veritum import paths
from veritum.arms import api_loop as L
from veritum.arms import selector_prompts as SP
from veritum.arms.inputs import ArmVariant
from veritum.arms.notools import query_block, variant_query
from veritum.arms.output import fenced_json
from veritum.arms.schema import ArmResult, UsageRow
from veritum.arms.tools_agent import arm2_server, logged_calls, tool_run_id, turn_usage
from veritum.collector import sections, therapy
from veritum.collector.collect import assign_ids, query_of, report_id, report_variant, to_line
from veritum.collector.conflicts import find_conflicts
from veritum.collector.recorder import Recorder
from veritum.collector.sections import Draft, Inputs
from veritum.collector.settings import collector
from veritum.schemas.evidence import EvidenceItem, ToolCall
from veritum.schemas.report import VariantReport
from veritum.scoring.records import keys_in_text, line_keys
from veritum.tools.base import ToolContext, ToolResult
from veritum.tools.knowledge_batch import lookup_ids

ARM = 9
ARM_FIRST = 10  # arm 9a: the first summary, before the verifier (as arm 3 to arm 5)
ARM_LABELS = {ARM: "9", ARM_FIRST: "9a"}
STEP = "s14-arm9"

Builder = Callable[[Recorder, Inputs], list[Draft]]


# --------------------------------------------------------------------------- selections


@dataclass(frozen=True)
class Selection:
    tool_call_id: str
    source: str
    source_record_id: str


def parse_selections(data: Mapping[str, Any] | None) -> tuple[list[Selection], int]:
    """The agent's records (duplicates removed, order kept) and the count of malformed items."""
    items = (data or {}).get("records")
    if not isinstance(items, list):
        return [], 0
    out: dict[Selection, None] = {}
    bad = 0
    for item in items:
        if not isinstance(item, Mapping):
            bad += 1
            continue
        tc, src, rid = (str(item.get(k) or "").strip() for k in SP.SELECTION_KEYS)
        if not tc or not src:
            bad += 1
            continue
        out[Selection(tc, src, rid)] = None
    return list(out), bad


# --------------------------------------------------------------------------- replay recorder


def tool_result(call: ToolCall) -> ToolResult:
    """The ToolResult a tool returns, rebuilt from its logged call (as `run_tool` builds it)."""
    evidence = [EvidenceItem(**d, tool_call_id=call.id) for d in call.outputs.get("evidence") or []]
    return ToolResult(call, evidence)


Server = Callable[[str, dict[str, Any]], ToolCall | None]


@dataclass
class ReplayRecorder(Recorder):
    """The collector's Recorder, answering each tool request with one of the agent's logged
    calls (`serve`) instead of running the tool; a request it cannot answer returns None (the
    builders' "no answer" path) and is listed in `missing`. Nothing is logged."""

    serve: Server = field(default=lambda tool, inputs: None)
    missing: list[tuple[str, dict[str, Any]]] = field(default_factory=list)
    used: list[str] = field(default_factory=list)

    def run(
        self, tool: str, source: str, inputs: dict[str, Any], fn: Callable[[], ToolResult]
    ) -> ToolResult | None:
        del source, fn
        call = self.serve(tool, inputs)
        if call is None:
            self.missing.append((tool, inputs))
            return None
        self.used.append(call.id)
        self.calls.append(call)
        return tool_result(call)

    def skip(self, tool: str, source: str, inputs: dict[str, Any], reason: str) -> None:
        del tool, source, inputs, reason  # a not-covered note: arm 9 has no not-covered list


# --------------------------------------------------------------------------- renderers


def _therapy_drafts(rows: Iterable[tuple[Any, ...]]) -> list[Draft]:
    """Therapy rows as the collector turns them into drafts (`collect._therapy`, through the
    EvidenceLine of `therapy.therapy_section`)."""
    return [
        Draft(
            "therapy",
            source,
            record_id,
            None,
            date,
            direction,
            match,
            text,
            cited_id=call.id,
            therapies=therapies or None,
            match_level=level,
        )
        for source, record_id, call, date, direction, match, text, therapies, level in rows
    ]


def therapy_civic(rec: Recorder, inp: Inputs) -> list[Draft]:
    return _therapy_drafts(therapy._civic_lines(rec, inp.variant, inp.cancer_type))


def therapy_fda(rec: Recorder, inp: Inputs) -> list[Draft]:
    return _therapy_drafts(therapy._fda_lines(rec, inp.variant, inp.cancer_type))


# The collector's builders that read each tool (a CIViC call feeds known and therapy lines).
RENDERERS: dict[str, tuple[Builder, ...]] = {
    "hotspot_lookup": (sections.known_and_germline,),
    "clinvar_lookup": (sections.known_and_germline,),
    "intogen_driver": (sections.known_and_germline,),
    "civic_lookup": (sections.known_and_germline, therapy_civic),
    "alphamissense_score": (sections.predicted,),
    "avi_score": (sections.predicted,),
    "alphagenome_score": (sections.predicted,),
    "mavedb_lookup": (sections.measured,),
    "gnomad_lookup": (sections.population_section,),
    "tumour_context": (sections.tumor_context_section,),
    "selection_level": (sections.tumor_context_section,),
    "fda_label_lookup": (therapy_fda,),
}
LITERATURE_TOOLS = frozenset({"litvar_lookup", "extract_passages", "verify_citation"})
# Tools whose found output is one record (any selection on the call means that record).
SINGLE_RECORD = frozenset(
    {
        "intogen_driver",
        "alphamissense_score",
        "avi_score",
        "gnomad_lookup",
        "tumour_context",
        "selection_level",
    }
)
BATCH_TOOLS = frozenset({"knowledge_batch"})
SCORE_TOOL = {
    "alphamissense": ("alphamissense_score", "score"),
    "avi": ("avi_score", "avi_percentile"),
}
_SOURCE_TOOL = (
    ("hotspot", "hotspot_lookup"),
    ("clinvar", "clinvar_lookup"),
    ("civic", "civic_lookup"),
    ("intogen", "intogen_driver"),
    ("selection", "selection_level"),
)


def call_keys(call: ToolCall) -> set[str]:
    """Record keys in a call's outputs (as `analysis.team.call_keys`), plus each CIViC item's
    evidence ID, ClinVar variation ID and Hotspots residue (given as bare fields)."""
    keys = keys_in_text(json.dumps(call.outputs, ensure_ascii=False, default=str))
    o = call.outputs
    if call.tool == "hotspot_lookup" and o.get("gene") and o.get("residue"):
        keys |= line_keys("hotspot", f"{o['gene']}:{o['residue']}")
    if call.tool == "clinvar_lookup":
        keys |= {
            f"clinvar:{int(r['variation_id'])}"
            for r in o.get("records") or []
            if isinstance(r, Mapping) and str(r.get("variation_id") or "").isdigit()
        }
    if call.tool == "civic_lookup":
        keys |= {
            f"civic:EID{i.get('evidence_id')}"
            for i in call.outputs.get("items") or []
            if isinstance(i, Mapping) and str(i.get("evidence_id") or "").isdigit()
        }
    for item in call.outputs.get("evidence") or []:
        if isinstance(item, Mapping):
            keys |= line_keys(
                str(item.get("source") or ""),
                str(item.get("source_record_id") or ""),
                text=str(item.get("description") or ""),
            )
    return keys


def selection_keys(sel: Selection) -> set[str]:
    return line_keys(sel.source, sel.source_record_id) - {"gnomad:found"}


def record_in_call(sel: Selection, call: ToolCall) -> bool:
    """Whether the selected record is in the call's output."""
    if call.outputs.get("status") != "found":
        return False
    if call.tool in SINGLE_RECORD:
        return True
    if call.tool in LITERATURE_TOOLS:
        # The PMID in the call's output, or the document the call was made on.
        text = json.dumps([call.outputs, call.inputs], default=str)
        pmid = pmid_of(sel.source_record_id)
        return pmid is not None and pmid in {pmid_of(k) for k in keys_in_text(text)}
    if selection_keys(sel) & call_keys(call):
        return True
    rid = sel.source_record_id.strip().lower()
    return len(rid) >= 4 and rid in json.dumps(call.outputs, default=str).lower()


_PMID = re.compile(r"(?i)\bPMID[:\s]*(\d+)|^(\d+)$|\b(PMC\d+)\b")


def pmid_of(text: str) -> str | None:
    """`PMID:<n>` (or `PMC<n>`) from a record ID, a key or a bare number."""
    m = _PMID.search(str(text).strip())
    if not m:
        return None
    if m.group(1) or m.group(2):
        return f"PMID:{m.group(1) or m.group(2)}"
    return str(m.group(3)).upper()


def draft_matches(d: Draft, sel: Selection, single: bool) -> bool:
    """Whether a rendered draft is the selected record."""
    if single:
        return True
    if line_keys(d.source, d.source_record_id, section=d.section) & selection_keys(sel):
        return True
    a, b = d.source_record_id.strip().lower(), sel.source_record_id.strip().lower()
    return bool(b) and (a == b or a.endswith(":" + b))


# --------------------------------------------------------------------------- resolving


@dataclass
class Rendered:
    """The lines code wrote from one variant's selections, and what happened to each."""

    drafts: list[Draft] = field(default_factory=list)
    dropped: list[dict[str, str]] = field(default_factory=list)  # selection + reason
    gaps: list[dict[str, str]] = field(default_factory=list)  # selection + source + reason
    rendered: list[dict[str, Any]] = field(default_factory=list)  # selection + lines
    resolved: Counter[str] = field(default_factory=Counter)


def _sel(sel: Selection) -> dict[str, str]:
    return dataclasses.asdict(sel)


def _family(source: str) -> str:
    """A selection's source family for reporting (lower case, first word)."""
    s = source.lower()
    for key in (
        "hotspot",
        "clinvar",
        "civic",
        "intogen",
        "alphamissense",
        "avi",
        "alphagenome",
        "mavedb",
        "gnomad",
        "fda",
        "context",
        "selection",
    ):
        if key in s:
            return {"context": "tumor context"}.get(key, key)
    if any(w in s for w in ("pubmed", "literature", "pmc", "pmid", "europe")):
        return "literature"
    return s.split()[0] if s.split() else "?"


def calibration_for(calls: Sequence[ToolCall], inputs: Mapping[str, Any]) -> ToolCall | None:
    """The agent's score_calibration call for the collector's request (same model and score)."""
    for c in calls:
        if c.tool != "score_calibration":
            continue
        ci = c.inputs
        try:
            same = (
                ci.get("model") == inputs.get("model")
                and abs(
                    float(ci.get("score")) - float(inputs.get("score"))  # type: ignore[arg-type]
                )
                < 1e-9
            )
        except (TypeError, ValueError):
            same = False
        if same:
            return c
    return None


def score_call_for(calls: Sequence[ToolCall], cal: ToolCall) -> ToolCall | None:
    """The agent's score call that a score_calibration call calibrates."""
    tool, key = SCORE_TOOL.get(str(cal.inputs.get("model")), ("", ""))
    for c in calls:
        if c.tool == tool and c.outputs.get(key) is not None:
            try:
                if abs(float(c.outputs[key]) - float(cal.inputs.get("score"))) < 1e-9:  # type: ignore[arg-type]
                    return c
            except (TypeError, ValueError):
                continue
    return None


def batch_lookup(sel: Selection, batch: ToolCall, by_id: Mapping[str, ToolCall]) -> ToolCall | None:
    """The batch's own lookup that holds the selected record (its tool chosen by the source)."""
    want = next((t for k, t in _SOURCE_TOOL if k in sel.source.lower()), None)
    for lid in lookup_ids(batch.outputs):
        call = by_id.get(lid)
        if call is not None and (want is None or call.tool == want) and record_in_call(sel, call):
            return call
    return None


def resolve(
    sel: Selection, by_id: Mapping[str, ToolCall], calls: Sequence[ToolCall], out: Rendered
) -> ToolCall | None:
    """The call whose record the renderer reads, or None (the selection is dropped)."""
    call = by_id.get(sel.tool_call_id)
    if call is None:
        out.dropped.append({**_sel(sel), "reason": "tool call not logged"})
        return None
    if call.tool in BATCH_TOOLS:
        found = batch_lookup(sel, call, by_id)
        if found is None:
            out.dropped.append({**_sel(sel), "reason": "record not in the batch's lookups"})
            return None
        out.resolved["from batch"] += 1
        call = found
    if call.tool == "score_calibration":
        score = score_call_for(calls, call)
        if score is None:
            out.dropped.append({**_sel(sel), "reason": "no score call for the calibration"})
            return None
        out.resolved["from calibration"] += 1
        call = score
    if call.tool not in RENDERERS and call.tool not in LITERATURE_TOOLS:
        out.gaps.append(
            {
                **_sel(sel),
                "tool": call.tool,
                "family": _family(sel.source),
                "reason": f"no renderer: {call.tool}",
            }
        )
        return None
    if call.outputs.get("status") != "found":
        out.dropped.append(
            {**_sel(sel), "tool": call.tool, "reason": "the cited call found nothing"}
        )
        return None
    if not record_in_call(sel, call):
        out.dropped.append(
            {**_sel(sel), "tool": call.tool, "reason": "record not in the cited call's output"}
        )
        return None
    return call


# --------------------------------------------------------------------------- render


def _keep(rec: ReplayRecorder, drafts: list[Draft]) -> list[Draft]:
    """Drafts that cite a call this pass served (the primary call or its calibration)."""
    used = set(rec.used)
    return [d for d in drafts if d.tool_call_id in used]


def render_call(
    inp: Inputs,
    ctx: ToolContext,
    call: ToolCall,
    sels: Sequence[Selection],
    calls: Sequence[ToolCall],
    out: Rendered,
) -> None:
    """Run the collector's builders for one of the agent's calls; keep the selected records."""

    def serve(tool: str, inputs: dict[str, Any]) -> ToolCall | None:
        if tool == call.tool:
            return call
        if tool == "score_calibration":
            return calibration_for(calls, inputs)
        return None

    rec = ReplayRecorder(ctx, serve=serve)
    drafts: list[Draft] = []
    for build in RENDERERS[call.tool]:
        drafts += build(rec, inp)
    drafts = _keep(rec, drafts)
    no_cal = any(t == "score_calibration" for t, _ in rec.missing)
    for sel in sels:
        mine = [d for d in drafts if draft_matches(d, sel, call.tool in SINGLE_RECORD)]
        if mine and no_cal and call.tool in ("alphamissense_score", "avi_score"):
            out.gaps.append(
                {
                    **_sel(sel),
                    "tool": call.tool,
                    "family": _family(sel.source),
                    "reason": "no score_calibration call for the score (the line needs it)",
                }
            )
            continue
        if not mine:
            out.gaps.append(
                {
                    **_sel(sel),
                    "tool": call.tool,
                    "family": _family(sel.source),
                    "reason": f"the collector writes no line for this record of {call.tool}",
                }
            )
            continue
        out.drafts += mine
        out.rendered.append({**_sel(sel), "lines": len(mine), "via": call.id})


def _litvar_for(calls: Sequence[ToolCall], gene: str | None, wanted: set[str]) -> ToolCall | None:
    """The agent's LitVar2 call for the gene holding most of the selected PMIDs."""
    top = int(collector()["literature"]["top_pmids"])
    best, score = None, -1
    for c in calls:
        if c.tool != "litvar_lookup" or c.outputs.get("status") != "found":
            continue
        if gene and str(c.inputs.get("gene") or "").upper() != gene.upper():
            continue
        ids = {pmid_of(str(d.get("id"))) for d in (c.outputs.get("items") or [])[:top]}
        n = len(ids & wanted)
        if n > score:
            best, score = c, n
    return best


def render_literature(
    inp: Inputs,
    ctx: ToolContext,
    sels: Sequence[Selection],
    calls: Sequence[ToolCall],
    out: Rendered,
) -> None:
    """The collector's literature builder on the agent's LitVar2, passage and verify calls."""
    wanted = {p for s in sels if (p := pmid_of(s.source_record_id))}
    litvar = _litvar_for(calls, inp.variant.gene, wanted)
    asked_verify: Counter[tuple[str, str]] = Counter()

    def serve(tool: str, inputs: dict[str, Any]) -> ToolCall | None:
        if tool == "litvar_lookup":
            return litvar
        if tool == "extract_passages":
            doc = pmid_of(str(inputs.get("doc_id")))
            found = [
                c
                for c in calls
                if c.tool == "extract_passages" and pmid_of(str(c.inputs.get("doc_id"))) == doc
            ]
            same = [c for c in found if c.inputs.get("terms") == inputs.get("terms")]
            return (same or found)[0] if found else None
        if tool == "verify_citation":
            same = [
                c
                for c in calls
                if c.tool == "verify_citation"
                and pmid_of(str(c.inputs.get("identifier")))
                == pmid_of(str(inputs.get("identifier")))
                and c.inputs.get("quote") == inputs.get("quote")
            ]
            # The same quote checked twice: the next call in log order (as the collector).
            k = asked_verify[(str(inputs.get("identifier")), str(inputs.get("quote")))]
            asked_verify[(str(inputs.get("identifier")), str(inputs.get("quote")))] += 1
            return same[min(k, len(same) - 1)] if same else None
        return None

    rec = ReplayRecorder(ctx, serve=serve)
    drafts = _keep(rec, sections.literature_section(rec, inp))
    top = int(collector()["literature"]["top_pmids"])
    listed = (
        {pmid_of(str(d.get("id"))) for d in (litvar.outputs.get("items") or [])[:top]}
        if litvar
        else set()
    )
    asked = {pmid_of(str(i.get("doc_id"))) for t, i in rec.missing if t == "extract_passages"}
    for sel in sels:
        pmid = pmid_of(sel.source_record_id)
        mine = [d for d in drafts if d.quote is not None and pmid_of(d.quote.identifier) == pmid]
        if mine:
            out.drafts += mine
            out.rendered.append({**_sel(sel), "lines": len(mine), "via": "literature"})
            continue
        if litvar is None:
            reason = "no LitVar2 call (the collector's literature renderer starts from LitVar2)"
        elif pmid not in listed:
            reason = "PMID not among the top LitVar2 items of the agent's call"
        elif pmid in asked:
            reason = "no extract_passages call for the PMID"
        else:
            reason = "no verify_citation call on an extracted passage of the PMID"
        out.gaps.append(
            {**_sel(sel), "tool": "literature", "family": "literature", "reason": reason}
        )


def render(
    v: ArmVariant, calls: Sequence[ToolCall], sels: Sequence[Selection], ctx: ToolContext
) -> Rendered:
    """Arm 9's lines for one variant from the agent's selections and logged calls."""
    out = Rendered()
    by_id = {c.id: c for c in calls}
    inp = Inputs(variant_query(v), v.cancer_type.upper(), v.sample_id, None, v.hgvsc)
    groups: dict[str, list[Selection]] = {}
    literature: list[Selection] = []
    for sel in sels:
        call = resolve(sel, by_id, calls, out)
        if call is None:
            continue
        if call.tool in LITERATURE_TOOLS:
            literature.append(sel)
        else:
            groups.setdefault(call.id, []).append(sel)
    for cid, group in groups.items():
        render_call(inp, ctx, by_id[cid], group, calls, out)
    if literature:
        render_literature(inp, ctx, literature, calls, out)
    unique: dict[tuple[Any, ...], Draft] = {}
    for d in out.drafts:
        unique.setdefault((d.group, d.source, d.source_record_id, d.tool_call_id, d.text), d)
    out.drafts = list(unique.values())
    return out


def build_report(
    v: ArmVariant, calls: Sequence[ToolCall], rendered: Rendered, ctx: ToolContext
) -> VariantReport:
    """A VariantReport (arm 4's form) with the rendered lines and the agent's logged calls."""
    import datetime as dt

    numbered = assign_ids(rendered.drafts)
    vq = variant_query(v)
    vcf = report_variant(ctx, vq)
    inp = Inputs(vq, v.cancer_type.upper(), v.sample_id, None, v.hgvsc)
    return VariantReport(
        report_id="arm9-" + report_id(inp, vcf),
        query=query_of(vq, v.protein_change),
        variant=vcf,
        sample_id=v.sample_id,
        cancer_type=inp.cancer_type,
        as_of=None,
        lines=[to_line(lid, d) for lid, d in numbered],
        not_covered=[],
        conflicts=find_conflicts(numbered),
        tool_calls=list(calls),
        models=[SP.MODEL],
        created_at=dt.datetime.now(dt.UTC),
    )


# --------------------------------------------------------------------------- agent + runner


def _usage(turns: Sequence[L.Turn]) -> list[UsageRow]:
    return [row.model_copy(update={"role": "arm9-select"}) for row in turn_usage(turns, SP.MODEL)]


def run_selector(
    variants: Sequence[ArmVariant],
    client: Any,
    *,
    run: int,
    run_label: str,
    batch: bool = False,
    max_turns: int = SP.MAX_TURNS,
    base_ctx: ToolContext | None = None,
    state_dir: Path | None = None,
) -> list[ArmResult]:
    """The selection agent (arm 2's loop, tools and caps; the selector prompt) and the render
    step for every variant. Each result's report is the rendered VariantReport (no summary)."""
    started = time.monotonic()
    base = base_ctx or ToolContext()
    ctxs = {
        v.item_id: dataclasses.replace(base, run_id=tool_run_id(run_label, run, v), as_of=None)
        for v in variants
    }
    cases = [
        L.CaseState(
            run_id=ctxs[v.item_id].run_id,
            case_id=v.item_id,
            model=SP.MODEL,
            prompt=SP.ARM9_USER.format(query=query_block(v, with_sample=True)),
            max_turns=max_turns,
        )
        for v in variants
    ]
    group = L.GroupState(
        group=f"{run_label}-arm9-r{run}",
        backend="batch" if batch else "messages",
        model=SP.MODEL,
        system=SP.ARM9_SYSTEM,
        cases=cases,
    )
    folder = state_dir or (paths.runs_dir() / run_label / "arm9" / f"run{run}")
    by_run = {c.run_id: ctxs[c.case_id] for c in cases}

    def tools_for(case: L.CaseState) -> L.LocalTools:
        return L.LocalTools(arm2_server(by_run[case.run_id]))

    if batch:
        state = folder / "state.json"
        if state.is_file():  # resume an interrupted lockstep run (same cases, same order)
            saved = L.GroupState.load(state)
            if [c.case_id for c in saved.cases] != [c.case_id for c in cases]:
                raise ValueError(f"{state} holds other cases; use another run label")
            group = saved
        L.run_batch_lockstep(group, state, client, tools_for, STEP)
    else:
        for case in cases:
            one = dataclasses.replace(group, cases=[case])
            try:
                L.run_messages(
                    one,
                    folder / f"{case.case_id.replace(':', '_')}.state.json",
                    client,
                    tools_for,
                    STEP,
                )
            except Exception as exc:  # noqa: BLE001 (the loop marked the case failed)
                if type(exc).__name__ in ("CostLimitExceeded", "OutOfCredit"):
                    raise
    out = []
    for v, case in zip(variants, group.cases, strict=True):
        ctx = ctxs[v.item_id]
        errors = [case.error] if case.error else []
        data = fenced_json(case.answer) if case.done else None
        if case.done and data is None and not case.error:
            errors.append("no JSON block in the final answer")
        sels, bad = parse_selections(data)
        calls = logged_calls(ctx)
        rendered = render(v, calls, sels, ctx)
        report = build_report(v, calls, rendered, ctx)
        out.append(
            ArmResult(
                arm=ARM,
                run=run,
                item_id=v.item_id,
                name=v.name,
                run_label=run_label,
                status="ok" if data is not None else "error",
                report=report.model_dump(mode="json"),
                usage=_usage(case.turns),
                seconds=round(time.monotonic() - started, 1),
                errors=errors,
                extra={
                    "stage": "lines",
                    "prompt_sha256": SP.prompt_sha256(),
                    "turns": len(case.turns),
                    "max_turns": case.max_turns,
                    "tool_uses": sum(t.tool_uses for t in case.turns),
                    "cache_hit_rate": L.cache_hit_rate(case.turns),
                    "tool_run_id": ctx.run_id,
                    "stop": case.error or "end_turn",
                    "selections": [dataclasses.asdict(s) for s in sels],
                    "malformed_selections": bad,
                    "dropped": rendered.dropped,
                    "gaps": rendered.gaps,
                    "rendered": rendered.rendered,
                    "resolved": dict(rendered.resolved),
                },
            )
        )
    return out


def summarize(
    lines: Sequence[ArmResult],
    *,
    run: int,
    label: str,
    label_first: str,
    batch: bool,
    max_usd: float | None,
) -> tuple[list[ArmResult], list[ArmResult]]:
    """Arm 9 (summary pipeline with the verifier, as arm 5) and arm 9a (first summary, as arm 3,
    reading arm 9's cached summarizer answer) on the rendered reports. A report with no line gets no
    summary call (an error result, as for a missing collector report)."""
    from veritum.arms.system_arms import run_summary_arm
    from veritum.summary.pipeline import make_caller as s5_caller

    usable = [
        r if (r.report or {}).get("lines") else r.model_copy(update={"status": "error"})
        for r in lines
    ]
    caller = s5_caller(label, cache=False, batch=batch, max_usd=max_usd)
    full = run_summary_arm(5, usable, run=run, run_label=label, cache=False, caller=caller)
    caller_a = s5_caller(label_first, cache=True, batch=batch, max_usd=max_usd)
    first = run_summary_arm(3, usable, run=run, run_label=label_first, cache=True, caller=caller_a)
    return relabel(full, ARM, lines), relabel(first, ARM_FIRST, lines)


def relabel(results: Sequence[ArmResult], arm: int, lines: Sequence[ArmResult]) -> list[ArmResult]:
    """The summary pipeline's arm-5/arm-3 results as arm 9/9a: arm number, source, and the
    selector's usage (the agent's cost belongs to every arm built on its lines)."""
    by_item = {r.item_id: r for r in lines}
    out = []
    for r in results:
        src = by_item.get(r.item_id)
        extra = {
            **r.extra,
            "collected_from": f"arm9-lines/run{r.run}",
            "arm_label": ARM_LABELS[arm],
        }
        if src is not None:
            extra["selector"] = {
                k: src.extra.get(k)
                for k in ("turns", "max_turns", "tool_uses", "stop", "prompt_sha256")
            }
        out.append(r.model_copy(update={"arm": arm, "extra": extra}))
    return out
