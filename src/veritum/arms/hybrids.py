"""Two hybrid arms built from saved outputs (post hoc, added after the multi-agent arm).

- Arm 7, "6+V": arm 6's saved summary goes through the summary pipeline's rule checks, verifier and
  one revision round (frozen v4 prompts; the `summary.pipeline` stage functions, unchanged). Only
  the first draft differs from arm 5: it is arm 6's writer summary, not the pipeline's summarizer.
  The verifier sees arm 6's own lines (all their fields, as the specialists wrote them); the judge
  sees, as for arm 6, the tool outputs those lines cite.
- Arm 8, "C+W": arm 4's saved lines (the collector's) go to arm 6's frozen writer
  (`multi_agent.writer_request`). The one adapter step: each line becomes an `ArmLine`, with a
  literature line's verified quote and a line's strength appended to its text (the writer sees
  ArmLine fields only, and arm 4 keeps these two in other fields). Judged as arms 3 and 5 (the
  cited lines, all fields).

Neither arm changes arms 1-6 or their prompts; both read saved results only (no tool call).
"""

from __future__ import annotations

import json
import time
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

from veritum.arms import multi_prompts as MP
from veritum.arms.calls import Caller as WriterCaller
from veritum.arms.inputs import ArmVariant
from veritum.arms.multi_agent import writer_request
from veritum.arms.schema import ArmLine, ArmResult, ArmSentence, LLMReport
from veritum.arms.system_arms import usage_rows, verifier_flags
from veritum.schemas.report import EvidenceLine, VariantReport
from veritum.summary.context import QueryInfo, ReportContext
from veritum.summary.llm import Caller
from veritum.summary.pipeline import KINDS, ReportState, stage_revise, stage_rules, stage_verify
from veritum.summary.rules import Draft, Kind, check_summary

ARM_6V = 7
ARM_CW = 8


# --------------------------------------------------------------------------- arm 7 (6+V)


class HybridLine(ArmLine):
    """An arm-6 line as the summary pipeline's stages read it: the line exactly as arm 6 wrote it,
    plus the two EvidenceLine attributes the stages read that arm-6 lines do not have (always
    None)."""

    quote: None = None
    strength: None = None


def report_context(report: LLMReport) -> ReportContext:
    """What the summary pipeline's stages read of an arm-6 report (no not-covered entries or
    conflicts: arm 6 writes neither)."""
    q = report.query
    lines = {x.line_id: HybridLine(**x.model_dump()) for x in report.lines}
    return ReportContext(
        report_id=report.report_id,
        query=QueryInfo(
            gene=q.gene,
            protein_change=q.protein_change,
            cancer_type=report.cancer_type,
            variant=f"{q.chrom}:{q.pos}:{q.ref}:{q.alt}",
        ),
        lines=cast(dict[str, EvidenceLine], lines),
    )


def _kind(value: str) -> Kind:
    return next((k for k in KINDS if k == value), "finding")


def first_drafts(state: ReportState, sentences: Sequence[ArmSentence]) -> list[Draft]:
    """Arm 6's sentences as summary-pipeline drafts (IDs S01, S02, ... given by code, as for
    the pipeline's summarizer)."""
    return [Draft(state.new_id(), s.text.strip(), list(s.cites), _kind(s.kind)) for s in sentences]


def run_from_drafts(states: Sequence[ReportState], caller: Caller) -> None:
    """`summary.pipeline.run_pipeline` (verify=True) from the rule checks on, for states whose
    drafts are already set; the stage functions are the summary pipeline's."""
    first = {s.case_id: list(s.drafts) for s in states}
    stage_rules(states, first, final=False)
    passed = {
        s.case_id: [x for x in first[s.case_id] if x in s.drafts and x not in s.failures]
        for s in states
    }
    stage_verify(states, passed, caller, final=False)
    changed = stage_revise(states, caller)
    stage_rules(states, changed, final=True)
    stage_verify(states, changed, caller, final=True)
    for s in states:
        for sid in list(s.drafts):
            if sid in s.failures and sid not in s.revised:
                verdict, checker, reason = s.last_verdict[sid]
                s.drop(sid, verdict, checker, reason)
        s.unresolved = [f.message for f in check_summary(list(s.drafts.values()), s.ctx)]


def released_6v(source: LLMReport, state: ReportState) -> dict[str, Any]:
    """Arm 6's report with the kept and revised sentences (renumbered from S01, as arm 6's) and
    each draft's summary-pipeline outcome in `s5_outcomes`."""
    kept = sorted(state.drafts, key=lambda x: int(x[1:]))
    summary = [
        {
            "sentence_id": f"S{k:02d}",
            "text": state.drafts[sid].text,
            "cites": state.drafts[sid].cites,
            "kind": state.drafts[sid].kind,
        }
        for k, sid in enumerate(kept, start=1)
    ]
    outcomes = []
    for sid in sorted(set(state.outcomes) | set(kept), key=lambda x: int(x[1:])):
        if sid in kept:
            verdict, checker, reason = state.last_verdict.get(sid, ("", "", ""))
            action = "revised" if sid in state.revised else "kept"
        else:
            o = state.outcomes[sid]
            verdict, checker, reason, action = o.verdict, o.checker, o.reason, o.action
        outcomes.append(
            {
                "draft_id": sid,
                "verdict": verdict,
                "checker": checker,
                "reason": reason,
                "action": action,
            }
        )
    data = source.model_dump(mode="json")
    data.update(
        report_id=source.report_id.replace("arm6-", "arm7-", 1),
        arm=ARM_6V,
        summary=summary,
        models=sorted(set(source.models) | state.models),
        errors=list(source.errors) + list(state.errors),
    )
    LLMReport.model_validate(data)  # the shape arm 6's scorer reads
    data["s5_outcomes"] = outcomes
    return data


def run_6v(
    arm6: Sequence[ArmResult], caller: Caller, *, run: int, run_label: str
) -> list[ArmResult]:
    """Arm 7 for each saved arm-6 result (the summary pipeline's stages in lockstep; with a batch
    caller each stage is one Message Batch)."""
    started = time.monotonic()
    ok = [r for r in arm6 if r.status == "ok" and r.report is not None]
    sources = [LLMReport.model_validate(r.report) for r in ok]
    states = []
    for src in sources:
        state = ReportState(
            cast(VariantReport, SimpleNamespace(report_id=src.report_id)), report_context(src)
        )
        drafts = first_drafts(state, src.summary)
        state.drafts = {d.sentence_id: d for d in drafts}
        state.trace.append(
            {"stage": "draft_from_arm6", "sentences": [d.__dict__.copy() for d in drafts]}
        )
        states.append(state)
    run_from_drafts(states, caller)
    seconds = round(time.monotonic() - started, 1)
    out = [
        ArmResult(
            arm=ARM_6V,
            run=run,
            item_id=r.item_id,
            name=r.name,
            run_label=run_label,
            status="error",
            errors=["no arm-6 report", *r.errors],
        )
        for r in arm6
        if r not in ok
    ]
    for r, src, state in zip(ok, sources, states, strict=True):
        report = released_6v(src, state)
        out.append(
            ArmResult(
                arm=ARM_6V,
                run=run,
                item_id=r.item_id,
                name=r.name,
                run_label=run_label,
                status="ok",
                report=report,
                usage=usage_rows(state.calls),
                seconds=seconds,
                errors=list(state.errors),
                extra={
                    "actions": dict(Counter(o["action"] for o in report["s5_outcomes"])),
                    "verifier_flags": verifier_flags(state.trace),
                    "unresolved": list(state.unresolved),
                    "first_draft_sentences": len(src.summary),
                    "from": f"arm6/run{r.run}",
                    "trace": state.trace,
                },
            )
        )
    return out


# --------------------------------------------------------------------------- arm 8 (C+W)


def writer_line(line: Mapping[str, Any]) -> ArmLine:
    """One of arm 4's lines as an ArmLine for arm 6's writer: same fields; the verified quote
    and the strength, which arm 4 keeps in other fields, appended to the text."""
    text = str(line.get("text") or "")
    quote = line.get("quote") or {}
    if quote.get("sentence"):
        text += f' Quote ({quote.get("identifier")}): "{quote["sentence"]}"'
    if line.get("strength"):
        text += f" Strength: {line['strength']}."
    tc = line.get("tool_call_id")
    return ArmLine(
        line_id=str(line["line_id"]),
        section=str(line.get("section") or ""),
        source=str(line.get("source") or ""),
        source_record_id=str(line.get("source_record_id") or ""),
        citations=[str(tc)] if tc else [],
        direction=str(line.get("direction") or ""),
        cancer_type_match=str(line.get("cancer_type_match") or ""),
        match_level=line.get("match_level"),
        therapies=[str(t) for t in line.get("therapies") or []],
        text=text,
    )


def released_cw(report: Mapping[str, Any], data: Mapping[str, Any] | None) -> dict[str, Any]:
    """Arm 4's report with the writer's sentences as its summary (S01, S02, ...; cites as the
    writer gave them, so a cite outside the report stays unresolved for the judge)."""
    out: dict[str, Any] = json.loads(json.dumps(report))
    sentences = [x for x in (data or {}).get("sentences") or [] if isinstance(x, dict)]
    out["summary"] = [
        {
            "sentence_id": f"S{k:02d}",
            "text": str(s.get("text") or "").strip(),
            "cites": list(dict.fromkeys(str(c) for c in s.get("cites") or [])),
            "kind": _kind(str(s.get("kind") or "finding")),
        }
        for k, s in enumerate(sentences, start=1)
    ]
    out["verdicts"] = []
    out["report_id"] = "arm8-" + str(out.get("report_id") or "")
    out["models"] = sorted(set(out.get("models") or []) | {MP.MODEL})
    return out


def run_cw(
    arm4: Sequence[ArmResult],
    variants: Mapping[str, ArmVariant],
    writer: WriterCaller,
    *,
    run: int,
    run_label: str,
) -> list[ArmResult]:
    """Arm 8 for each saved arm-4 result: one writer request per report."""
    started = time.monotonic()
    ok = [r for r in arm4 if r.status == "ok" and r.report is not None]
    requests = {}
    for r in ok:
        assert r.report is not None
        lines = [writer_line(x) for x in r.report.get("lines") or []]
        requests[r.item_id] = writer_request(variants[r.item_id], run, lines)
    answers = writer.call_many(list(requests.values())) if requests else {}
    seconds = round(time.monotonic() - started, 1)
    out = [
        ArmResult(
            arm=ARM_CW,
            run=run,
            item_id=r.item_id,
            name=r.name,
            run_label=run_label,
            status="error",
            errors=["no arm-4 report", *r.errors],
        )
        for r in arm4
        if r not in ok
    ]
    for r in ok:
        assert r.report is not None
        res = answers[requests[r.item_id].custom_id]
        out.append(
            ArmResult(
                arm=ARM_CW,
                run=run,
                item_id=r.item_id,
                name=r.name,
                run_label=run_label,
                status="ok" if res.data is not None else "error",
                report=released_cw(r.report, res.data),
                usage=[res.usage_row()],
                seconds=seconds,
                errors=[f"writer: {res.error}"] if res.error else [],
                extra={
                    "from": f"arm4/run{r.run}",
                    "writer": {
                        "prompt_sha256": MP.prompt_sha256("writer"),
                        "cost_usd": round(res.cost_usd, 6),
                        "stop": res.stop_reason or res.error,
                    },
                },
            )
        )
    return out


def load_variants(inputs: Path) -> dict[str, ArmVariant]:
    """ArmVariants by item_id from a saved arms folder's inputs.jsonl."""
    fields = set(ArmVariant.__dataclass_fields__)
    out = {}
    for row in inputs.read_text("utf-8").splitlines():
        if row.strip():
            d = json.loads(row)
            out[d["item_id"]] = ArmVariant(**{k: v for k, v in d.items() if k in fields})
    return out
