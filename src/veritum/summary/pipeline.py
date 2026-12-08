"""The summary pipeline: summarize -> rule checks -> verifier -> one revision round ->
release.

    summarize_report(report, *, verify=True, run_label=..., cache=True) -> VariantReport

is the entry point the arms call (arm 5: verify=True; arm 3: verify=False). `summarize_reports` runs
many reports in lockstep, one LLM stage at a time, so batch mode sends each stage as one Message
Batch.

Stages, per report:
1. summarizer: 3-8 sentences (IDs S01, S02, ... given by code);
2. rule checks (rules.py): a sentence citing an ID outside the report is dropped at once; other
   failures go to the revision round;
3. verifier (verify=True): one call with the sentences that passed the rule checks; any verdict
   other than supported goes to the revision round;
4. revision round, once: the summarizer rewrites or drops each failed sentence (and adds a
   sentence for a summary-level failure);
5. revised and added sentences go through the rule checks and the verifier again; anything still
   failing is dropped.

Release: the report with the kept and revised sentences and one `SentenceVerdict` per sentence
(action kept / revised / dropped; checker_model = the verifier's model as returned, or
`rules.RULES_VERSION` when the rule checks decided). With verify=False only rule-check drops get a
verdict. A report whose summary ends up empty is still released with its evidence lines. A trace
of every stage is written to runs/<run_label>/traces/<report_id>.json.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from veritum import paths
from veritum.evidence_rules import banned_labels
from veritum.schemas.report import SentenceVerdict, SummarySentence, VariantReport
from veritum.summary.context import ReportContext, line_record, query_block, report_input
from veritum.summary.llm import (
    BatchCaller,
    Caller,
    CallLog,
    LLMRequest,
    LLMResult,
    MessagesCaller,
    ResponseCache,
    result_dict,
)
from veritum.summary.prompts import (
    MODEL,
    REVISION_USER,
    SUMMARIZER_USER,
    VERIFIER_USER,
    Role,
    prompt_sha256,
    request_params,
)
from veritum.summary.rules import (
    RULES_VERSION,
    Draft,
    Kind,
    RuleFailure,
    check_sentence,
    check_summary,
)

VERDICT_OK = "supported"
KINDS: tuple[Kind, ...] = ("finding", "conflict", "uncertainty")


@dataclass
class Outcome:
    """The decision about one sentence."""

    verdict: str
    checker: str
    reason: str
    action: str  # kept | revised | dropped


@dataclass
class ReportState:
    report: VariantReport
    ctx: ReportContext
    drafts: dict[str, Draft] = field(default_factory=dict)
    revised: set[str] = field(default_factory=set)
    failures: dict[str, list[str]] = field(default_factory=dict)  # sid -> reasons (round 1)
    last_verdict: dict[str, tuple[str, str, str]] = field(default_factory=dict)  # sid -> v
    outcomes: dict[str, Outcome] = field(default_factory=dict)
    summary_failures: list[RuleFailure] = field(default_factory=list)
    unresolved: list[str] = field(default_factory=list)
    models: set[str] = field(default_factory=set)
    calls: list[LLMResult] = field(default_factory=list)
    trace: list[dict[str, Any]] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    next_id: int = 1

    @property
    def case_id(self) -> str:
        return self.report.report_id

    def new_id(self) -> str:
        sid = f"S{self.next_id:02d}"
        self.next_id += 1
        return sid

    def record(self, result: LLMResult) -> None:
        self.calls.append(result)
        if result.model:
            self.models.add(result.model)
        if result.error:
            self.errors.append(f"{result.role}: {result.error}")

    def drop(self, sid: str, verdict: str, checker: str, reason: str) -> None:
        self.drafts.pop(sid, None)
        self.outcomes[sid] = Outcome(verdict, checker, reason, "dropped")


# ---------------------------------------------------------------------- requests


def _request(role: Role, user: str, case_id: str, tag: str) -> LLMRequest:
    return LLMRequest(
        custom_id=f"{tag}-{role}",
        role=role,
        params=request_params(role, user),
        prompt_sha256=prompt_sha256(role),
        case_id=case_id,
    )


def _summary_json(drafts: Sequence[Draft]) -> str:
    return "\n".join(
        json.dumps(
            {"sentence_id": d.sentence_id, "text": d.text, "cites": d.cites, "kind": d.kind},
            ensure_ascii=False,
        )
        for d in drafts
    )


def verifier_user(ctx: ReportContext, drafts: Sequence[Draft]) -> str:
    """The verifier's input: the query and, per sentence, only its cited lines (all fields)."""
    blocks = []
    for d in drafts:
        blocks.append(
            json.dumps(
                {
                    "sentence_id": d.sentence_id,
                    "sentence": d.text,
                    "cited_lines": [line_record(ctx.lines[c]) for c in d.cites],
                },
                ensure_ascii=False,
            )
        )
    return VERIFIER_USER.format(query=query_block(ctx), sentences="\n".join(blocks))


def _kind(value: Any, default: Kind = "finding") -> Kind:
    for kind in KINDS:
        if value == kind:
            return kind
    return default


def _drafts_from(items: Any, state: ReportState) -> list[Draft]:
    out: list[Draft] = []
    for item in items if isinstance(items, list) else []:
        if not isinstance(item, dict):
            continue
        kind = _kind(item.get("kind"))
        out.append(
            Draft(
                state.new_id(),
                str(item.get("text") or "").strip(),
                [str(c) for c in item.get("cites") or []],
                kind,
            )
        )
    return out


# ---------------------------------------------------------------------- stages


def stage_summarize(states: Sequence[ReportState], caller: Caller) -> None:
    requests = {
        s.case_id: _request(
            "summarizer",
            SUMMARIZER_USER.format(report=report_input(s.ctx)),
            s.case_id,
            f"r{i:04d}",
        )
        for i, s in enumerate(states)
    }
    results = caller.call_many(list(requests.values()))
    for s in states:
        res = results[requests[s.case_id].custom_id]
        s.record(res)
        drafts = _drafts_from((res.data or {}).get("sentences"), s)
        s.drafts = {d.sentence_id: d for d in drafts}
        s.trace.append(
            {
                "stage": "summarize",
                "sentences": [d.__dict__.copy() for d in drafts],
                "error": res.error,
            }
        )


def _rule_message(failures: Sequence[RuleFailure]) -> str:
    return " ".join(f"[{f.rule}] {f.message}" for f in failures)


def stage_rules(states: Sequence[ReportState], sids: dict[str, list[str]], final: bool) -> None:
    """Rule checks on the given sentences. Round 1: failures go to revision (fatal ones are
    dropped). Final round: any failure drops the sentence."""
    for s in states:
        checked = []
        for sid in sids.get(s.case_id, []):
            draft = s.drafts.get(sid)
            if draft is None:
                continue
            check = check_sentence(draft, s.ctx)
            checked.append({"sentence_id": sid, "failures": [f.__dict__ for f in check.failures]})
            if check.passed:
                continue
            message = _rule_message(check.failures)
            if check.fatal or final:
                s.drop(sid, "unsupported", RULES_VERSION, message)
            else:
                s.failures.setdefault(sid, []).append(message)
                s.last_verdict[sid] = ("unsupported", RULES_VERSION, message)
        summary_level = check_summary(list(s.drafts.values()), s.ctx)
        if final:
            s.unresolved = [f.message for f in summary_level]
        else:
            s.summary_failures = summary_level
        s.trace.append(
            {
                "stage": "rules_final" if final else "rules",
                "checked": checked,
                "summary_failures": [f.message for f in summary_level],
            }
        )


def stage_verify(
    states: Sequence[ReportState], sids: dict[str, list[str]], caller: Caller, final: bool
) -> None:
    requests: dict[str, LLMRequest] = {}
    for i, s in enumerate(states):
        todo = [s.drafts[x] for x in sids.get(s.case_id, []) if x in s.drafts]
        if todo:
            tag = f"r{i:04d}{'b' if final else 'a'}"
            requests[s.case_id] = _request("verifier", verifier_user(s.ctx, todo), s.case_id, tag)
    results = caller.call_many(list(requests.values())) if requests else {}
    for s in states:
        if s.case_id not in requests:
            continue
        res = results[requests[s.case_id].custom_id]
        s.record(res)
        checker = res.model or MODEL
        given: dict[str, dict[str, Any]] = {}
        for v in (res.data or {}).get("verdicts") or []:
            if isinstance(v, dict) and str(v.get("sentence_id")) not in given:
                given[str(v.get("sentence_id"))] = v
        judged = []
        for sid in sids[s.case_id]:
            if sid not in s.drafts:
                continue
            v = given.get(sid)
            if v is None:
                verdict = "not_enough_information"
                reason = "The verifier returned no verdict for this sentence." + (
                    f" ({res.error})" if res.error else ""
                )
            else:
                verdict = str(v.get("verdict"))
                reason = str(v.get("reason") or "").strip() or "(no reason given)"
            judged.append({"sentence_id": sid, "verdict": verdict, "reason": reason})
            s.last_verdict[sid] = (verdict, checker, reason)
            if verdict == VERDICT_OK:
                continue
            if final:
                s.drop(sid, verdict, checker, reason)
            else:
                s.failures.setdefault(sid, []).append(f"[verifier: {verdict}] {reason}")
        s.trace.append(
            {"stage": "verify_final" if final else "verify", "verdicts": judged, "error": res.error}
        )


def stage_revise(states: Sequence[ReportState], caller: Caller) -> dict[str, list[str]]:
    """One revision call per report with failures. Returns the revised and added IDs."""
    requests: dict[str, LLMRequest] = {}
    for i, s in enumerate(states):
        failed = [x for x in s.failures if x in s.drafts]
        if not failed and not s.summary_failures:
            continue
        lines = [f"- {sid}: {' '.join(s.failures[sid])}" for sid in failed]
        lines += [f"- (summary): [{f.rule}] {f.message}" for f in s.summary_failures]
        user = REVISION_USER.format(
            report=report_input(s.ctx),
            summary=_summary_json(list(s.drafts.values())),
            failed="\n".join(lines),
        )
        requests[s.case_id] = _request("revision", user, s.case_id, f"r{i:04d}")
    results = caller.call_many(list(requests.values())) if requests else {}
    changed: dict[str, list[str]] = {}
    for s in states:
        if s.case_id not in requests:
            continue
        res = results[requests[s.case_id].custom_id]
        s.record(res)
        data = res.data or {}
        given = {
            str(r.get("sentence_id")): r for r in data.get("revisions") or [] if isinstance(r, dict)
        }
        mine: list[str] = []
        actions = []
        for sid in [x for x in s.failures if x in s.drafts]:
            r = given.get(sid)
            verdict, checker, reason = s.last_verdict.get(
                sid, ("unsupported", RULES_VERSION, "failed")
            )
            if r is None or r.get("action") != "rewrite" or not str(r.get("text") or "").strip():
                why = "dropped in the revision round" if r is not None else "not revised"
                s.drop(sid, verdict, checker, f"{reason} ({why})")
                actions.append({"sentence_id": sid, "action": "drop"})
                continue
            kind = _kind(r.get("kind"), s.drafts[sid].kind)
            s.drafts[sid] = Draft(
                sid, str(r["text"]).strip(), [str(c) for c in r.get("cites") or []], kind
            )
            s.revised.add(sid)
            mine.append(sid)
            actions.append({"sentence_id": sid, "action": "rewrite", **s.drafts[sid].__dict__})
        added = _drafts_from(data.get("new_sentences"), s) if s.summary_failures else []
        for d in added:
            s.drafts[d.sentence_id] = d
            s.revised.add(d.sentence_id)
            mine.append(d.sentence_id)
        changed[s.case_id] = mine
        s.trace.append(
            {
                "stage": "revise",
                "actions": actions,
                "added": [d.__dict__.copy() for d in added],
                "error": res.error,
            }
        )
    return changed


# ---------------------------------------------------------------------- release


def _safe_reason(reason: str) -> str:
    reason = " ".join(reason.split()) or "(no reason given)"
    if banned_labels(reason):
        reason = "The sentence put a forbidden label on the variant (rule 9)."
    return reason[:600]


def release(state: ReportState, verify: bool) -> VariantReport:
    sentences: list[SummarySentence] = []
    verdicts: list[SentenceVerdict] = []
    for sid in sorted(state.drafts, key=lambda x: int(x[1:])):
        d = state.drafts[sid]
        sentences.append(SummarySentence(sentence_id=sid, text=d.text, cites=d.cites, kind=d.kind))
        if verify:
            verdict, checker, reason = state.last_verdict[sid]
            action = "revised" if sid in state.revised else "kept"
            state.outcomes[sid] = Outcome(verdict, checker, reason, action)
        elif sid in state.revised:
            state.outcomes[sid] = Outcome("", RULES_VERSION, "", "revised")
        else:
            state.outcomes[sid] = Outcome("", RULES_VERSION, "", "kept")
    for sid in sorted(state.outcomes, key=lambda x: int(x[1:])):
        o = state.outcomes[sid]
        if not o.verdict:
            continue  # verify=False: kept and revised sentences have no verifier verdict
        verdicts.append(
            SentenceVerdict(
                sentence_id=sid,
                verdict=o.verdict,
                checker_model=o.checker,
                reason=_safe_reason(o.reason),
                action=o.action,
            )
        )
    data = state.report.model_dump(mode="json")
    data["summary"] = [s.model_dump(mode="json") for s in sentences]
    data["verdicts"] = [v.model_dump(mode="json") for v in verdicts]
    data["models"] = sorted(set(data.get("models") or []) | state.models)
    try:
        return VariantReport.model_validate(data)
    except ValueError as exc:  # pragma: no cover - the rule checks should prevent this
        state.errors.append(f"release: {exc}")
        data["summary"], data["verdicts"] = [], []
        return VariantReport.model_validate(data)


def trace_dict(state: ReportState, verify: bool) -> dict[str, Any]:
    return {
        "report_id": state.case_id,
        "verify": verify,
        "stages": state.trace,
        "outcomes": {k: v.__dict__ for k, v in state.outcomes.items()},
        "unresolved_summary_failures": state.unresolved,
        "errors": state.errors,
        "calls": [result_dict(c) for c in state.calls],
        "cost_usd": round(sum(c.cost_usd for c in state.calls), 6),
    }


# ---------------------------------------------------------------------- driver


def run_pipeline(
    reports: Sequence[VariantReport], caller: Caller, *, verify: bool
) -> list[ReportState]:
    """All stages for all reports in lockstep. Reports keep their order."""
    states = [ReportState(r, ReportContext.from_report(r)) for r in reports]
    stage_summarize(states, caller)
    first = {s.case_id: list(s.drafts) for s in states}
    stage_rules(states, first, final=False)
    if verify:
        passed = {
            s.case_id: [x for x in first[s.case_id] if x in s.drafts and x not in s.failures]
            for s in states
        }
        stage_verify(states, passed, caller, final=False)
    changed = stage_revise(states, caller)
    stage_rules(states, changed, final=True)
    if verify:
        stage_verify(states, changed, caller, final=True)
    for s in states:
        # A sentence that failed round 1 and was neither revised nor dropped cannot remain.
        for sid in list(s.drafts):
            if sid in s.failures and sid not in s.revised:
                verdict, checker, reason = s.last_verdict[sid]
                s.drop(sid, verdict, checker, reason)
        s.unresolved = [f.message for f in check_summary(list(s.drafts.values()), s.ctx)]
    return states


_CALLERS: dict[tuple[str, bool, bool], Caller] = {}


MODEL_CONFIG = paths.REPO_ROOT / "configs" / "summary_model.yaml"


def configured_model(path: Path = MODEL_CONFIG) -> str:
    """The pipeline's model from configs/summary_model.yaml (Claude Sonnet 5.5 when the file or
    its `model` is missing). Only the frozen Claude model or a Gemini model is accepted."""
    import yaml

    model = MODEL
    if path.is_file():
        model = str((yaml.safe_load(path.read_text(encoding="utf-8")) or {}).get("model") or MODEL)
    return check_model(model)


def check_model(model: str) -> str:
    if model != MODEL and not model.startswith("gemini-"):
        raise ValueError(f"summary model {model!r}: use {MODEL} or a Gemini model")
    return model


def make_caller(
    run_label: str,
    *,
    cache: bool = True,
    batch: bool = False,
    max_usd: float | None = None,
    model: str | None = None,
    deadline: Any = None,
) -> Caller:
    """A cost-guarded caller for `run_label` (the request-log run id). `max_usd` (or the
    VERITUM_LLM_MAX_USD environment variable) sets an optional per-run cost limit; none by
    default. `model` defaults to configs/summary_model.yaml; a Gemini model gets a
    `GeminiCaller` (its own request log; `deadline` is its batch deadline)."""
    from veritum.llm.client import GuardedClient
    from veritum.llm.costs import Ledger, load_cost_config

    model = check_model(model) if model is not None else configured_model()
    if model != MODEL:
        return _gemini_caller(
            run_label, model, cache=cache, batch=batch, max_usd=max_usd, deadline=deadline
        )
    config = load_cost_config(max_usd)
    client = GuardedClient(run_id=run_label, ledger=Ledger.default(config=config))
    log = CallLog(paths.runs_dir() / run_label / "llm_calls.jsonl")
    if batch:
        return BatchCaller(client, ResponseCache(), log, use_cache=cache)
    return MessagesCaller(client, ResponseCache(), log, use_cache=cache)


def _gemini_caller(
    run_label: str,
    model: str,
    *,
    cache: bool,
    batch: bool,
    max_usd: float | None,
    deadline: Any,
) -> Caller:
    from veritum.scoring.gemini_judge import gemini_client
    from veritum.summary.gemini_caller import GeminiCaller

    return GeminiCaller(
        client=gemini_client(run_label, max_usd),
        cache=ResponseCache(),
        log=CallLog(paths.runs_dir() / run_label / "llm_calls.jsonl"),
        run_label=run_label,
        model=model,
        use_cache=cache,
        batch=batch,
        deadline=deadline,
    )


def write_trace(state: ReportState, verify: bool, run_label: str) -> Path:
    out = paths.runs_dir() / run_label / "traces" / f"{state.case_id}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(trace_dict(state, verify), indent=2) + "\n", encoding="utf-8")
    return out


def summarize_reports(
    reports: Sequence[VariantReport],
    *,
    verify: bool = True,
    run_label: str,
    cache: bool = True,
    batch: bool = False,
    caller: Caller | None = None,
    write_traces: bool = True,
) -> list[tuple[VariantReport, ReportState]]:
    """Summarize many reports in lockstep (batch=True: each stage is one Message Batch)."""
    caller = caller or make_caller(run_label, cache=cache, batch=batch)
    states = run_pipeline(reports, caller, verify=verify)
    out = []
    for s in states:
        released = release(s, verify)
        if write_traces:
            write_trace(s, verify, run_label)
        out.append((released, s))
    return out


def summarize_report(
    report: VariantReport, *, verify: bool = True, run_label: str, cache: bool = True
) -> VariantReport:
    """The released report: summary sentences that passed the rule checks and (verify=True) the
    verifier, with their verdicts. Same pipeline with verify=False is arm 3."""
    key = (run_label, cache, False)
    if key not in _CALLERS:
        _CALLERS[key] = make_caller(run_label, cache=cache)
    return summarize_reports(
        [report], verify=verify, run_label=run_label, cache=cache, caller=_CALLERS[key]
    )[0][0]
