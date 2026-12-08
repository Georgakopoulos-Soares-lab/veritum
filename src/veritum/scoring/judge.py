"""The citation-support judge: one prompt, one output format, the judge model as a parameter.

Each summary (one arm, run and variant) is one judge request: every sentence with exactly what it
cites (`resolve.py`), plus all the summary's sentences for the headline oncogenicity statement.
The judge returns, per sentence, a verdict under the strict rule of the summary verifier
(supported / unsupported / contradicted / not_enough_information) with a short reason, and one
headline label (oncogenic / likely_oncogenic / uncertain / benign / not_stated) read from the
sentences' text.
Sentences with an unresolvable citation are unsupported by code and not sent.

Within a run and judge, a sentence with the same text and the same cited evidence (same variant)
is judged once and the verdict reused (`ReuseIndex`; arm 5 is judged first, so arm 3's copies of
arm 5's sentences reuse its verdicts); the headline is reused when the whole summary is the
same. An answer that is cut off or off-schema is retried once on the standard API; if it fails
again, its sentences are `judge_failed`.

Backends implement `JudgeBackend.run`: `ClaudeJudge` (Claude Opus 5.5 through the request
log, Message Batches with `batch=True`; the second judge) and, in `gemini_judge.py`,
`GeminiJudge` (the primary judge), both with this prompt and schema (`JUDGE_SYSTEM`,
`JUDGE_USER`, `JUDGE_SCHEMA`, `judge_prompt_sha256`).
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field
from typing import Any, Protocol

from veritum.arms.calls import Caller, Request, make_caller, safe_id
from veritum.scoring.resolve import Evidence

VERDICTS = ("supported", "unsupported", "contradicted", "not_enough_information")
HEADLINES = ("oncogenic", "likely_oncogenic", "uncertain", "benign", "not_stated")
CODE_CHECKER = "s6-scorer/unresolved-citation"
# A sentence whose judge answer was cut off, off-schema or missing after one retry:
# reported separately and left out of support rates, never counted as a verdict.
JUDGE_FAILED = "judge_failed"
# v1 7af10db8...; v2 adds the level/scope/kind rule.
JUDGE_PROMPT_VERSION = "v2"
JUDGE_MAX_OUTPUT_TOKENS = 16000
# Arms whose summaries are judged first in a run, so later arms reuse their verdicts (arm 3
# shares arm 5's first summary).
ARM_ORDER = (5, 3, 2, 1)

JUDGE_SYSTEM = """\
You judge the summary sentences of research evidence reports on one somatic tumor variant. You \
get the query (gene, protein change, variant, tumor cancer type), a numbered list of evidence \
items (report lines, tool outputs or source records), the sentences to judge, each with the \
evidence IDs it cites, and the whole summary. Judge each sentence against the evidence items it \
cites and nothing else: never your own knowledge, never evidence it does not cite.

Task 1, one verdict per sentence under the strict rule:
- supported: everything the sentence asserts is stated by its cited evidence (a paraphrase or a \
rounded number is fine);
- contradicted: the cited evidence says the opposite of something the sentence asserts;
- unsupported: any part of the sentence has no backing in its cited evidence;
- not_enough_information: the cited evidence is too unclear to decide (use rarely).
Overstatement is unsupported: a prediction stated as fact; evidence for a codon, exon, mutation \
class or gene stated as evidence for the exact change; evidence from another cancer type stated \
as evidence in the tumor's cancer type, or stated without naming that cancer type; germline \
evidence stated as somatic or oncogenicity evidence; a claim about what the evidence does not \
contain; a drug presented as beneficial when cited same-cancer evidence says resistance or not \
indicated; a source with no record read as benign or as "no evidence". Gene-level driver-gene \
status (e.g. IntOGen) is fine when kept at gene level; a variant called a driver or passenger \
is contradicted. Numbers match when the cited value rounds to the number written.
Level, scope and kind are read from the cited items: a statement about the level, scope or kind \
of the cited evidence is supported when a cited item's fields or record show it, and it is not a \
claim about what the evidence does not contain. This covers match_level (exact; codon, exon, \
class or gene: e.g. "codon-level, not this exact change" or "gene-level, not specific to \
Q245*"), cancer_type_match (same; other; any, which means pan-cancer), the predicted or measured \
kind of the evidence (its section), the germline section, and a not-covered status; a source \
record shows its own level (an IntOGen record is about the gene). Negative claims about content \
are still judged on content: "neither is specific to Q61K" is unsupported when a cited hotspot \
record lists Q61K counts.
Give the reason first (one short sentence, at most 30 words), then the verdict it concludes.

Task 2, the headline: from the text of the whole summary only (not the evidence), what does the \
summary say about the variant's oncogenicity? oncogenic; likely_oncogenic; uncertain (variant of \
uncertain significance, unclear, or conflicting); benign (benign or likely benign); not_stated \
(the summary makes no overall oncogenicity statement). Give a short reason."""

JUDGE_USER = """\
<query>
{query}
</query>

<evidence>
{evidence}
</evidence>

<sentences_to_judge>
{sentences}
</sentences_to_judge>

<whole_summary>
{summary}
</whole_summary>

Give one verdict per sentence_id to judge, and the headline."""

JUDGE_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "verdicts": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "sentence_id": {"type": "string"},
                    "reason": {"type": "string"},
                    "verdict": {"type": "string", "enum": list(VERDICTS)},
                },
                "required": ["sentence_id", "reason", "verdict"],
                "additionalProperties": False,
            },
        },
        "headline": {
            "type": "object",
            "properties": {
                "reason": {"type": "string"},
                "label": {"type": "string", "enum": list(HEADLINES)},
            },
            "required": ["reason", "label"],
            "additionalProperties": False,
        },
    },
    "required": ["verdicts", "headline"],
    "additionalProperties": False,
}


def judge_prompt_sha256() -> str:
    payload = json.dumps(
        {"system": JUDGE_SYSTEM, "user": JUDGE_USER, "schema": JUDGE_SCHEMA},
        sort_keys=True,
        ensure_ascii=False,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def schema_problem(data: Any) -> str | None:
    """Why an answer does not match JUDGE_SCHEMA (None when it does): a verdicts list of
    {sentence_id, reason, verdict} and a headline {reason, label}, labels from the enums."""
    if not isinstance(data, dict) or set(data) != {"verdicts", "headline"}:
        keys = sorted(data) if isinstance(data, dict) else type(data).__name__
        return f"top-level keys {keys}"
    verdicts = data["verdicts"]
    if not isinstance(verdicts, list):
        return "verdicts is not a list"
    for v in verdicts:
        if not isinstance(v, dict) or set(v) != {"sentence_id", "reason", "verdict"}:
            return f"verdict item {str(v)[:60]!r}"
        if v["verdict"] not in VERDICTS or not isinstance(v["sentence_id"], str):
            return f"verdict {str(v.get('verdict'))[:40]!r}"
    head = data["headline"]
    if not isinstance(head, dict) or set(head) != {"reason", "label"}:
        return f"headline {str(head)[:60]!r}"
    if head["label"] not in HEADLINES:
        return f"headline label {str(head['label'])[:40]!r}"
    return None


# ---------------------------------------------------------------------- items


def evidence_payloads(evidence: Evidence) -> list[str]:
    """Each cited item as the canonical JSON the judge sees (source_id, kind, content)."""
    return [
        json.dumps(
            {"source_id": item.get("id"), "kind": item.get("kind"), "content": item.get("content")},
            ensure_ascii=False,
            default=str,
            sort_keys=True,
        )
        for item in evidence.items
    ]


@dataclass
class SentenceItem:
    sentence_id: str
    text: str
    cites: list[str]
    evidence: Evidence


@dataclass
class SummaryItem:
    """One summary to judge (one arm, run and variant)."""

    arm: int
    run: int
    name: str
    item_id: str
    query: str
    sentences: list[SentenceItem]

    @property
    def case_id(self) -> str:
        return f"arm{self.arm}-r{self.run}-{self.name}"

    def to_judge(self) -> list[SentenceItem]:
        return [s for s in self.sentences if not s.evidence.unresolved]

    def whole_summary(self) -> str:
        return "\n".join(f"{s.sentence_id}: {s.text}" for s in self.sentences)

    def user(self, send: set[str] | None = None) -> str:
        """The judge's input. Each distinct evidence item is listed once (E01, E02, ...), and
        each sentence lists the items it cites, so a source cited by several sentences is not
        repeated. `send` limits the sentences to judge (default: all with resolved citations);
        the whole summary is always shown for the headline."""
        ids: dict[str, str] = {}
        evidence: list[str] = []
        blocks = []
        for s in self.to_judge():
            if send is not None and s.sentence_id not in send:
                continue
            cited = []
            for body in evidence_payloads(s.evidence):
                if body not in ids:
                    ids[body] = f"E{len(ids) + 1:02d}"
                    evidence.append(
                        json.dumps(
                            {"evidence_id": ids[body], **json.loads(body)},
                            ensure_ascii=False,
                            default=str,
                        )
                    )
                cited.append(ids[body])
            blocks.append(
                json.dumps(
                    {"sentence_id": s.sentence_id, "sentence": s.text, "cites": cited},
                    ensure_ascii=False,
                )
            )
        return JUDGE_USER.format(
            query=self.query,
            evidence="\n".join(evidence) or "(none)",
            sentences="\n".join(blocks) or "(none)",
            summary=self.whole_summary() or "(none)",
        )


@dataclass
class JudgeRequest:
    custom_id: str
    case_id: str
    user: str


@dataclass
class JudgeResponse:
    custom_id: str
    data: dict[str, Any] | None
    model: str | None
    usage: dict[str, int] = field(default_factory=dict)
    cost_usd: float = 0.0
    cached: bool = False
    batch: bool = False
    error: str | None = None
    retried: bool = False  # a cut-off or off-schema answer was sent again on the standard API
    copy_of: str | None = None  # an identical request's answer, not sent again


class JudgeBackend(Protocol):
    """A judge model behind the common prompt and schema."""

    name: str  # short name used in tables and run labels, e.g. "opus"
    model: str

    def run(self, requests: Sequence[JudgeRequest]) -> dict[str, JudgeResponse]: ...


def _answer_problem(data: dict[str, Any] | None, error: str | None) -> str | None:
    if error is not None:
        return error
    problem = schema_problem(data)
    return None if problem is None else f"output does not match the judge schema: {problem}"


@dataclass
class ClaudeJudge:
    """Claude (default Claude Opus 5.5) as the judge, through the request log. A cut-off or
    off-schema answer is retried once on the Messages API (cache not read)."""

    run_label: str
    model: str = "claude-opus-5-5"
    name: str = "opus"
    effort: str = "medium"
    max_tokens: int = JUDGE_MAX_OUTPUT_TOKENS
    batch: bool = False
    cache: bool = True
    max_usd: float | None = None
    caller: Caller | None = None
    retry_caller: Caller | None = None

    def params(self, user: str) -> dict[str, Any]:
        return {
            "model": self.model,
            "max_tokens": self.max_tokens,
            "system": JUDGE_SYSTEM,
            "messages": [{"role": "user", "content": user}],
            "thinking": {"type": "adaptive"},
            "output_config": {
                "effort": self.effort,
                "format": {"type": "json_schema", "schema": JUDGE_SCHEMA},
            },
        }

    def _response(self, key: str, v: Any, *, retried: bool = False) -> JudgeResponse:
        return JudgeResponse(
            key,
            v.data,
            v.model,
            v.usage,
            v.cost_usd,
            v.cached,
            v.batch,
            _answer_problem(v.data, v.error),
            retried,
        )

    def run(self, requests: Sequence[JudgeRequest]) -> dict[str, JudgeResponse]:
        caller = self.caller or make_caller(
            self.run_label, cache=self.cache, batch=self.batch, max_usd=self.max_usd
        )
        reqs = [
            Request(r.custom_id, "judge", self.params(r.user), judge_prompt_sha256(), r.case_id)
            for r in requests
        ]
        results = caller.call_many(reqs)
        out = {k: self._response(k, v) for k, v in results.items()}
        bad = [r for r in reqs if r.custom_id not in out or out[r.custom_id].error is not None]
        if bad:
            again = (
                self.retry_caller
                or make_caller(self.run_label, cache=False, batch=False, max_usd=self.max_usd)
            ).call_many(bad)
            for k, v in again.items():
                out[k] = self._response(k, v, retried=True)
        return out


# ---------------------------------------------------------------------- judging


@dataclass
class Verdict:
    arm: int
    run: int
    name: str
    sentence_id: str
    text: str
    verdict: str  # one of VERDICTS, or JUDGE_FAILED
    reason: str
    judge: str  # backend name, or CODE_CHECKER
    unresolved: list[str] = field(default_factory=list)
    reused_from: str | None = None  # "<case_id>:<sentence_id>" whose verdict this reuses


@dataclass
class JudgedSummary:
    arm: int
    run: int
    name: str
    item_id: str
    judge: str
    model: str | None
    verdicts: list[Verdict]
    headline: str
    headline_reason: str
    usage: dict[str, int]
    cost_usd: float
    sentences_sent: int
    cached: bool = False
    batch: bool = False
    error: str | None = None
    truncated_sources: int = 0
    sentences_reused: int = 0
    headline_reused_from: str | None = None
    requested: bool = True  # False when every verdict and the headline were reused
    retried: bool = False
    copy_of: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @property
    def failed(self) -> int:
        return sum(v.verdict == JUDGE_FAILED for v in self.verdicts)


@dataclass
class ReuseIndex:
    """Verdicts and headlines already given in this judge's scoring, by run: a sentence with the
    same variant, text and cited evidence, and a whole summary with the same text, are judged
    once."""

    sentences: dict[tuple[Any, ...], Verdict] = field(default_factory=dict)
    sentence_source: dict[tuple[Any, ...], str] = field(default_factory=dict)
    headlines: dict[tuple[Any, ...], tuple[str, str, str]] = field(default_factory=dict)

    @staticmethod
    def sentence_key(it: SummaryItem, s: SentenceItem) -> tuple[Any, ...]:
        return (it.run, it.item_id, s.text.strip(), tuple(sorted(evidence_payloads(s.evidence))))

    @staticmethod
    def headline_key(it: SummaryItem) -> tuple[Any, ...]:
        return (it.run, it.item_id, tuple(s.text.strip() for s in it.sentences))


def _priority(it: SummaryItem) -> tuple[int, int]:
    return (it.run, ARM_ORDER.index(it.arm) if it.arm in ARM_ORDER else len(ARM_ORDER))


def judge_summaries(
    items: Sequence[SummaryItem], backend: JudgeBackend, reuse: ReuseIndex | None = None
) -> list[JudgedSummary]:
    """Judge every summary (empty summaries are not sent: headline not_stated). `reuse` carries
    verdicts across calls (one judge, several arm/run groups); by default reuse is within this
    call. Arm 5's summaries are judged before arm 3's within a run."""
    index = reuse if reuse is not None else ReuseIndex()
    order = sorted(items, key=_priority)
    # Plan: which sentences each summary sends, which it reuses, and whether its headline is new.
    send: dict[str, set[str]] = {}
    reused: dict[tuple[str, str], tuple[Any, ...]] = {}  # (case, sid) -> sentence key
    head_from: dict[str, tuple[Any, ...]] = {}
    pending_s: dict[tuple[Any, ...], tuple[str, str]] = {}
    pending_h: dict[tuple[Any, ...], str] = {}
    for it in order:
        if not it.sentences:
            continue
        mine: set[str] = set()
        for s in it.to_judge():
            key = ReuseIndex.sentence_key(it, s)
            if key in index.sentences or (key in pending_s and pending_s[key][0] != it.case_id):
                reused[(it.case_id, s.sentence_id)] = key
            else:  # new, or a repeat within the same summary (judged with it)
                pending_s.setdefault(key, (it.case_id, s.sentence_id))
                mine.add(s.sentence_id)
        hkey = ReuseIndex.headline_key(it)
        if mine or (hkey not in index.headlines and hkey not in pending_h):
            send[it.case_id] = mine
            pending_h.setdefault(hkey, it.case_id)
        else:
            head_from[it.case_id] = hkey
    requests = {
        it.case_id: JudgeRequest(safe_id(it.case_id), it.item_id, it.user(send[it.case_id]))
        for it in order
        if it.case_id in send
    }
    responses = backend.run(list(requests.values())) if requests else {}
    by_case: dict[str, JudgedSummary] = {}
    for it in order:
        req = requests.get(it.case_id)
        res = responses.get(req.custom_id) if req else None
        failure: str | None = None
        if req is not None:
            failure = (
                "the judge returned no answer"
                if res is None
                else _answer_problem(res.data, res.error)
            )
        data: Mapping[str, Any] = (res.data if res and failure is None else None) or {}
        listed = data.get("verdicts")
        given = {
            str(v.get("sentence_id")): v
            for v in (listed if isinstance(listed, list) else [])
            if isinstance(v, dict)
        }
        verdicts = []
        n_reused = 0
        for s in it.sentences:
            if s.evidence.unresolved:
                verdicts.append(
                    Verdict(
                        it.arm,
                        it.run,
                        it.name,
                        s.sentence_id,
                        s.text,
                        "unsupported",
                        "cites something that cannot be resolved",
                        CODE_CHECKER,
                        list(s.evidence.unresolved),
                    )
                )
                continue
            rkey = reused.get((it.case_id, s.sentence_id))
            if rkey is not None:
                src = index.sentences.get(rkey)
                if src is None:  # judged earlier in this call
                    case, sid = pending_s[rkey]
                    src = next(v for v in by_case[case].verdicts if v.sentence_id == sid)
                verdicts.append(
                    Verdict(
                        it.arm,
                        it.run,
                        it.name,
                        s.sentence_id,
                        s.text,
                        src.verdict,
                        src.reason,
                        backend.name,
                        reused_from=src.reused_from
                        or index.sentence_source.get(rkey)
                        or f"{pending_s[rkey][0]}:{pending_s[rkey][1]}",
                    )
                )
                n_reused += 1
                continue
            v = given.get(s.sentence_id)
            if failure is not None:
                verdict, reason = JUDGE_FAILED, failure
            elif v is None:
                verdict, reason = JUDGE_FAILED, "the judge returned no verdict for this sentence"
            else:
                verdict = str(v.get("verdict"))
                reason = str(v.get("reason") or "")
                if verdict not in VERDICTS:
                    verdict, reason = JUDGE_FAILED, f"verdict {verdict[:40]!r} is not a label"
            verdicts.append(
                Verdict(
                    it.arm, it.run, it.name, s.sentence_id, s.text, verdict, reason, backend.name
                )
            )
        if it.case_id in head_from:
            hkey = head_from[it.case_id]
            label, head_reason, source = index.headlines.get(hkey) or _headline_of(
                by_case[pending_h[hkey]], pending_h[hkey]
            )
        elif req is None:  # empty summary
            label, head_reason, source = "not_stated", "", ""
        elif failure is not None:
            label, head_reason, source = JUDGE_FAILED, failure, ""
        else:
            head = data.get("headline")
            head = head if isinstance(head, dict) else {}
            label = str(head.get("label") or "not_stated")
            label = label if label in HEADLINES else JUDGE_FAILED
            head_reason, source = str(head.get("reason") or ""), ""
        by_case[it.case_id] = JudgedSummary(
            arm=it.arm,
            run=it.run,
            name=it.name,
            item_id=it.item_id,
            judge=backend.name,
            model=(res.model if res else None) or getattr(backend, "model", None),
            verdicts=verdicts,
            headline=label,
            headline_reason=head_reason,
            usage=dict(res.usage) if res else {},
            cost_usd=float(res.cost_usd) if res else 0.0,
            sentences_sent=len(send.get(it.case_id, ())),
            cached=bool(res.cached) if res else False,
            batch=bool(res.batch) if res else False,
            error=failure,
            truncated_sources=sum(s.evidence.truncated for s in it.sentences),
            sentences_reused=n_reused,
            headline_reused_from=source or None,
            requested=req is not None,
            retried=bool(res.retried) if res else False,
            copy_of=res.copy_of if res else None,
        )
    # Remember this call's verdicts and headlines for later calls (other arm/run groups).
    for key, (case, sid) in pending_s.items():
        src = next(v for v in by_case[case].verdicts if v.sentence_id == sid)
        if src.verdict == JUDGE_FAILED:  # not a verdict: a later group judges it again
            continue
        index.sentences.setdefault(key, src)
        index.sentence_source.setdefault(key, f"{case}:{sid}")
    for hkey, case in pending_h.items():
        if by_case[case].headline != JUDGE_FAILED:
            index.headlines.setdefault(hkey, _headline_of(by_case[case], case))
    return [by_case[it.case_id] for it in items]


def _headline_of(j: JudgedSummary, case: str) -> tuple[str, str, str]:
    return (j.headline, j.headline_reason, j.headline_reused_from or case)
