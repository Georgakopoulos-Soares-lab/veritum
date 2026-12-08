"""Arm 9 (post hoc): the single-agent selector prompt and render adapter. No data, no network,
no model call: tools are faked (tests/collector_fakes.py) and the "agent's" logged calls are the
calls a faked collector run logged, so the replayed lines can be compared with the collector's."""

from __future__ import annotations

import datetime as dt
import json
from pathlib import Path
from typing import Any

import pytest
from collector_fakes import (
    KRAS,
    FakeTools,
    am_found,
    calibration_found,
    civic_found,
    civic_item,
    clinvar_found,
    clinvar_record,
    ctx_for,
    hotspot_found,
    mavedb_found,
)

from veritum.arms import prompts as P
from veritum.arms import selector as S
from veritum.arms import selector_prompts as SP
from veritum.arms.inputs import ArmVariant
from veritum.arms.schema import ArmResult
from veritum.collector.collect import collect
from veritum.schemas.evidence import ToolCall
from veritum.schemas.report import VariantReport

V = ArmVariant(
    item_id="T:S1:chr12:25245350:C:T",
    name="S1_chr12_25245350_C_T",
    slice="dev",
    chrom="chr12",
    pos=25245350,
    ref="C",
    alt="T",
    cancer_type="COADREAD",
    gene="KRAS",
    protein_change="G12D",
    sample_id=None,
)


@pytest.fixture
def fake(monkeypatch: pytest.MonkeyPatch) -> FakeTools:
    return FakeTools(monkeypatch)


def _collected(fake: FakeTools, tmp_path: Path) -> tuple[VariantReport, list[ToolCall]]:
    """A faked collector report; its calls get the real logged inputs the replay matches on
    (fake calls log only the tool name)."""
    fake.answers |= {
        "hotspot_lookup": hotspot_found(),
        "clinvar_lookup": clinvar_found(clinvar_record(oncogenicity="Oncogenic")),
        "civic_lookup": civic_found(
            civic_item("1", "Oncogenic", "Supports", "Oncogenicity"),
            civic_item("3", "Prognostic", "Supports", "Poor Outcome", disease="Lung Cancer"),
            civic_item("4", "Predictive", "Supports", "Resistance", therapies=["Cetuximab"]),
        ),
        "alphamissense_score": am_found(0.998),
        "score_calibration": calibration_found("moderate"),
        "mavedb_lookup": mavedb_found("abnormal"),
    }
    report = collect(KRAS, "COADREAD", ctx=ctx_for(tmp_path)).report
    calls = []
    for c in report.tool_calls:
        if c.tool == "score_calibration":
            inputs = {"model": "alphamissense", "score": 0.998}
            c = c.model_copy(update={"inputs": inputs, "inputs_hash": ToolCall.hash_inputs(inputs)})
        calls.append(c)
    return report, calls


def _selections(report: VariantReport) -> list[S.Selection]:
    by_id = {c.id: c for c in report.tool_calls}
    out = []
    for line in report.lines:
        cid = str(line.tool_call_id)
        if by_id[cid].tool == "score_calibration":  # the agent cites the score call
            cid = next(c.id for c in report.tool_calls if c.tool == "alphamissense_score")
        out.append(S.Selection(cid, line.source, line.source_record_id))
    return out


def _form(report: VariantReport) -> list[tuple[Any, ...]]:
    return [
        (
            x.line_id,
            x.section,
            x.source,
            x.source_record_id,
            x.tool_call_id,
            x.direction,
            x.strength,
            x.cancer_type_match,
            x.match_level,
            x.therapies,
            x.text,
        )
        for x in report.lines
    ]


# --------------------------------------------------------------------------- prompt


def test_selector_prompt_keeps_arm2_rules_and_work_plan() -> None:
    assert SP.ARM9_SYSTEM.startswith(SP.ARM2_PART)
    assert "Evidence rules (hard):" in SP.ARM2_PART and "Work plan:" in SP.ARM2_PART
    assert P.ARM2_SYSTEM.startswith(SP.ARM2_PART)
    assert "Part 2, summary" not in SP.ARM9_SYSTEM  # no lines, no summary
    assert '{"records": [...]}' in SP.ARM9_SYSTEM
    assert SP.MODEL == P.MODEL and SP.MAX_TURNS == P.MAX_TURNS == 25
    assert len(SP.prompt_sha256()) == 64


def test_parse_selections_dedupes_and_counts_malformed() -> None:
    data = {
        "records": [
            {"tool_call_id": "tc-1", "source": "CIViC", "source_record_id": "EID1"},
            {"tool_call_id": "tc-1", "source": "CIViC", "source_record_id": "EID1"},
            {"tool_call_id": "", "source": "CIViC", "source_record_id": "EID2"},
            "junk",
        ]
    }
    sels, bad = S.parse_selections(data)
    assert sels == [S.Selection("tc-1", "CIViC", "EID1")] and bad == 2
    assert S.parse_selections(None) == ([], 0)


def test_pmid_of() -> None:
    assert S.pmid_of("PMID:123") == S.pmid_of("123") == S.pmid_of("PMID:123:body:5") == "PMID:123"
    assert S.pmid_of("pmc999") == "PMC999" and S.pmid_of("EID5") is None


# --------------------------------------------------------------------------- render


def test_replay_writes_the_collectors_lines(fake: FakeTools, tmp_path: Path) -> None:
    report, calls = _collected(fake, tmp_path)
    assert {x.section for x in report.lines} >= {"known", "predicted", "measured", "therapy"}
    out = S.render(V, calls, _selections(report), ctx_for(tmp_path))
    assert not out.dropped and not out.gaps
    built = S.build_report(V, calls, out, ctx_for(tmp_path))
    assert _form(built) == _form(report)
    assert built.conflicts == report.conflicts
    assert built.report_id.startswith("arm9-VR-") and built.not_covered == []


def test_only_selected_records_are_written(fake: FakeTools, tmp_path: Path) -> None:
    report, calls = _collected(fake, tmp_path)
    civic = next(c for c in calls if c.tool == "civic_lookup")
    out = S.render(V, calls, [S.Selection(civic.id, "CIViC", "EID4")], ctx_for(tmp_path))
    assert [(d.section, d.source_record_id) for d in out.drafts] == [("therapy", "EID4")]
    assert out.drafts[0].therapies


def test_selection_drops_are_counted(fake: FakeTools, tmp_path: Path) -> None:
    report, calls = _collected(fake, tmp_path)
    civic = next(c for c in calls if c.tool == "civic_lookup")
    sels = [
        S.Selection("tc-not-logged", "CIViC", "EID1"),
        S.Selection(civic.id, "CIViC", "EID999"),
        S.Selection(next(c.id for c in calls if c.tool == "gnomad_lookup"), "gnomAD", "x"),
    ]
    out = S.render(V, calls, sels, ctx_for(tmp_path))
    assert [d["reason"] for d in out.dropped] == [
        "tool call not logged",
        "record not in the cited call's output",
        "the cited call found nothing",
    ]
    assert out.drafts == []


def test_prediction_without_calibration_is_a_gap(fake: FakeTools, tmp_path: Path) -> None:
    report, calls = _collected(fake, tmp_path)
    no_cal = [c for c in calls if c.tool != "score_calibration"]
    am = next(c for c in calls if c.tool == "alphamissense_score")
    out = S.render(V, no_cal, [S.Selection(am.id, "AlphaMissense", "KRAS G12D")], ctx_for(tmp_path))
    assert out.drafts == [] and out.gaps[0]["family"] == "alphamissense"
    assert "score_calibration" in out.gaps[0]["reason"]


def test_calibration_cite_resolves_to_the_score_call(fake: FakeTools, tmp_path: Path) -> None:
    report, calls = _collected(fake, tmp_path)
    cal = next(c for c in calls if c.tool == "score_calibration")
    out = S.render(V, calls, [S.Selection(cal.id, "AlphaMissense", "x")], ctx_for(tmp_path))
    assert out.resolved["from calibration"] == 1
    assert [d.tool_call_id for d in out.drafts] == [cal.id]  # the line cites the calibration


def test_batch_cite_resolves_to_its_lookup(fake: FakeTools, tmp_path: Path) -> None:
    report, calls = _collected(fake, tmp_path)
    civic = next(c for c in calls if c.tool == "civic_lookup")
    now = dt.datetime.now(dt.UTC)
    batch = ToolCall(
        id="tc-t-batch",
        tool="knowledge_batch",
        tool_version="knowledge_batch/1",
        inputs={},
        inputs_hash=ToolCall.hash_inputs({}),
        outputs={
            "status": "found",
            "variants": [{"id": "v1", "civic": {"tool_call_id": civic.id, "status": "found"}}],
            "evidence": [],
        },
        model_version=None,
        started_at=now,
        finished_at=now,
    )
    out = S.render(V, [*calls, batch], [S.Selection(batch.id, "CIViC", "EID1")], ctx_for(tmp_path))
    assert out.resolved["from batch"] == 1
    assert [(d.source_record_id, d.tool_call_id) for d in out.drafts] == [("EID1", civic.id)]


def test_tool_without_renderer_and_literature_without_litvar_are_gaps(
    fake: FakeTools, tmp_path: Path
) -> None:
    report, calls = _collected(fake, tmp_path)
    now = dt.datetime.now(dt.UTC)

    def call(cid: str, tool: str, inputs: dict[str, Any], outputs: dict[str, Any]) -> ToolCall:
        return ToolCall(
            id=cid,
            tool=tool,
            tool_version=f"{tool}/1",
            inputs=inputs,
            inputs_hash=ToolCall.hash_inputs(inputs),
            outputs={"status": "found", "evidence": [], **outputs},
            model_version=None,
            started_at=now,
            finished_at=now,
        )

    search = call("tc-s", "pubmed_search", {"query": "KRAS"}, {"items": [{"id": "PMID:7"}]})
    verify = call(
        "tc-v",
        "verify_citation",
        {"identifier": "PMID:7", "quote": "q"},
        {"identifier": "PMID:7", "verification": "verified"},
    )
    sels = [S.Selection("tc-s", "PubMed", "PMID:7"), S.Selection("tc-v", "PubMed", "PMID:7")]
    out = S.render(V, [*calls, search, verify], sels, ctx_for(tmp_path))
    reasons = [g["reason"] for g in out.gaps]
    assert reasons[0] == "no renderer: pubmed_search"
    assert reasons[1].startswith("no LitVar2 call")
    assert out.drafts == []


def test_literature_chain_is_replayed(fake: FakeTools, tmp_path: Path) -> None:
    fake.answers["litvar_lookup"] = {
        "status": "found",
        "items": [{"id": "PMID:1", "date": "2020-01-02"}],
        "evidence": [],
    }
    fake.answers["extract_passages"] = {
        "status": "found",
        "items": [
            {
                "id": "PMID:1",
                "date": "2020-01-02",
                "type": "article",
                "quote": "PMID:1 G12D.",
                "quote_at": {"field": "abstract", "start": 5, "end": 15},
            }
        ],
        "documents": [{"source": "PubMed"}],
        "evidence": [],
    }
    fake.answers["verify_citation"] = {
        "status": "found",
        "verification": "verified",
        "evidence": [],
    }
    report = collect(KRAS, "COADREAD", ctx=ctx_for(tmp_path)).report
    fixed = {
        "litvar_lookup": {"gene": "KRAS"},
        "extract_passages": {"doc_id": "PMID:1", "terms": ["G12D"]},
        "verify_citation": {"identifier": "PMID:1", "quote": "PMID:1 G12D."},
    }
    calls = [
        c.model_copy(
            update={"inputs": fixed[c.tool], "inputs_hash": ToolCall.hash_inputs(fixed[c.tool])}
        )
        if c.tool in fixed
        else c
        for c in report.tool_calls
    ]
    lit = next(x for x in report.lines if x.section == "literature")
    out = S.render(
        V, calls, [S.Selection(str(lit.tool_call_id), "PubMed", "PMID:1")], ctx_for(tmp_path)
    )
    assert [(d.source_record_id, d.tool_call_id) for d in out.drafts] == [
        (lit.source_record_id, lit.tool_call_id)
    ]


def test_relabel_marks_arm_9_and_9a() -> None:
    lines = [ArmResult(arm=9, run=1, item_id="a", name="a", extra={"turns": 3, "stop": "end_turn"})]
    res = [ArmResult(arm=3, run=1, item_id="a", name="a", extra={"actions": {}})]
    out = S.relabel(res, S.ARM_FIRST, lines)
    assert out[0].arm == 10 and out[0].extra["arm_label"] == "9a"
    assert out[0].extra["selector"]["turns"] == 3


# --------------------------------------------------------------------------- selector loop


class _Message:
    def __init__(self, text: str) -> None:
        from types import SimpleNamespace

        self.content = [{"type": "text", "text": text}]
        self.model = "claude-sonnet-5-5"
        self.usage = SimpleNamespace(
            input_tokens=100,
            output_tokens=50,
            cache_creation_input_tokens=0,
            cache_read_input_tokens=0,
            cache_creation=None,
        )
        self.stop_reason = "end_turn"
        self.id = "msg_1"


class _Client:
    """Answers at once (no tool use) with one selection of a call that was never made."""

    def __init__(self) -> None:
        self.params: list[dict[str, Any]] = []

    def create_message(self, params: dict[str, Any], **kw: Any) -> _Message:
        self.params.append(params)
        sel = {"tool_call_id": "tc-none", "source": "CIViC", "source_record_id": "EID1"}
        return _Message("Done.\n```json\n" + json.dumps({"records": [sel]}) + "\n```")


def test_run_selector_sends_the_selector_prompt_and_counts_drops(tmp_path: Path) -> None:
    from veritum.tools.base import ToolContext

    base = ToolContext(data_dir=tmp_path, cache_path=None, runs_dir=tmp_path / "runs")
    client = _Client()
    (res,) = S.run_selector(
        [V], client, run=1, run_label="t-arm9sel-r1", base_ctx=base, state_dir=tmp_path / "s"
    )
    assert client.params[0]["system"][0]["text"] == SP.ARM9_SYSTEM
    assert "Gene: KRAS" in json.dumps(client.params[0]["messages"][0]["content"])
    assert res.arm == 9 and res.status == "ok" and res.extra["turns"] == 1
    assert res.extra["dropped"][0]["reason"] == "tool call not logged"
    assert (res.report or {})["lines"] == [] and res.usage[0].role == "arm9-select"
    assert res.extra["prompt_sha256"] == SP.prompt_sha256()


# --------------------------------------------------------------------------- frozen prompt

FROZEN_SHA256 = "a0deae86c4f2a8529592d4ca5e11c41800a8437ad546fb60f42d28fdc1a42c32"


def test_selector_prompt_is_frozen() -> None:
    """Frozen on 2026-11-29, before the test runs."""
    assert SP.prompt_sha256() == FROZEN_SHA256


def test_arms_9_and_9a_are_judged_like_arms_3_and_5() -> None:
    from veritum.arms.schema import SUMMARY_ARMS
    from veritum.scoring.resolve import evidence_for

    assert {9, 10} <= set(SUMMARY_ARMS)
    report = {
        "lines": [{"line_id": "L01", "text": "t", "tool_call_id": "tc-1"}],
        "tool_calls": [],
        "not_covered": [],
    }
    for arm in (9, 10):
        assert evidence_for(arm, report, ["L01"], None) == evidence_for(5, report, ["L01"], None)


class _BatchClient(_Client):
    def __init__(self) -> None:
        super().__init__()
        self.submitted = 0

    def submit_batch(self, requests: list[dict[str, Any]], **kw: Any) -> str:
        self.submitted += 1
        self.ids = [r["custom_id"] for r in requests]
        return "b1"

    def batch_status(self, batch_id: str) -> Any:
        from types import SimpleNamespace

        return SimpleNamespace(processing_status="ended")

    def collect_batch(self, batch_id: str) -> Any:
        from types import SimpleNamespace

        return SimpleNamespace(cost_usd=0.0)

    def batch_messages(self, batch_id: str) -> dict[str, Any]:
        return {i: self.create_message({}) for i in self.ids}


def test_run_selector_batch_resumes_from_saved_state(tmp_path: Path) -> None:
    from veritum.tools.base import ToolContext

    base = ToolContext(data_dir=tmp_path, cache_path=None, runs_dir=tmp_path / "runs")
    kw: dict[str, Any] = {
        "run": 1,
        "run_label": "t-arm9sel-r1",
        "base_ctx": base,
        "state_dir": tmp_path / "s",
        "batch": True,
    }
    first = _BatchClient()
    (res,) = S.run_selector([V], first, **kw)
    assert first.submitted == 1 and res.extra["turns"] == 1
    again = _BatchClient()
    (res2,) = S.run_selector([V], again, **kw)
    assert again.submitted == 0  # every case was done in the saved state
    assert res2.extra["selections"] == res.extra["selections"]
    other = V.__class__(**{**V.__dict__, "item_id": "other", "name": "other"})
    with pytest.raises(ValueError, match="other cases"):
        S.run_selector([other], _BatchClient(), **kw)
