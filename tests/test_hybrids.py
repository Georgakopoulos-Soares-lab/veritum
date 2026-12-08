"""Post hoc hybrid arms 7 (6+V) and 8 (C+W): adapters and stages with scripted callers (no API)."""

from __future__ import annotations

import dataclasses
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from veritum.arms import hybrids as H
from veritum.arms.calls import Request, Result
from veritum.arms.inputs import ArmVariant
from veritum.arms.schema import SUMMARY_ARMS, ArmResult, LLMReport
from veritum.scoring.resolve import evidence_for
from veritum.summary.llm import LLMRequest, LLMResult

QUERY = {"chrom": "chr1", "pos": 114713909, "ref": "G", "alt": "T", "gene": "NRAS"}
QUERY["protein_change"] = "Q61K"


def arm6_result() -> ArmResult:
    lines = [
        {
            "line_id": "L01",
            "section": "known",
            "source": "CIViC",
            "source_record_id": "EID1",
            "citations": ["tc-1"],
            "direction": "supports_oncogenic",
            "cancer_type_match": "same",
            "text": "CIViC EID1 lists NRAS Q61K as oncogenic in COAD.",
        },
        {
            "line_id": "L02",
            "section": "predicted",
            "source": "AlphaMissense",
            "source_record_id": "AM:chr1:114713909:G:T",
            "citations": ["tc-2"],
            "direction": "supports_oncogenic",
            "cancer_type_match": "not_applicable",
            "text": "AlphaMissense predicts the change is likely pathogenic.",
        },
    ]
    summary = [
        {"sentence_id": "S01", "text": "CIViC lists NRAS Q61K as oncogenic.", "cites": ["L01"]},
        {"sentence_id": "S02", "text": "Another record agrees.", "cites": ["L09"]},
        {"sentence_id": "S03", "text": "AlphaMissense predicts a small effect.", "cites": ["L02"]},
    ]
    report = LLMReport.model_validate(
        {
            "report_id": "arm6-V1",
            "arm": 6,
            "query": QUERY,
            "cancer_type": "COAD",
            "lines": lines,
            "summary": summary,
            "models": ["claude-opus-5-5"],
        }
    ).model_dump(mode="json")
    return ArmResult(arm=6, run=1, item_id="X1", name="V1", report=report)


class ScriptedS5:
    """Verifier: S03 unsupported in round 1, everything else supported; revision rewrites S03."""

    def __init__(self) -> None:
        self.roles: list[str] = []

    def call_many(self, requests: Sequence[LLMRequest]) -> dict[str, LLMResult]:
        out = {}
        for req in requests:
            self.roles.append(req.role)
            user = json.dumps(req.params)
            if req.role == "verifier":
                first = "S03" in user and "small effect" in user
                verdicts = [
                    {"sentence_id": sid, "verdict": "supported", "reason": "ok"}
                    for sid in ("S01", "S03")
                    if sid in user
                ]
                if first:
                    verdicts = [
                        v
                        if v["sentence_id"] != "S03"
                        else {"sentence_id": "S03", "verdict": "unsupported", "reason": "small"}
                        for v in verdicts
                    ]
                data: dict[str, Any] = {"verdicts": verdicts}
            else:
                data = {
                    "revisions": [
                        {
                            "sentence_id": "S03",
                            "action": "rewrite",
                            "text": "AlphaMissense predicts the change is likely pathogenic.",
                            "cites": ["L02"],
                        }
                    ]
                }
            out[req.custom_id] = LLMResult(req.custom_id, req.role, data, "claude-opus-5-5")
        return out


def test_6v_runs_s5_stages_on_arm6_summary() -> None:
    caller = ScriptedS5()
    (res,) = H.run_6v([arm6_result()], caller, run=1, run_label="t")
    assert res.arm == 7 and res.status == "ok" and res.report is not None
    LLMReport.model_validate({k: v for k, v in res.report.items() if k != "s5_outcomes"})
    texts = [s["text"] for s in res.report["summary"]]
    assert texts == [
        "CIViC lists NRAS Q61K as oncogenic.",
        "AlphaMissense predicts the change is likely pathogenic.",
    ]
    assert [s["sentence_id"] for s in res.report["summary"]] == ["S01", "S02"]
    actions = {o["draft_id"]: o["action"] for o in res.report["s5_outcomes"]}
    assert actions == {"S01": "kept", "S02": "dropped", "S03": "revised"}
    assert caller.roles == ["verifier", "revision", "verifier"]
    assert res.extra["first_draft_sentences"] == 3 and res.extra["verifier_flags"] == 1
    assert res.extra["actions"] == {"kept": 1, "dropped": 1, "revised": 1}
    assert res.report["lines"][0]["citations"] == ["tc-1"]  # arm 6's lines unchanged


def test_report_context_keeps_arm6_lines() -> None:
    report = LLMReport.model_validate(arm6_result().report)
    ctx = H.report_context(report)
    line = ctx.lines["L01"]
    assert line.quote is None and line.strength is None
    assert line.model_dump(mode="json", exclude_none=True)["citations"] == ["tc-1"]
    assert ctx.query.variant == "chr1:114713909:G:T" and ctx.not_covered == []


def arm4_report() -> dict[str, Any]:
    return {
        "report_id": "V1",
        "query": QUERY,
        "cancer_type": "COAD",
        "lines": [
            {
                "line_id": "L01",
                "section": "literature",
                "source": "PubMed",
                "source_record_id": "PMID:1:body:5",
                "tool_call_id": "tc-9",
                "quote": {"identifier": "PMID:1", "sentence": "Q61K activates NRAS."},
                "direction": "not_assessed",
                "strength": None,
                "cancer_type_match": "not_applicable",
                "text": "Literature: PMID:1 mentions Q61K (quoted).",
            },
            {
                "line_id": "L02",
                "section": "predicted",
                "source": "AVI",
                "source_record_id": "AVI:x",
                "tool_call_id": None,
                "direction": "supports_oncogenic",
                "strength": "moderate",
                "cancer_type_match": "not_applicable",
                "text": "AVI score high.",
            },
        ],
        "summary": [{"sentence_id": "S01", "text": "old", "cites": ["L01"], "kind": "finding"}],
    }


def test_writer_line_appends_quote_and_strength() -> None:
    lit, pred = (H.writer_line(x) for x in arm4_report()["lines"])
    assert lit.text.endswith('Quote (PMID:1): "Q61K activates NRAS."')
    assert lit.citations == ["tc-9"] and pred.citations == []
    assert pred.text == "AVI score high. Strength: moderate."


class ScriptedWriter:
    def __init__(self) -> None:
        self.requests: list[Request] = []

    def call_many(self, requests: Sequence[Request]) -> dict[str, Result]:
        self.requests += list(requests)
        data = {
            "sentences": [
                {"text": "A study quotes Q61K.", "cites": ["L01", "L01"], "kind": "finding"},
                {"text": "x", "cites": ["L07"], "kind": "odd"},
            ]
        }
        return {
            r.custom_id: Result(r.custom_id, r.role, data, "m", cost_usd=0.01) for r in requests
        }


def variant() -> ArmVariant:
    return ArmVariant(
        item_id="X1",
        name="V1",
        slice="test",
        chrom="chr1",
        pos=114713909,
        ref="G",
        alt="T",
        cancer_type="COAD",
        gene="NRAS",
        protein_change="Q61K",
        sample_id="S1",
    )


def test_cw_writes_summary_over_arm4_lines() -> None:
    arm4 = ArmResult(arm=4, run=1, item_id="X1", name="V1", report=arm4_report())
    writer = ScriptedWriter()
    (res,) = H.run_cw([arm4], {"X1": variant()}, writer, run=1, run_label="t")
    assert res.arm == 8 and res.status == "ok" and res.report is not None
    assert res.report["summary"] == [
        {"sentence_id": "S01", "text": "A study quotes Q61K.", "cites": ["L01"], "kind": "finding"},
        {"sentence_id": "S02", "text": "x", "cites": ["L07"], "kind": "finding"},
    ]
    assert res.report["lines"] == arm4_report()["lines"]  # the judge sees arm 4's lines as is
    assert res.report["report_id"] == "arm8-V1" and res.usage[0].cost_usd == 0.01
    assert "Q61K activates NRAS." in json.dumps(writer.requests[0].params)
    # nothing from the writer: the report keeps its lines and has no summary
    empty = H.released_cw(arm4_report(), None)
    assert empty["summary"] == [] and empty["verdicts"] == []


def test_hybrid_arms_are_judged_like_their_evidence() -> None:
    assert {7, 8} <= set(SUMMARY_ARMS)
    six = arm6_result().report
    assert six is not None
    six["tool_calls"] = []
    ev7 = evidence_for(7, six, ["L01"], None)
    assert ev7.unresolved == ["tc-1 (cited by L01; not a logged tool call of this run)"]
    ev8 = evidence_for(8, arm4_report(), ["L01"], None)
    assert ev8.items[0]["kind"] == "report line" and not ev8.unresolved


def test_load_variants(tmp_path: Path) -> None:
    row = {"set": "test", **dataclasses.asdict(variant())}
    path = tmp_path / "inputs.jsonl"
    path.write_text(json.dumps(row) + "\n\n", "utf-8")
    assert H.load_variants(path) == {"X1": variant()}
