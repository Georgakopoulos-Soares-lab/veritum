"""The summary pipeline with a scripted LLM (no API calls)."""

from __future__ import annotations

import inspect
import json
import re
from pathlib import Path
from typing import Any

import pytest
from summary_fakes import ScriptedCaller, all_supported, make_report, sentences
from typer.testing import CliRunner

from veritum.cli import app
from veritum.schemas.report import VariantReport
from veritum.summary import cli as summary_cli
from veritum.summary import pipeline
from veritum.summary.llm import LLMRequest
from veritum.summary.pipeline import summarize_report, summarize_reports, verifier_user
from veritum.summary.rules import RULES_VERSION

HOTSPOT = ("Cancer Hotspots v2 lists NRAS Q61 as a hotspot (142 of 422 mutations Q61K).", ["L01"])
RESIST = ("CIViC reports resistance to cetuximab plus chemotherapy in colorectal cancer.", ["L04"])
WRONG_NUMBER = ("Cancer Hotspots v2 lists 152 Q61K mutations at NRAS Q61.", ["L01"])
UNKNOWN = ("A sentence citing a line that is not there.", ["L99"])
PREDICTED_AS_FACT = ("Q61K is pathogenic with a score of 0.985.", ["L02"])


def summarizer(*items: tuple[str, list[str]]) -> Any:
    return lambda _r: sentences(*[(t, c, "finding") for t, c in items])


def verifier_rejecting(*sids: str) -> Any:
    def answer(request: LLMRequest) -> dict[str, Any]:
        out = all_supported(request)
        for v in out["verdicts"]:
            if v["sentence_id"] in sids:
                v["verdict"], v["reason"] = "unsupported", "Not in the cited line."
        return out

    return answer


def reviser(**rewrites: tuple[str, list[str]] | None) -> Any:
    def answer(_r: LLMRequest) -> dict[str, Any]:
        revs = []
        for sid, new in rewrites.items():
            if new is None:
                revs.append(
                    {
                        "sentence_id": sid,
                        "action": "drop",
                        "text": "",
                        "cites": [],
                        "kind": "finding",
                    }
                )
            else:
                revs.append(
                    {
                        "sentence_id": sid,
                        "action": "rewrite",
                        "text": new[0],
                        "cites": new[1],
                        "kind": "finding",
                    }
                )
        return {"revisions": revs, "new_sentences": []}

    return answer


def run(caller: ScriptedCaller, verify: bool = True) -> tuple[VariantReport, Any]:
    ((released, state),) = summarize_reports(
        [make_report()], verify=verify, run_label="test", caller=caller, write_traces=False
    )
    return released, state


def test_all_kept() -> None:
    caller = ScriptedCaller({"summarizer": summarizer(HOTSPOT, RESIST), "verifier": all_supported})
    report, _ = run(caller)
    assert [s.sentence_id for s in report.summary] == ["S01", "S02"]
    assert [(v.verdict, v.action) for v in report.verdicts] == [("supported", "kept")] * 2
    assert report.verdicts[0].checker_model == "claude-sonnet-5-5"
    assert report.models == ["claude-sonnet-5-5"]
    assert [r.role for r in caller.requests] == ["summarizer", "verifier"]


def test_rule_failure_is_revised_and_rechecked() -> None:
    fixed = ("AlphaMissense predicts Q61K is pathogenic (0.985).", ["L02"])
    caller = ScriptedCaller(
        {
            "summarizer": summarizer(HOTSPOT, RESIST, PREDICTED_AS_FACT),
            "verifier": all_supported,
            "revision": reviser(S03=fixed),
        }
    )
    report, state = run(caller)
    assert [r.role for r in caller.requests] == ["summarizer", "verifier", "revision", "verifier"]
    # the rule-failing sentence was never sent to the first verifier call
    assert '"S03"' not in caller.requests[1].params["messages"][0]["content"]
    revision_input = caller.requests[2].params["messages"][0]["content"]
    assert "[predicted]" in revision_input
    s03 = next(s for s in report.summary if s.sentence_id == "S03")
    assert s03.text == fixed[0]
    assert {v.sentence_id: v.action for v in report.verdicts}["S03"] == "revised"


def test_verifier_failure_dropped_after_revision_fails() -> None:
    caller = ScriptedCaller(
        {
            "summarizer": summarizer(HOTSPOT, RESIST),
            "verifier": verifier_rejecting("S01"),
            "revision": reviser(S01=("Cancer Hotspots v2 lists NRAS Q61 as a hotspot.", ["L01"])),
        }
    )
    report, state = run(caller)
    assert [s.sentence_id for s in report.summary] == ["S02"]
    dropped = {v.sentence_id: v for v in report.verdicts}["S01"]
    assert (dropped.verdict, dropped.action) == ("unsupported", "dropped")


def test_unknown_ids_and_numbers() -> None:
    caller = ScriptedCaller(
        {
            "summarizer": summarizer(HOTSPOT, RESIST, UNKNOWN, WRONG_NUMBER),
            "verifier": all_supported,
            "revision": reviser(S04=None),
        }
    )
    report, state = run(caller)
    assert [s.sentence_id for s in report.summary] == ["S01", "S02"]
    verdicts = {v.sentence_id: v for v in report.verdicts}
    assert verdicts["S03"].checker_model == RULES_VERSION and verdicts["S03"].action == "dropped"
    assert verdicts["S04"].action == "dropped" and "Numbers" in verdicts["S04"].reason
    # the fatal one never reached the revision round
    assert "S03" not in caller.requests[2].params["messages"][0]["content"].split("<failed>")[1]


def test_summary_level_failure_adds_a_sentence() -> None:
    def revision(_r: LLMRequest) -> dict[str, Any]:
        return {
            "revisions": [],
            "new_sentences": [{"text": RESIST[0], "cites": RESIST[1], "kind": "finding"}],
        }

    caller = ScriptedCaller(
        {"summarizer": summarizer(HOTSPOT), "verifier": all_supported, "revision": revision}
    )
    report, state = run(caller)
    assert [s.sentence_id for s in report.summary] == ["S01", "S02"]
    assert {v.sentence_id: v.action for v in report.verdicts}["S02"] == "revised"
    assert state.unresolved == []


def test_no_verify_is_arm_3() -> None:
    caller = ScriptedCaller(
        {
            "summarizer": summarizer(HOTSPOT, RESIST, PREDICTED_AS_FACT),
            "revision": reviser(S03=None),
        }
    )
    report, _ = run(caller, verify=False)
    assert [r.role for r in caller.requests] == ["summarizer", "revision"]
    assert [s.sentence_id for s in report.summary] == ["S01", "S02"]
    assert [(v.sentence_id, v.action) for v in report.verdicts] == [("S03", "dropped")]


def test_empty_summary_is_released() -> None:
    caller = ScriptedCaller(
        {"summarizer": lambda _r: None, "verifier": all_supported, "revision": lambda _r: None}
    )
    report, state = run(caller)
    assert report.summary == [] and report.lines and state.errors


def test_verifier_sees_only_cited_lines() -> None:
    from veritum.summary.context import ReportContext
    from veritum.summary.rules import Draft

    ctx = ReportContext.from_report(make_report())
    text = verifier_user(ctx, [Draft("S01", "x", ["L04"], "finding")])
    assert "EID2189" in text and "EID1226" not in text and "Write the summary" not in text
    assert "Tumor cancer type: COAD" in text


def test_summarize_report_signature(monkeypatch: pytest.MonkeyPatch) -> None:
    sig = inspect.signature(summarize_report)
    assert list(sig.parameters) == ["report", "verify", "run_label", "cache"]
    assert sig.parameters["verify"].default is True and sig.parameters["cache"].default is True
    assert sig.parameters["run_label"].kind is inspect.Parameter.KEYWORD_ONLY
    caller = ScriptedCaller({"summarizer": summarizer(HOTSPOT, RESIST), "verifier": all_supported})
    monkeypatch.setattr(pipeline, "make_caller", lambda *a, **k: caller)
    monkeypatch.setattr(pipeline, "write_trace", lambda *a, **k: None)
    pipeline._CALLERS.clear()
    out = summarize_report(make_report(), run_label="t", cache=True)
    assert isinstance(out, VariantReport) and len(out.summary) == 2


def test_cli_summarize_folder(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    src = tmp_path / "in"
    src.mkdir()
    (src / "a.json").write_text(make_report().model_dump_json())
    (src / "batch_summary.json").write_text("{}")
    caller = ScriptedCaller({"summarizer": summarizer(HOTSPOT, RESIST), "verifier": all_supported})
    monkeypatch.setattr(summary_cli, "make_caller", lambda *a, **k: caller)
    monkeypatch.setattr(pipeline, "write_trace", lambda *a, **k: None)
    out = tmp_path / "out"
    result = CliRunner().invoke(app, ["summarize", "--batch", str(src), "--out-dir", str(out)])
    assert result.exit_code == 0, result.output
    released = VariantReport.model_validate_json((out / "a.json").read_text())
    assert len(released.summary) == 2
    rows = json.loads((out / "summary_rows.json").read_text())
    assert rows[0]["actions"] == {"kept": 2}
    tsv = tmp_path / "list.tsv"
    tsv.write_text("report\nin/a.json\n")
    assert summary_cli.report_paths(tsv) == [(src / "a.json").resolve()]


def test_request_ids_are_batch_safe() -> None:
    caller = ScriptedCaller({"summarizer": summarizer(HOTSPOT, RESIST), "verifier": all_supported})
    run(caller)
    assert all(re.fullmatch(r"[A-Za-z0-9_-]{1,64}", r.custom_id) for r in caller.requests)
