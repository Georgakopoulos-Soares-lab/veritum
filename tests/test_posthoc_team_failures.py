"""Post hoc team analysis: taxonomy, samples, hybrid comparison, gathered-evidence SOP score and
the corrected literature diagnostic (saved-output fixtures; no API)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from analysis import posthoc_team_failures as B
from veritum.arms.schema import ArmResult, UsageRow
from veritum.scoring.judge import JUDGE_FAILED, JudgedSummary, Verdict

QUERY = {"chrom": "chr1", "pos": 114713909, "ref": "G", "alt": "T", "protein_change": "Q61K"}


def _call(cid: str, tool: str, outputs: dict[str, Any]) -> dict[str, Any]:
    return {"id": cid, "tool": tool, "outputs": outputs}


def report6() -> dict[str, Any]:
    lines = [
        {
            "line_id": "L01",
            "section": "known",
            "source": "CIViC",
            "source_record_id": "EID1",
            "citations": ["tc-1"],
            "text": "CIViC EID1: oncogenic.",
        },
        {
            "line_id": "L02",
            "section": "predicted",
            "source": "AVI",
            "source_record_id": "AVI",
            "citations": ["tc-2"],
            "text": "AVI Phred 30.5, a high score.",
        },
        {
            "line_id": "L03",
            "section": "tumor_context",
            "source": "selection_level",
            "source_record_id": "sel",
            "citations": ["tc-missing"],
            "text": "Selection moderate.",
        },
        {
            "line_id": "L04",
            "section": "literature",
            "source": "PubMed",
            "source_record_id": "PMID:5",
            "citations": [],
            "text": "A study.",
        },
    ]
    summary = [
        {"sentence_id": "S01", "text": "CIViC EID1 calls it oncogenic.", "cites": ["L01"]},
        {"sentence_id": "S02", "text": "AVI Phred 30.5 is a small score.", "cites": ["L02"]},
        {"sentence_id": "S03", "text": "Selection is moderate.", "cites": ["L03"]},
        {"sentence_id": "S04", "text": "AVI gives 0.9991 for this change.", "cites": ["L01"]},
        {"sentence_id": "S05", "text": "A study exists.", "cites": ["L04"]},
        {"sentence_id": "S06", "text": "x", "cites": ["L01"]},
    ]
    calls = [
        _call("tc-1", "civic_lookup", {"items": [{"evidence_id": "EID1", "citation_id": "99"}]}),
        _call("tc-2", "avi_score", {"phred": 30.5, "percentile": 0.9991}),
        _call("tc-3", "gnomad_lookup", {"status": "not_found"}),
    ]
    return {"query": QUERY, "lines": lines, "summary": summary, "tool_calls": calls}


def result(arm: int = 6, report: dict[str, Any] | None = None, run: int = 1) -> ArmResult:
    return ArmResult(
        arm=arm,
        run=run,
        item_id="X1",
        name="V1",
        report=report if report is not None else report6(),
        usage=[UsageRow(role="r", cost_usd=0.2)],
        extra={"actions": {"kept": 2, "revised": 1}, "first_draft_sentences": 3},
    )


def verdict(
    sid: str, v: str, judge: str = "gemini", unresolved: list[str] | None = None
) -> Verdict:
    return Verdict(6, 1, "V1", sid, "t", v, f"reason {sid}", judge, unresolved or [])


def judged(verdicts: list[Verdict], judge: str = "gemini", arm: int = 6) -> JudgedSummary:
    for v in verdicts:
        v.arm = arm
    return JudgedSummary(arm, 1, "V1", "X1", judge, None, verdicts, "", "", {}, 0.0, len(verdicts))


def test_sentence_tokens() -> None:
    toks = B.sentence_tokens("EID12, PMID: 34 and 0.25 in 2025 at 114713909; 61 and 432.", QUERY)
    assert toks == {"eid12", "pmid:34", "0.25", "432"}


def test_classify_each_category() -> None:
    r = result()
    s = {x["sentence_id"]: x for x in r.report["summary"]}  # type: ignore[index]
    cut = {(6, 1, "V1", "S06")}
    cat = {
        sid: B.classify(r, s[sid], verdict(sid, "unsupported").__dict__, cut)[0]
        for sid in ("S01", "S02", "S04", "S06")
    }
    assert cat == {
        "S01": "added words",
        "S02": "added words",
        "S04": "wrong record",  # 0.9991 is in tc-2's output, not in L01's call
        "S06": "cut record",
    }
    missing = verdict("S03", "unsupported", unresolved=["tc-missing (cited by L03; not a ...)"])
    assert B.classify(r, s["S03"], missing.__dict__, cut)[0] == "wrong record"
    no_call = verdict("S05", "unsupported", unresolved=["L04 (the line cites no tool call)"])
    assert B.classify(r, s["S05"], no_call.__dict__, cut)[0] == "parse failure"
    failed = verdict("S01", JUDGE_FAILED)
    assert B.classify(r, s["S01"], failed.__dict__, cut)[0] == "parse failure"
    bad_cite = {"sentence_id": "S09", "text": "y", "cites": ["L77"]}
    assert B.classify(r, bad_cite, verdict("S09", "unsupported").__dict__, set())[0] == (
        "wrong record"
    )


def test_cited_and_other_bundle_arm_uses_tool_call_id() -> None:
    rep = {
        "lines": [
            {"line_id": "L01", "tool_call_id": "c1", "text": "a"},
            {"line_id": "L02", "tool_call_id": "c2", "text": "b"},
        ],
        "tool_calls": [_call("c1", "t", {"v": "111"}), _call("c2", "t", {"v": "222"})],
    }
    cited, other = B.cited_and_other(result(arm=5, report=rep), ["L01"])
    assert "111" in cited and "222" not in cited and "222" in other


def test_taxonomy_rows_and_samples() -> None:
    r = result()
    j = judged(
        [verdict("S01", "supported"), verdict("S02", "unsupported"), verdict("S04", "contradicted")]
    )
    entries = B.taxonomy([j, j], [r])  # a repeated judgment counts once
    assert [(e["sentence_id"], e["category"]) for e in entries] == [
        ("S02", "added words"),
        ("S04", "wrong record"),
    ]
    assert entries[0]["cited_lines"][0]["line_id"] == "L02"
    (row,) = B.taxonomy_rows(entries)
    assert row["not supported"] == 2 and row["wrong record"] == 1 and row["added words %"] == 50
    many = [dict(entries[0], i=i) for i in range(40)] + [dict(entries[1], i=i) for i in range(2)]
    hand = B.hand_sample(many, 30, seed=1)
    assert len(hand) == 30 and hand[0]["sample_index"] == 1
    assert hand == B.hand_sample(many, 30, seed=1)
    strat = B.stratified_sample(many, 10, seed=1)
    cats = [e["category"] for e in strat]
    assert cats.count("wrong record") == 2 and cats.count("added words") == 10
    md = B.entries_md(entries, "T", "intro")
    assert md.startswith("# T") and "### 1. added words" in md


def test_one_quote() -> None:
    text = 'Paper: "First sentence." Then "second one." more'
    assert B.one_quote(text) == 'Paper: "First sentence." [...]'
    assert B.one_quote("no quotes here") == "no quotes here"
    assert B.one_quote('Title: "Only one."') == 'Title: "Only one."'


def test_support_paired_and_hybrid_rows() -> None:
    r6, r7 = result(6), result(7)
    j6 = judged([verdict("S01", "supported"), verdict("S02", "unsupported")], arm=6)
    j7 = judged([verdict("S01", "supported"), verdict("S02", "supported")], arm=7)
    rows = B.support_rows([j6, j7], [r6, r7], {"X1"}, (6, 7))
    by_arm = {(x["judge"], x["arm"]): x for x in rows}
    assert by_arm[("gemini", 6)]["supported_pct"] == 50.0
    assert by_arm[("gemini", 7)]["supported_pct"] == 100.0
    assert by_arm[("gemini", 6)]["sentences"] == 2
    pairs = B.hybrid_paired_rows([j6, j7], {"X1"})
    assert pairs[0]["a"] == "arm7" and pairs[0]["b"] == "arm6" and pairs[0]["diff"] == 0.5
    (h,) = B.hybrid_rows([r7])
    assert h["arm"] == 7 and h["kept"] == 2 and h["revised"] == 1 and h["cost_usd"] == 0.2


def _horak(folder: Path, truth: str) -> None:
    row = {
        "chrom": "chr1",
        "start": 114713909,
        "ref": "G",
        "alt": "T",
        "liftover_status": "ok",
        "oncogenicity": truth,
    }
    (folder / "horak.jsonl").write_text(json.dumps(row) + "\n")


def test_gathered_sop_and_rows(tmp_path: Path) -> None:
    rep = report6()
    base = B.sop_score(rep)
    got = B.gathered_sop(rep)
    assert "OP4" not in base.met and "OP4" in got.met and got.points == base.points + 1
    cited = dict(rep, not_covered=[{"tool_call_id": "tc-3"}])  # the collector's route
    assert B.gathered_sop(cited).met == B.sop_score(cited).met  # nothing added twice
    found = dict(rep, tool_calls=[_call("g", "gnomad_lookup", {"status": "not_covered"})])
    assert B.gathered_sop(found).met == B.sop_score(found).met  # not covered is not absence
    _horak(tmp_path, "Likely oncogenic")
    rep_lo = dict(
        rep,
        lines=[
            *rep["lines"],
            {
                "line_id": "L09",
                "section": "known",
                "source": "ClinVar",
                "source_record_id": "7",
                "direction": "supports_oncogenic",
                "text": "ClinVar",
            },
        ],
    )
    rep_lo["lines"].append(
        {
            "line_id": "L10",
            "section": "predicted",
            "source": "AlphaMissense",
            "source_record_id": "am",
            "direction": "supports_oncogenic",
            "text": "AlphaMissense pathogenic",
        }
    )
    rows = B.gathered_rows([result(6, rep_lo), result(4, report6())], tmp_path)
    six = next(x for x in rows if x["arm"] == 6)
    assert B.sop_score(rep_lo).sop_class == "uncertain"  # OS1 4 + OP1 1 = 5
    assert six["class_changes"] == 1 and six["agree_gathered"] == 1 and six["agree_reported"] == 0
    assert six["changed"][0]["gathered"] == "likely_oncogenic"


def test_corrected_literature_rows(tmp_path: Path) -> None:
    refs = {"literature": [{"pmid": "99"}, {"pmid": "100"}]}
    (tmp_path / "references.jsonl").write_text(json.dumps({"item_id": "X1", "references": refs}))
    (row,) = B.corrected_literature_rows([result(6)], tmp_path)
    assert row["records"] == 2 and row["in_tool_outputs_prespecified"] == 0
    assert row["in_tool_outputs_corrected"] == 1 and row["in_report"] == 0
