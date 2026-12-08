"""Post hoc collector-line fidelity sampling, judge items and report helpers."""

from __future__ import annotations

from typing import Any

from analysis import posthoc_line_fidelity
from veritum.arms.schema import ArmResult
from veritum.scoring.judge import JudgedSummary, Verdict
from veritum.scoring.resolve import MAX_CHARS


def _call(cid: str, outputs: Any, tool: str = "civic_lookup") -> dict[str, Any]:
    return {"id": cid, "tool": tool, "inputs": {"q": 1}, "outputs": outputs}


def _line(lid: str, section: str, cid: str, **kw: Any) -> dict[str, Any]:
    return {
        "line_id": lid,
        "section": section,
        "tool_call_id": cid,
        "text": f"line {lid}",
        "source_record_id": kw.pop("rid", "EID390"),
        **kw,
    }


def _result(name: str, lines: list[dict[str, Any]], calls: list[dict[str, Any]]) -> ArmResult:
    report = {
        "query": {"gene": "TP53", "protein_change": "R248Q", "chrom": "chr17", "pos": 1},
        "cancer_type": "BRCA",
        "lines": lines,
        "tool_calls": calls,
    }
    return ArmResult(
        arm=4, run=1, item_id=name, name=name, run_label="x", status="ok", report=report
    )


def test_allocate_floor_and_proportional() -> None:
    counts = {"a": 800, "b": 190, "c": 5, "d": 5}
    alloc = posthoc_line_fidelity.allocate(counts, 100)
    assert sum(alloc.values()) == 100
    assert alloc["c"] == 5 and alloc["d"] == 5  # all of a small section
    assert alloc["a"] > alloc["b"] >= 10
    assert all(alloc[s] <= counts[s] for s in counts)


def test_allocate_never_above_population() -> None:
    assert posthoc_line_fidelity.allocate({"a": 3, "b": 4}, 100) == {"a": 3, "b": 4}


def test_sample_is_stratified_and_seeded() -> None:
    lines = [
        {"item_id": f"v{i}", "name": f"v{i}", "line": {"line_id": "L01", "section": s}}
        for i, s in enumerate(["known"] * 50 + ["germline"] * 12)
    ]
    one = posthoc_line_fidelity.sample_lines(lines, 30, seed=1)
    two = posthoc_line_fidelity.sample_lines(lines, 30, seed=1)
    assert [posthoc_line_fidelity.key_of(x) for x in one] == [
        posthoc_line_fidelity.key_of(x) for x in two
    ]
    secs = [x["line"]["section"] for x in one]
    assert secs.count("germline") >= 10 and len(one) == 30


def test_line_sentence_appends_quote() -> None:
    line = {"text": "Literature: PMID:1.", "quote": {"identifier": "PMID:1", "sentence": "R248Q."}}
    assert (
        posthoc_line_fidelity.line_sentence(line) == 'Literature: PMID:1. Quote (PMID:1): "R248Q."'
    )
    assert posthoc_line_fidelity.line_sentence({"text": "t", "quote": None}) == "t"


def test_items_judge_raw_call_and_set_apart_no_output() -> None:
    big = {"status": "found", "items": ["x" * (MAX_CHARS + 50)]}
    calls = [
        _call("c1", {"status": "found", "evidence_id": "390"}),
        _call("c2", {"status": "not_found"}),
        _call("c3", big),
    ]
    lines = [
        _line("L01", "known", "c1"),
        _line("L02", "known", "c2"),
        _line("L03", "therapy", "c3"),
        _line("L04", "known", "missing"),
    ]
    sample = posthoc_line_fidelity.all_lines([_result("v1", lines, calls)])
    items, apart = posthoc_line_fidelity.line_items(sample)
    assert [it.name for it in items] == ["v1--L01", "v1--L03"]
    assert {a["why"] for a in apart} == {"status not_found", "no logged tool call"}
    ev = items[0].sentences[0].evidence
    assert '"inputs": {"q": 1}' in ev.items[0]["content"] and ev.truncated == 0
    assert items[1].sentences[0].evidence.truncated == 1
    assert items[0].arm == 4 and items[0].sentences[0].cites == ["c1"]


def test_record_in_kept_and_excerpt() -> None:
    line = _line("L01", "known", "c1", rid="EID390")
    call = _call("c1", {"status": "found", "pad": "y" * 50, "evidence_id": "390"})
    assert posthoc_line_fidelity.record_in_kept(line, call)
    assert '"390"' in posthoc_line_fidelity.excerpt(line, call, n=40)
    far = _call("c1", {"pad": "y" * (MAX_CHARS + 10), "evidence_id": "390"})
    assert not posthoc_line_fidelity.record_in_kept(line, far)


def test_wilson() -> None:
    lo, hi = posthoc_line_fidelity.wilson(9, 10)
    assert 0.55 < lo < 0.6 and 0.98 < hi <= 1.0


def _judged(judge: str, name: str, verdict: str) -> JudgedSummary:
    v = Verdict(4, 1, name, "L01", "t", verdict, "why", judge)
    return JudgedSummary(4, 1, name, name, judge, None, [v], "not_stated", "", {}, 0.01, 1)


def test_section_rows_unsupported_and_agreement() -> None:
    calls = [
        _call("c1", {"status": "found"}),
        _call("c2", {"status": "found", "x": "y" * MAX_CHARS}),
    ]
    lines = [_line("L01", "known", "c1"), _line("L02", "therapy", "c2")]
    sample = posthoc_line_fidelity.all_lines([_result("v1", lines, calls)])
    judged = [
        _judged("gemini", "v1--L01", "supported"),
        _judged("opus", "v1--L01", "supported"),
        _judged("gemini", "v1--L02", "unsupported"),
        _judged("opus", "v1--L02", "supported"),
    ]
    rows = posthoc_line_fidelity.section_rows(sample, judged, {"known": 10, "therapy": 30})
    allg = next(r for r in rows if r["judge"] == "gemini" and r["section"] == "all")
    assert allg["supported"] == 1 and allg["judged"] == 2 and allg["cut"] == 1
    assert allg["pct_without_cut"] == 100.0
    assert allg["pct_weighted"] == 25.0  # known 100% x 10 + therapy 0% x 30
    bad = posthoc_line_fidelity.unsupported(sample, judged)
    assert [b["key"] for b in bad] == ["v1--L02"] and bad[0]["cut"]
    assert bad[0]["verdicts"] == {"gemini": "unsupported", "opus": "supported"}
    assert "## 1. v1--L02" in posthoc_line_fidelity.unsupported_md(bad, "T", "I")
    assert posthoc_line_fidelity.agreement(sample, judged) == {
        "gemini_s_opus_s": 1,
        "gemini_n_opus_s": 1,
    }


def test_missing_tokens_found_in_another_call() -> None:
    calls = [
        _call("c1", {"status": "found", "likelihood_ratio": 17.8}, tool="score_calibration"),
        _call("c2", {"status": "found", "avi_phred": 28.41}, tool="avi_score"),
    ]
    line = _line("L01", "predicted", "c1")
    line["text"] = "Phred 28.4 on ENST00000373001.4; likelihood ratio 17.8; sha 0516cfd71c07."
    x = posthoc_line_fidelity.all_lines([_result("v1", [line], calls)])[0]
    miss, other = posthoc_line_fidelity.missing_tokens(x)
    assert miss == ["0516cfd71c07", "28.4", "enst00000373001.4"]
    assert other == ["28.4"]
