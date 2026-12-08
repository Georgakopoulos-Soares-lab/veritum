"""Post hoc single-agent selector diagnostics (analysis/posthoc_selector.py) on synthetic saved
results."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from analysis import posthoc_selector as A
from veritum.arms.schema import ArmResult, UsageRow

ITEM = "TCGA:S1:chr1:114713909:G:T"


def _refs(folder: Path) -> None:
    refs = {
        "civic": [
            {"source_record_id": "EID1", "match_level": "exact"},
            {"source_record_id": "EID2", "match_level": "exact"},
        ],
        "gnomad": {"status": "found"},
    }
    (folder / "references.jsonl").write_text(
        json.dumps({"item_id": ITEM, "references": refs}) + "\n"
    )


def _call(cid: str, tool: str, outputs: dict[str, Any]) -> dict[str, Any]:
    return {"id": cid, "tool": tool, "outputs": {"status": "found", **outputs}}


def _lines_result() -> ArmResult:
    calls = [
        _call("tc-c", "civic_lookup", {"items": [{"x": "EID1"}, {"x": "EID2"}]}),
        _call("tc-g", "gnomad_lookup", {"af": 0.1}),
    ]
    lines = [{"line_id": "L01", "section": "known", "source": "CIViC", "source_record_id": "EID1"}]
    return ArmResult(
        arm=9,
        run=1,
        item_id=ITEM,
        name="V1",
        report={"lines": lines, "tool_calls": calls},
        usage=[UsageRow(role="arm9-select", cost_usd=0.2)],
        extra={
            "turns": 3,
            "max_turns": 25,
            "stop": "end_turn",
            "selections": [
                {"tool_call_id": "tc-c", "source": "CIViC", "source_record_id": "EID1"},
                {"tool_call_id": "tc-g", "source": "gnomAD", "source_record_id": "x"},
            ],
            "dropped": [{"tool": "gnomad_lookup", "reason": "r1"}],
            "gaps": [
                {"tool": "avi_score", "reason": "no cal"},
                {"tool": "avi_score", "reason": "no cal"},
            ],
            "rendered": [{"lines": 1}],
        },
    )


def test_selector_rows_and_totals() -> None:
    rows = A.selector_rows([_lines_result()])
    assert rows[0]["selections"] == 2 and rows[0]["lines"] == 1 and not rows[0]["cap_hit"]
    t = A.totals(rows)
    assert t["cap_hits"] == 0 and t["gaps_sum"] == 2 and t["turns_max"] == 3
    assert A.reason_rows([_lines_result()], "gaps") == [
        {"tool": "avi_score", "reason": "no cal", "selections": 2}
    ]


def test_record_rows_tools_vs_selected_vs_lines(tmp_path: Path) -> None:
    _refs(tmp_path)
    rows = {r["source"]: r for r in A.record_rows([_lines_result()], [], tmp_path)}
    civic = rows["civic"]
    assert (civic["records"], civic["9_tools"], civic["9_selected"], civic["9_lines"]) == (
        2,
        2,
        1,
        1,
    )
    gnomad = rows["gnomad"]
    assert (gnomad["9_tools"], gnomad["9_selected"], gnomad["9_lines"]) == (1, 1, 0)
    assert rows["code_retrievable"]["records"] == 3


def test_cost_rows_project_batch() -> None:
    s5 = ArmResult(
        arm=10, run=1, item_id=ITEM, name="V1", usage=[UsageRow(role="s", cost_usd=0.1, batch=True)]
    )
    rows = {r["stage"]: r for r in A.cost_rows([_lines_result()], [s5])}
    assert rows["selector"]["batch_projection_per_variant_run"] == 0.1
    assert rows["summary arm 9a"]["batch_projection_per_variant_run"] == 0.1


def test_example_report() -> None:
    r = _lines_result()
    assert r.report is not None
    r.report["summary"] = [{"sentence_id": "S01", "cites": ["L01"], "text": "CIViC lists it."}]
    r.report["lines"][0] |= {"direction": "neutral", "cancer_type_match": "same", "text": "t"}
    md = A.example_report(r)
    assert "| L01 | known | CIViC | EID1 |" in md and "- S01 [L01] CIViC lists it." in md


def test_part_b_cost_rows_total_selector_plus_s5() -> None:
    from analysis import posthoc_selector_results as B

    lines = [_lines_result()]
    s5 = ArmResult(arm=9, run=1, item_id=ITEM, name="V1", usage=[UsageRow(role="s", cost_usd=0.1)])
    first = ArmResult(arm=10, run=1, item_id=ITEM, name="V1", usage=[])
    rows = {r["arm"]: r for r in B.cost_rows([s5, first], lines)}
    assert rows["arm 9 total"]["per_variant_run"] == 0.3
    assert rows["arm 9a summary (extra)"]["cost_usd"] == 0
    assert B.name(10) == "9a" and B.name(9) == "9"
