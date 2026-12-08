"""Post hoc multi-agent selector results (analysis/posthoc_team_selector_results.py) on
synthetic saved results and judgments."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from analysis import posthoc_team_selector_results as B
from veritum.arms.schema import ArmResult, UsageRow, save_result
from veritum.scoring.judge import JudgedSummary, Verdict

ITEMS = [f"TCGA:S{i}:chr1:{1000 + i}:G:T" for i in range(6)]


def _verdicts(arm: int, name: str, judge: str, supported: int, total: int) -> list[Verdict]:
    return [
        Verdict(
            arm=arm,
            run=1,
            name=name,
            sentence_id=f"S{k:02d}",
            text="t",
            verdict="supported" if k < supported else "unsupported",
            reason="",
            judge=judge,
        )
        for k in range(total)
    ]


def _judged(arm: int, item: str, judge: str, supported: int, total: int = 4) -> JudgedSummary:
    name = item.replace(":", "_")
    return JudgedSummary(
        arm=arm,
        run=1,
        name=name,
        item_id=item,
        judge=judge,
        model="m",
        verdicts=_verdicts(arm, name, judge, supported, total),
        headline="",
        headline_reason="",
        usage={},
        cost_usd=0.0,
        sentences_sent=total,
    )


def _lines(arm: int, item: str, cost: float, cap_hit: bool = False) -> ArmResult:
    calls = [{"id": "tc-c", "tool": "civic_lookup", "outputs": {"status": "found", "x": "EID1"}}]
    lines = [{"line_id": "L01", "section": "known", "source": "CIViC", "source_record_id": "EID1"}]
    agents = {
        "knowledge": {"turns": 25 if cap_hit else 4, "cap_hit": cap_hit, "stop": "end_turn"},
        "literature": {"turns": 6, "cap_hit": False, "stop": "end_turn"},
    }
    return ArmResult(
        arm=arm,
        run=1,
        item_id=item,
        name=item.replace(":", "_"),
        report={"lines": lines, "tool_calls": calls},
        usage=[UsageRow(role="sel", cost_usd=cost)],
        extra={
            "turns": 10,
            "max_turns": 50,
            "stop": "end_turn",
            "selections": [{"tool_call_id": "tc-c", "source": "CIViC", "source_record_id": "EID1"}],
            "agents": agents if arm == 11 else {},
            "dropped": [],
            "gaps": [{"tool": "avi_score", "reason": "no cal"}] if arm == 11 else [],
            "rendered": [{"lines": 1}],
        },
    )


def test_names_and_pairs_match_the_addendum() -> None:
    assert B.name(12) == "11a" and B.name(10) == "9a" and B.name(11) == "11"
    assert [(B.name(a), B.name(b)) for a, b in B.PAIRS] == [
        ("11", "9"),
        ("11", "6"),
        ("11", "5"),
        ("11a", "9a"),
        ("11", "11a"),
    ]


def test_paired_rows_cover_both_judges_and_skip_missing_arms() -> None:
    judged = [
        _judged(arm, item, judge, sup)
        for judge in ("gemini", "opus")
        for item in ITEMS
        for arm, sup in ((11, 4), (9, 3), (12, 4), (10, 4))
    ]
    rows = B.paired_rows(judged, set(ITEMS))
    # arms 5 and 6 have no judgments here: their pairs are left out.
    assert len(rows) == 6
    labels = json.dumps(rows)
    assert "arm11" in labels and "arm11a" in labels and "arm9a" in labels
    assert "arm6" not in labels and "arm5" not in labels


def test_cost_rows_total_specialists_plus_s5() -> None:
    lines11 = [_lines(11, ITEMS[0], 0.08)]
    lines9 = [_lines(9, ITEMS[0], 0.03)]
    s5 = ArmResult(
        arm=11, run=1, item_id=ITEMS[0], name="V", usage=[UsageRow(role="s", cost_usd=0.02)]
    )
    first = ArmResult(arm=12, run=1, item_id=ITEMS[0], name="V", usage=[])
    rows = {r["arm"]: r for r in B.cost_rows([s5, first], lines9, lines11)}
    assert rows["arm 11 total"]["per_variant_run"] == 0.1
    assert rows["arm 11a summary (extra)"]["cost_usd"] == 0
    assert "arm 9 total" not in rows  # arm 9 has no summary result here


def test_cap_rows_count_one_specialist_at_its_own_cap() -> None:
    caps = B.cap_rows([_lines(11, ITEMS[0], 0.1, cap_hit=True), _lines(11, ITEMS[1], 0.1)])
    assert caps["agent_runs"] == 4
    assert caps["agent_cap_hits"] == 1 and caps["variant_runs_with_cap_hit"] == 1
    assert caps["agent_errors"] == 0


def test_s5_rows_name_the_four_summary_arms() -> None:
    rs = [
        ArmResult(arm=a, run=1, item_id=ITEMS[0], name="V", report={"summary": [{}]})
        for a in (9, 10, 11, 12)
    ]
    assert [r["arm"] for r in B.s5_rows(rs)] == ["9", "9a", "11", "11a"]


def _write_judged(path: Path, js: list[JudgedSummary]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(j.to_dict()) + "\n" for j in js))


def test_analyse_end_to_end_on_synthetic_runs(tmp_path: Path) -> None:
    folder = tmp_path / "bench"
    folder.mkdir()
    (folder / "s13_subset.tsv").write_text("item_id\n" + "".join(f"{i}\n" for i in ITEMS))
    refs = {"civic": [{"source_record_id": "EID1", "match_level": "exact"}]}
    (folder / "references.jsonl").write_text(
        "".join(json.dumps({"item_id": i, "references": refs}) + "\n" for i in ITEMS)
    )
    runs = tmp_path / "runs"
    for arm, sub in ((9, "s14-test"), (11, "s14b-test")):
        lines_dir = runs / sub / "arms" / "lines" / "run1"
        lines_dir.mkdir(parents=True)
        for item in ITEMS:
            r = _lines(arm, item, 0.05)
            (lines_dir / f"{r.name}.json").write_text(r.model_dump_json())
            for summ in (arm, arm + 1):
                report: dict[str, Any] = {
                    **(r.report or {}),
                    "summary": [{"sentence_id": "S00", "cites": ["L01"], "text": "x"}],
                }
                save_result(
                    runs / sub / "arms",
                    r.model_copy(
                        update={
                            "arm": summ,
                            "report": report,
                            "usage": [UsageRow(role="s5", cost_usd=0.01)],
                            "extra": {},
                        }
                    ),
                )
        for judge in ("gemini", "opus"):
            _write_judged(
                runs / sub / f"scored-{judge}" / "judgments.jsonl",
                [_judged(a, i, judge, 3 if a < 11 else 4) for i in ITEMS for a in (arm, arm + 1)],
            )
    data = B.analyse(runs, folder, None)
    assert data["variants"] == 6
    assert data["variant_runs"]["arm 11 lines"] == 6 and data["variant_runs"]["arm 11a"] == 6
    support = {(r["judge"], r["arm"]): r for r in data["support"]}
    assert support[("opus", "11")]["supported_pct"] == 100.0
    assert support[("gemini", "9a")]["supported_pct"] == 75.0
    # 11-9, 11a-9a, 11-11a per judge; no arms 5 or 6 here.
    pairs = {(r["measure"], r["a"], r["b"]): r for r in data["paired"]}
    assert len(pairs) == 6
    p = pairs[("citation support (opus)", "arm11", "arm9")]
    assert p["diff"] == 0.25 and p["n_units"] == 6
    recall = {r["source"]: r for r in data["recall"]}
    assert recall["civic"]["arm 11"] == "6/6 (100.0)"
    assert recall["civic"]["arm 9"] == "6/6 (100.0)"
    assert data["caps_11"]["agent_runs"] == 12
    assert {r["arm"] for r in data["totals"]} == {"arm 11", "arm 9"}
    assert data["gaps_11"] == [{"tool": "avi_score", "reason": "no cal", "selections": 6}]
    cost = {r["arm"]: r for r in data["cost"]}
    assert cost["arm 11 total"]["per_variant_run"] == 0.06
    md = B.tables(data)
    assert "## Paired differences" in md and "Multi-agent selector results" in md
