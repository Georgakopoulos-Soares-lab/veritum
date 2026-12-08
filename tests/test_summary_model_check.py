"""Post hoc summary-model check (analysis/summary_model_check.py) on a synthetic runs folder:
two variants, Claude and Gemini, arms 3 and 5, Opus judgments, traces and request logs. No model
call."""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

from analysis import summary_model_check
from veritum.arms.schema import ArmResult, UsageRow, save_result
from veritum.scoring.judge import JudgedSummary, Verdict

IDS = ["I1", "I2"]


def report(item: str, cites: list[list[str]]) -> dict[str, Any]:
    lines = [
        {
            "line_id": "L01",
            "section": "therapy",
            "source": "FDA label",
            "direction": "sensitivity",
            "cancer_type_match": "same",
            "text": "FDA label line.",
        },
        {"line_id": "L02", "section": "germline", "text": "Germline line."},
    ]
    summary = [
        {
            "sentence_id": f"S{k + 1:02d}",
            "text": f"Sentence {k + 1}.",
            "cites": c,
            "kind": "finding",
        }
        for k, c in enumerate(cites)
    ]
    return {"report_id": f"VR-{item}", "lines": lines, "summary": summary}


def arm_result(arm: int, item: str, cites: list[list[str]], flags: int = 0) -> ArmResult:
    return ArmResult(
        arm=arm,
        run=1,
        item_id=item,
        name=item,
        report=report(item, cites),
        usage=[UsageRow(role="summarizer", model="m", cost_usd=0.01, batch=True)],
        extra={"actions": {"kept": len(cites)}, "verifier_flags": flags},
    )


def judged(arm: int, item: str, verdicts: list[str]) -> dict[str, Any]:
    vs = [
        Verdict(arm, 1, item, f"S{k:02d}", f"Sentence {k}.", v, "r", "opus")
        for k, v in enumerate(verdicts, 1)
    ]
    j = JudgedSummary(
        arm, 1, item, item, "opus", "claude-opus-5-5", vs, "not_stated", "", {}, 0.05, 1
    )
    d = asdict(j)
    return d


def trace(path: Path, item: str, passed: int, failed: int) -> None:
    checked = [{"sentence_id": f"S{k:02d}", "failures": []} for k in range(passed)]
    checked += [{"sentence_id": "SX", "failures": [{"rule": "R10"}]} for _ in range(failed)]
    path.mkdir(parents=True, exist_ok=True)
    data = {
        "stages": [
            {"stage": "rules", "checked": checked, "summary_failures": []},
            {"stage": "rules_final", "checked": []},
        ],
        "unresolved_summary_failures": [],
    }
    (path / f"VR-{item}.json").write_text(json.dumps(data))


def build(runs: Path) -> None:
    arms_c, arms_g = runs / "s9-test" / "arms", runs / "s10b" / "arms"
    (arms_g).mkdir(parents=True)
    (arms_g / "sample.json").write_text(json.dumps({"item_ids": IDS}))
    jc, jg = [], []
    for item in IDS:
        for arm in (3, 5):
            save_result(arms_c, arm_result(arm, item, [["L01"], ["L02"]], flags=1))
            save_result(
                arms_g, arm_result(arm, item, [["L01"]] if arm == 5 else [["L01"], ["L09"]])
            )
            trace(runs / f"s9-test-arm{arm}-r1" / "traces", item, 2, 0)
            trace(runs / f"s10b-gemini-arm{arm}-r1" / "traces", item, 1, 1)
        jc += [
            judged(3, item, ["supported", "supported"]),
            judged(5, item, ["supported", "supported"]),
        ]
        jg += [judged(3, item, ["supported", "unsupported"]), judged(5, item, ["supported"])]
    save_result(arms_c, arm_result(5, "OTHER", [["L01"]]))  # not in the subset
    jc.append(judged(5, "OTHER", ["unsupported"]))
    (runs / "s9-test" / "judgments-r1-both.jsonl").write_text(
        "".join(json.dumps(x) + "\n" for x in jc)
    )
    (runs / "s10b" / "scored").mkdir(parents=True)
    (runs / "s10b" / "scored" / "judgments.jsonl").write_text(
        "".join(json.dumps(x) + "\n" for x in jg)
    )


def test_compare_tables_and_unsupported(tmp_path: Path) -> None:
    runs = tmp_path / "runs"
    build(runs)
    d = summary_model_check.compare(runs)
    c, g = d["per_model"]["claude"], d["per_model"]["gemini"]
    assert d["variants"] == 2
    assert (
        c["arm5"]["support_pct"] == 100.0 and c["arm5"]["sentences_judged"] == 4
    )  # OTHER left out
    assert g["arm3"]["support_pct"] == 50.0 and g["arm5"]["support_pct"] == 100.0
    assert g["arm5"]["rules"]["pass_pct"] == 50.0 and c["arm5"]["rules"]["pass_pct"] == 100.0
    assert g["arm5"]["rules"]["failures_by_rule"] == {"R10": 2}
    assert c["arm5"]["flags"]["verifier_flags"] == 2 and g["arm5"]["flags"]["verifier_flags"] == 0
    assert c["claims_kept_vs_arm3_pct"] == 100.0 and g["claims_kept_vs_arm3_pct"] == 50.0
    assert g["arm5"]["sentences_per_summary"] == 1.0
    assert g["arm5"]["must_not_miss"]["fda_approval_same"]["lines_cited_pct"] == 100.0
    assert g["arm5"]["must_not_miss"]["germline"]["lines_cited_pct"] == 0.0
    by = {r["measure"]: r for r in d["paired"]}
    assert by["Opus citation support, arm 3"]["diff"] == -50.0
    assert by["Rule-check pass, first draft"]["value_a"] == 50.0
    assert by["Sentences per summary, arm 5"]["diff"] == -1.0
    assert "Must-not-miss germline lines cited, arm 5" in by
    assert len(d["unsupported"]["gemini"]) == 2  # S02 of arm 3 in both variants
    u = d["unsupported"]["gemini"][0]
    assert u["arm"] == 3 and u["sentence_id"] == "S02" and u["cited_lines"][0]["line_id"] == "L09"
    assert d["unsupported"]["claude"] == []
    assert "spend" not in d
    text = summary_model_check.tables(d)
    assert "| gemini | 3 |" in text and "Paired differences" in text
    md = summary_model_check.unsupported_md(d["unsupported"])
    assert "### Arm 3 · I1 · S02 · unsupported" in md and "- L09 (None): None" in md


def test_main_writes_outputs(tmp_path: Path) -> None:
    runs = tmp_path / "runs"
    build(runs)
    out = tmp_path / "out"
    assert summary_model_check.main(["--runs", str(runs), "--out", str(out)]) == 0
    assert {p.name for p in out.iterdir()} == {"s10b.json", "s10b-tables.md", "s10b-unsupported.md"}
