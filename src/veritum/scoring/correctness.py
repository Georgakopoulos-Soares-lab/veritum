"""Correctness of the correctness sets: the Horak set and the time-held-out set.

These sets are run with arms 1, 2 and 4 only and are never judged, so they are scored here and
not by `score run` (which judges every summary). The measure is the existing one,
`measures.correctness_rows` (the SOP points rule on each arm's own evidence vs the expert or
ClinVar oncogenicity class; unchanged). Beside it, the two comparison baselines (recorded
in docs/analysis-plan.md), both computed from arm 4's reports with no LLM:

- `sop_rule_alone`: the SOP rule on the collector's evidence (arm 4's row of the measure);
- `alphamissense_alone`: the AlphaMissense class the SOP rule reads from the same report
  (`sop.sop_score(...).inputs["alphamissense_class"]`): pathogenic -> likely_oncogenic, benign ->
  likely_benign, ambiguous or none -> uncertain, compared with the truth class the same way.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from veritum.arms.schema import ArmResult
from veritum.scoring import references as REF
from veritum.scoring.measures import correctness_rows, pct
from veritum.scoring.sop import sop_score, truth_class

AM_TO_CLASS = {"pathogenic": "likely_oncogenic", "benign": "likely_benign"}


def report_truth(report: dict[str, Any], folder: Path) -> str | None:
    """The truth class of a report's variant, as `correctness_rows` finds it (Horak first)."""
    horak, held = REF.horak_truth(folder), REF.heldout_clinvar(folder)
    q = report.get("query") or {}
    key = REF.variant_key(
        str(q.get("chrom")), str(q.get("pos")), str(q.get("ref")), str(q.get("alt"))
    )
    if key in horak:
        return truth_class(str(horak[key].get("oncogenicity") or ""))
    if key in held:
        return truth_class(str(held[key].get("new_onc") or ""))
    return None


def alphamissense_alone(report: dict[str, Any]) -> str:
    am = sop_score(report).inputs.get("alphamissense_class")
    return AM_TO_CLASS.get(str(am), "uncertain")


def baseline_rows(results: Sequence[ArmResult], folder: Path) -> list[dict[str, Any]]:
    arm4 = [r for r in results if r.arm == 4 and r.report is not None]
    rows = []
    for name in ("sop_rule_alone", "alphamissense_alone"):
        classes: Counter[str] = Counter()
        n_truth = right = 0
        cases = []
        for r in arm4:
            assert r.report is not None
            cls = (
                sop_score(r.report).sop_class
                if name == "sop_rule_alone"
                else alphamissense_alone(r.report)
            )
            classes[cls] += 1
            truth = report_truth(r.report, folder)
            if truth is not None:
                n_truth += 1
                right += cls == truth
            cases.append({"name": r.name, "run": r.run, "class": cls, "truth": truth})
        rows.append(
            {
                "baseline": name,
                "reports": len(arm4),
                "classes": dict(classes),
                "with_truth": n_truth,
                "class_agrees": right,
                "agree_pct": pct(right, n_truth),
                "cases": cases,
            }
        )
    return rows


def correctness_table(results: Sequence[ArmResult], folder: Path) -> dict[str, Any]:
    return {
        "references": str(folder),
        "correctness": correctness_rows(results, folder),
        "baselines": baseline_rows(results, folder),
    }


def render(table: dict[str, Any]) -> str:
    lines = [
        "## Correctness (SOP points on each arm's evidence)\n",
        "| arm | reports | with_truth | class_agrees | agree_pct | sop_classes |",
        "| --- | ---: | ---: | ---: | ---: | --- |",
    ]
    for r in table["correctness"]:
        lines.append(
            f"| {r['arm']} | {r['reports']} | {r['with_truth']} | {r['class_agrees']} | "
            f"{r['agree_pct']} | {r['sop_classes']} |"
        )
    lines += [
        "\n## Baselines (arm 4's reports, no LLM)\n",
        "| baseline | reports | with_truth | class_agrees | agree_pct | classes |",
        "| --- | ---: | ---: | ---: | ---: | --- |",
    ]
    for r in table["baselines"]:
        lines.append(
            f"| {r['baseline']} | {r['reports']} | {r['with_truth']} | {r['class_agrees']} | "
            f"{r['agree_pct']} | {r['classes']} |"
        )
    return "\n".join(lines) + "\n"
