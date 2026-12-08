"""Single-agent selector results (post hoc, exploratory): arm 9 and 9a beside arms 2, 3, 5, 6
and 8 on the 139 test variants of `s13_subset.tsv`, run 1. No model call: saved results and
judgments only.

    PYTHONPATH=. uv run python -m analysis.posthoc_selector_results --runs runs \
        --out runs/s14/part-b

Reads the main test runs (arms 2-5, `s9-test/arms`, judgments `s9-test/scored-r1-both`), the
team runs (arm 6, `s13-test/arms`, judgments `scored-gemini-r1`, `scored-opus-r1`), the hybrid
runs (arm 8, `s13b-test/arms`, `scored-{gemini,opus}`) and the selector runs (arms 9 and
10 = 9a, `s14-test/arms`,
`scored-{gemini,opus}`). Writes `<out>/s14-results.json` and `s14-tables.md`:
- citation support per judge and arm with 95% intervals and the size-cap-excluded figure
  (`analysis.posthoc_team_failures.support_rows`);
- paired differences (frozen `paired_ratio`, 2,000 resamples, seed 6301): 9-5, 9-6, 9-8, 9a-3,
  9-9a, 9-2;
- code-retrievable recall overall and by source (CIViC-cited literature = source
  `literature`), arms 2, 4 (= 3, 5, 8's lines), 6, 9;
- records in arm 9's tool outputs vs selected vs reported (`analysis.posthoc_selector.record_rows`);
- selector totals (turns, tool calls, cap hits, drops, gaps) and cost per variant-run.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from analysis import paired, posthoc_selector, posthoc_team_failures, team
from analysis.common import md_table
from veritum.arms.schema import ArmResult, load_results
from veritum.scoring import measures as M
from veritum.scoring.judge import JudgedSummary
from veritum.scoring.stats import paired_ratio

ARMS = (2, 3, 5, 6, 8, 9, 10)
NAMES = {10: "9a"}
PAIRS = ((9, 5), (9, 6), (9, 8), (10, 3), (9, 10), (9, 2))


def name(arm: int) -> str:
    return NAMES.get(arm, str(arm))


def paired_rows(
    judged: Sequence[JudgedSummary], ids: set[str], run: int = 1
) -> list[dict[str, Any]]:
    js = [j for j in judged if j.item_id in ids and j.run == run]
    rows = []
    for judge in ("gemini", "opus"):
        for a, b in PAIRS:
            oa = paired.support_obs(js, judge, a, run)
            ob = paired.support_obs(js, judge, b, run)
            if oa and ob:
                p = paired_ratio(
                    f"citation support ({judge})", oa, ob, (f"arm{name(a)}", f"arm{name(b)}")
                )
                rows.append(p.row())
    return rows


def recall_rows(
    results: Sequence[ArmResult], folder: Path, aliases: Mapping[str, str] | None
) -> list[dict[str, Any]]:
    """Recall by source (all levels), sources as rows, arms 2, 4, 6, 9 as columns."""
    rows = [
        r
        for r in M.completeness_rows([x for x in results if x.arm in (2, 4, 6, 9)], folder, aliases)
        if r["level"] == "all"
    ]
    cell = {(r["arm"], r["source"]): r for r in rows}
    out = []
    for source in sorted({r["source"] for r in rows}):
        row: dict[str, Any] = {"source": source}
        for arm in (2, 4, 6, 9):
            c = cell.get((arm, source))
            row[f"arm {arm}"] = f"{c['found']}/{c['records']} ({c['recall_pct']})" if c else ""
        out.append(row)
    return out


def cost_rows(results: Sequence[ArmResult], lines: Sequence[ArmResult]) -> list[dict[str, Any]]:
    """Cost per variant-run as charged: arm 2 (agent), arm 5 (summary pipeline only; the
    collector is free), arm 6 (specialists + writer), arm 8 (writer), arm 9 (selector + summary
    pipeline), 9a (extra summary call)."""
    rows = []
    groups: dict[str, list[ArmResult]] = {
        "arm 2": [r for r in results if r.arm == 2],
        "arm 5 (summary)": [r for r in results if r.arm == 5],
        "arm 6": [r for r in results if r.arm == 6],
        "arm 8 (writer)": [r for r in results if r.arm == 8],
        "arm 9 selector": list(lines),
        "arm 9 summary": [r for r in results if r.arm == 9],
        "arm 9a summary (extra)": [r for r in results if r.arm == 10],
    }
    for label, rs in groups.items():
        cost = sum(u.cost_usd for r in rs for u in r.usage)
        rows.append(
            {
                "arm": label,
                "variant_runs": len(rs),
                "cost_usd": round(cost, 4),
                "per_variant_run": round(cost / len(rs), 4) if rs else None,
            }
        )
    nine = [r for r in rows if r["arm"] in ("arm 9 selector", "arm 9 summary")]
    if all(r["variant_runs"] for r in nine):
        total = sum(r["cost_usd"] for r in nine)
        n = nine[0]["variant_runs"]
        rows.append(
            {
                "arm": "arm 9 total",
                "variant_runs": n,
                "cost_usd": round(total, 4),
                "per_variant_run": round(total / n, 4),
            }
        )
    return rows


def analyse(runs: Path, folder: Path, aliases: Mapping[str, str] | None) -> dict[str, Any]:
    ids = posthoc_team_failures.subset(folder)

    def keep(rs: Sequence[ArmResult], arms: Sequence[int]) -> list[ArmResult]:
        return [r for r in rs if r.item_id in ids and r.run == 1 and r.arm in arms]

    s9 = keep(load_results(runs / "s9-test" / "arms"), (2, 3, 4, 5))
    six = keep(load_results(runs / "s13-test" / "arms"), (6,))
    eight = keep(load_results(runs / "s13b-test" / "arms"), (8,))
    nine = keep(load_results(runs / "s14-test" / "arms"), (9, 10))
    lines = [r for r in posthoc_selector.load_lines(runs / "s14-test" / "arms") if r.item_id in ids]
    judged = (
        [
            j
            for j in posthoc_team_failures._judged(
                [runs / "s9-test" / "scored-r1-both" / "judgments.jsonl"]
            )
            if j.arm in (2, 3, 5)
        ]
        + [
            j
            for j in posthoc_team_failures._judged(
                [
                    runs / "s13-test" / "scored-gemini-r1" / "judgments.jsonl",
                    runs / "s13-test" / "scored-opus-r1" / "judgments.jsonl",
                ]
            )
            if j.arm == 6 and j.run == 1
        ]
        + [
            j
            for j in posthoc_team_failures._judged(
                [runs / "s13b-test" / f"scored-{k}" / "judgments.jsonl" for k in ("gemini", "opus")]
            )
            if j.arm == 8
        ]
        + [
            j
            for j in posthoc_team_failures._judged(
                [runs / "s14-test" / f"scored-{k}" / "judgments.jsonl" for k in ("gemini", "opus")]
            )
            if j.arm in (9, 10)
        ]
    )
    results = [*s9, *six, *eight, *nine]
    support = posthoc_team_failures.support_rows(judged, results, ids, ARMS)
    for row in support:
        row["arm"] = name(int(row["arm"]))
    per_variant = posthoc_selector.selector_rows(lines)
    return {
        "variants": len(ids),
        "support": support,
        "paired": paired_rows(judged, ids),
        "recall": recall_rows(
            [*s9, *six, *[r.model_copy(update={"arm": 9}) for r in lines]], folder, aliases
        ),
        "records": posthoc_selector.record_rows(
            lines, [r for r in s9 if r.arm in (2, 4)], folder, aliases
        ),
        "selector": posthoc_selector.totals(per_variant),
        "dropped": posthoc_selector.reason_rows(lines, "dropped"),
        "gaps": posthoc_selector.reason_rows(lines, "gaps"),
        "sections": posthoc_selector.section_rows(lines, [r for r in s9 if r.arm == 4]),
        "s5": posthoc_selector.s5_rows(nine),
        "cost": cost_rows(results, lines),
        "cost_by_arm_s13": team.cost_rows([r for r in results if r.arm in (2, 6)]),
    }


def tables(data: Mapping[str, Any]) -> str:
    parts = [
        "# Single-agent selector results: arm 9 on the 139 test variants, run 1 (post hoc)",
        "",
        f"Variants: {data['variants']}. Selector totals: {json.dumps(data['selector'])}",
        "",
    ]
    for key, title in (
        ("support", "Citation support (95% intervals; size-cap-excluded for tool-judged arms)"),
        ("paired", "Paired differences (paired_ratio, 2,000 resamples, seed 6301)"),
        ("recall", "Code-retrievable recall by source (all levels)"),
        ("records", "Reference records: arm 9 tool outputs vs selected vs lines"),
        ("dropped", "Arm 9 selections dropped"),
        ("gaps", "Arm 9 renderer gaps"),
        ("sections", "Lines per section, arm 9 vs arm 4"),
        ("s5", "Summary-pipeline outcomes, arms 9 and 9a"),
        ("cost", "Cost per variant-run"),
    ):
        parts += [f"## {title}", "", md_table(data.get(key) or [])]
    return "\n".join(parts)


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Single-agent selector results (post hoc)")
    ap.add_argument("--runs", type=Path, default=Path("runs"))
    ap.add_argument("--out", type=Path, default=Path("runs/s14/part-b"))
    a = ap.parse_args(argv)
    from veritum.arms.inputs import benchmark_dir

    data = analyse(a.runs, benchmark_dir(), M.fda_aliases())
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "s14-results.json").write_text(json.dumps(data, indent=1, default=str) + "\n")
    (a.out / "s14-tables.md").write_text(tables(data) + "\n", "utf-8")
    print(f"wrote {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
