"""Multi-agent selector results (post hoc, exploratory): arm 11 and 11a (five specialists
select, code writes, frozen summary pipeline) beside arms 2, 3, 5, 6, 8, 9 and 9a on the 139
test variants of `s13_subset.tsv`, run 1. No model call: saved results and judgments only.

    PYTHONPATH=. uv run python -m analysis.posthoc_team_selector_results --runs runs \
        --out runs/s14b/part-b

Reads everything `analysis.posthoc_selector_results` reads (arms 2-5, 6, 8, 9 and 10 = 9a) plus
the multi-agent selector runs (arms 11 and 12 = 11a, `s14b-test/arms`, judgments
`s14b-test/scored-{gemini,opus}`). Writes `<out>/s14b-results.json` and `s14b-tables.md`, the
measures fixed for arm 11 before its test runs (as for arm 9):
- citation support per judge and arm with 95% intervals and the size-cap-excluded figure
  (`analysis.posthoc_team_failures.support_rows`);
- paired differences (frozen `paired_ratio`, 2,000 resamples, seed 6301): 11-9, 11-6, 11-5,
  11a-9a, 11-11a;
- code-retrievable recall overall and by source (CIViC-cited literature = source
  `literature`), arms 2, 4 (= 3, 5, 8's lines), 6, 9, 11;
- records in each selector arm's tool outputs vs selected vs reported
  (`analysis.posthoc_team_selector`);
- lines per section, drops and renderer gaps;
- cost per variant-run, turns and cap hits (per specialist for arm 11).
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from analysis import paired, posthoc_selector, posthoc_team_failures, posthoc_team_selector
from analysis.common import md_table
from veritum.arms.schema import ArmResult, load_results
from veritum.scoring import measures as M
from veritum.scoring.judge import JudgedSummary
from veritum.scoring.stats import paired_ratio

ARMS = (2, 3, 5, 6, 8, 9, 10, 11, 12)
NAMES = {10: "9a", 12: "11a"}
PAIRS = ((11, 9), (11, 6), (11, 5), (12, 10), (11, 12))
RECALL_ARMS = (2, 4, 6, 9, 11)


def name(arm: int) -> str:
    return NAMES.get(arm, str(arm))


def paired_rows(
    judged: Sequence[JudgedSummary], ids: set[str], run: int = 1
) -> list[dict[str, Any]]:
    """The addendum's pairs per judge; a pair with an arm that has no judgment is left out."""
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
    """Recall by source (all levels), sources as rows, `RECALL_ARMS` as columns."""
    rows = [
        r
        for r in M.completeness_rows([x for x in results if x.arm in RECALL_ARMS], folder, aliases)
        if r["level"] == "all"
    ]
    cell = {(r["arm"], r["source"]): r for r in rows}
    out = []
    for source in sorted({r["source"] for r in rows}):
        row: dict[str, Any] = {"source": source}
        for arm in RECALL_ARMS:
            c = cell.get((arm, source))
            row[f"arm {arm}"] = f"{c['found']}/{c['records']} ({c['recall_pct']})" if c else ""
        out.append(row)
    return out


def _cost_row(label: str, rs: Sequence[ArmResult]) -> dict[str, Any]:
    cost = sum(u.cost_usd for r in rs for u in r.usage)
    return {
        "arm": label,
        "variant_runs": len(rs),
        "cost_usd": round(cost, 4),
        "per_variant_run": round(cost / len(rs), 4) if rs else None,
    }


def cost_rows(
    results: Sequence[ArmResult],
    lines9: Sequence[ArmResult],
    lines11: Sequence[ArmResult],
) -> list[dict[str, Any]]:
    """Cost per variant-run as charged: arm 5 (summary pipeline only; the collector is free),
    arm 6 (specialists + writer), arm 9 (selector + summary pipeline) and arm 11 (specialists +
    summary pipeline), each with its first summary's extra call (9a, 11a) and a total."""
    groups: dict[str, list[ArmResult]] = {
        "arm 5 (summary)": [r for r in results if r.arm == 5],
        "arm 6": [r for r in results if r.arm == 6],
        "arm 9 selector": list(lines9),
        "arm 9 summary": [r for r in results if r.arm == 9],
        "arm 9a summary (extra)": [r for r in results if r.arm == 10],
        "arm 11 specialists": list(lines11),
        "arm 11 summary": [r for r in results if r.arm == 11],
        "arm 11a summary (extra)": [r for r in results if r.arm == 12],
    }
    rows = [_cost_row(label, rs) for label, rs in groups.items()]
    by = {r["arm"]: r for r in rows}
    for arm, parts in (
        ("arm 9", ("arm 9 selector", "arm 9 summary")),
        ("arm 11", ("arm 11 specialists", "arm 11 summary")),
    ):
        both = [by[p] for p in parts]
        if all(r["variant_runs"] for r in both):
            total = sum(r["cost_usd"] for r in both)
            n = both[0]["variant_runs"]
            rows.append(
                {
                    "arm": f"{arm} total",
                    "variant_runs": n,
                    "cost_usd": round(total, 4),
                    "per_variant_run": round(total / n, 4),
                }
            )
    return rows


def cap_rows(lines11: Sequence[ArmResult]) -> dict[str, Any]:
    """Arm 11's specialist cap hits and errors as recorded per agent (the summed-turns rule of
    `posthoc_selector.selector_rows` cannot see one specialist reaching its own 25-turn cap)."""
    agents = [a for r in lines11 for a in (r.extra.get("agents") or {}).values()]
    return {
        "variant_runs": len(lines11),
        "agent_runs": len(agents),
        "agent_cap_hits": sum(bool(a.get("cap_hit")) for a in agents),
        "agent_errors": sum(a.get("stop") != "end_turn" for a in agents),
        "variant_runs_with_cap_hit": sum(
            any(a.get("cap_hit") for a in (r.extra.get("agents") or {}).values()) for r in lines11
        ),
        "variant_runs_with_error": sum(bool(r.errors) for r in lines11),
    }


def s5_rows(summaries: Sequence[ArmResult]) -> list[dict[str, Any]]:
    """Summary-pipeline outcomes for arms 9, 9a, 11 and 11a (`posthoc_selector.s5_rows`, names
    mapped)."""
    rows = []
    for arm in (9, 10, 11, 12):
        rs = [r.model_copy(update={"arm": 9}) for r in summaries if r.arm == arm]
        for row in posthoc_selector.s5_rows(rs):
            rows.append({**row, "arm": name(arm)})
    return rows


def _judged_s14b(runs: Path) -> list[JudgedSummary]:
    return [
        j
        for j in posthoc_team_failures._judged(
            [runs / "s14b-test" / f"scored-{k}" / "judgments.jsonl" for k in ("gemini", "opus")]
        )
        if j.arm in (11, 12)
    ]


def analyse(runs: Path, folder: Path, aliases: Mapping[str, str] | None) -> dict[str, Any]:
    ids = posthoc_team_failures.subset(folder)

    def keep(rs: Sequence[ArmResult], arms: Sequence[int]) -> list[ArmResult]:
        return [r for r in rs if r.item_id in ids and r.run == 1 and r.arm in arms]

    def keep_lines(path: Path) -> list[ArmResult]:
        return [r for r in posthoc_selector.load_lines(path) if r.item_id in ids and r.run == 1]

    s9 = keep(load_results(runs / "s9-test" / "arms"), (2, 3, 4, 5))
    six = keep(load_results(runs / "s13-test" / "arms"), (6,))
    eight = keep(load_results(runs / "s13b-test" / "arms"), (8,))
    nine = keep(load_results(runs / "s14-test" / "arms"), (9, 10))
    eleven = keep(load_results(runs / "s14b-test" / "arms"), (11, 12))
    lines9 = keep_lines(runs / "s14-test" / "arms")
    lines11 = keep_lines(runs / "s14b-test" / "arms")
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
        + _judged_s14b(runs)
    )
    results = [*s9, *six, *eight, *nine, *eleven]
    support = posthoc_team_failures.support_rows(judged, results, ids, ARMS)
    for row in support:
        row["arm"] = name(int(row["arm"]))
    selectors = {"arm 11": lines11, "arm 9": lines9}
    base = [r for r in s9 if r.arm in (2, 4)]
    return {
        "variants": len(ids),
        "variant_runs": {
            "arm 9 lines": len(lines9),
            "arm 11 lines": len(lines11),
            **{f"arm {name(a)}": sum(r.arm == a for r in results) for a in ARMS},
        },
        "support": support,
        "paired": paired_rows(judged, ids),
        "recall": recall_rows(
            [
                *s9,
                *six,
                *[r.model_copy(update={"arm": 9}) for r in lines9],
                *[r.model_copy(update={"arm": 11}) for r in lines11],
            ],
            folder,
            aliases,
        ),
        "records": posthoc_team_selector.record_table(selectors, base, folder, aliases),
        "totals": posthoc_team_selector.compare_rows(selectors),
        "caps_11": cap_rows(lines11),
        "agents_11": posthoc_team_selector.agent_rows(lines11),
        "sections": posthoc_team_selector.section_table(selectors, [r for r in s9 if r.arm == 4]),
        "dropped_11": posthoc_selector.reason_rows(lines11, "dropped"),
        "gaps_11": posthoc_selector.reason_rows(lines11, "gaps"),
        "dropped_9": posthoc_selector.reason_rows(lines9, "dropped"),
        "gaps_9": posthoc_selector.reason_rows(lines9, "gaps"),
        "s5": s5_rows([*nine, *eleven]),
        "cost": cost_rows(results, lines9, lines11),
    }


def tables(data: Mapping[str, Any]) -> str:
    parts = [
        "# Multi-agent selector results: arm 11 on the 139 test variants, run 1 "
        "(post hoc, exploratory)",
        "",
        f"Variants: {data['variants']}. Variant-runs: {json.dumps(data['variant_runs'])}",
        "",
        f"Arm 11 specialist caps: {json.dumps(data['caps_11'])}",
        "",
    ]
    for key, title in (
        ("support", "Citation support (95% intervals; size-cap-excluded for tool-judged arms)"),
        ("paired", "Paired differences (paired_ratio, 2,000 resamples, seed 6301)"),
        ("recall", "Code-retrievable recall by source (all levels)"),
        ("records", "Reference records: tool outputs / selected / lines, arms 11 and 9"),
        ("totals", "Selector totals, arms 11 and 9"),
        ("agents_11", "Arm 11 per specialist (turns, tool calls, cap hits, cost)"),
        ("sections", "Lines per section, arms 11, 9 and 4"),
        ("dropped_11", "Arm 11 selections dropped"),
        ("gaps_11", "Arm 11 renderer gaps"),
        ("dropped_9", "Arm 9 selections dropped"),
        ("gaps_9", "Arm 9 renderer gaps"),
        ("s5", "Summary-pipeline outcomes, arms 9, 9a, 11 and 11a"),
        ("cost", "Cost per variant-run"),
    ):
        parts += [f"## {title}", "", md_table(data.get(key) or [])]
    return "\n".join(parts)


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Multi-agent selector results (post hoc)")
    ap.add_argument("--runs", type=Path, default=Path("runs"))
    ap.add_argument("--out", type=Path, default=Path("runs/s14b/part-b"))
    a = ap.parse_args(argv)
    from veritum.arms.inputs import benchmark_dir

    data = analyse(a.runs, benchmark_dir(), M.fda_aliases())
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "s14b-results.json").write_text(json.dumps(data, indent=1, default=str) + "\n")
    (a.out / "s14b-tables.md").write_text(tables(data) + "\n", "utf-8")
    print(f"wrote {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
