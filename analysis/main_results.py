"""Main results: every computed table, from the saved test-run outputs (arms 1-5, three runs;
the CIViC-Fact rerun; the Horak set). No model call.

    uv run python -m analysis.main_results --runs runs --out runs/s10 --figures figures/data

Writes `<out>/s10.json` and `<out>/s10-tables.md` (gitignored run outputs) and the figures with
their CSVs (aggregates only) to `--figures`. Must run from a checkout that holds `runs/`,
`cache/` and the data (the main checkout); the write guard allows writes inside that repo only."""

from __future__ import annotations

import argparse
import json
import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from analysis import civicfact_onesided, figures, horak, paired, summary_list
from analysis.common import ARM_NAMES, arm_interval, md_table, pooled
from veritum.arms.inputs import benchmark_dir
from veritum.arms.schema import load_results
from veritum.scoring import measures as M
from veritum.scoring.cli import load_judgments

SOURCES = (
    ("civic", "all", "CIViC"),
    ("clinvar", "all", "ClinVar"),
    ("hotspots", "all", "Hotspots"),
    ("mavedb", "all", "MaveDB"),
    ("gnomad", "all", "gnomAD"),
    ("fda", "all", "FDA labels"),
    ("literature", "all", "Literature"),
)


def _f(x: float) -> float | None:
    return None if x is None or (isinstance(x, float) and math.isnan(x)) else round(x, 4)


def per_arm_rows(obs: Mapping[str, Mapping[int, Any]]) -> list[dict[str, Any]]:
    """Each measure's per-arm pooled value and 95% interval (bootstrap over variants)."""
    rows = []
    for measure, per_arm in obs.items():
        for arm, o in sorted(per_arm.items()):
            if not o:
                continue
            lo, hi = arm_interval(o)
            rows.append(
                {
                    "measure": measure,
                    "arm": arm,
                    "variants": len(o),
                    "value": _f(pooled(o)),
                    "low": _f(lo),
                    "high": _f(hi),
                }
            )
    return rows


def frozen_check(
    frozen: Sequence[Mapping[str, Any]], ours: Sequence[Mapping[str, Any]]
) -> list[dict[str, Any]]:
    """Compare the frozen scorer's two bootstrap measures with this analysis's recomputation."""
    names = {
        "citation support (gemini)": "citation support (gemini, runs 1-3)",
        "code-retrievable recall": "code-retrievable recall",
    }
    by = {(r["measure"], r["b"]): r for r in ours}
    out = []
    for f in frozen:
        o = by.get((names.get(str(f["measure"]), ""), f["b"]))
        if o is None:
            continue
        same = all(
            abs(float(f[k]) - float(o[k])) < 1e-9 for k in ("value_a", "value_b", "diff")
        ) and all(
            abs(float(a) - float(b)) < 1e-9 for a, b in zip(f["ci95"], o["ci95"], strict=True)
        )
        out.append({"measure": f["measure"], "b": f["b"], "identical": same})
    return out


def heldout_cases(runs: Path) -> list[dict[str, Any]]:
    """The 4 time-held-out variants: SOP class per arm and the record IDs each arm reported."""
    data = json.loads((runs / "s9-heldout" / "scored" / "correctness.json").read_text("utf-8"))
    results = load_results(runs / "s9-heldout" / "arms")
    out = []
    for r in results:
        if r.report is None:
            continue
        case: dict[str, Any] = next(
            (
                c
                for row in data["correctness"]
                if row["arm"] == r.arm
                for c in row["cases"]
                if c["name"] == r.name
            ),
            {},
        )
        out.append(
            {
                "item": r.item_id,
                "arm": r.arm,
                "sop_class": case.get("class"),
                "met": case.get("met"),
                "truth": case.get("truth"),
                "lines": len(r.report.get("lines") or []),
                "records": sorted(M.evidence_records(r.report))[:40],
                "summary": [s.get("text") for s in r.report.get("summary") or []],
            }
        )
    return out


def main(argv: Sequence[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="Main analyses (no model calls)")
    p.add_argument("--runs", type=Path, default=Path("runs"))
    p.add_argument("--out", type=Path, default=Path("runs/s10"))
    p.add_argument("--figures", type=Path, default=Path("figures/data"))
    p.add_argument("--cache", type=Path, default=Path("cache/llm.sqlite"))
    args = p.parse_args(argv)
    runs, out, figs = args.runs, args.out, args.figures
    folder = benchmark_dir()
    test = runs / "s9-test"

    results = load_results(test / "arms")
    judged_g = load_judgments(test / "scored-gemini" / "judgments.jsonl")
    judged_r1 = load_judgments(test / "scored-r1-both" / "judgments.jsonl")
    scored_g = json.loads((test / "scored-gemini" / "scored.json").read_text("utf-8"))
    scored_r1 = json.loads((test / "scored-r1-both" / "scored.json").read_text("utf-8"))
    aliases = M.fda_aliases()

    obs = paired.all_obs(results, judged_g, judged_r1, folder, aliases)
    paired_rows = paired.paired_rows(obs)
    arm_rows = per_arm_rows(obs)
    check = frozen_check(scored_g["bootstrap"], paired_rows)

    profiles: dict[int, list[dict[str, Any]]] = {3: [], 5: []}
    for r in results:
        if r.arm in profiles and r.report is not None:
            profiles[r.arm].append(summary_list.report_profile(r.report))
    sl = {arm: summary_list.summarize(ps) for arm, ps in profiles.items()}

    cf_inputs = (
        runs / "s9b-civicfact" / "results.json",
        runs / "s9b-civicfact" / "llm_calls.jsonl",
        args.cache,
        folder / "civicfact_pairs.jsonl.gz",
    )
    missing = [str(p) for p in cf_inputs if not p.is_file()]
    if missing:  # CIViC-Fact pairs and per-pair calls are never redistributed
        cf: dict[str, Any] = {"not_reproducible": "inputs not available", "missing": missing}
    else:
        cf = civicfact_onesided.analyse(*cf_inputs)

    horak_gold = folder / "horak.jsonl"
    if not horak_gold.is_file():  # Horak et al. 2022 expert classes are never redistributed
        hk: dict[str, Any] = {"not_reproducible": f"needs {horak_gold} (bench build)"}
    else:
        hk_data = json.loads((runs / "s9-horak" / "scored" / "correctness.json").read_text("utf-8"))
        with horak_gold.open(encoding="utf-8") as fh:
            hrows = [json.loads(x) for x in fh if x.strip()]
        hmap = {horak.horak_key(h): h for h in hrows}
        hk = {"agreement": {}, "criteria": {}}
        for row in hk_data["correctness"]:
            hk["agreement"][f"arm{row['arm']}"] = horak.agreement(row["cases"])
            crit = horak.criteria_rows(row["cases"], hmap)
            hk["criteria"][f"arm{row['arm']}"] = {
                "table": horak.criterion_table(crit),
                "undercalls": horak.undercall_summary(crit),
                "rows": crit,
            }
        for row in hk_data["baselines"]:
            hk["agreement"][row["baseline"]] = horak.agreement(row["cases"])
        arm4 = next(r for r in hk_data["correctness"] if r["arm"] == 4)
        hk["confusion_arm4"] = horak.confusion(arm4["cases"])

    result = {
        "paired": paired_rows,
        "per_arm": arm_rows,
        "frozen_bootstrap_check": check,
        "judge_comparison_r1": scored_r1.get("judge_comparison"),
        "summary_vs_list": sl,
        "civicfact": cf,
        "horak": hk,
        "heldout": heldout_cases(runs),
        "gemini_bootstrap_frozen": scored_g["bootstrap"],
    }
    out.mkdir(parents=True, exist_ok=True)
    (out / "s10.json").write_text(json.dumps(result, indent=1, default=str) + "\n", "utf-8")

    # Figures and their data (aggregates only).
    def fig_rows(measure: str) -> list[dict[str, Any]]:
        return [
            {
                "arm": r["arm"],
                "label": ARM_NAMES[r["arm"]],
                "value": 100 * r["value"],
                "low": 100 * r["low"],
                "high": 100 * r["high"],
                "variants": r["variants"],
            }
            for r in arm_rows
            if r["measure"] == measure
        ]

    cs = fig_rows("citation support (gemini, runs 1-3)")
    figures.write_csv(figs / "fig1_citation_support.csv", cs)
    figures.bars_with_intervals(
        cs,
        "Citation support by arm (Gemini judge, runs 1-3, 95% CI)",
        "% of summary sentences supported",
        figs / "fig1_citation_support.png",
    )
    comp = []
    for src, level, label in SOURCES:
        for row in scored_g["completeness"]:
            if row["source"] == src and row["level"] == level:
                comp.append(
                    {
                        "group": label,
                        "arm": row["arm"],
                        "value": row["recall_pct"],
                        "found": row["found"],
                        "records": row["records"],
                    }
                )
    figures.write_csv(figs / "fig2_completeness.csv", comp)
    figures.grouped_bars(
        comp,
        [s[2] for s in SOURCES],
        [1, 2, 3, 4, 5],
        ARM_NAMES,
        "Completeness: reference records found, by source (runs 1-3 pooled)",
        "% of reference records found",
        figs / "fig2_completeness.png",
    )
    stab = []
    for measure, label in (
        ("evidence-record Jaccard", "Evidence records (Jaccard)"),
        ("cited-record Jaccard", "Cited records (Jaccard)"),
        ("cited in every run", "Cited in all 3 runs"),
    ):
        for ar in arm_rows:
            if ar["measure"] == measure:
                stab.append(
                    {
                        "group": label,
                        "arm": ar["arm"],
                        "value": 100 * ar["value"],
                        "low": 100 * ar["low"],
                        "high": 100 * ar["high"],
                    }
                )
    figures.write_csv(figs / "fig3_stability.csv", stab)
    figures.grouped_bars(
        stab,
        ["Evidence records (Jaccard)", "Cited records (Jaccard)", "Cited in all 3 runs"],
        [1, 2, 3, 4, 5],
        ARM_NAMES,
        "Stability across three runs (x100)",
        "x100",
        figs / "fig3_stability.png",
    )
    rc = fig_rows("resistance catch rate")
    figures.write_csv(figs / "fig4_resistance_catch.csv", rc)
    figures.bars_with_intervals(
        rc,
        "Resistance catch rate by arm (111 same-cancer triples in 5 variants, 95% CI)",
        "% of resistance triples caught",
        figs / "fig4_resistance_catch.png",
    )

    tables = [
        "# Main results tables (computed)\n",
        "## Paired bootstrap (arm 5 minus other arm)\n",
        md_table(paired_rows),
        "\n## Per-arm values with 95% intervals\n",
        md_table(arm_rows),
        "\n## Frozen bootstrap reproduced\n",
        md_table(check),
    ]
    (out / "s10-tables.md").write_text("\n".join(tables), "utf-8")
    print("\n".join(tables))


if __name__ == "__main__":
    main()
