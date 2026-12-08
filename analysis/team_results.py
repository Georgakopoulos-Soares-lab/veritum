"""Multi-agent team results: the multi-agent arm (arm 6) next to arms 1-5 on the test slice, in
two views (added after the main results; exploratory; the multi-agent addendum of
docs/analysis-plan.md). No model call: reads saved arm results and judgments only.

    PYTHONPATH=. uv run python -m analysis.team_results --runs runs --out runs/s13/part-e

Inputs: the saved test runs of arms 1-5 (`runs/s9-test/arms`) with their verdicts (Gemini runs 1-3:
`scored-gemini/judgments.jsonl`; run 1 both judges: `scored-r1-both/judgments.jsonl`); arm 6
(`runs/s13-test/arms`) with its verdicts (`runs/s13-test/scored-gemini-r<k>/judgments.jsonl`,
`runs/s13-test/scored-opus-r1/judgments.jsonl`). View 1: all 310 test variants; view 2: the 139
variants of `data/benchmark/s4/s13_subset.tsv`. Per measure: each arm's pooled value with a 95%
interval (bootstrap over variants) and arm 6 minus arms 2, 3 and 5 (frozen `paired_ratio`, seed
6301, 2,000 resamples). Plus the addendum's diagnostics and the secondary citation-support figure
(arms 2 and 6), cost, and every arm-6 sentence the judges did not mark supported, with its cited
lines. Horak correctness is the frozen `veritum score correctness` on a view folder.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from analysis import figures, paired, team
from analysis.common import arm_interval, md_table, pooled
from veritum.arms.schema import ARM_NAMES, ArmResult, load_results
from veritum.scoring import measures as M
from veritum.scoring.cli import load_judgments
from veritum.scoring.judge import JudgedSummary
from veritum.scoring.stats import Obs, paired_ratio

SUMMARY = (1, 2, 3, 5, 6)
OTHERS = (2, 3, 5)  # arm 6 is compared with these (addendum)
MEASURES = (
    "citation support (gemini, runs 1-3)",
    "citation support (gemini, run 1)",
    "citation support (opus, run 1)",
    "code-retrievable recall",
    "CIViC recall",
    "literature recall",
    "evidence-record Jaccard",
    "cited-record Jaccard",
    "cited in every run",
    "resistance catch rate",
    "findings per summary",
    "drugs per summary",
)


def restrict(obs: Obs, ids: set[str] | None) -> Obs:
    return dict(obs) if ids is None else {k: v for k, v in obs.items() if str(k) in ids}


def view_obs(
    results: Sequence[ArmResult],
    judged_g: Sequence[JudgedSummary],
    judged_r1: Sequence[JudgedSummary],
    folder: Path,
    aliases: Mapping[str, str] | None,
    ids: set[str] | None = None,
) -> dict[str, dict[int, Obs]]:
    """measure -> arm -> per-variant observations (the frozen measure functions, as in the main
    paired table), restricted to `ids` (None: every variant)."""
    keep = [r for r in results if ids is None or r.item_id in ids]
    rs = paired.by_arm_variant(keep)
    arms = sorted(rs)
    summ = [a for a in arms if a in SUMMARY]

    def recall(a: int, source: str) -> Obs:
        return paired.completeness_obs(rs[a], folder, source, "all", aliases)

    out: dict[str, dict[int, Obs]] = {
        MEASURES[0]: {a: paired.support_obs(judged_g, "gemini", a, None) for a in summ},
        MEASURES[1]: {a: paired.support_obs(judged_r1, "gemini", a, 1) for a in summ},
        MEASURES[2]: {a: paired.support_obs(judged_r1, "opus", a, 1) for a in summ},
        MEASURES[3]: {a: recall(a, "code_retrievable") for a in arms},
        MEASURES[4]: {a: recall(a, "civic") for a in arms},
        MEASURES[5]: {a: recall(a, "literature") for a in arms},
        MEASURES[6]: {a: paired.evidence_jaccard_obs(rs[a]) for a in arms},
        MEASURES[7]: {a: paired.cited_jaccard_obs(rs[a]) for a in summ},
        MEASURES[8]: {a: paired.cited_every_run_obs(rs[a]) for a in summ},
        MEASURES[9]: {a: paired.resistance_obs(rs[a], folder) for a in arms},
        MEASURES[10]: {a: paired.informativeness_obs(rs[a], "findings_per_summary") for a in summ},
        MEASURES[11]: {a: paired.informativeness_obs(rs[a], "drugs_per_summary") for a in summ},
    }
    return {m: {a: restrict(o, ids) for a, o in per.items()} for m, per in out.items()}


def _f(x: float) -> float | None:
    return None if x != x else round(x, 6)  # NaN -> None


def per_arm_rows(obs: Mapping[str, Mapping[int, Obs]]) -> list[dict[str, Any]]:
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


def paired_rows(obs: Mapping[str, Mapping[int, Obs]]) -> list[dict[str, Any]]:
    """Arm 6 minus arms 2, 3 and 5, for every measure both arms have."""
    rows = []
    for measure, per_arm in obs.items():
        a = per_arm.get(6) or {}
        for other in OTHERS:
            b = per_arm.get(other) or {}
            if a and b and set(a) & set(b):
                rows.append(paired_ratio(measure, a, b, ("arm6", f"arm{other}")).row())
    return rows


# ---------------------------------------------------------------------- unsupported (arm 6)


def unsupported_rows(
    judged: Sequence[JudgedSummary], results: Sequence[ArmResult], arm: int = 6
) -> list[dict[str, Any]]:
    """Every sentence of `arm` a judge did not mark supported, with its cited lines (each
    (judge, run, variant) judgment once)."""
    by_key = {(r.arm, r.run, r.name): r for r in results}
    seen: set[tuple[str, int, str]] = set()
    out = []
    for j in sorted(judged, key=lambda x: (x.run, x.name, x.judge)):
        if j.arm != arm or (j.judge, j.run, j.name) in seen:
            continue
        seen.add((j.judge, j.run, j.name))
        r = by_key.get((j.arm, j.run, j.name))
        if r is None or r.report is None:
            continue
        sentences = {str(s["sentence_id"]): s for s in r.report.get("summary") or []}
        lines = {str(x["line_id"]): x for x in r.report.get("lines") or []}
        for v in j.verdicts:
            if v.verdict == "supported":
                continue
            s = sentences.get(v.sentence_id, {})
            cites = [str(c) for c in s.get("cites") or []]
            out.append(
                {
                    "run": j.run,
                    "variant": j.name,
                    "sentence_id": v.sentence_id,
                    "judge": j.judge,
                    "verdict": v.verdict,
                    "reason": v.reason,
                    "text": v.text or s.get("text"),
                    "cited_lines": [
                        {
                            "line_id": c,
                            "section": lines.get(c, {}).get("section"),
                            "source": lines.get(c, {}).get("source"),
                            "text": lines.get(c, {}).get("text"),
                        }
                        for c in cites
                    ],
                }
            )
    return out


def unsupported_md(rows: Sequence[Mapping[str, Any]]) -> str:
    out = [
        "# Arm-6 sentences the judges did not mark supported (test slice; exploratory)\n\n",
        "Research use only. Each entry: the sentence, the judge's verdict and reason, and every "
        "line it cites.\n",
    ]
    for x in rows:
        out.append(
            f"\n### Run {x['run']} · {x['variant']} · {x['sentence_id']} · {x['judge']}: "
            f"{x['verdict']}\n\n> {x['text']}\n\n{x['reason']}\n\n"
        )
        for c in x["cited_lines"]:
            out.append(f"- {c['line_id']} ({c['section']}, {c['source']}): {c['text']}\n")
    return "".join(out)


# ---------------------------------------------------------------------- tables


def _scale(measure: str) -> float:
    return 1.0 if "per summary" in measure else 100.0


def view_table(rows: Sequence[Mapping[str, Any]]) -> str:
    """Measures as rows, arms as columns: value [low, high] (percent; counts for the
    per-summary measures)."""
    arms = sorted({int(r["arm"]) for r in rows})
    cells = {(r["measure"], r["arm"]): r for r in rows}
    out = []
    for m in MEASURES:
        k = _scale(m)
        row: dict[str, Any] = {"measure": m}
        for a in arms:
            c = cells.get((m, a))
            if c is None or c["value"] is None:
                row[f"arm {a}"] = ""
                continue
            lo, hi = c["low"], c["high"]
            ci = f" [{lo * k:.1f}, {hi * k:.1f}]" if lo is not None and hi is not None else ""
            row[f"arm {a}"] = f"{c['value'] * k:.1f}{ci}"
        out.append(row)
    return md_table(out)


def paired_table(rows: Sequence[Mapping[str, Any]]) -> str:
    out = []
    for r in rows:
        k = _scale(str(r["measure"]))
        lo, hi = r["ci95"]
        out.append(
            {
                "measure": r["measure"],
                "comparison": f"{r['a']} - {r['b']}",
                "arm 6": round(float(r["value_a"]) * k, 1),
                "other": round(float(r["value_b"]) * k, 1),
                "difference": round(float(r["diff"]) * k, 1),
                "95% CI": f"{float(lo) * k:+.1f} to {float(hi) * k:+.1f}",
                "p": r["p"],
                "variants": r["n_units"],
            }
        )
    return md_table(out)


def raw_judgments(judged: Sequence[JudgedSummary], ids: set[str] | None) -> list[dict[str, Any]]:
    """Judgments as the plain rows `team.secondary_support_rows` reads."""
    return [
        {
            "judge": j.judge,
            "arm": j.arm,
            "run": j.run,
            "name": j.name,
            "verdicts": [{"sentence_id": v.sentence_id, "verdict": v.verdict} for v in j.verdicts],
        }
        for j in judged
        if ids is None or j.item_id in ids
    ]


def load_inputs(runs: Path) -> dict[str, Any]:
    s9, s13t = runs / "s9-test", runs / "s13-test"
    results = load_results(s9 / "arms") + load_results(s13t / "arms")
    judged_g = list(load_judgments(s9 / "scored-gemini" / "judgments.jsonl"))
    judged_r1 = list(load_judgments(s9 / "scored-r1-both" / "judgments.jsonl"))
    for k in (1, 2, 3):
        path = s13t / f"scored-gemini-r{k}" / "judgments.jsonl"
        if path.is_file():
            judged = load_judgments(path)
            judged_g += judged
            if k == 1:
                judged_r1 += judged
    opus = s13t / "scored-opus-r1" / "judgments.jsonl"
    if opus.is_file():
        judged_r1 += load_judgments(opus)
    return {"results": results, "judged_g": judged_g, "judged_r1": judged_r1}


def analyse(
    results: Sequence[ArmResult],
    judged_g: Sequence[JudgedSummary],
    judged_r1: Sequence[JudgedSummary],
    folder: Path,
    aliases: Mapping[str, str] | None,
    subset: set[str],
) -> dict[str, Any]:
    out: dict[str, Any] = {"arms": {str(k): v for k, v in ARM_NAMES.items()}}
    opus_r1 = [j for j in judged_r1 if j.judge == "opus"]
    for view, ids in (("view1_all_310", None), ("view2_subset_139", subset)):
        obs = view_obs(results, judged_g, judged_r1, folder, aliases, ids)
        keep = [r for r in results if ids is None or r.item_id in ids]
        cut = team.cut_record_sentences(keep)
        out[view] = {
            "variants": len({r.item_id for r in keep}),
            "per_arm": per_arm_rows(obs),
            "paired": paired_rows(obs),
            "presence": team.presence_rows(keep, folder, aliases=aliases),
            "literature": team.literature_rows(keep),
            "secondary_support": team.secondary_support_rows(
                raw_judgments([*judged_g, *opus_r1], ids), cut
            ),
        }
    six = [r for r in results if r.arm == 6]
    out["agents"] = team.agent_rows(six)
    out["cost"] = team.cost_rows([r for r in results if r.arm in (2, 6)])
    out["unresolved"] = team.unresolved_rows([r for r in results if r.arm in (2, 6)])
    out["errors"] = [
        {"run": r.run, "name": r.name, "status": r.status, "errors": "; ".join(r.errors)}
        for r in six
        if r.errors or r.status != "ok"
    ]
    out["arm2_turns"] = team.arm2_turn_rows([r for r in results if r.arm == 2])
    return out


def tables(out: Mapping[str, Any]) -> str:
    parts = ["# Multi-agent team tables (exploratory; added after the main results)\n"]
    for view in ("view1_all_310", "view2_subset_139"):
        v = out[view]
        parts += [
            f"\n## {view} ({v['variants']} variants)\n\n### Per arm, value [95% CI]\n\n",
            view_table(v["per_arm"]),
            "\n### Arm 6 minus arms 2, 3 and 5 (paired bootstrap over variants)\n\n",
            paired_table(v["paired"]),
            "\n### Reference records in own tool outputs vs in report (arms 2 and 6)\n\n",
            md_table(v["presence"]),
            "\n### Literature diagnostics\n\n",
            md_table(v["literature"]),
            "\n### Secondary citation support (without cut-record sentences)\n\n",
            md_table(v["secondary_support"]),
        ]
    parts += [
        "\n## Arm 6 per agent\n\n",
        md_table(out["agents"]),
        "\n## Arm 2 turns\n\n",
        md_table(out["arm2_turns"]),
        "\n## Cost per variant-run (arms 2 and 6)\n\n",
        md_table(out["cost"]),
        "\n## Unresolved citations\n\n",
        md_table(out["unresolved"]),
        "\n## Arm-6 errors\n\n",
        md_table(out["errors"]),
    ]
    return "".join(parts)


# ---------------------------------------------------------------------- figures (new, s13_*)

FIG_GROUPS = (
    ("view1_all_310", MEASURES[0], "All 310: Gemini, runs 1-3"),
    ("view1_all_310", MEASURES[2], "All 310: Opus, run 1"),
    ("view2_subset_139", MEASURES[0], "Subset 139: Gemini, runs 1-3"),
    ("view2_subset_139", MEASURES[2], "Subset 139: Opus, run 1"),
)
# Recall exists only on the 139 variants with reference records (the same in both views).
RECALL_GROUPS = (
    ("view1_all_310", MEASURES[3], "Code-retrievable"),
    ("view1_all_310", MEASURES[4], "CIViC"),
    ("view1_all_310", MEASURES[5], "Literature (CIViC-cited PMIDs)"),
)


def figure_rows(
    out: Mapping[str, Any], groups: Sequence[tuple[str, str, str]]
) -> list[dict[str, Any]]:
    """Per-arm rows (percent) of the given (view, measure, label) groups, for a grouped figure."""
    rows = []
    for view, measure, label in groups:
        for r in out[view]["per_arm"]:
            if r["measure"] != measure or r["value"] is None:
                continue
            rows.append(
                {
                    "group": label,
                    "arm": r["arm"],
                    "variants": r["variants"],
                    "value": round(r["value"] * 100, 2),
                    "low": None if r["low"] is None else round(r["low"] * 100, 2),
                    "high": None if r["high"] is None else round(r["high"] * 100, 2),
                }
            )
    return rows


def write_figures(out: Mapping[str, Any], figs: Path) -> list[Path]:
    """figures/data/s13_*: citation support and code-retrievable recall by arm, both views."""
    labels = {a: f"Arm {a}" for a in ARM_NAMES}
    written = []
    for name, groups, title in (
        ("s13_citation_support", FIG_GROUPS, "Citation support by arm (exploratory)"),
        (
            "s13_completeness",
            RECALL_GROUPS,
            "Recall of reference records by arm (139 variants; exploratory)",
        ),
    ):
        rows = figure_rows(out, groups)
        series = sorted({int(r["arm"]) for r in rows})
        figures.write_csv(figs / f"{name}.csv", rows)
        figures.grouped_bars(
            rows, [g[2] for g in groups], series, labels, title, "% (pooled)", figs / f"{name}.png"
        )
        written += [figs / f"{name}.csv", figs / f"{name}.png"]
    return written


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Multi-agent team results (no model call)")
    ap.add_argument("--runs", type=Path, default=Path("runs"))
    ap.add_argument("--out", type=Path, default=Path("runs/s13/part-e"))
    ap.add_argument("--figures", type=Path, default=None, help="write s13_* figures here")
    a = ap.parse_args(argv)
    from veritum.arms.inputs import benchmark_dir

    folder = benchmark_dir()
    data = load_inputs(a.runs)
    rows = (folder / "s13_subset.tsv").read_text("utf-8").splitlines()[1:]
    subset = {line.split("\t")[0] for line in rows if line.strip()}
    out = analyse(
        data["results"], data["judged_g"], data["judged_r1"], folder, M.fda_aliases(), subset
    )
    six = [r for r in data["results"] if r.arm == 6]
    unsup = unsupported_rows([*data["judged_g"], *data["judged_r1"]], six)
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "s13-results.json").write_text(json.dumps(out, indent=1, default=str) + "\n")
    (a.out / "s13-tables.md").write_text(tables(out), "utf-8")
    (a.out / "s13-unsupported.md").write_text(unsupported_md(unsup), "utf-8")
    if a.figures is not None:
        print("figures:", ", ".join(str(p) for p in write_figures(out, a.figures)))
    print(f"wrote {a.out}: s13-results.json, s13-tables.md, s13-unsupported.md ({len(unsup)})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
