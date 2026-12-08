"""Summary-model robustness check (post hoc): Gemini vs Claude as the summary model on the same
50 test variants (added after the main results). No model call: reads the saved arms, traces,
judgments and request logs.

    PYTHONPATH=. uv run python -m analysis.summary_model_check --runs runs --out runs/s10b

Claude: test run 1, arms 3 and 5 (`runs/s9-test/arms`), Opus verdicts from
`runs/s9-test/judgments-r1-both.jsonl`. Gemini: `runs/s10b/arms` (labels s10b-gemini-arm<n>-r1),
Opus verdicts from `runs/s10b/scored/judgments.jsonl`. Paired differences use the frozen
`paired_ratio` (bootstrap over variants, seed 6301, 2,000 resamples). Writes `<out>/s10b.json`,
`<out>/s10b-tables.md` and `<out>/s10b-unsupported.md` (every sentence Opus did not mark
supported, with its cited lines).
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Hashable, Mapping, Sequence
from pathlib import Path
from typing import Any

from analysis import summary_list
from analysis.common import md_table, pct
from veritum.arms.schema import ArmResult, load_results
from veritum.scoring import measures as M
from veritum.scoring.cli import load_judgments
from veritum.scoring.judge import JUDGE_FAILED
from veritum.scoring.stats import Obs, paired_ratio

MODELS = ("claude", "gemini")
ARMS = (3, 5)


def subset(sample_path: Path) -> list[str]:
    return list(json.loads(sample_path.read_text("utf-8"))["item_ids"])


def summary_results(arms_dir: Path, ids: set[str], run: int = 1) -> dict[int, list[ArmResult]]:
    out: dict[int, list[ArmResult]] = {a: [] for a in ARMS}
    for r in load_results(arms_dir):
        if r.arm in ARMS and r.run == run and r.item_id in ids and r.report is not None:
            out[r.arm].append(r)
    return out


def judged_subset(path: Path, ids: set[str], judge: str = "opus", run: int = 1) -> list[Any]:
    return [
        j
        for j in load_judgments(path)
        if j.judge == judge and j.run == run and j.arm in ARMS and j.item_id in ids
    ]


# ---------------------------------------------------------------------- per-variant observations


def support(judged: Sequence[Any], arm: int) -> Obs:
    return M.support_obs(list(judged), "opus", arm)


def verdict_counts(judged: Sequence[Any], arm: int) -> dict[str, int]:
    counts: dict[str, int] = {}
    for j in judged:
        if j.arm == arm:
            for v in j.verdicts:
                counts[v.verdict] = counts.get(v.verdict, 0) + 1
    return counts


def trace_of(traces: Path, result: ArmResult) -> dict[str, Any]:
    report_id = str((result.report or {}).get("report_id"))
    return dict(json.loads((traces / f"{report_id}.json").read_text("utf-8")))


def rule_obs(traces: Path, results: Sequence[ArmResult]) -> dict[str, Any]:
    """Round-1 rule checks of the first summary: per variant (sentences passing every check,
    sentences checked); summaries with a summary-level failure; final-round drops; summaries
    left with an unresolved summary-level failure."""
    obs: dict[Hashable, tuple[float, float]] = {}
    summary_level = final_drops = unresolved = 0
    failed_rules: dict[str, int] = {}
    for r in results:
        t = trace_of(traces, r)
        first = next((s for s in t["stages"] if s["stage"] == "rules"), None)
        checked = first["checked"] if first else []
        passed = sum(not c["failures"] for c in checked)
        obs[r.item_id] = (float(passed), float(len(checked)))
        for c in checked:
            for f in c["failures"]:
                failed_rules[str(f.get("rule"))] = failed_rules.get(str(f.get("rule")), 0) + 1
        summary_level += bool(first and first.get("summary_failures"))
        final = next((s for s in t["stages"] if s["stage"] == "rules_final"), None)
        final_drops += sum(bool(c["failures"]) for c in (final or {}).get("checked", []))
        unresolved += bool(t.get("unresolved_summary_failures"))
    checked_n = sum(d for _, d in obs.values())
    passed_n = sum(n for n, _ in obs.values())
    return {
        "obs": obs,
        "sentences_checked": int(checked_n),
        "sentences_passed": int(passed_n),
        "pass_pct": pct(passed_n, checked_n),
        "failures_by_rule": dict(sorted(failed_rules.items())),
        "summaries_with_summary_level_failure": summary_level,
        "final_round_drops": final_drops,
        "summaries_unresolved": unresolved,
    }


def sentences_obs(results: Sequence[ArmResult]) -> Obs:
    return {r.item_id: (float(len((r.report or {}).get("summary") or [])), 1.0) for r in results}


def kept_obs(arm5: Sequence[ArmResult], arm3: Sequence[ArmResult]) -> Obs:
    three = {r.item_id: len((r.report or {}).get("summary") or []) for r in arm3}
    return {
        r.item_id: (float(len((r.report or {}).get("summary") or [])), float(three[r.item_id]))
        for r in arm5
        if r.item_id in three
    }


def must_not_miss_obs(results: Sequence[ArmResult]) -> dict[str, Obs]:
    out: dict[str, dict[Hashable, tuple[float, float]]] = {k: {} for k in summary_list.KINDS}
    for r in results:
        prof = summary_list.report_profile(r.report or {})
        for k, v in prof["kinds"].items():
            if v["present"]:
                out[k][r.item_id] = (float(v["cited"]), float(v["present"]))
    return dict(out)


def flags(results: Sequence[ArmResult]) -> dict[str, Any]:
    actions: dict[str, int] = {}
    for r in results:
        for k, n in (r.extra.get("actions") or {}).items():
            actions[k] = actions.get(k, 0) + int(n)
    return {
        "verifier_flags": sum(int(r.extra.get("verifier_flags") or 0) for r in results),
        "actions": dict(sorted(actions.items())),
        "errors": sum(bool(r.errors) for r in results),
        "error_texts": sorted({e for r in results for e in r.errors}),
    }


def usage_cost(results: Sequence[ArmResult]) -> dict[str, Any]:
    rows = [u for r in results for u in r.usage]
    return {
        "requests": sum(not u.cached for u in rows),
        "cached": sum(u.cached for u in rows),
        "input_tokens": sum(u.input_tokens for u in rows if not u.cached),
        "output_tokens": sum(u.output_tokens for u in rows if not u.cached),
        "cost_usd": round(sum(u.cost_usd for u in rows), 4),
    }


def judge_cost(judged: Sequence[Any]) -> float:
    return round(sum(float(j.cost_usd or 0) for j in judged), 4)


# ---------------------------------------------------------------------- unsupported sentences


def unsupported(
    judged: Sequence[Any], results: Mapping[int, Sequence[ArmResult]]
) -> list[dict[str, Any]]:
    """Every sentence Opus did not mark supported, with its cited lines."""
    by_key = {(r.arm, r.item_id): r for arm in results for r in results[arm]}
    out = []
    for j in sorted(judged, key=lambda x: (x.arm, x.name)):
        r = by_key.get((j.arm, j.item_id))
        if r is None:
            continue
        report = r.report or {}
        sentences = {str(s["sentence_id"]): s for s in report.get("summary") or []}
        lines = {str(x["line_id"]): x for x in report.get("lines") or []}
        for v in j.verdicts:
            if v.verdict == "supported":
                continue
            s = sentences.get(v.sentence_id, {})
            cites = [str(c) for c in s.get("cites") or []]
            out.append(
                {
                    "arm": j.arm,
                    "variant": j.name,
                    "sentence_id": v.sentence_id,
                    "verdict": v.verdict,
                    "decided_by": v.judge,
                    "reason": v.reason,
                    "text": v.text or s.get("text"),
                    "cited_lines": [
                        {
                            "line_id": c,
                            "section": lines.get(c, {}).get("section"),
                            "text": lines.get(c, {}).get("text"),
                        }
                        for c in cites
                    ],
                }
            )
    return out


def unsupported_md(rows: Mapping[str, Sequence[Mapping[str, Any]]]) -> str:
    out = [
        "# Summary-model check (post hoc): sentences Opus did not mark supported\n",
        "Research use only. Same 50 test variants, run 1. Claude = test run 1 (saved); Gemini = "
        "the post hoc rerun. Each entry: the sentence, Opus's verdict and reason, and every line "
        "it cites.\n",
    ]
    for model in MODELS:
        out.append(f"\n## {model.capitalize()}\n")
        if not rows.get(model):
            out.append("(none)\n")
        for x in rows.get(model, []):
            out.append(
                f"\n### Arm {x['arm']} · {x['variant']} · {x['sentence_id']} · {x['verdict']}\n"
            )
            out.append(f"\n> {x['text']}\n\nOpus ({x['decided_by']}): {x['reason']}\n\n")
            for c in x["cited_lines"]:
                out.append(f"- {c['line_id']} ({c['section']}): {c['text']}\n")
    return "".join(out)


# ---------------------------------------------------------------------- comparison


def _p(paired: Any, scale: float = 100.0) -> dict[str, Any]:
    lo, hi = paired.ci95
    return {
        "measure": paired.measure,
        "a": paired.a,
        "b": paired.b,
        "value_a": round(paired.value_a * scale, 2),
        "value_b": round(paired.value_b * scale, 2),
        "diff": round(paired.diff * scale, 2),
        "ci95": [round(lo * scale, 2), round(hi * scale, 2)],
        "p": round(paired.p, 4),
        "variants": paired.n_units,
    }


def compare(runs: Path) -> dict[str, Any]:
    ids = subset(runs / "s10b" / "arms" / "sample.json")
    idset = set(ids)
    res = {
        "claude": summary_results(runs / "s9-test" / "arms", idset),
        "gemini": summary_results(runs / "s10b" / "arms", idset),
    }
    judged = {
        "claude": judged_subset(runs / "s9-test" / "judgments-r1-both.jsonl", idset),
        "gemini": judged_subset(runs / "s10b" / "scored" / "judgments.jsonl", idset),
    }
    traces = {
        "claude": {a: runs / f"s9-test-arm{a}-r1" / "traces" for a in ARMS},
        "gemini": {a: runs / f"s10b-gemini-arm{a}-r1" / "traces" for a in ARMS},
    }
    out: dict[str, Any] = {"variants": len(ids), "item_ids": ids, "per_model": {}, "paired": []}
    obs: dict[str, dict[str, Any]] = {}
    for m in MODELS:
        o: dict[str, Any] = {}
        per: dict[str, Any] = {}
        for a in ARMS:
            sup = support(judged[m], a)
            o[f"support{a}"] = sup
            o[f"sent{a}"] = sentences_obs(res[m][a])
            o[f"mnm{a}"] = must_not_miss_obs(res[m][a])
            num = sum(n for n, _ in sup.values())
            den = sum(d for _, d in sup.values())
            per[f"arm{a}"] = {
                "summaries": len(res[m][a]),
                "judged_summaries": sum(j.arm == a for j in judged[m]),
                "sentences_judged": int(den),
                "supported": int(num),
                "support_pct": pct(num, den),
                "verdicts": verdict_counts(judged[m], a),
                "judge_failed": verdict_counts(judged[m], a).get(JUDGE_FAILED, 0),
                "sentences": sum(int(n) for n, _ in o[f"sent{a}"].values()),
                "sentences_per_summary": round(
                    sum(n for n, _ in o[f"sent{a}"].values()) / max(1, len(res[m][a])), 2
                ),
                "must_not_miss": summary_list.summarize(
                    [summary_list.report_profile(r.report or {}) for r in res[m][a]]
                )["kinds"],
                "rules": {k: v for k, v in rule_obs(traces[m][a], res[m][a]).items() if k != "obs"},
                "flags": flags(res[m][a]),
                "usage": usage_cost(res[m][a]),
                "opus_judge_cost_usd": judge_cost([j for j in judged[m] if j.arm == a]),
            }
        rules5 = rule_obs(traces[m][5], res[m][5])
        o["rules"] = rules5["obs"]
        o["kept"] = kept_obs(res[m][5], res[m][3])
        kept = o["kept"]
        per["claims_kept_vs_arm3_pct"] = pct(
            sum(n for n, _ in kept.values()), sum(d for _, d in kept.values())
        )
        out["per_model"][m] = per
        obs[m] = o
    rows: list[dict[str, Any]] = []
    for a in ARMS:
        rows.append(
            _p(
                paired_ratio(
                    f"Opus citation support, arm {a}",
                    obs["gemini"][f"support{a}"],
                    obs["claude"][f"support{a}"],
                    ("gemini", "claude"),
                )
            )
        )
    for m in MODELS:
        rows.append(
            _p(
                paired_ratio(
                    f"Opus citation support, {m}: arm 5 vs arm 3",
                    obs[m]["support5"],
                    obs[m]["support3"],
                    ("arm5", "arm3"),
                )
            )
        )
    rows.append(
        _p(
            paired_ratio(
                "Rule-check pass, first draft",
                obs["gemini"]["rules"],
                obs["claude"]["rules"],
                ("gemini", "claude"),
            )
        )
    )
    rows.append(
        _p(
            paired_ratio(
                "Claims kept vs arm 3",
                obs["gemini"]["kept"],
                obs["claude"]["kept"],
                ("gemini", "claude"),
            )
        )
    )
    for a in ARMS:
        rows.append(
            _p(
                paired_ratio(
                    f"Sentences per summary, arm {a}",
                    obs["gemini"][f"sent{a}"],
                    obs["claude"][f"sent{a}"],
                    ("gemini", "claude"),
                ),
                scale=1.0,
            )
        )
        for k in summary_list.KINDS:
            g, c = obs["gemini"][f"mnm{a}"][k], obs["claude"][f"mnm{a}"][k]
            if g or c:
                rows.append(
                    _p(
                        paired_ratio(
                            f"Must-not-miss {k} lines cited, arm {a}", g, c, ("gemini", "claude")
                        )
                    )
                )
    out["paired"] = rows
    out["unsupported"] = {m: unsupported(judged[m], res[m]) for m in MODELS}
    return out


def tables(d: Mapping[str, Any]) -> str:
    pm = d["per_model"]
    out = [f"# Summary-model check tables ({d['variants']} test variants, run 1; post hoc)\n\n"]
    rows = []
    for m in MODELS:
        for a in ARMS:
            x = pm[m][f"arm{a}"]
            rows.append(
                {
                    "model": m,
                    "arm": a,
                    "summaries": x["summaries"],
                    "sentences judged": x["sentences_judged"],
                    "supported": x["supported"],
                    "support %": x["support_pct"],
                    "verdicts": json.dumps(x["verdicts"]),
                    "sentences/summary": x["sentences_per_summary"],
                    "rule pass % (round 1)": x["rules"]["pass_pct"],
                    "verifier flags": x["flags"]["verifier_flags"],
                    "actions": json.dumps(x["flags"]["actions"]),
                    "errors": x["flags"]["errors"],
                    "cost $": x["usage"]["cost_usd"],
                }
            )
    out.append(md_table(rows))
    out.append("\n## Paired differences (gemini - claude unless named)\n\n")
    out.append(md_table(d["paired"]))
    out.append("\n## Must-not-miss\n\n")
    mrows = []
    for m in MODELS:
        for a in ARMS:
            for k, v in pm[m][f"arm{a}"]["must_not_miss"].items():
                mrows.append({"model": m, "arm": a, "kind": k, **v})
    out.append(md_table(mrows))
    out.append("\n## Rules\n\n")
    out.append(
        md_table(
            [
                {
                    "model": m,
                    **{
                        k: json.dumps(v) if isinstance(v, dict) else v
                        for k, v in pm[m]["arm5"]["rules"].items()
                    },
                }
                for m in MODELS
            ]
        )
    )
    return "".join(out)


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--runs", type=Path, default=Path("runs"))
    ap.add_argument("--out", type=Path, default=Path("runs/s10b"))
    a = ap.parse_args(argv)
    d = compare(a.runs)
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "s10b.json").write_text(json.dumps(d, indent=1, default=str) + "\n", "utf-8")
    (a.out / "s10b-tables.md").write_text(tables(d), "utf-8")
    (a.out / "s10b-unsupported.md").write_text(unsupported_md(d["unsupported"]), "utf-8")
    print(tables(d))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
