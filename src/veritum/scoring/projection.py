"""Claude cost projections from measured tokens.

- Pilot (and its re-check): 20 variants; arms 1 and 2 once, arms 3 and 5 twice (arm 3 in every
  run); the Opus judge on every summary (6 per variant).
- Full run (main test runs): 310 variants; arms 1, 2, 3 and 5, three runs each; Gemini judges every
  summary, the Opus judge run 1 of every judged arm (decided 2026-11-27; 4 per variant).
  `judge_opus_runs_2_3_usd` prices Opus on runs 2 and 3 too, which may be added later with the
  same model, the frozen judge prompt and the saved test-run outputs (not in `total_usd`).
Per-variant costs are the measured mean tokens of each arm priced at standard and at batch
prices (arm 4 calls no LLM). Arm 3 is priced two ways: as run (its first summary shared with
arm 5's, so mostly revision calls) and standalone (arm 5's summarizer and revision calls).
Arm 2 in batch mode is the lockstep backend; its tokens are priced at batch rates (an estimate:
batch turns use 1-hour cache writes, priced higher than the 5-minute writes measured).

Gemini (the primary judge) has its own bill and a $50 ceiling: `gemini_projections` prices the
Gemini judge's measured mean tokens per summary at November and at December prices (they double
on 2026-12-01), for the same plans.

Each judge's cost is projected per arm, from the tokens of the requests that scoring
needed divided by all of that arm's summaries (`judge_cost_rows`' `*_all` fields): sentences
judged once and reused (most of arm 3, which shares arm 5's first summary) cost nothing. An arm
with no judged summaries falls back to the judge's mean over all arms.
"""

from __future__ import annotations

import datetime as dt
from collections.abc import Mapping, Sequence
from typing import Any

from veritum.arms.schema import ArmResult
from veritum.scoring.measures import usage_cost

CEILING_CLAUDE_USD = 200.0
CEILING_GEMINI_USD = 50.0
# The UTC run dates priced: full-run Gemini judging (by Nov 30) at November prices, December
# prices (from 2026-12-01 UTC) for comparison.
GEMINI_PRICE_DATES = {"november": dt.date(2026, 11, 30), "december": dt.date(2026, 12, 1)}
PLANS: dict[str, dict[str, Any]] = {
    "pilot": {
        "variants": 20,
        "runs": {1: 1, 2: 1, 3: 2, 5: 2},
        "opus_runs": {1: 1, 2: 1, 3: 2, 5: 2},
    },
    "full": {
        "variants": 310,
        "runs": {1: 3, 2: 3, 3: 3, 5: 3},
        "opus_runs": {1: 1, 2: 1, 3: 1, 5: 1},
    },
}


def per_variant(
    results: Sequence[ArmResult], arm: int, roles: set[str] | None = None, *, batch: bool
) -> float:
    """Mean dollars per variant-run of `arm` (fresh calls; `roles` limits the calls)."""
    units = [r for r in results if r.arm == arm and r.status == "ok"]
    if not units:
        return 0.0
    total = 0.0
    for r in units:
        for u in r.usage:
            if u.cached or (roles is not None and u.role not in roles):
                continue
            d = u.model_dump(
                include={
                    "input_tokens",
                    "output_tokens",
                    "cache_write_5m_tokens",
                    "cache_write_1h_tokens",
                    "cache_read_tokens",
                }
            )
            total += usage_cost(d, u.model, batch=batch)
    return total / len(units)


def judge_rows_by_arm(
    judge_rows: Sequence[Mapping[str, Any]], judge: str
) -> dict[int | str, Mapping[str, Any]]:
    return {r["arm"]: r for r in judge_rows if r.get("judge") == judge}


def judge_arm_row(
    by_arm: Mapping[int | str, Mapping[str, Any]], arm: int
) -> Mapping[str, Any] | None:
    """The judge's row for `arm`, or its all-arms row when the arm was not judged."""
    return by_arm.get(arm) or by_arm.get("all")


def projections(
    results: Sequence[ArmResult], judge_rows: Sequence[Mapping[str, Any]]
) -> list[dict[str, Any]]:
    """Rows: plan x pricing, with dollars per arm, the judge, the total and the $200 check."""
    by_arm = judge_rows_by_arm(judge_rows, "opus")
    rows = []
    for plan, spec in PLANS.items():
        n = spec["variants"]
        for pricing in ("standard", "batch"):
            batch = pricing == "batch"
            arm_cost = {a: per_variant(results, a, batch=batch) for a in (1, 2, 3, 5)}
            arm3_alone = per_variant(results, 5, {"summarizer", "revision"}, batch=batch)
            costs = {f"arm{a}": arm_cost[a] * n * k for a, k in spec["runs"].items()}
            judge = later = 0.0
            for a, k in spec["runs"].items():
                row = judge_arm_row(by_arm, a)
                per = float((row or {}).get(f"{pricing}_usd_per_summary_all") or 0.0) * n
                judge += per * spec["opus_runs"][a]
                later += per * (k - spec["opus_runs"][a])
            costs["judge_opus"] = judge
            total = sum(costs.values())
            alone = total - costs["arm3"] + arm3_alone * n * spec["runs"][3]
            rows.append(
                {
                    "plan": plan,
                    "pricing": pricing,
                    "variants": n,
                    **{k: round(v, 2) for k, v in costs.items()},
                    "total_usd": round(total, 2),
                    "judge_opus_runs_2_3_usd": round(later, 2),
                    "total_with_opus_all_runs_usd": round(total + later, 2),
                    "total_with_standalone_arm3_usd": round(alone, 2),
                    "ceiling_usd": CEILING_CLAUDE_USD,
                    "within_ceiling": total <= CEILING_CLAUDE_USD,
                }
            )
    return rows


def gemini_projections(judge_rows: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Rows: plan x pricing x price date, the Gemini judge on every summary of the plan, priced
    per arm from the tokens it needed per summary, against the $50 Gemini ceiling."""
    from veritum.scoring.measures import usage_cost

    by_arm = judge_rows_by_arm(judge_rows, "gemini")
    if "all" not in by_arm:
        return []
    model = str(by_arm["all"].get("model") or "gemini-4-carbon")
    rows = []
    for plan, spec in PLANS.items():
        summaries = spec["variants"] * sum(spec["runs"].values())
        sentences = 0.0
        for a, k in spec["runs"].items():
            row = judge_arm_row(by_arm, a) or {}
            per = row.get("sentences_all", 0) / max(1, row.get("summaries_all", 0) or 1)
            sentences += per * spec["variants"] * k
        for prices, day in GEMINI_PRICE_DATES.items():
            for pricing in ("standard", "batch"):
                total = 0.0
                for a, k in spec["runs"].items():
                    row = judge_arm_row(by_arm, a) or {}
                    usage = {
                        key: round(v) for key, v in (row.get("usage_per_summary_all") or {}).items()
                    }
                    per = usage_cost(usage, model, batch=pricing == "batch", on=day)
                    total += per * spec["variants"] * k
                rows.append(
                    {
                        "plan": plan,
                        "prices": prices,
                        "pricing": pricing,
                        "summaries": summaries,
                        "usd_per_summary": round(total / summaries, 4),
                        "usd_per_sentence": round(total / sentences, 5) if sentences else None,
                        "total_usd": round(total, 2),
                        "ceiling_usd": CEILING_GEMINI_USD,
                        "within_ceiling": total <= CEILING_GEMINI_USD,
                    }
                )
    return rows
