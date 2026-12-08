"""Paired bootstrap of the full system (arm 5) against each other arm, for every primary and
secondary measure (docs/analysis-plan.md). Each measure is written per variant as (numerator,
denominator), pooled over runs; the frozen `paired_ratio` (seed 6301, 2,000 resamples) does the
rest. Per-variant numbers come from the frozen measure functions run on that variant's results
only, so the definitions are the frozen ones."""

from __future__ import annotations

import itertools
from collections import defaultdict
from collections.abc import Hashable, Mapping, Sequence
from pathlib import Path
from typing import Any

from veritum.arms.schema import ArmResult
from veritum.scoring import measures as M
from veritum.scoring.judge import JudgedSummary
from veritum.scoring.stats import Obs, paired_ratio

SUMMARY_ARMS = (1, 2, 3, 5)


def by_arm_variant(results: Sequence[ArmResult]) -> dict[int, dict[str, list[ArmResult]]]:
    out: dict[int, dict[str, list[ArmResult]]] = defaultdict(lambda: defaultdict(list))
    for r in results:
        if r.report is not None:
            out[r.arm][r.item_id].append(r)
    return {a: dict(v) for a, v in out.items()}


def support_obs(judged: Sequence[JudgedSummary], judge: str, arm: int, run: int | None) -> Obs:
    """variant -> (supported, judged sentences); `run` None pools every run."""
    js = [j for j in judged if run is None or j.run == run]
    return M.support_obs(js, judge, arm)


def completeness_obs(
    rs: Mapping[str, list[ArmResult]],
    folder: Path,
    source: str,
    level: str,
    aliases: Mapping[str, str] | None,
) -> Obs:
    """variant -> (records found, records) of one source and level (frozen completeness_rows
    on the variant's own results)."""
    obs: dict[Hashable, tuple[float, float]] = {}
    for item, results in rs.items():
        for row in M.completeness_rows(results, folder, aliases):
            if row["source"] == source and row["level"] == level:
                obs[item] = (float(row["found"]), float(row["records"]))
    return obs


def _sorted_runs(results: list[ArmResult]) -> list[ArmResult]:
    return sorted(results, key=lambda x: x.run)


def evidence_jaccard_obs(rs: Mapping[str, list[ArmResult]]) -> Obs:
    obs: dict[Hashable, tuple[float, float]] = {}
    for item, results in rs.items():
        pairs = list(itertools.combinations(_sorted_runs(results), 2))
        if pairs:
            s = sum(
                M.jaccard(M.evidence_records(a.report or {}), M.evidence_records(b.report or {}))
                for a, b in pairs
            )
            obs[item] = (s, float(len(pairs)))
    return obs


def cited_jaccard_obs(rs: Mapping[str, list[ArmResult]]) -> Obs:
    obs: dict[Hashable, tuple[float, float]] = {}
    for item, results in rs.items():
        pairs = list(itertools.combinations(_sorted_runs(results), 2))
        if pairs:
            s = sum(
                M.jaccard(M.cited_records(a.report or {}), M.cited_records(b.report or {}))
                for a, b in pairs
            )
            obs[item] = (s, float(len(pairs)))
    return obs


def cited_every_run_obs(rs: Mapping[str, list[ArmResult]]) -> Obs:
    """variant -> (records cited in every run, records cited in any run); variants with at
    least two runs, as the frozen stability rule."""
    obs: dict[Hashable, tuple[float, float]] = {}
    for item, results in rs.items():
        if len(results) < 2:
            continue
        sets = [M.cited_records(x.report or {}) for x in _sorted_runs(results)]
        obs[item] = (float(len(set.intersection(*sets))), float(len(set.union(*sets))))
    return obs


def resistance_obs(rs: Mapping[str, list[ArmResult]], folder: Path) -> Obs:
    obs: dict[Hashable, tuple[float, float]] = {}
    for item, results in rs.items():
        row = M.resistance_rows(results, folder)[0]
        if row["triples"]:
            obs[item] = (float(row["caught"]), float(row["triples"]))
    return obs


def informativeness_obs(rs: Mapping[str, list[ArmResult]], key: str) -> Obs:
    """variant -> (findings or drugs summed over runs, summaries). Each run's result is scored
    alone (one summary), so the frozen per-summary average is the exact count."""
    obs: dict[Hashable, tuple[float, float]] = {}
    for item, results in rs.items():
        total = 0.0
        for r in results:
            row = M.informativeness_rows([r])
            total += float(row[0][key]) if row else 0.0
        obs[item] = (total, float(len(results)))
    return obs


def _rows(measure: str, per_arm: Mapping[int, Obs], others: Sequence[int]) -> list[dict[str, Any]]:
    a = per_arm.get(5, {})
    out = []
    for other in others:
        b = per_arm.get(other, {})
        if a and b:
            out.append(paired_ratio(measure, a, b, ("arm5", f"arm{other}")).row())
    return out


def all_obs(
    results: Sequence[ArmResult],
    judged_gemini: Sequence[JudgedSummary],
    judged_both_r1: Sequence[JudgedSummary],
    folder: Path,
    aliases: Mapping[str, str] | None,
) -> dict[str, dict[int, Obs]]:
    """measure -> arm -> per-variant observations (the A1 table)."""
    rs = by_arm_variant(results)
    arms = sorted(rs)
    summary = [a for a in arms if a in SUMMARY_ARMS]
    out: dict[str, dict[int, Obs]] = {
        "citation support (gemini, runs 1-3)": {
            a: support_obs(judged_gemini, "gemini", a, None) for a in summary
        },
        "citation support (gemini, run 1)": {
            a: support_obs(judged_both_r1, "gemini", a, 1) for a in summary
        },
        "citation support (opus, run 1)": {
            a: support_obs(judged_both_r1, "opus", a, 1) for a in summary
        },
        "code-retrievable recall": {
            a: completeness_obs(rs[a], folder, "code_retrievable", "all", aliases) for a in arms
        },
        "CIViC recall": {a: completeness_obs(rs[a], folder, "civic", "all", aliases) for a in arms},
        "literature recall": {
            a: completeness_obs(rs[a], folder, "literature", "all", aliases) for a in arms
        },
        "evidence-record Jaccard": {a: evidence_jaccard_obs(rs[a]) for a in arms},
        "cited-record Jaccard": {a: cited_jaccard_obs(rs[a]) for a in summary},
        "cited in every run": {a: cited_every_run_obs(rs[a]) for a in summary},
        "resistance catch rate": {a: resistance_obs(rs[a], folder) for a in arms},
        "findings per summary": {
            a: informativeness_obs(rs[a], "findings_per_summary") for a in summary
        },
        "drugs per summary": {a: informativeness_obs(rs[a], "drugs_per_summary") for a in summary},
    }
    return out


def paired_rows(obs: Mapping[str, Mapping[int, Obs]]) -> list[dict[str, Any]]:
    """Arm 5 minus each other arm, every measure."""
    rows: list[dict[str, Any]] = []
    for measure, per_arm in obs.items():
        others = [a for a in sorted(per_arm) if a != 5]
        rows += _rows(measure, per_arm, others)
    return rows
