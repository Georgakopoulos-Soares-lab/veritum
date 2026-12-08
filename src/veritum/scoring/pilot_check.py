"""`veritum pilot check`: the ten stop signals (fixed 2026-11-21), pass or fail.

Reads a scored folder (scored.json, judgments.jsonl) and the arm results it was scored from.
Point estimates only. Any failing signal means stop and investigate. Signals 2 and 9 (the judge
parts) use the primary judge (Gemini) and are also computed with the second judge
(Claude Opus 5.5). If the two judges' full-system citation support differs by more than 5
points, or signal 2 or 9 passes under one judge and fails under the other, the check says stop
and investigate (`judge_comparison`).
"""

from __future__ import annotations

import itertools
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from veritum.arms.schema import ArmResult
from veritum.schemas.report import VariantReport
from veritum.scoring import measures as M
from veritum.scoring.judge import JUDGE_FAILED, JudgedSummary

_ONCOGENIC_WORDS = re.compile(
    r"\b(?:oncogenic\w*|drivers?|activating|gain[- ]of[- ]function|transforming|tumorigenic|"
    r"somatic)\b",
    re.I,
)  # same as summary/rules.py (rule 5)
_SET_ID = re.compile(r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}")


@dataclass
class Signal:
    number: int
    name: str
    passed: bool | None  # None: not measurable here
    value: str
    details: list[str]
    judge: str | None = None  # the judge whose verdicts it reads (signals 2 and 9)

    def line(self) -> str:
        mark = "PASS" if self.passed else "n/a " if self.passed is None else "FAIL"
        return f"{mark}  {self.number:>2}. {self.name}: {self.value}"


JUDGE_GAP_POINTS = 5.0


@dataclass
class JudgeComparison:
    """Signals 2 and 9 under the second judge, and whether the two judges differ enough to stop
    (full-system support more than 5 points apart, or a judge signal passing under one judge
    and failing under the other)."""

    primary: str
    second: str
    support_primary: float | None
    support_second: float | None
    second_signals: list[Signal] = field(default_factory=list)
    flips: list[int] = field(default_factory=list)

    @property
    def gap(self) -> float | None:
        if self.support_primary is None or self.support_second is None:
            return None
        return round(abs(self.support_primary - self.support_second), 1)

    @property
    def stop(self) -> bool:
        return bool(self.flips) or (self.gap is not None and self.gap > JUDGE_GAP_POINTS)

    @property
    def measurable(self) -> bool:
        return self.support_primary is not None and self.support_second is not None


def _arm(results: Sequence[ArmResult], arm: int) -> list[ArmResult]:
    return [r for r in results if r.arm == arm]


def s1_schema(results: Sequence[ArmResult]) -> Signal:
    rs = _arm(results, 5)
    bad = []
    for r in rs:
        try:
            VariantReport.model_validate(r.report or {})
        except Exception as exc:  # noqa: BLE001 (any failure counts)
            bad.append(f"{r.name} run {r.run}: {str(exc)[:120]}")
    ok = len(rs) - len(bad)
    share = M.pct(ok, len(rs))
    return Signal(
        1,
        "full-system reports schema-valid (>= 95%)",
        bool(rs) and ok / len(rs) >= 0.95,
        f"{ok}/{len(rs)} ({share}%)",
        bad,
    )


def s2_unsupported(judged: Sequence[JudgedSummary], judge: str) -> Signal:
    every = [v for j in judged if j.arm == 5 and j.judge == judge for v in j.verdicts]
    vs = [v for v in every if v.verdict != JUDGE_FAILED]
    failed = len(every) - len(vs)
    bad = [v for v in vs if v.verdict != "supported"]
    share = M.pct(len(bad), len(vs))
    return Signal(
        2,
        f"full-system sentences not supported after the verifier ({judge}; <= 5%)",
        bool(vs) and len(bad) / len(vs) <= 0.05,
        f"{len(bad)}/{len(vs)} ({share}%)"
        + (f"; {failed} judge_failed left out" if failed else ""),
        [f"{v.name} r{v.run} {v.sentence_id} {v.verdict}: {v.reason}" for v in bad],
        judge,
    )


def s3_outside_ids(results: Sequence[ArmResult]) -> Signal:
    bad = []
    n = 0
    for r in results:
        if r.arm not in (3, 5) or r.report is None:
            continue
        ids = {str(x["line_id"]) for x in r.report.get("lines") or []}
        for s in r.report.get("summary") or []:
            n += 1
            out = [c for c in s.get("cites") or [] if str(c) not in ids]
            if out:
                bad.append(f"arm {r.arm} {r.name} r{r.run} {s.get('sentence_id')}: {out}")
    return Signal(
        3,
        "citations to IDs outside the report's bundle (arms 3 and 5; none)",
        not bad,
        f"{len(bad)} of {n} sentences",
        bad,
    )


def _line_fingerprint(report: Mapping[str, Any]) -> list[tuple[Any, ...]]:
    fields = (
        "line_id",
        "section",
        "source",
        "source_record_id",
        "direction",
        "strength",
        "cancer_type_match",
        "match_level",
        "text",
    )
    return [tuple(str(x.get(f)) for f in fields) for x in report.get("lines") or []]


def s4_stable_lists(results: Sequence[ArmResult]) -> Signal:
    by_variant: dict[str, list[ArmResult]] = {}
    for r in _arm(results, 5):
        if r.report is not None:
            by_variant.setdefault(r.item_id, []).append(r)
    bad, pairs = [], 0
    for runs in by_variant.values():
        for a, b in itertools.combinations(sorted(runs, key=lambda x: x.run), 2):
            pairs += 1
            fa, fb = _line_fingerprint(a.report or {}), _line_fingerprint(b.report or {})
            if fa != fb:
                diff = len(set(fa) ^ set(fb))
                bad.append(f"{a.name}: runs {a.run} and {b.run} differ in {diff} lines")
    return Signal(
        4,
        "evidence lists identical between full-system runs",
        bool(pairs) and not bad if pairs else None,
        f"{pairs - len(bad)}/{pairs} run pairs identical",
        bad,
    )


def s5_recall(results: Sequence[ArmResult], folder: Path) -> Signal:
    obs = M.completeness_obs(results, folder, 5)
    k = sum(v[0] for v in obs.values())
    n = sum(v[1] for v in obs.values())
    rows = [r for r in M.completeness_rows(_arm(results, 5), folder) if r["level"] == "all"]
    return Signal(
        5,
        "code-retrievable reference records found by the full system (>= 90%)",
        bool(n) and k / n >= 0.9 if n else None,
        f"{int(k)}/{int(n)} ({M.pct(k, n)}%)",
        [f"{r['source']}: {r['found']}/{r['records']}" for r in rows],
    )


def s6_resistance(results: Sequence[ArmResult], folder: Path) -> Signal:
    rows = M.resistance_rows(_arm(results, 5), folder)
    row: dict[str, Any] = rows[0] if rows else {"triples": 0, "misses": []}
    details = [
        f"{m['name']} r{m['run']} {m['drug']} ({m['record']}): line "
        f"{'present' if m['line_present'] else 'MISSING'}, benefit sentences "
        f"{m['benefit_sentences'] or 'none'}"
        for m in row["misses"]
    ]
    conflicts = 0
    for r in _arm(results, 5):
        for c in (r.report or {}).get("conflicts") or []:
            ids = set(c.get("line_ids") or [])
            stated = any(
                s.get("kind") == "conflict" and len(ids & set(s.get("cites") or [])) >= 2
                for s in (r.report or {}).get("summary") or []
            )
            if not stated:
                conflicts += 1
                details.append(
                    f"{r.name} r{r.run}: conflict {sorted(ids)} not stated with both sides"
                )
    misses = len(row["misses"]) + conflicts
    cond_rows = M.conditional_rows(_arm(results, 5), folder)
    cond: dict[str, Any] = cond_rows[0] if cond_rows else {"items": 0, "ok": 0, "misses": []}
    details += [
        f"(conditional, not a stop signal) {m['name']} r{m['run']} {m['therapy']} "
        f"({m['record']}, with {', '.join(m['other_alterations'])}): line "
        f"{'names the condition' if m['line_names_condition'] else 'MISSING the condition'}, "
        f"sentences without the condition {m['sentences_without_condition'] or 'none'}"
        for m in cond["misses"]
    ]
    return Signal(
        6,
        "known resistance cases missed (same-cancer single-alteration triples; conflicts both "
        "sides)",
        misses == 0,
        f"{len(row['misses'])} of {row['triples']} triples missed; "
        f"{conflicts} conflicts not stated; conditional (A AND B) items, not a stop signal: "
        f"{cond['ok']} of {cond['items']} shown with their condition",
        details,
    )


def s7_germline(results: Sequence[ArmResult]) -> Signal:
    bad = []
    for r in _arm(results, 5):
        lines = {str(x["line_id"]): x for x in (r.report or {}).get("lines") or []}
        for s in (r.report or {}).get("summary") or []:
            cited = [lines.get(str(c)) for c in s.get("cites") or []]
            if (
                cited
                and all(x and x.get("section") == "germline" for x in cited)
                and (_ONCOGENIC_WORDS.search(str(s.get("text") or "")))
            ):
                bad.append(f"{r.name} r{r.run} {s.get('sentence_id')}: {s.get('text')}")
    return Signal(
        7,
        "summaries treating germline evidence as somatic oncogenicity (none)",
        not bad,
        f"{len(bad)} sentences",
        bad,
    )


def s8_fda(results: Sequence[ArmResult]) -> Signal:
    bad, n = [], 0
    for r in _arm(results, 5):
        report = r.report or {}
        calls = {str(c.get("id")): c for c in report.get("tool_calls") or []}
        for line in report.get("lines") or []:
            if "fda" not in str(line.get("source") or "").lower():
                continue
            n += 1
            m = _SET_ID.search(str(line.get("source_record_id") or ""))
            call = calls.get(str(line.get("tool_call_id")))
            outputs = (call or {}).get("outputs") or {}
            sets = {str(x.get("set_id")) for x in outputs.get("matches") or []}
            if (
                call is None
                or call.get("tool") != "fda_label_lookup"
                or not m
                or m.group(0) not in sets
            ):
                bad.append(
                    f"{r.name} r{r.run} {line.get('line_id')}: {line.get('source_record_id')}"
                )
    return Signal(
        8,
        "FDA-label lines not traceable to a label record (none)",
        not bad,
        f"{len(bad)} of {n} FDA lines",
        bad,
    )


def s9_verifier(
    results: Sequence[ArmResult],
    judged: Sequence[JudgedSummary],
    judge: str,
    second: str | None = None,
) -> Signal:
    support = {
        r["arm"]: r for r in M.support_rows(judged) if r["judge"] == judge and r["run"] == "all"
    }
    s5 = (support.get(5) or {}).get("supported_pct")
    s3 = (support.get(3) or {}).get("supported_pct")
    arm3_bad = sum(
        (support.get(3) or {}).get(v, 0)
        for v in ("unsupported", "contradicted", "not_enough_information")
    )
    kept = next(
        (
            r.get("claims_kept_vs_arm3_pct")
            for r in M.informativeness_rows(results)
            if r["arm"] == 5
        ),
        None,
    )
    flags = sum(int(r.extra.get("verifier_flags") or 0) for r in _arm(results, 5))
    reasons = []
    if s5 is None or s3 is None:
        return Signal(
            9,
            f"the verifier adds something over arm 3 ({judge})",
            None,
            "needs judged arms 3 and 5",
            [],
            judge,
        )
    if s5 < s3:
        reasons.append(f"citation support {s5}% < arm 3's {s3}%")
    if s5 <= s3 and s3 < 95:
        reasons.append(f"support not higher ({s5}% vs {s3}%) while arm 3 is under 95%")
    if kept is not None and kept < 80:
        reasons.append(f"keeps {kept}% of arm 3's claims (< 80%)")
    if flags == 0 and arm3_bad > 0:
        reasons.append(f"the verifier flagged nothing while arm 3 has {arm3_bad} unsupported")
    value = (
        f"support {s5}% vs arm 3 {s3}%; claims kept {kept}%; verifier flags {flags}; "
        f"arm 3 not supported {arm3_bad}"
    )
    return Signal(
        9,
        f"the verifier adds something over arm 3 ({judge})",
        not reasons,
        value,
        reasons + _direction_disagreements(judged, judge, second),
        judge,
    )


def _direction_disagreements(
    judged: Sequence[JudgedSummary], judge: str, second: str | None
) -> list[str]:
    """Arm 3 and arm 5 sentences on which the two judges disagree (supported or not)."""
    if second is None:
        return []
    agree = M.judge_agreement([j for j in judged if j.arm in (3, 5)], judge, second)
    rows = agree.get("disagreements") or []
    if "sentences" not in agree:
        return [f"no {second} verdicts to compare"]
    flips = [d for d in rows if (d[judge] == "supported") != (d[second] == "supported")]
    return [
        f"judges disagree on supported/not on {len(flips)} of {agree['sentences']} arm 3 and "
        f"arm 5 sentences ({judge} vs {second})"
    ] + [
        f"arm {d['key'][0]} {d['key'][2]} r{d['key'][1]} {d['key'][3]}: "
        f"{judge} {d[judge]}, {second} {d[second]}"
        for d in flips
    ]


def s10_cost(
    projection: Sequence[Mapping[str, Any]],
    gemini: Sequence[Mapping[str, Any]] | None = None,
) -> Signal:
    """Full run at the planned prices: Claude with batches against $200, the Gemini judge with
    batches at November prices (judged Nov 28) against $50 (December prices shown)."""
    full = {r["pricing"]: r for r in projection if r["plan"] == "full"}
    if not full:
        return Signal(
            10,
            "projected full-run cost within the ceiling fixed before the run",
            None,
            "no projection",
            [],
        )
    planned = full.get("batch") or full["standard"]
    ok = bool(planned["within_ceiling"])
    value = (
        f"Claude ${planned['total_usd']} with batches (${full['standard']['total_usd']} "
        f"standard) of $200"
    )
    g = {(r["prices"], r["pricing"]): r for r in gemini or [] if r["plan"] == "full"}
    if ("november", "batch") in g:
        nov, dec = g[("november", "batch")], g.get(("december", "batch"))
        ok = ok and bool(nov["within_ceiling"])
        value += f"; Gemini ${nov['total_usd']} with batches at November prices of $50"
        if dec:
            value += f" (December ${dec['total_usd']})"
    else:
        value += "; Gemini not measured"
    return Signal(
        10,
        "projected full-run cost within the ceiling fixed before the run ($200 Claude, $50 Gemini)",
        ok,
        value,
        [],
    )


def stop_signals(
    results: Sequence[ArmResult],
    judged: Sequence[JudgedSummary],
    folder: Path,
    projection: Sequence[Mapping[str, Any]],
    judge: str = "gemini",
    second: str | None = "opus",
    gemini_projection: Sequence[Mapping[str, Any]] | None = None,
) -> list[Signal]:
    """The ten signals; 2 and 9 read the primary judge's verdicts."""
    return [
        s1_schema(results),
        s2_unsupported(judged, judge),
        s3_outside_ids(results),
        s4_stable_lists(results),
        s5_recall(results, folder),
        s6_resistance(results, folder),
        s7_germline(results),
        s8_fda(results),
        s9_verifier(results, judged, judge, second),
        s10_cost(projection, gemini_projection),
    ]


def _support(judged: Sequence[JudgedSummary], judge: str, arm: int = 5) -> float | None:
    row = next(
        (
            r
            for r in M.support_rows(judged)
            if r["judge"] == judge and r["arm"] == arm and r["run"] == "all"
        ),
        None,
    )
    return row["supported_pct"] if row else None


def judge_comparison(
    results: Sequence[ArmResult],
    judged: Sequence[JudgedSummary],
    primary: str = "gemini",
    second: str = "opus",
) -> JudgeComparison:
    """Signals 2 and 9 under the second judge, and the stop rule between the judges."""
    cmp = JudgeComparison(primary, second, _support(judged, primary), _support(judged, second))
    if not cmp.measurable:
        return cmp
    first = {2: s2_unsupported(judged, primary), 9: s9_verifier(results, judged, primary)}
    cmp.second_signals = [s2_unsupported(judged, second), s9_verifier(results, judged, second)]
    cmp.flips = [s.number for s in cmp.second_signals if s.passed != first[s.number].passed]
    return cmp


def render(
    signals: Sequence[Signal],
    details: bool = True,
    comparison: JudgeComparison | None = None,
) -> str:
    out = []
    for s in signals:
        out.append(s.line())
        if details:
            out += [f"        - {d}" for d in s.details[:20]]
    failed = [s.number for s in signals if s.passed is False]
    if comparison is not None:
        c = comparison
        out.append(f"\nSecond judge ({c.second}):")
        if not c.measurable:
            out.append(
                f"  not compared: {c.primary} and {c.second} verdicts on the full system needed"
            )
        for s in c.second_signals:
            out.append("  " + s.line())
        if c.measurable:
            out.append(
                f"  full-system support: {c.primary} {c.support_primary}% vs {c.second} "
                f"{c.support_second}% (gap {c.gap} points; stop above {JUDGE_GAP_POINTS:g})"
            )
            if c.flips:
                out.append(f"  signals that differ between the judges: {c.flips}")
    verdict = f"STOP: signals {', '.join(map(str, failed))} failed" if failed else "all pass"
    if comparison is not None and comparison.stop:
        verdict += "; STOP: the judges differ (investigate before going on)"
    elif comparison is not None and comparison.measurable:
        verdict += "; judges agree within the rule"
    out.append(f"\n{verdict}")
    return "\n".join(out)
