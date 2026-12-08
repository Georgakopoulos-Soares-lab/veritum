"""Team failure analysis (post hoc, added after the multi-agent team results): no model call,
saved outputs only.

    PYTHONPATH=. uv run python -m analysis.posthoc_team_failures --runs runs --out runs/s13b

1. Failure taxonomy of every arm-6 sentence a judge did not mark supported (test runs 1-3,
   Gemini; run 1, Opus), by code plus the judge's reason, in this order (first match wins):
   - parse failure: the judge's answer for the sentence could not be read (`judge_failed`), or a
     cited line has no tool-call citation to read its record from;
   - cut record: the pre-specified size-cap rule (`team.cut_record_sentences`);
   - wrong record: a citation that does not resolve (a cited line or tool call that does not
     exist), or a distinctive token of the sentence (a record ID, or a number with a decimal
     point or of three or more digits; years and the query's own numbers left out) that is not
     in the cited evidence (the cited lines and the full outputs of the calls they cite) but is
     elsewhere in the same report;
   - added words: everything else (the judge found words not backed by the cited evidence).
   A random sample of 30 is printed for a hand check (`hand_check_md`); a stratified sample of
   about 50 (by category; at most one quoted sentence per literature line) goes to docs.
2. The hybrid arms 7 (6+V) and 8 (C+W) next to arms 3, 5 and 6 on the 139 variants, run 1:
   citation support under both judges with 95% intervals, the size-cap-excluded figure, the
   taxonomy, and paired differences (frozen `paired_ratio`).
3. "Gathered evidence" correctness for arms 2 and 6: OP4 is credited when the arm's saved tool
   calls include a gnomad_lookup that returned not_found and the reported score evaluated no
   gnomAD criterion. Shown beside the unchanged "reported evidence" score.
Also the corrected literature diagnostic: reference PMIDs in the arm's tool outputs, reading
CIViC's `citation_id` field as a PMID (the pre-specified diagnostic does not; it is unchanged).
"""

from __future__ import annotations

import argparse
import json
import random
import re
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

from analysis import paired, team
from analysis.common import arm_interval, md_table, pct, pooled
from veritum.arms.schema import ArmResult, load_results
from veritum.scoring import references as REF
from veritum.scoring.cli import load_judgments
from veritum.scoring.correctness import report_truth
from veritum.scoring.judge import JUDGE_FAILED, JudgedSummary
from veritum.scoring.measures import report_record_keys
from veritum.scoring.sop import POINTS, SopResult, sop_class, sop_score
from veritum.scoring.stats import paired_ratio

CATEGORIES = ("parse failure", "cut record", "wrong record", "added words")
TOOL_ARMS = (2, 6, 7)  # judged against the tool outputs their lines cite
_TOKEN = re.compile(
    r"(?i)(?<![\w.])(EID\d+|PMID:?\s?\d+|rs\d+|VCV\d+|\d+\.\d+(?:e-?\d+)?|\d{3,})(?![\w])"
)
_YEAR = re.compile(r"^(19|20)\d\d$")


# ---------------------------------------------------------------------- (1) taxonomy


def _norm(text: str) -> str:
    return re.sub(r"pmid:?\s?", "pmid:", text.lower())


def sentence_tokens(text: str, query: Mapping[str, Any] | None = None) -> set[str]:
    """Distinctive tokens of a sentence: record IDs and numbers with a decimal point or of three
    or more digits; years and the query's own numbers (position, protein change) left out."""
    skip = _norm(json.dumps(query or {}))
    out = set()
    for tok in _TOKEN.findall(text):
        t = _norm(tok)
        if _YEAR.match(t) or (t.isdigit() and t in skip):
            continue
        out.add(t)
    return out


def cited_and_other(r: ArmResult, cites: Sequence[str]) -> tuple[str, str]:
    """(cited, other): the text of what a sentence cites (the cited lines and, for arms judged on
    tool outputs, the full logged outputs of the calls they cite) and of the rest of the
    report."""
    report = r.report or {}
    lines = {str(x["line_id"]): x for x in report.get("lines") or []}
    calls = {str(c.get("id")): c for c in report.get("tool_calls") or []}
    cited_lines = [lines[c] for c in cites if c in lines]
    cited_calls = {str(t) for x in cited_lines for t in x.get("citations") or []}
    if r.arm not in TOOL_ARMS:
        cited_calls |= {str(x.get("tool_call_id")) for x in cited_lines if x.get("tool_call_id")}
    cited = [json.dumps(x, default=str) for x in cited_lines]
    cited += [json.dumps(calls[c].get("outputs"), default=str) for c in cited_calls if c in calls]
    other = [json.dumps(x, default=str) for k, x in lines.items() if k not in cites]
    other += [json.dumps(c.get("outputs"), default=str) for k, c in calls.items()]
    other += [json.dumps(x, default=str) for x in report.get("not_covered") or []]
    return _norm(" ".join(cited)), _norm(" ".join(other))


def classify(
    r: ArmResult,
    sentence: Mapping[str, Any],
    verdict: Mapping[str, Any],
    cut: set[team.Key],
) -> tuple[str, str]:
    """(category, basis) of one sentence a judge did not mark supported."""
    report = r.report or {}
    cites = [str(c) for c in sentence.get("cites") or []]
    lines = {str(x["line_id"]): x for x in report.get("lines") or []}
    unresolved = [str(u) for u in verdict.get("unresolved") or []]
    if verdict.get("verdict") == JUDGE_FAILED:
        return "parse failure", "the judge's answer could not be read"
    if any("cites no tool call" in u for u in unresolved):
        return "parse failure", "a cited line has no tool-call citation"
    if (r.arm, r.run, r.name, str(sentence.get("sentence_id"))) in cut:
        return "cut record", "cited record cut from the judge's view by the size cap"
    if unresolved:
        return "wrong record", "cites a line or tool call that does not exist"
    cited, other = cited_and_other(r, cites)
    moved = sorted(
        t
        for t in sentence_tokens(str(sentence.get("text") or ""), report.get("query"))
        if t not in cited and t in other
    )
    if moved:
        return "wrong record", "not in the cited evidence, elsewhere in the report: " + ", ".join(
            moved[:3]
        )
    if any(c not in lines for c in cites):
        return "wrong record", "cites a line that does not exist"
    return "added words", "the judge found words the cited evidence does not back"


def taxonomy(
    judged: Sequence[JudgedSummary], results: Sequence[ArmResult], arms: Iterable[int] = (6,)
) -> list[dict[str, Any]]:
    """Every sentence of `arms` a judge did not mark supported, classified, with its cited
    lines (each (judge, arm, run, variant) judgment once)."""
    keep = set(arms)
    by_key = {(r.arm, r.run, r.name): r for r in results if r.arm in keep}
    cut = team.cut_record_sentences(list(by_key.values()), arms=TOOL_ARMS)
    seen: set[tuple[str, int, int, str]] = set()
    out = []
    for j in sorted(judged, key=lambda x: (x.arm, x.run, x.name, x.judge)):
        if j.arm not in keep or (j.judge, j.arm, j.run, j.name) in seen:
            continue
        seen.add((j.judge, j.arm, j.run, j.name))
        r = by_key.get((j.arm, j.run, j.name))
        if r is None or r.report is None:
            continue
        sentences = {str(s["sentence_id"]): s for s in r.report.get("summary") or []}
        lines = {str(x["line_id"]): x for x in r.report.get("lines") or []}
        for v in j.verdicts:
            if v.verdict == "supported":
                continue
            s = sentences.get(v.sentence_id, {"sentence_id": v.sentence_id, "cites": []})
            cat, basis = classify(r, s, v.__dict__, cut)
            out.append(
                {
                    "judge": j.judge,
                    "arm": j.arm,
                    "run": j.run,
                    "variant": j.name,
                    "item_id": j.item_id,
                    "sentence_id": v.sentence_id,
                    "verdict": v.verdict,
                    "checker": v.judge,
                    "reason": v.reason,
                    "text": v.text or s.get("text"),
                    "category": cat,
                    "basis": basis,
                    "cited_lines": [
                        {
                            "line_id": c,
                            "section": lines.get(c, {}).get("section"),
                            "source": lines.get(c, {}).get("source"),
                            "text": lines.get(c, {}).get("text"),
                        }
                        for c in s.get("cites") or []
                    ],
                }
            )
    return out


def taxonomy_rows(entries: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Counts per judge and arm (runs pooled), by category."""
    cells: dict[tuple[str, int], Counter[str]] = defaultdict(Counter)
    for e in entries:
        cells[(str(e["judge"]), int(e["arm"]))][str(e["category"])] += 1
    rows = []
    for (judge, arm), c in sorted(cells.items()):
        n = sum(c.values())
        row: dict[str, Any] = {"judge": judge, "arm": arm, "not supported": n}
        for cat in CATEGORIES:
            row[cat] = c[cat]
            row[f"{cat} %"] = pct(c[cat], n)
        rows.append(row)
    return rows


def hand_sample(entries: Sequence[Mapping[str, Any]], n: int, seed: int) -> list[dict[str, Any]]:
    """A simple random sample (fixed seed) for the hand check."""
    idx = sorted(random.Random(seed).sample(range(len(entries)), min(n, len(entries))))
    return [dict(entries[i], sample_index=k) for k, i in enumerate(idx, start=1)]


def stratified_sample(
    entries: Sequence[Mapping[str, Any]], n: int, seed: int
) -> list[dict[str, Any]]:
    """About `n` entries, allocated to categories in proportion to their counts (at least 3 per
    non-empty category, or all of a smaller one), each drawn at random with a fixed seed."""
    by_cat: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for e in entries:
        by_cat[str(e["category"])].append(e)
    total = len(entries)
    rng = random.Random(seed)
    out: list[dict[str, Any]] = []
    for cat in CATEGORIES:
        pool = by_cat.get(cat, [])
        if not pool:
            continue
        k = min(len(pool), max(3, round(n * len(pool) / total)))
        out += [dict(e) for e in rng.sample(pool, k)]
    return out


def one_quote(text: str) -> str:
    """A literature line's text up to the end of its first quoted passage ('...' or "..." or
    curly quotes), so the docs show at most one quoted sentence per line."""
    m = re.search(r"([\"“'‘])(.+?)([\"”'’])(?=[\s.,;:)]|$)", text)
    if m is None:
        return text
    cut = text[: m.end()]
    return cut + (" [...]" if len(text) > m.end() else "")


def entries_md(entries: Sequence[Mapping[str, Any]], title: str, intro: str) -> str:
    out = [f"# {title}\n\n{intro}\n"]
    for k, e in enumerate(entries, start=1):
        out.append(
            f"\n### {k}. {e['category']}: run {e['run']} · {e['variant']} · {e['sentence_id']} "
            f"· {e['judge']} ({e['verdict']})\n\n> {e['text']}\n\nJudge: {e['reason']}\n\n"
            f"Code: {e['basis']}\n\n"
        )
        for c in e["cited_lines"]:
            text = str(c["text"] or "")
            if c["section"] == "literature":
                text = one_quote(text)
            out.append(f"- {c['line_id']} ({c['section']}, {c['source']}): {text}\n")
    return "".join(out)


# ---------------------------------------------------------------------- (2) hybrid comparison


def support_rows(
    judged: Sequence[JudgedSummary],
    results: Sequence[ArmResult],
    ids: set[str],
    arms: Sequence[int],
    run: int = 1,
) -> list[dict[str, Any]]:
    """Per arm and judge on `ids`, run `run`: sentences, support with a 95% interval, and support
    without the size-cap cut-record sentences (arms judged on tool outputs)."""
    keep = [r for r in results if r.item_id in ids and r.run == run and r.arm in arms]
    cut = team.cut_record_sentences(keep, arms=TOOL_ARMS)
    js = [j for j in judged if j.item_id in ids and j.run == run]
    rows = []
    for judge in ("gemini", "opus"):
        for arm in arms:
            obs = paired.support_obs(js, judge, arm, run)
            if not obs:
                continue
            lo, hi = arm_interval(obs)
            n = ok = n_cut = ok_cut = 0
            for j in js:
                if j.judge != judge or j.arm != arm:
                    continue
                for v in j.verdicts:
                    if v.verdict == JUDGE_FAILED:
                        continue
                    n += 1
                    ok += v.verdict == "supported"
                    if (arm, j.run, j.name, v.sentence_id) not in cut:
                        n_cut += 1
                        ok_cut += v.verdict == "supported"
            rows.append(
                {
                    "judge": judge,
                    "arm": arm,
                    "summaries": len(obs),
                    "sentences": n,
                    "supported_pct": round(100 * pooled(obs), 1),
                    "ci95": [round(100 * lo, 1), round(100 * hi, 1)],
                    "cut_record_sentences": n - n_cut,
                    "supported_pct_without_cut": pct(ok_cut, n_cut),
                }
            )
    return rows


PAIRS = ((7, 6), (7, 5), (8, 3), (8, 6), (8, 5))


def hybrid_paired_rows(
    judged: Sequence[JudgedSummary], ids: set[str], run: int = 1
) -> list[dict[str, Any]]:
    js = [j for j in judged if j.item_id in ids and j.run == run]
    rows = []
    for judge in ("gemini", "opus"):
        for a, b in PAIRS:
            oa = paired.support_obs(js, judge, a, run)
            ob = paired.support_obs(js, judge, b, run)
            if oa and ob:
                p = paired_ratio(f"citation support ({judge})", oa, ob, (f"arm{a}", f"arm{b}"))
                rows.append(p.row())
    return rows


def hybrid_rows(results: Sequence[ArmResult]) -> list[dict[str, Any]]:
    """Arms 7 and 8: reports, sentences, verifier actions (arm 7), cost."""
    rows = []
    for arm in (7, 8):
        rs = [r for r in results if r.arm == arm]
        if not rs:
            continue
        actions: Counter[str] = Counter()
        for r in rs:
            actions.update(r.extra.get("actions") or {})
        cost = sum(u.cost_usd for r in rs for u in r.usage)
        rows.append(
            {
                "arm": arm,
                "reports": len(rs),
                "ok": sum(r.status == "ok" for r in rs),
                "first_draft_sentences": sum(
                    int(r.extra.get("first_draft_sentences") or 0) for r in rs
                ),
                "sentences": sum(len((r.report or {}).get("summary") or []) for r in rs),
                "kept": actions.get("kept"),
                "revised": actions.get("revised"),
                "dropped": actions.get("dropped"),
                "verifier_flags": sum(int(r.extra.get("verifier_flags") or 0) for r in rs),
                "cost_usd": round(cost, 4),
                "cost_per_report": round(cost / len(rs), 4),
            }
        )
    return rows


# ---------------------------------------------------------------------- (3) gathered evidence

GNOMAD_CRITERIA = frozenset({"OP4", "SBS1", "SBVS1"})


def gathered_sop(report: Mapping[str, Any]) -> SopResult:
    """The SOP score with OP4 also credited from gathered evidence: when the reported score
    evaluated no gnomAD criterion and a saved gnomad_lookup call returned not_found (cited or
    not). Otherwise the reported score."""
    res = sop_score(report)
    if GNOMAD_CRITERIA & set(res.met) or "gnomad" in res.inputs:
        return res
    found = any(
        c.get("tool") == "gnomad_lookup" and (c.get("outputs") or {}).get("status") == "not_found"
        for c in report.get("tool_calls") or []
    )
    if not found:
        return res
    points = res.points + POINTS["OP4"]
    inputs = {**res.inputs, "gnomad_gathered": "not_found"}
    return SopResult(points, sop_class(points), [*res.met, "OP4"], inputs)


def gathered_rows(results: Sequence[ArmResult], folder: Path) -> list[dict[str, Any]]:
    """Per arm: the reported-evidence score (unchanged) and the gathered-evidence score side by
    side, and the reports whose class changes."""
    cells: dict[int, dict[str, Any]] = {}
    for r in results:
        if r.report is None:
            continue
        c = cells.setdefault(
            r.arm,
            {
                "reports": 0,
                "with_truth": 0,
                "agree_reported": 0,
                "agree_gathered": 0,
                "class_changes": 0,
                "changes_with_truth": 0,
                "changed": [],
            },
        )
        rep, gat = sop_score(r.report), gathered_sop(r.report)
        truth = report_truth(r.report, folder)
        c["reports"] += 1
        if truth is not None:
            c["with_truth"] += 1
            c["agree_reported"] += rep.sop_class == truth
            c["agree_gathered"] += gat.sop_class == truth
        if rep.sop_class != gat.sop_class:
            c["class_changes"] += 1
            c["changes_with_truth"] += truth is not None
            c["changed"].append(
                {
                    "name": r.name,
                    "run": r.run,
                    "reported": rep.sop_class,
                    "gathered": gat.sop_class,
                    "truth": truth,
                }
            )
    return [
        {
            "arm": arm,
            **{k: v for k, v in c.items() if k != "changed"},
            "agree_reported_pct": pct(c["agree_reported"], c["with_truth"]),
            "agree_gathered_pct": pct(c["agree_gathered"], c["with_truth"]),
            "changed": c["changed"],
        }
        for arm, c in sorted(cells.items())
    ]


# ---------------------------------------------------------------------- corrected literature


def _civic_pmids(obj: Any) -> set[str]:
    out: set[str] = set()
    if isinstance(obj, Mapping):
        cid = obj.get("citation_id")
        if isinstance(cid, str | int) and str(cid).isdigit():
            out.add(f"pmid:{int(cid)}")
        for v in obj.values():
            out |= _civic_pmids(v)
    elif isinstance(obj, list):
        for v in obj:
            out |= _civic_pmids(v)
    return out


def corrected_literature_rows(
    results: Sequence[ArmResult], folder: Path, arms: Iterable[int] = (2, 6)
) -> list[dict[str, Any]]:
    """Reference literature records (CIViC-cited PMIDs) in the arm's own tool outputs, as the
    pre-specified diagnostic counts them and with CIViC's `citation_id` read as a PMID (post
    hoc), and in the report."""
    refs = REF.load_references(folder)
    cells: dict[int, list[int]] = defaultdict(lambda: [0, 0, 0, 0])
    for r in results:
        if r.arm not in set(arms) or r.report is None or r.item_id not in refs:
            continue
        item = refs[r.item_id]
        pre = team.tool_output_keys(r.report)
        post = set(pre)
        for call in r.report.get("tool_calls") or []:
            if call.get("tool") == "civic_lookup":
                post |= _civic_pmids(call.get("outputs"))
        in_report = report_record_keys(r.report, None)
        for rec in REF.ref_records(item):
            if rec.source != "literature":
                continue
            c = cells[r.arm]
            c[0] += 1
            c[1] += rec.key in pre
            c[2] += rec.key in post
            c[3] += rec.key in in_report
    return [
        {
            "arm": arm,
            "records": n,
            "in_tool_outputs_prespecified": a,
            "in_tool_outputs_prespecified_pct": pct(a, n),
            "in_tool_outputs_corrected": b,
            "in_tool_outputs_corrected_pct": pct(b, n),
            "in_report": k,
            "in_report_pct": pct(k, n),
        }
        for arm, (n, a, b, k) in sorted(cells.items())
    ]


# ---------------------------------------------------------------------- driver


def subset(folder: Path) -> set[str]:
    rows = (folder / "s13_subset.tsv").read_text("utf-8").splitlines()[1:]
    return {r.split("\t")[0] for r in rows if r.strip()}


def _judged(paths: Iterable[Path]) -> list[JudgedSummary]:
    out: list[JudgedSummary] = []
    for p in paths:
        if p.is_file():
            out += load_judgments(p)
    return out


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Team failure analysis (post hoc; no model call)")
    ap.add_argument("--runs", type=Path, default=Path("runs"))
    ap.add_argument("--out", type=Path, default=Path("runs/s13b"))
    ap.add_argument("--seed", type=int, default=20261129)
    a = ap.parse_args(argv)
    from veritum.arms.inputs import benchmark_dir

    folder = benchmark_dir()
    runs = a.runs
    six = [r for r in load_results(runs / "s13-test" / "arms") if r.arm == 6]
    judged6 = _judged(
        [runs / "s13-test" / f"scored-gemini-r{k}" / "judgments.jsonl" for k in (1, 2, 3)]
        + [runs / "s13-test" / "scored-opus-r1" / "judgments.jsonl"]
    )
    entries = taxonomy(judged6, six)
    out: dict[str, Any] = {"taxonomy": taxonomy_rows(entries)}
    hand = hand_sample(entries, 30, a.seed)
    strat = stratified_sample(entries, 50, a.seed)

    ids = subset(folder)
    s9 = load_results(runs / "s9-test" / "arms")
    hyb = (
        load_results(runs / "s13b-test" / "arms") if (runs / "s13b-test" / "arms").is_dir() else []
    )
    s9_judged = _judged([runs / "s9-test" / "scored-r1-both" / "judgments.jsonl"])
    hyb_judged = _judged(
        [runs / "s13b-test" / f"scored-{j}" / "judgments.jsonl" for j in ("gemini", "opus")]
    )
    # Arm 6 from its own test-run verdicts (re-judging arm 6 here gives cache hits, checked).
    cmp_judged = (
        [j for j in s9_judged if j.arm in (3, 5)]
        + [j for j in judged6 if j.run == 1]
        + [j for j in hyb_judged if j.arm in (7, 8)]
    )
    cmp_results = [r for r in s9 if r.arm in (3, 5)] + six + hyb
    out["hybrids"] = hybrid_rows(hyb)
    out["support_139_run1"] = support_rows(cmp_judged, cmp_results, ids, (3, 5, 6, 7, 8))
    out["paired_139_run1"] = hybrid_paired_rows(cmp_judged, ids)
    cmp_entries = taxonomy(
        [j for j in cmp_judged if j.item_id in ids and j.run == 1],
        [r for r in cmp_results if r.item_id in ids and r.run == 1],
        arms=(3, 5, 6, 7, 8),
    )
    out["taxonomy_139_run1"] = taxonomy_rows(cmp_entries)
    if hyb_judged:
        arm6_s13b = [j for j in hyb_judged if j.arm == 6]
        same = {(j.judge, j.name): [v.verdict for v in j.verdicts] for j in arm6_s13b}
        orig = {
            (j.judge, j.name): [v.verdict for v in j.verdicts]
            for j in judged6
            if j.run == 1 and j.item_id in ids
        }
        out["arm6_rejudged_identical"] = {
            "summaries": len(same),
            "identical": sum(orig.get(k) == v for k, v in same.items()),
            "cached": sum(j.cached for j in arm6_s13b),
        }

    horak = load_results(runs / "s9-horak" / "arms") + [
        r for r in load_results(runs / "s13-horak" / "arms") if r.arm == 6
    ]
    test = s9 + six
    out["gathered_horak"] = gathered_rows(horak, folder)
    out["gathered_test"] = gathered_rows(test, folder)
    out["literature_corrected"] = corrected_literature_rows(test, folder)

    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "s13b-results.json").write_text(json.dumps(out, indent=1, default=str) + "\n")
    (a.out / "s13b-taxonomy.jsonl").write_text(
        "".join(json.dumps(e, default=str) + "\n" for e in entries), "utf-8"
    )
    (a.out / "s13b-hand-check.md").write_text(
        entries_md(
            hand,
            "Hand check: 30 random arm-6 sentences not marked supported (post hoc)",
            "Seed fixed in `analysis.posthoc_team_failures`. Each entry shows the code's "
            "category and basis.",
        ),
        "utf-8",
    )
    (a.out / "s13b-sample.md").write_text(
        entries_md(
            strat,
            "A stratified sample of arm-6 sentences the judges did not mark supported",
            "Post hoc. About 50 entries, allocated by failure category; at most one quoted "
            "sentence per literature line. The full list stays in runs/ (gitignored).",
        ),
        "utf-8",
    )
    (a.out / "s13b-tables.md").write_text(tables(out), "utf-8")
    print(f"wrote {a.out}: {len(entries)} classified; hand check {len(hand)}; sample {len(strat)}")
    return 0


def tables(out: Mapping[str, Any]) -> str:
    parts = [
        "# Team failure analysis tables (post hoc)\n",
        "\n## (1) Taxonomy, arm 6, test runs\n\n",
    ]
    parts.append(md_table(out["taxonomy"]))
    for key, title in (
        ("hybrids", "(2) Hybrid arms"),
        ("support_139_run1", "(2) Citation support, 139 variants, run 1"),
        ("paired_139_run1", "(2) Paired differences, 139 variants, run 1"),
        ("taxonomy_139_run1", "(1)+(2) Taxonomy, 139 variants, run 1"),
    ):
        parts += [f"\n## {title}\n\n", md_table(out.get(key) or [])]
    for key in ("gathered_horak", "gathered_test"):
        rows = [{k: v for k, v in r.items() if k != "changed"} for r in out[key]]
        parts += [f"\n## (3) {key}\n\n", md_table(rows)]
    parts += ["\n## Corrected literature diagnostic (post hoc)\n\n"]
    parts.append(md_table(out["literature_corrected"]))
    if "arm6_rejudged_identical" in out:
        parts.append(f"\n\nArm 6 re-judged in this analysis: {out['arm6_rejudged_identical']}\n")
    return "".join(parts)


if __name__ == "__main__":
    raise SystemExit(main())
