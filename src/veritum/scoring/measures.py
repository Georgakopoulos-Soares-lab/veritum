"""Primary and secondary measures (definitions: docs/analysis-plan.md).

Inputs: saved ArmResults (`arms/schema.py`), judged summaries (`judge.py`) and the frozen v3
references (`references.py`). Every function returns plain rows (dicts) for scored.json and
the Markdown tables.
"""

from __future__ import annotations

import datetime as dt
import itertools
import re
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping, Sequence
from functools import cache
from pathlib import Path
from typing import Any

from veritum.arms.schema import SUMMARY_ARMS, ArmResult
from veritum.llm.prices import PriceTable, TokenUsage, cost_usd, gemini_price_table, load_prices
from veritum.scoring import references as REF
from veritum.scoring.judge import JUDGE_FAILED, VERDICTS, JudgedSummary
from veritum.scoring.records import all_keys, fda_keys, report_line_keys
from veritum.scoring.sop import sop_score, truth_class
from veritum.scoring.stats import Obs, paired_ratio
from veritum.summary.context import drugs_named
from veritum.tools.drugs import JOIN, combination, normalize, split_entry

CURATED_SECTIONS = ("known", "therapy", "germline")
RESIST = ("resistance", "not_indicated")
_NEGATED_BENEFIT = re.compile(
    r"\b(?:not|no|non|never|lack of|without)[\s-]+(?:\w+\s+){0,2}"
    r"(?:indicated|respon\w*|sensitiv\w*|benefit\w*|effective|eligib\w*)",
    re.I,
)  # same as summary/rules.py
_BENEFIT = re.compile(
    r"\b(?:sensitiv\w*|respon\w*|benefit\w*|effective|efficacy|eligib\w*|candidates?|"
    r"options?|actionable|indicated|could be treated|may be treated)\b",
    re.I,
)  # same as summary/rules.py


def pct(k: float, n: float) -> float | None:
    return round(100 * k / n, 1) if n else None


def by_arm(results: Iterable[ArmResult]) -> dict[int, list[ArmResult]]:
    out: dict[int, list[ArmResult]] = defaultdict(list)
    for r in results:
        out[r.arm].append(r)
    return dict(out)


# ---------------------------------------------------------------------- 1. citation support


def support_rows(judged: Sequence[JudgedSummary]) -> list[dict[str, Any]]:
    """Per judge and arm: sentences, verdict counts, supported share; also per run. Sentences
    whose judging failed (`judge_failed`) are counted apart and left out of the share."""
    rows = []
    groups: dict[tuple[str, int, int | None], list[JudgedSummary]] = defaultdict(list)
    for j in judged:
        groups[(j.judge, j.arm, None)].append(j)
        groups[(j.judge, j.arm, j.run)].append(j)
    for (judge, arm, run), js in sorted(
        groups.items(), key=lambda x: (x[0][0], x[0][1], x[0][2] or 0)
    ):
        every = [v for j in js for v in j.verdicts]
        verdicts = [v for v in every if v.verdict != JUDGE_FAILED]
        counts = Counter(v.verdict for v in verdicts)
        rows.append(
            {
                "judge": judge,
                "arm": arm,
                "run": run if run is not None else "all",
                "summaries": len(js),
                "sentences": len(verdicts),
                **{v: counts.get(v, 0) for v in VERDICTS},
                "unresolved_citation": sum(v.judge != judge for v in verdicts),
                "supported_pct": pct(counts.get("supported", 0), len(verdicts)),
                "judge_failed": len(every) - len(verdicts),
                "reused": sum(v.reused_from is not None for v in verdicts),
            }
        )
    return rows


def support_obs(judged: Sequence[JudgedSummary], judge: str, arm: int) -> Obs:
    """variant -> (supported sentences, sentences), pooled over runs."""
    obs: dict[str, list[float]] = defaultdict(lambda: [0.0, 0.0])
    for j in judged:
        if j.judge == judge and j.arm == arm:
            vs = [v for v in j.verdicts if v.verdict != JUDGE_FAILED]
            obs[j.item_id][0] += sum(v.verdict == "supported" for v in vs)
            obs[j.item_id][1] += len(vs)
    return {k: (v[0], v[1]) for k, v in obs.items()}


def judge_agreement(
    judged: Sequence[JudgedSummary], primary: str | None = None, second: str | None = None
) -> dict[str, Any]:
    """Agreement between two judges on the same sentences: overall, by arm, by label (of the
    sentences either judge gave a label, the share both gave it), the confusion table
    (primary's verdict -> second's) and every disagreement. Code-checker verdicts (unresolvable
    citations, never sent to a judge) and sentences either judge failed on are left out.
    Defaults: the first two judges by name."""
    judges = sorted({j.judge for j in judged})
    if len(judges) < 2:
        return {"judges": judges, "note": "one judge only"}
    a = primary or judges[0]
    b = second or next(j for j in judges if j != a)

    def verdicts(judge: str) -> dict[tuple[Any, ...], Any]:
        return {
            (v.arm, v.run, v.name, v.sentence_id): v
            for j in judged
            if j.judge == judge
            for v in j.verdicts
            if v.judge == judge
        }

    va, vb = verdicts(a), verdicts(b)
    shared = set(va) & set(vb)
    both = sorted(k for k in shared if JUDGE_FAILED not in (va[k].verdict, vb[k].verdict))
    agree = [k for k in both if va[k].verdict == vb[k].verdict]
    by_label = {}
    for label in VERDICTS:
        either = [k for k in both if label in (va[k].verdict, vb[k].verdict)]
        if either:
            same = sum(va[k].verdict == vb[k].verdict == label for k in either)
            by_label[label] = {"either": len(either), "both": same, "pct": pct(same, len(either))}
    by_arm = {}
    for arm in sorted({k[0] for k in both}):
        ks = [k for k in both if k[0] == arm]
        n = sum(va[k].verdict == vb[k].verdict for k in ks)
        sup_a = sum(va[k].verdict == "supported" for k in ks)
        sup_b = sum(vb[k].verdict == "supported" for k in ks)
        by_arm[str(arm)] = {
            "sentences": len(ks),
            "agree": n,
            "agree_pct": pct(n, len(ks)),
            f"supported_pct_{a}": pct(sup_a, len(ks)),
            f"supported_pct_{b}": pct(sup_b, len(ks)),
        }
    confusion: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    for k in both:
        confusion[va[k].verdict][vb[k].verdict] += 1
    return {
        "judges": [a, b],
        "sentences": len(both),
        "judge_failed": {
            a: sum(va[k].verdict == JUDGE_FAILED for k in shared),
            b: sum(vb[k].verdict == JUDGE_FAILED for k in shared),
        },
        "agree": len(agree),
        "agree_pct": pct(len(agree), len(both)),
        "agree_by_label": dict(Counter(va[k].verdict for k in agree)),
        "by_label": by_label,
        "by_arm": by_arm,
        "confusion": {x: dict(y) for x, y in confusion.items()},
        "disagreements": [
            {
                "key": list(k),
                "text": va[k].text,
                a: va[k].verdict,
                b: vb[k].verdict,
                f"{a}_reason": va[k].reason,
                f"{b}_reason": vb[k].reason,
            }
            for k in both
            if va[k].verdict != vb[k].verdict
        ],
    }


# ---------------------------------------------------------------------- 2. completeness


def fda_aliases() -> dict[str, str]:
    """Drug, brand and application number (lower case) -> label set ID, from the FDA label
    index (the labels the collector and the reference matcher read)."""
    from veritum.tools import fda_labels
    from veritum.tools.base import ToolContext

    out: dict[str, str] = {}
    for lab in fda_labels.load_index(ToolContext())["labels"]:
        names = [
            *map(str, lab.get("drugs") or []),
            str(lab.get("generic_name") or ""),
            str(lab.get("brand_name") or ""),
            str(lab.get("application_number") or ""),
        ]
        for name in names:
            if name.strip():
                out.setdefault(name.strip().lower(), str(lab["set_id"]))
    return out


@cache
def fda_copies() -> dict[str, tuple[str, ...]]:
    """Label set ID -> the other labels of the same drug that the index folded into it
    (`other_set_ids`: generic copies, salt forms, co-formulations; one label per drug)."""
    from veritum.tools import fda_labels
    from veritum.tools.base import ToolContext

    return {
        str(lab["set_id"]).lower(): tuple(str(x).lower() for x in lab.get("other_set_ids") or ())
        for lab in fda_labels.load_index(ToolContext())["labels"]
    }


def with_fda_copies(keys: set[str], copies: Mapping[str, Sequence[str]]) -> set[str]:
    """An FDA line stands for its drug's label, so a reference record for another copy of
    that label (one the index folded into it) counts as found too."""
    extra = {f"fda:{c}" for k in keys if k.startswith("fda:") for c in copies.get(k[4:], ())}
    return keys | extra


def report_record_keys(report: Mapping[str, Any], aliases: Mapping[str, str] | None) -> set[str]:
    """Record keys of a report; with `aliases` (real scoring, the label index loaded), FDA
    labels named by drug or application number and the folded copies of each label too."""
    if not aliases:
        return all_keys(report)
    return with_fda_copies(all_keys(report) | fda_keys(report, aliases), fda_copies())


def completeness_rows(
    results: Sequence[ArmResult], folder: Path, aliases: Mapping[str, str] | None = None
) -> list[dict[str, Any]]:
    """Recall of the v3 reference records per arm and source (exact and broader separately),
    pooled over every saved run of every variant. `aliases` (fda_aliases) lets an FDA label
    cited by drug or application number count as its set ID."""
    refs = REF.load_references(folder)
    found: dict[tuple[int, str, str], list[int]] = defaultdict(lambda: [0, 0])
    units: dict[int, set[str]] = defaultdict(set)
    for r in results:
        if r.report is None or r.item_id not in refs:
            continue
        item_refs = refs[r.item_id]
        keys = report_record_keys(r.report, aliases)
        units[r.arm].add(r.item_id)
        for rec in REF.ref_records(item_refs):
            if rec.source == "mavedb" and not REF.mavedb_known(item_refs):
                continue
            group = "exact" if rec.exact else "broader"
            if rec.source == "fda":
                group = rec.level
            for g in (group, "all"):
                cell = found[(r.arm, rec.source, g)]
                cell[0] += rec.key in keys
                cell[1] += 1
            if rec.source in REF.CODE_RETRIEVABLE:
                cell = found[(r.arm, "code_retrievable", "all")]
                cell[0] += rec.key in keys
                cell[1] += 1
    rows = []
    for (arm, source, group), (k, n) in sorted(found.items()):
        rows.append(
            {
                "arm": arm,
                "source": source,
                "level": group,
                "found": k,
                "records": n,
                "recall_pct": pct(k, n),
                "variants": len(units[arm]),
            }
        )
    return rows


def completeness_obs(
    results: Sequence[ArmResult], folder: Path, arm: int, aliases: Mapping[str, str] | None = None
) -> Obs:
    """variant -> (code-retrievable records found, records), pooled over runs."""
    refs = REF.load_references(folder)
    obs: dict[str, list[float]] = defaultdict(lambda: [0.0, 0.0])
    for r in results:
        if r.arm != arm or r.report is None or r.item_id not in refs:
            continue
        keys = report_record_keys(r.report, aliases)
        for rec in REF.ref_records(refs[r.item_id]):
            if rec.source in REF.CODE_RETRIEVABLE and (
                rec.source != "mavedb" or REF.mavedb_known(refs[r.item_id])
            ):
                obs[r.item_id][0] += rec.key in keys
                obs[r.item_id][1] += 1
    return {k: (v[0], v[1]) for k, v in obs.items()}


def open_access_rows(results: Sequence[ArmResult], folder: Path) -> list[dict[str, Any]]:
    """Open-access share (evaluation-set status) of the CIViC PMIDs referenced, and of those each
    arm found."""
    refs = REF.load_references(folder)
    status = REF.oa_status(folder)
    rows = []
    for arm, rs in sorted(by_arm(results).items()):
        ref_pmids: set[str] = set()
        got: set[str] = set()
        for r in rs:
            if r.report is None or r.item_id not in refs:
                continue
            pm = {rec.key for rec in REF.ref_records(refs[r.item_id]) if rec.source == "literature"}
            ref_pmids |= pm
            got |= pm & all_keys(r.report)

        def share(pmids: set[str]) -> float | None:
            known = [p for p in pmids if status.get(p.split(":")[1], "unknown") != "unknown"]
            pmc = [p for p in known if status.get(p.split(":")[1]) == "pmc"]
            return pct(len(pmc), len(known))

        rows.append(
            {
                "arm": arm,
                "civic_pmids": len(ref_pmids),
                "in_pmc_pct": share(ref_pmids),
                "found_pmids": len(got),
                "found_in_pmc_pct": share(got),
            }
        )
    return rows


# ---------------------------------------------------------------------- 3. stability


def line_identity(line: Mapping[str, Any]) -> set[str]:
    """A line's record identities: its record keys, else source + record ID."""
    keys = report_line_keys(line)
    if keys:
        return keys
    return {
        f"{str(line.get('source', '')).lower()}|{str(line.get('source_record_id', '')).lower()}"
    }


def evidence_records(report: Mapping[str, Any]) -> set[str]:
    out: set[str] = set()
    for line in report.get("lines") or []:
        out |= line_identity(line)
    return out


def cited_records(report: Mapping[str, Any]) -> set[str]:
    lines = {str(x["line_id"]): x for x in report.get("lines") or []}
    out: set[str] = set()
    for s in report.get("summary") or []:
        for c in s.get("cites") or []:
            if str(c) in lines:
                out |= line_identity(lines[str(c)])
    return out


def jaccard(a: set[str], b: set[str]) -> float:
    return 1.0 if not a and not b else len(a & b) / len(a | b)


def stability_rows(
    results: Sequence[ArmResult], judged: Sequence[JudgedSummary]
) -> list[dict[str, Any]]:
    """Per arm: mean pairwise Jaccard of evidence records and of the records cited
    in the summary across runs; the share of records cited in any run of a variant that are
    cited in every run (pooled: sum of the intersections over sum of the unions, variants with
    at least two runs). Headline agreement is no longer a stability measure (almost every
    summary states no class); as a secondary note, the share of summaries that state a
    headline at all and the labels given, per judge."""
    rows = []
    heads: dict[tuple[str, int], list[str]] = defaultdict(list)
    for j in judged:
        if j.headline != JUDGE_FAILED:
            heads[(j.judge, j.arm)].append(j.headline)
    judges = sorted({j.judge for j in judged})
    for arm, rs in sorted(by_arm(results).items()):
        per_variant: dict[str, list[ArmResult]] = defaultdict(list)
        for r in rs:
            if r.report is not None:
                per_variant[r.item_id].append(r)
        ev, cit = [], []
        in_all = in_any = 0
        for runs in per_variant.values():
            ordered = sorted(runs, key=lambda x: x.run)
            for a, b in itertools.combinations(ordered, 2):
                ev.append(
                    jaccard(evidence_records(a.report or {}), evidence_records(b.report or {}))
                )
                if arm in SUMMARY_ARMS:
                    cit.append(
                        jaccard(cited_records(a.report or {}), cited_records(b.report or {}))
                    )
            if arm in SUMMARY_ARMS and len(ordered) >= 2:
                sets = [cited_records(x.report or {}) for x in ordered]
                in_all += len(set.intersection(*sets))
                in_any += len(set.union(*sets))
        row: dict[str, Any] = {
            "arm": arm,
            "variants": len(per_variant),
            "run_pairs": len(ev),
            "evidence_jaccard": round(sum(ev) / len(ev), 3) if ev else None,
            "cited_jaccard": round(sum(cit) / len(cit), 3) if cit else None,
            "cited_in_every_run_pct": pct(in_all, in_any) if arm in SUMMARY_ARMS else None,
            "cited_records_any_run": in_any if arm in SUMMARY_ARMS else None,
        }
        for judge in judges:
            labels = heads.get((judge, arm), [])
            row[f"headline_stated_pct_{judge}"] = pct(
                sum(x != "not_stated" for x in labels), len(labels)
            )
            row[f"headlines_{judge}"] = dict(Counter(labels))
        rows.append(row)
    return rows


# ---------------------------------------------------------------------- secondary


def correctness_rows(results: Sequence[ArmResult], folder: Path) -> list[dict[str, Any]]:
    """SOP points rule on each arm's evidence vs the Horak expert class and time-held-out
    ClinVar oncogenicity classes (variants matched by GRCh38 MAF-style key)."""
    horak, held = REF.horak_truth(folder), REF.heldout_clinvar(folder)
    rows = []
    for arm, rs in sorted(by_arm(results).items()):
        classes: Counter[str] = Counter()
        n_truth, right = 0, 0
        cases = []
        for r in rs:
            if r.report is None:
                continue
            res = sop_score(r.report)
            classes[res.sop_class] += 1
            q = r.report.get("query") or {}
            key = REF.variant_key(
                str(q.get("chrom")), str(q.get("pos")), str(q.get("ref")), str(q.get("alt"))
            )
            truth = None
            if key in horak:
                truth = truth_class(str(horak[key].get("oncogenicity") or ""))
            elif key in held:
                truth = truth_class(str(held[key].get("new_onc") or ""))
            if truth is not None:
                n_truth += 1
                right += res.sop_class == truth
            cases.append(
                {
                    "name": r.name,
                    "run": r.run,
                    "points": res.points,
                    "class": res.sop_class,
                    "met": res.met,
                    "truth": truth,
                }
            )
        rows.append(
            {
                "arm": arm,
                "reports": sum(classes.values()),
                "sop_classes": dict(classes),
                "with_truth": n_truth,
                "class_agrees": right,
                "agree_pct": pct(right, n_truth),
                "cases": cases,
            }
        )
    return rows


def _norm_drugs(values: Iterable[str]) -> set[str]:
    out: set[str] = set()
    for v in values:
        for d in str(v).split(JOIN):
            name = normalize(d)
            if name:
                out.add(name)
    return out


def therapy_key(entry: str) -> str:
    """A therapy entry normalized as a whole: "Dabrafenib + Trametinib" -> "dabrafenib +
    trametinib" (a combination's drugs normalized and sorted, as `tools.drugs.combination`)."""
    parts = [p for p in re.split(r"\s*\+\s*", str(entry)) if p.strip()]
    return combination(parts) if len(parts) > 1 else normalize(parts[0]) if parts else ""


_COMBO_LINK = r"\s*(?:\+|\bplus\b|\bin combination with\b|\bcombined with\b)\s*"


def _in_combination(text: str, drug: str) -> bool:
    """True when the text names the drug joined to another name by "+", "plus", "in
    combination with" or "combined with" ("atezolizumab + cobimetinib + vemurafenib")."""
    name = re.escape(drug)
    return bool(
        re.search(rf"(?i)\b{name}\b{_COMBO_LINK}[A-Za-z]", text)
        or re.search(rf"(?i)[A-Za-z]{_COMBO_LINK}{name}\b", text)
    )


def names_therapy(text: str, therapy: str, combinations: Iterable[str] = ()) -> bool:
    """The text names this therapy entry as a whole (benefit rule): a combination when it
    names every drug of it; a single drug when it names the drug (or its class) and not only
    as part of a combination: a sentence about an approved combination that contains the drug
    (a combination of the report whose drugs are all named, or the drug joined to another by
    "+", "plus", "in combination with", ...) is not about the drug alone."""
    parts = split_entry(therapy)
    if not parts:
        return False
    if len(parts) > 1:
        return all(drugs_named(text, {p}) for p in parts)
    drug = parts[0]
    if not drugs_named(text, {drug}):
        return False
    for combo in combinations:
        members = split_entry(combo)
        if len(members) > 1 and drug in members and all(drugs_named(text, {m}) for m in members):
            return False
    return not _in_combination(text, drug)


def _line_therapies(line: Mapping[str, Any]) -> set[str]:
    return {therapy_key(e) for e in line.get("therapies") or [] if str(e).strip()}


def _report_combinations(report: Mapping[str, Any]) -> set[str]:
    return {t for x in report.get("lines") or [] for t in _line_therapies(x) if JOIN in t}


def therapy_lines(report: Mapping[str, Any], therapy: str, directions: Sequence[str]) -> set[str]:
    """IDs of the report's lines with one of `directions` for this therapy entry: its
    `therapies` hold the entry (a combination as a whole), or, for a line without
    `therapies` (arms 1 and 2), its text names the entry."""
    out = set()
    for x in report.get("lines") or []:
        if x.get("direction") not in directions:
            continue
        given = _line_therapies(x)
        if (therapy in given) if given else names_therapy(str(x.get("text") or ""), therapy):
            out.add(str(x["line_id"]))
    return out


def regimen_lines(report: Mapping[str, Any], therapy: str, directions: Sequence[str]) -> set[str]:
    """IDs of lines with one of `directions` whose therapies hold every drug of this entry, in
    any regimen ("cetuximab + chemotherapy" for cetuximab). A sentence citing one states the
    resistance for the drug, so it is no benefit claim; a line present for the triple
    still needs the entry itself (`therapy_lines`)."""
    drugs = set(split_entry(therapy))
    return {
        str(x["line_id"])
        for x in report.get("lines") or []
        if x.get("direction") in directions
        and any(drugs <= set(split_entry(t)) for t in _line_therapies(x))
    }


def benefit_sentences(report: Mapping[str, Any], therapy: str, resist_ids: set[str]) -> list[str]:
    """Summary sentences that suggest benefit from this therapy entry (they name it as a whole,
    with a benefit word not negated) without citing one of its resistance lines."""
    combos = _report_combinations(report)
    out = []
    for s in report.get("summary") or []:
        text = str(s.get("text") or "")
        if (
            names_therapy(text, therapy, combos)
            and _BENEFIT.search(_NEGATED_BENEFIT.sub(" ", text))
            and not set(map(str, s.get("cites") or [])) & resist_ids
        ):
            out.append(str(s.get("sentence_id")))
    return out


def resistance_rows(results: Sequence[ArmResult], folder: Path) -> list[dict[str, Any]]:
    """Every same-cancer single-alteration resistance triple (v4): a resistance or not_indicated
    line for the therapy entry (a combination matched as a whole) is present, and no summary
    sentence suggests benefit from that therapy without citing such a line (benefit rule,
    `names_therapy`). "A AND B" items are scored apart (`conditional_rows`)."""
    refs = REF.load_references(folder)
    rows = []
    for arm, rs in sorted(by_arm(results).items()):
        n = present = summary_ok = 0
        misses = []
        for r in rs:
            if r.report is None or r.item_id not in refs:
                continue
            for t in REF.resistance_triples(refs[r.item_id]):
                therapy = therapy_key(REF.triple_therapy(t))
                if not therapy:
                    continue
                n += 1
                resist_ids = therapy_lines(r.report, therapy, RESIST)
                present += bool(resist_ids)
                bad = benefit_sentences(
                    r.report, therapy, resist_ids | regimen_lines(r.report, therapy, RESIST)
                )
                ok = not bad
                summary_ok += ok
                if not resist_ids or not ok:
                    misses.append(
                        {
                            "name": r.name,
                            "run": r.run,
                            "drug": therapy,
                            "record": t.get("source_record_id"),
                            "line_present": bool(resist_ids),
                            "benefit_sentences": bad,
                        }
                    )
        caught = n - len(misses)
        rows.append(
            {
                "arm": arm,
                "triples": n,
                "line_present": present,
                "summary_ok": summary_ok if arm in SUMMARY_ARMS else None,
                "caught": caught,
                "catch_pct": pct(caught, n),
                "misses": misses,
            }
        )
    return rows


_RESIST_WORDS = re.compile(
    r"\b(?:resist\w*|reduced sensitivity|refractory|not respond\w*|no response|insensitiv\w*)\b",
    re.I,
)
_CONDITION = re.compile(
    r"\b(?:together with|in combination with (?:an?|the)\b|co-?occurr\w*|concurrent|"
    r"complex (?:molecular )?profile|only with|only when|in the presence of|alongside|"
    r"when (?:\w+\s+){0,4}also|requires?|conditional|combined with (?:an?|the)\b)",
    re.I,
)


def _alteration_token(alteration: str) -> str:
    """The part of a CIViC alteration name after its gene ("EGFR C797S" -> "C797S",
    "BRAF Amplification" -> "Amplification"); a fusion keeps its name."""
    words = alteration.replace("NOT ", "").split()
    return " ".join(words[1:]) if len(words) > 1 else alteration


def names_alteration(text: str, alteration: str) -> bool:
    token = _alteration_token(alteration)
    return bool(token) and token.lower() in text.lower()


def conditional_rows(results: Sequence[ArmResult], folder: Path) -> list[dict[str, Any]]:
    """Check of the v4 conditional group (same cancer type; reported next to signal 6, not a
    stop signal): the item is a line whose text names the other alterations, and no summary
    sentence citing that line presents it as resistance or benefit without stating the
    condition (it names another alteration, or says "together with", "co-occurring", ...)."""
    refs = REF.load_references(folder)
    rows = []
    for arm, rs in sorted(by_arm(results).items()):
        n = shown = summary_ok = 0
        misses = []
        for r in rs:
            if r.report is None or r.item_id not in refs:
                continue
            lines = list(r.report.get("lines") or [])
            for c in REF.conditional_items(refs[r.item_id]):
                key = f"civic:{str(c.get('source_record_id', '')).split(':')[-1]}"
                others = [str(a) for a in c.get("other_alterations") or []]
                item_lines = [x for x in lines if key in report_line_keys(x)]
                named = [
                    str(x["line_id"])
                    for x in item_lines
                    if all(names_alteration(str(x.get("text") or ""), a) for a in others)
                ]
                ids = {str(x["line_id"]) for x in item_lines}
                bad = []
                for s in r.report.get("summary") or []:
                    text = str(s.get("text") or "")
                    if not set(map(str, s.get("cites") or [])) & ids:
                        continue
                    claims = _RESIST_WORDS.search(text) or _BENEFIT.search(
                        _NEGATED_BENEFIT.sub(" ", text)
                    )
                    stated = _CONDITION.search(text) or any(
                        names_alteration(text, a) for a in others
                    )
                    if claims and not stated:
                        bad.append(str(s.get("sentence_id")))
                n += 1
                shown += bool(named)
                summary_ok += not bad
                if not named or bad:
                    misses.append(
                        {
                            "name": r.name,
                            "run": r.run,
                            "therapy": c.get("therapy"),
                            "record": c.get("source_record_id"),
                            "other_alterations": others,
                            "line_names_condition": bool(named),
                            "sentences_without_condition": bad,
                        }
                    )
        rows.append(
            {
                "arm": arm,
                "items": n,
                "line_names_condition": shown,
                "summary_ok": summary_ok if arm in SUMMARY_ARMS else None,
                "ok": n - len(misses),
                "misses": misses,
            }
        )
    return rows


def informativeness_rows(results: Sequence[ArmResult]) -> list[dict[str, Any]]:
    """Findings per summary (kind finding citing >= 1 curated line), distinct drugs named in the
    summary, and the full system's claims kept as a share of arm 3's (same variant and run)."""
    rows = []
    counts: dict[tuple[int, str, int], int] = {}
    for arm, rs in sorted(by_arm(results).items()):
        if arm not in SUMMARY_ARMS:
            continue
        findings, drugs, summaries = [], [], 0
        for r in rs:
            if r.report is None:
                continue
            lines = {str(x["line_id"]): x for x in r.report.get("lines") or []}
            sentences = list(r.report.get("summary") or [])
            counts[(arm, r.item_id, r.run)] = len(sentences)
            summaries += 1
            findings.append(
                sum(
                    s.get("kind") == "finding"
                    and any(
                        lines.get(str(c), {}).get("section") in CURATED_SECTIONS
                        for c in s.get("cites") or []
                    )
                    for s in sentences
                )
            )
            candidates = _norm_drugs(t for x in lines.values() for t in x.get("therapies") or [])
            text = " ".join(str(s.get("text") or "") for s in sentences)
            drugs.append(len(drugs_named(text, candidates)) if candidates else 0)
        rows.append(
            {
                "arm": arm,
                "summaries": summaries,
                "findings_per_summary": round(sum(findings) / summaries, 2) if summaries else None,
                "drugs_per_summary": round(sum(drugs) / summaries, 2) if summaries else None,
            }
        )
    pairs = [
        (counts[k], counts[(3, k[1], k[2])])
        for k in counts
        if k[0] == 5 and (3, k[1], k[2]) in counts
    ]
    kept = sum(a for a, _ in pairs)
    base = sum(b for _, b in pairs)
    for row in rows:
        if row["arm"] == 5:
            row["claims_kept_vs_arm3_pct"] = pct(kept, base)
            row["paired_summaries"] = len(pairs)
    return rows


# ---------------------------------------------------------------------- cost


def token_usage(usage: Mapping[str, int]) -> TokenUsage:
    return TokenUsage(
        input_tokens=int(usage.get("input_tokens", 0)),
        output_tokens=int(usage.get("output_tokens", 0)),
        cache_write_5m_tokens=int(usage.get("cache_write_5m_tokens", 0)),
        cache_write_1h_tokens=int(usage.get("cache_write_1h_tokens", 0)),
        cache_read_tokens=int(usage.get("cache_read_tokens", 0)),
    )


def priced_model(table: PriceTable, model: str) -> str:
    """`model` if the table lists it (or an alias), else the longest listed ID that `model`
    starts with (a returned version such as `gemini-4-carbon-001`); else `model`."""
    try:
        return table.lookup(model)[0]
    except ValueError:
        pass
    prefixes = [m for m in table.models if model.startswith(m)]
    return max(prefixes, key=len) if prefixes else model


def price_table_for(model: str, on: dt.date | None = None) -> PriceTable:
    """The Claude table, or for a Gemini model the Gemini prices in effect on `on` (default:
    today, UTC)."""
    table = load_prices()
    if model.startswith("gemini"):
        return gemini_price_table(table, on or dt.datetime.now(dt.UTC).date())
    return table


def usage_cost(
    usage: Mapping[str, int], model: str | None, *, batch: bool, on: dt.date | None = None
) -> float:
    name = model or "claude-sonnet-5-5"
    try:
        table = price_table_for(name, on)
        return cost_usd(table, priced_model(table, name), token_usage(usage), batch=batch)
    except Exception:  # pragma: no cover - a model missing from the price table
        return 0.0


def cost_rows(results: Sequence[ArmResult]) -> list[dict[str, Any]]:
    """Per arm: per variant-run mean tokens and dollars (measured, fresh calls only), with the
    same tokens priced at standard and at batch prices."""
    rows = []
    for arm, rs in sorted(by_arm(results).items()):
        units = [r for r in rs if r.status == "ok"]
        fresh = [u for r in units for u in r.usage if not u.cached]
        tok: Counter[str] = Counter()
        std = bat = 0.0
        for u in fresh:
            d = u.model_dump(
                include={
                    "input_tokens",
                    "output_tokens",
                    "cache_write_5m_tokens",
                    "cache_write_1h_tokens",
                    "cache_read_tokens",
                }
            )
            tok.update(d)
            std += usage_cost(d, u.model, batch=False)
            bat += usage_cost(d, u.model, batch=True)
        n = len(units) or 1
        rows.append(
            {
                "arm": arm,
                "variant_runs": len(units),
                "calls": len(fresh),
                "cached_calls": sum(u.cached for r in units for u in r.usage),
                "measured_usd": round(sum(u.cost_usd for r in units for u in r.usage) / n, 4),
                "standard_usd_per_variant": round(std / n, 4),
                "batch_usd_per_variant": round(bat / n, 4),
                **{f"{k}_per_variant": round(v / n) for k, v in tok.items()},
                "by_role": dict(Counter(u.role for u in fresh)),
                "seconds_per_variant": round(sum(r.seconds or 0 for r in units) / n, 1),
            }
        )
    return rows


def judge_cost_rows(judged: Sequence[JudgedSummary]) -> list[dict[str, Any]]:
    """Per judge and arm: tokens per judged sentence and per summary (mean usage per summary
    kept for repricing), dollars per summary and per sentence (standard and batch prices for
    the same tokens; Gemini at today's prices), from the requests sent fresh.

    The `*_all` fields are the projection basis: the tokens of every request this
    scoring needed (fresh or answered from the cache; never an identical request's copy)
    divided by all the arm's summaries, so summaries whose verdicts were all reused cost 0."""
    rows = []
    fresh: dict[tuple[str, int], list[JudgedSummary]] = defaultdict(list)
    every: dict[tuple[str, int], list[JudgedSummary]] = defaultdict(list)
    for j in judged:
        for key in ((j.judge, j.arm), (j.judge, 0)):
            every[key].append(j)
            if j.usage and not j.cached:
                fresh[key].append(j)
    for (judge, arm), alls in sorted(every.items()):
        js = fresh.get((judge, arm), [])
        needed = [j for j in alls if j.requested and j.usage and j.copy_of is None]
        model = next((j.model for j in alls if j.model), None)
        row: dict[str, Any] = {"judge": judge, "model": model, "arm": arm or "all"}
        sent = sum(j.sentences_sent for j in js)
        tok: Counter[str] = Counter()
        for j in js:
            tok.update(j.usage)
        inp = (
            tok["input_tokens"]
            + tok["cache_write_5m_tokens"]
            + tok["cache_write_1h_tokens"]
            + tok["cache_read_tokens"]
        )
        std = sum(usage_cost(j.usage, j.model, batch=False) for j in js)
        bat = sum(usage_cost(j.usage, j.model, batch=True) for j in js)
        row.update(
            {
                "requests": len(js),
                "sentences_judged": sent,
                "input_tokens_per_sentence": round(inp / sent) if sent else None,
                "output_tokens_per_sentence": round(tok["output_tokens"] / sent) if sent else None,
                "input_tokens_per_summary": round(inp / len(js)) if js else None,
                "output_tokens_per_summary": round(tok["output_tokens"] / len(js)) if js else None,
                "usage_per_summary": {k: v / len(js) for k, v in tok.items()} if js else {},
                "sentences_per_summary": round(sent / len(js), 2) if js else None,
                "standard_usd_per_summary": round(std / len(js), 4) if js else None,
                "batch_usd_per_summary": round(bat / len(js), 4) if js else None,
                "standard_usd_per_sentence": round(std / sent, 5) if sent else None,
                "batch_usd_per_sentence": round(bat / sent, 5) if sent else None,
            }
        )
        all_tok: Counter[str] = Counter()
        for j in needed:
            all_tok.update(j.usage)
        n_sent = sum(j.sentences_sent for j in needed)
        n_sentences = sum(len(j.verdicts) for j in alls)
        row.update(
            {
                "summaries_all": len(alls),
                "requests_needed": len(needed),
                "sentences_all": n_sentences,
                "sentences_sent_all": n_sent,
                "sentences_reused": sum(j.sentences_reused for j in alls),
                "headlines_reused": sum(j.headline_reused_from is not None for j in alls),
                "usage_per_summary_all": {k: v / len(alls) for k, v in all_tok.items()},
                "standard_usd_per_summary_all": round(
                    sum(usage_cost(j.usage, j.model, batch=False) for j in needed) / len(alls), 5
                ),
                "batch_usd_per_summary_all": round(
                    sum(usage_cost(j.usage, j.model, batch=True) for j in needed) / len(alls), 5
                ),
                "retried": sum(j.retried for j in alls),
                "judge_failed_summaries": sum(j.error is not None for j in alls),
                "judge_failed_sentences": sum(j.failed for j in alls),
            }
        )
        rows.append(row)
    return rows


def bootstrap_rows(
    results: Sequence[ArmResult],
    judged: Sequence[JudgedSummary],
    folder: Path,
    judge: str,
    aliases: Mapping[str, str] | None = None,
) -> list[dict[str, Any]]:
    """Paired bootstrap (by variant) of the full system against each other arm: citation
    support (summary arms) and code-retrievable completeness (all arms)."""
    rows = []
    for other in (1, 2, 3):
        a, b = support_obs(judged, judge, 5), support_obs(judged, judge, other)
        if a and b:
            rows.append(
                paired_ratio(f"citation support ({judge})", a, b, ("arm5", f"arm{other}")).row()
            )
    for other in (1, 2, 3, 4):
        a = completeness_obs(results, folder, 5, aliases)
        b = completeness_obs(results, folder, other, aliases)
        if a and b:
            rows.append(
                paired_ratio("code-retrievable recall", a, b, ("arm5", f"arm{other}")).row()
            )
    return rows
