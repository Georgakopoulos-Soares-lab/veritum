"""Exploratory: CIViC-Fact read as a one-sided test. Per-label results,
balanced accuracy, the score of a checker that rejects everything, and a keyword tally of the
verifier's own reasons for rejecting the true (SUPPORTS) claims. Reads saved outputs only."""

from __future__ import annotations

import json
import random
import re
import sqlite3
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

from analysis.common import pct
from veritum.scoring.civicfact import claim_record, expected

LABELS = ("SUPPORTS", "REVISIONS", "NEI")
CATEGORIES = ("variant origin", "evidence type", "disease name", "phenotypes", "therapy", "other")
GENERIC = {
    "cancer",
    "carcinoma",
    "tumor",
    "tumour",
    "disease",
    "neoplasm",
    "malignant",
    "solid",
    "primary",
    "cell",
    "type",
}
_ORIGIN = re.compile(r"germline|somatic|\borigin\b")
_TYPE = re.compile(
    r"\b(?:predictive|diagnostic|prognostic|predisposing|functional|oncogenic)\W+(?:\w+\W+)?"
    r"(?:evidence|label|type|framing|category|categories|classification)\b|evidence[- ]type"
)
_DISEASE = re.compile(r"\bdisease\b|cancer type|tumou?r type|\bindication\b|\bdiagnosis\b")
_PHENOTYPE = re.compile(r"phenotype")
_THERAPY = re.compile(r"\btherap(?:y|ies)\b")
_NOT_MENTIONED = re.compile(
    r"says nothing about|does not mention|doesn't mention|no mention|never mentions|not mentioned"
)


def _words(names: Sequence[str]) -> set[str]:
    out: set[str] = set()
    for n in names:
        out |= {w for w in re.findall(r"[a-z0-9]+", n.lower()) if len(w) >= 4}
    return out - GENERIC


def categories(reason: str, record: Mapping[str, Any]) -> list[str]:
    """Every A3 category the reason matches; ["other"] when none does."""
    r = reason.lower()
    words = set(re.findall(r"[a-z0-9]+", r))
    disease = str(record.get("disease") or "")
    phenotypes = [str(p) for p in record.get("phenotypes") or []]
    therapies = [str(t) for t in record.get("therapies") or []]
    hits = []
    if _ORIGIN.search(r):
        hits.append("variant origin")
    if _TYPE.search(r):
        hits.append("evidence type")
    if _DISEASE.search(r) or (disease and _words([disease]) & words):
        hits.append("disease name")
    if _PHENOTYPE.search(r) or any(p.lower() in r for p in phenotypes if p):
        hits.append("phenotypes")
    if _THERAPY.search(r) or (_words(therapies) & words):
        hits.append("therapy")
    return hits or ["other"]


def not_mentioned(reason: str) -> bool:
    return bool(_NOT_MENTIONED.search(reason.lower()))


def label_table(
    rows: Sequence[Mapping[str, Any]], verdict: Callable[[Mapping[str, Any]], str]
) -> dict[str, Any]:
    """Per-label agreement (plan mapping), overall agreement and balanced accuracy, with the
    verdict read by `verdict` (the verifier's, or a fixed one)."""
    by: dict[str, list[int]] = {g: [0, 0] for g in LABELS}
    for r in rows:
        g = str(r["gold"]).upper()
        cell = by.setdefault(g, [0, 0])
        cell[0] += verdict(r) in expected(g)
        cell[1] += 1
    shares = [k / n for k, n in by.values() if n]
    agree = sum(k for k, _ in by.values())
    n = sum(m for _, m in by.values())
    return {
        "by_label": {g: {"agree": k, "n": m, "pct": pct(k, m)} for g, (k, m) in by.items()},
        "agree": agree,
        "n": n,
        "agree_pct": pct(agree, n),
        "balanced_accuracy_pct": round(100 * sum(shares) / len(shares), 1) if shares else None,
    }


def two_sided(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    true_claims = [r for r in rows if str(r["gold"]).upper() == "SUPPORTS"]
    other = [r for r in rows if str(r["gold"]).upper() != "SUPPORTS"]
    accepted = sum(r["verdict"] == "supported" for r in true_claims)
    rejected = sum(r["verdict"] != "supported" for r in other)
    return {
        "true_claims_accepted": accepted,
        "true_claims": len(true_claims),
        "true_claims_accepted_pct": pct(accepted, len(true_claims)),
        "other_claims_rejected": rejected,
        "other_claims": len(other),
        "other_claims_rejected_pct": pct(rejected, len(other)),
    }


def load_reasons(calls_path: Path, cache_path: Path) -> dict[str, str]:
    """pair id -> the verifier's stated reason, from the saved response (read only)."""
    keys: dict[str, str] = {}
    for line in calls_path.read_text("utf-8").splitlines():
        if line.strip():
            c = json.loads(line)
            keys[str(c["case_id"]).removeprefix("civicfact-")] = str(c["request_key"])
    con = sqlite3.connect(f"file:{cache_path}?immutable=1", uri=True)
    try:
        out: dict[str, str] = {}
        for pid, key in keys.items():
            row = con.execute("select content from responses where key = ?", (key,)).fetchone()
            if row is None:
                continue
            verdicts = json.loads(row[0]).get("verdicts") or [{}]
            out[pid] = str(verdicts[0].get("reason") or "")
        return out
    finally:
        con.close()


def reason_tally(
    rows: Sequence[Mapping[str, Any]],
    reasons: Mapping[str, str],
    pairs: Mapping[str, Mapping[str, Any]],
    seed: int = 6301,
    n_examples: int = 20,
) -> dict[str, Any]:
    """Categories of the reasons for the SUPPORTS pairs not judged supported."""
    rejected = [
        r for r in rows if str(r["gold"]).upper() == "SUPPORTS" and r["verdict"] != "supported"
    ]
    counts: Counter[str] = Counter()
    n_cats: Counter[int] = Counter()
    modified: Counter[str] = Counter()
    tagged = []
    missing = 0
    mentioned = 0
    for r in rejected:
        pid = str(r["id"])
        reason = reasons.get(pid)
        if reason is None:
            missing += 1
            continue
        pair = pairs.get(pid) or {}
        cats = categories(reason, claim_record(pair) if pair else {})
        counts.update(cats)
        n_cats[0 if cats == ["other"] else len(cats)] += 1
        mentioned += not_mentioned(reason)
        if "modified" in str(pair.get("claim.source") or ""):
            modified.update(cats)
        tagged.append({"id": pid, "claim": r.get("claim"), "reason": reason, "categories": cats})
    rng = random.Random(seed)
    examples = rng.sample(tagged, min(n_examples, len(tagged)))
    n = len(tagged)
    return {
        "rejected_true_claims": len(rejected),
        "with_reason": n,
        "missing_reason": missing,
        "by_category": {
            c: {"n": counts.get(c, 0), "pct": pct(counts.get(c, 0), n)} for c in CATEGORIES
        },
        "categories_per_reason": {str(k): v for k, v in sorted(n_cats.items())},
        "passage_does_not_mention_variant": mentioned,
        "modified_disease_claims": {
            "n": sum(
                "modified" in str((pairs.get(str(r["id"])) or {}).get("claim.source") or "")
                for r in rejected
            ),
            "by_category": dict(modified),
        },
        "examples": examples,
    }


def analyse(
    results_path: Path, calls_path: Path, cache_path: Path, pairs_path: Path
) -> dict[str, Any]:
    """The whole one-sided analysis, from the saved CIViC-Fact rerun outputs."""
    from veritum.scoring.civicfact import load_subset

    data = json.loads(results_path.read_text("utf-8"))
    rows = list(data["rows"])
    pairs = {str(p["id"]): p for p in load_subset(pairs_path)}
    reasons = load_reasons(calls_path, cache_path)
    return {
        "pre_specified": {
            "agree": data["agree"],
            "pairs": data["pairs"],
            "flag_agree": data["flag_agree"],
        },
        "verifier": label_table(rows, lambda r: str(r["verdict"])),
        "reject_everything": label_table(rows, lambda r: "unsupported"),
        "two_sided": two_sided(rows),
        "reasons": reason_tally(rows, reasons, pairs),
    }
