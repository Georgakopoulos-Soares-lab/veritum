"""Exploratory: Horak set in three classes, and the SOP criteria our
evidence met against the criteria Horak et al. list; which missing criteria explain the
under-calls. Reads `runs/s9-horak/scored/correctness.json` and `horak.jsonl`."""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Mapping, Sequence
from typing import Any

from analysis.common import pct
from veritum.scoring.sop import sop_class

ORDER = ("benign", "likely_benign", "uncertain", "likely_oncogenic", "oncogenic")
THREE = {
    "oncogenic": "O/LO",
    "likely_oncogenic": "O/LO",
    "uncertain": "VUS",
    "likely_benign": "LB/B",
    "benign": "LB/B",
}
# Horak et al. 2022 points per criterion.
HORAK_POINTS = {
    "OVS1": 8,
    "OS1": 4,
    "OS2": 4,
    "OS3": 4,
    "OM1": 2,
    "OM2": 2,
    "OM3": 2,
    "OM4": 2,
    "OP1": 1,
    "OP2": 1,
    "OP3": 1,
    "OP4": 1,
    "SBVS1": -8,
    "SBS1": -4,
    "SBS2": -4,
    "SBP1": -1,
    "SBP2": -1,
}
STRENGTH_POINTS = {"very strong": 8, "verystrong": 8, "strong": 4, "moderate": 2, "supporting": 1}
EVALUABLE = {
    "OVS1",
    "OS1",
    "OS3",
    "OM2",
    "OM3",
    "OM4",
    "OP1",
    "OP3",
    "OP4",
    "SBVS1",
    "SBS1",
    "SBP1",
}


def three(cls: str | None) -> str | None:
    return THREE.get(cls or "")


def parse_codes(text: str) -> list[str]:
    """Horak's listed codes ("OS2, OS3, OP4, OP1"), as written (e.g. "OS2_Moderate"); "None"
    (no criterion met) gives an empty list."""
    codes = [c.strip() for c in re.split(r"[,;]", text or "") if c.strip()]
    return [c for c in codes if c.lower() != "none"]


def base(code: str) -> str:
    return re.split(r"[_\s(]", code.strip())[0].upper()


def code_points(code: str) -> int:
    """Points of a listed code; a written strength overrides the default (sign kept)."""
    b = base(code)
    default = HORAK_POINTS.get(b, 0)
    m = re.search(r"(very\s*strong|strong|moderate|supporting)", code, re.I)
    if m and default:
        size = STRENGTH_POINTS[m.group(1).lower().replace(" ", "")]
        return size if default > 0 else -size
    return default


def agreement(cases: Sequence[Mapping[str, Any]], key: str = "class") -> dict[str, Any]:
    """Five-class and three-class agreement of cases with `truth`."""
    n = sum(c.get("truth") is not None for c in cases)
    five = sum(c.get(key) == c.get("truth") for c in cases if c.get("truth") is not None)
    grouped = sum(
        three(c.get(key)) == three(c.get("truth")) for c in cases if c.get("truth") is not None
    )
    return {
        "n": n,
        "five_class": five,
        "five_class_pct": pct(five, n),
        "three_class": grouped,
        "three_class_pct": pct(grouped, n),
        "predicted_three": dict(Counter(three(c.get(key)) for c in cases)),
        "truth_three": dict(Counter(three(c.get("truth")) for c in cases)),
    }


def confusion(cases: Sequence[Mapping[str, Any]], key: str = "class") -> dict[str, dict[str, int]]:
    out: dict[str, dict[str, int]] = {t: {p: 0 for p in ORDER} for t in ORDER}
    for c in cases:
        t, p = c.get("truth"), c.get(key)
        if t in out and p in out[t]:
            out[str(t)][str(p)] += 1
    return out


def horak_key(row: Mapping[str, Any]) -> str:
    return f"HORAK_{row['chrom']}_{row['start']}_{row['ref']}_{row['alt']}"


def criteria_rows(
    cases: Sequence[Mapping[str, Any]], horak: Mapping[str, Mapping[str, Any]]
) -> list[dict[str, Any]]:
    """Per variant: Horak's codes and points, our met codes, points and class."""
    rows = []
    for c in cases:
        h = horak.get(str(c["name"]))
        if h is None:
            continue
        listed = parse_codes(str(h.get("sop_codes") or ""))
        met = [str(x) for x in c.get("met") or []]
        rows.append(
            {
                "name": c["name"],
                "variant": f"{h.get('gene')} {h.get('protein_change')}",
                "horak_class": c.get("truth"),
                "horak_points": h.get("points"),
                "horak_codes": listed,
                "horak_codes_points": sum(code_points(x) for x in listed),
                "our_class": c.get("class"),
                "our_points": c.get("points"),
                "our_codes": met,
            }
        )
    return rows


def criterion_table(rows: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Per criterion: variants where Horak lists it, where we met it, both; evaluable or not."""
    listed: Counter[str] = Counter()
    ours: Counter[str] = Counter()
    both: Counter[str] = Counter()
    for r in rows:
        h = {base(x) for x in r["horak_codes"]}
        o = {base(x) for x in r["our_codes"]}
        listed.update(h)
        ours.update(o)
        both.update(h & o)
    codes = sorted(set(listed) | set(ours), key=lambda c: (-HORAK_POINTS.get(c, 0), c))
    return [
        {
            "criterion": c,
            "points": HORAK_POINTS.get(c),
            "evaluable": c in EVALUABLE,
            "horak_lists": listed[c],
            "we_met": ours[c],
            "both": both[c],
            "horak_only": listed[c] - both[c],
            "ours_only": ours[c] - both[c],
        }
        for c in codes
    ]


def rank(cls: str | None) -> int:
    return ORDER.index(cls) if cls in ORDER else -1


def explain_undercall(row: Mapping[str, Any]) -> str | None:
    """A4 groups for an under-call; None if the variant is not under-called."""
    truth, ours = row["horak_class"], row["our_class"]
    if rank(ours) >= rank(truth):
        return None
    our_codes = {base(x) for x in row["our_codes"]}
    missing = [x for x in row["horak_codes"] if base(x) not in our_codes]
    not_eval = sum(code_points(x) for x in missing if base(x) not in EVALUABLE)
    evaluable = sum(code_points(x) for x in missing if base(x) in EVALUABLE)
    points = int(row["our_points"] or 0)
    if rank(sop_class(points + not_eval)) >= rank(truth):
        return "non-evaluable criteria"
    if rank(sop_class(points + not_eval + evaluable)) >= rank(truth):
        return "evaluable criteria we did not meet"
    return "not explained"


def undercall_summary(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Under-calls by group, the missing criteria behind them, and over-calls."""
    groups: Counter[str] = Counter()
    missing_codes: Counter[str] = Counter()
    over = 0
    details = []
    for r in rows:
        g = explain_undercall(r)
        if rank(r["our_class"]) > rank(r["horak_class"]):
            over += 1
        if g is None:
            continue
        groups[g] += 1
        ours = {base(x) for x in r["our_codes"]}
        miss = sorted({base(x) for x in r["horak_codes"]} - ours)
        missing_codes.update(miss)
        details.append({"variant": r["variant"], "group": g, "missing": miss})
    return {
        "undercalls": sum(groups.values()),
        "overcalls": over,
        "by_group": dict(groups),
        "missing_criteria": dict(missing_codes.most_common()),
        "points_mismatch": [
            r["variant"] for r in rows if r["horak_points"] != r["horak_codes_points"]
        ],
        "details": details,
    }
