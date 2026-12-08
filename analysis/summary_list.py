"""Exploratory: what the summary adds over the plain evidence list.
Size, compression and line coverage of arm 3 and arm 5 summaries, and whether they cite the
must-not-miss lines (same-cancer resistance, same-cancer FDA approval, conflict, germline)."""

from __future__ import annotations

import statistics
from collections.abc import Mapping, Sequence
from typing import Any

from analysis.common import pct

KINDS = ("resistance_same", "fda_approval_same", "conflict", "germline")


def kind_of(line: Mapping[str, Any]) -> str | None:
    """The must-not-miss kind of a line (conflict lines are found from `conflicts`)."""
    section = line.get("section")
    direction = line.get("direction")
    same = line.get("cancer_type_match") == "same"
    if section == "germline":
        return "germline"
    if section == "therapy" and same and direction == "resistance":
        return "resistance_same"
    if (
        section == "therapy"
        and same
        and direction == "sensitivity"
        and str(line.get("source") or "").startswith("FDA label")
    ):
        return "fda_approval_same"
    return None


def cited_ids(report: Mapping[str, Any]) -> set[str]:
    return {str(c) for s in report.get("summary") or [] for c in s.get("cites") or []}


def report_profile(report: Mapping[str, Any]) -> dict[str, Any]:
    """Per report: lines, sentences, lines cited, and for each must-not-miss kind the lines
    present and cited; conflicts present and stated."""
    lines = list(report.get("lines") or [])
    sentences = list(report.get("summary") or [])
    cited = cited_ids(report)
    ids = {str(x.get("line_id")) for x in lines}
    kinds: dict[str, set[str]] = {k: set() for k in KINDS}
    for x in lines:
        k = kind_of(x)
        if k:
            kinds[k].add(str(x.get("line_id")))
    conflicts = [
        [str(i) for i in c.get("line_ids") or [] if str(i) in ids]
        for c in report.get("conflicts") or []
    ]
    for c in conflicts:
        kinds["conflict"] |= set(c)
    stated = sum(
        any(len(set(map(str, s.get("cites") or [])) & set(c)) >= 2 for s in sentences)
        for c in conflicts
    )
    return {
        "lines": len(lines),
        "sentences": len(sentences),
        "lines_cited": len(ids & cited),
        "kinds": {k: {"present": len(v), "cited": len(v & cited)} for k, v in kinds.items()},
        "conflicts": len(conflicts),
        "conflicts_stated": stated,
    }


def _spread(values: Sequence[int]) -> dict[str, Any]:
    if not values:
        return {"median": None, "min": None, "max": None}
    q = statistics.quantiles(values, n=4) if len(values) > 1 else [values[0]] * 3
    return {
        "median": statistics.median(values),
        "q1": q[0],
        "q3": q[2],
        "min": min(values),
        "max": max(values),
    }


def summarize(profiles: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Pooled size, compression and coverage, and the must-not-miss table, of one arm."""
    lines = sum(p["lines"] for p in profiles)
    sentences = sum(p["sentences"] for p in profiles)
    cited = sum(p["lines_cited"] for p in profiles)
    out: dict[str, Any] = {
        "reports": len(profiles),
        "lines": lines,
        "sentences": sentences,
        "lines_per_report": _spread([p["lines"] for p in profiles]),
        "sentences_per_report": _spread([p["sentences"] for p in profiles]),
        "compression": round(sentences / lines, 3) if lines else None,
        "lines_cited_pct": pct(cited, lines),
        "kinds": {},
    }
    for k in KINDS:
        having = [p for p in profiles if p["kinds"][k]["present"]]
        present = sum(p["kinds"][k]["present"] for p in having)
        got = sum(p["kinds"][k]["cited"] for p in having)
        every = sum(p["kinds"][k]["cited"] == p["kinds"][k]["present"] for p in having)
        out["kinds"][k] = {
            "reports_with": len(having),
            "lines": present,
            "lines_cited": got,
            "lines_cited_pct": pct(got, present),
            "reports_all_cited": every,
            "reports_all_cited_pct": pct(every, len(having)),
        }
    n_conf = sum(p["conflicts"] for p in profiles)
    stated = sum(p["conflicts_stated"] for p in profiles)
    out["conflicts"] = {"conflicts": n_conf, "stated": stated, "stated_pct": pct(stated, n_conf)}
    return out


def table_rows(by_arm: Mapping[int, Mapping[str, Any]]) -> list[dict[str, Any]]:
    """One row per arm and must-not-miss kind, for the results file."""
    rows = []
    for arm, s in sorted(by_arm.items()):
        for k, v in s["kinds"].items():
            rows.append({"arm": arm, "kind": k, **v})
    return rows
