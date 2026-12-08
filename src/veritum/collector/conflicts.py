"""Conflict rules (configs/conflicts.yaml): flag lines of one report that point in opposite
directions. Code only; the description is written here from the lines."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from veritum.collector.sections import STRENGTH_ORDER, Draft
from veritum.collector.settings import conflict_config
from veritum.schemas.report import Conflict

DIRECTION_WORDS = {
    "supports_oncogenic": "supports oncogenicity",
    "against_oncogenic": "against oncogenicity",
    "sensitivity": "sensitivity",
    "resistance": "resistance",
}


def matches(draft: Draft, cond: Mapping[str, Any]) -> bool:
    """One side of a rule: every condition given must hold."""
    if "direction" in cond and draft.direction != cond["direction"]:
        return False
    if "section" in cond and draft.section != cond["section"]:
        return False
    if "source" in cond and draft.source != cond["source"]:
        return False
    if "cancer_type_match" in cond and draft.cancer_type_match != cond["cancer_type_match"]:
        return False
    if "min_strength" in cond:
        if draft.strength is None:
            return False
        if STRENGTH_ORDER.index(draft.strength) < STRENGTH_ORDER.index(cond["min_strength"]):
            return False
    return all(draft.tags.get(k) == v for k, v in (cond.get("tag") or {}).items())


def therapies(draft: Draft) -> set[str]:
    """Therapy names of a therapy line (its `therapies` field, schema 1.1.0), lower-cased."""
    return {t.strip().lower() for t in draft.therapies or [] if t.strip()}


def _describe(
    rule: Mapping[str, Any], a: list[tuple[str, Draft]], b: list[tuple[str, Draft]]
) -> str:
    def side(items: list[tuple[str, Draft]]) -> str:
        return "; ".join(f"{lid} ({d.source}, {DIRECTION_WORDS.get(d.direction, d.direction)})"
                         for lid, d in items)  # fmt: skip

    return (
        f"Rule {rule['id']}: {side(a)} vs {side(b)}. The lines point in opposite directions; "
        "both are shown."
    )[:600]


def find_conflicts(lines: Sequence[tuple[str, Draft]]) -> list[Conflict]:
    """Conflicts among the report's lines (line ID, draft), one per rule (per therapy for the
    therapy rule), in rule order."""
    config = conflict_config()
    out: list[Conflict] = []
    for rule in config["rules"]:
        a = [(lid, d) for lid, d in lines if matches(d, rule["a"])]
        b = [(lid, d) for lid, d in lines if matches(d, rule["b"])]
        if not a or not b:
            continue
        if rule.get("same_therapy"):
            drugs = sorted(
                set().union(*(therapies(d) for _, d in a))
                & set().union(*(therapies(d) for _, d in b))
            )
            for drug in drugs:
                sa = [(lid, d) for lid, d in a if drug in therapies(d)]
                sb = [(lid, d) for lid, d in b if drug in therapies(d)]
                out.append(
                    Conflict(
                        line_ids=[lid for lid, _ in sa + sb],
                        description=_describe({"id": f"{rule['id']} ({drug})"}, sa, sb),
                        kind=rule["kind"],
                    )
                )
            continue
        out.append(
            Conflict(
                line_ids=[lid for lid, _ in a + b],
                description=_describe(rule, a, b),
                kind=rule["kind"],
            )
        )
    return out
