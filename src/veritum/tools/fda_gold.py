"""FDA label gold list evaluation (tests/gold/fda_pairs.yaml).

Recall: the share of positive pairs (expect sensitivity or not_indicated) for which
`fda_label_lookup` gives a line with that direction, the drug in its therapies and
cancer_type_match same or any. False matches: negative pairs (expect none) that get a
sensitivity line naming the drug with cancer_type_match same or any.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from veritum import paths
from veritum.tools import drugs, fda_labels
from veritum.tools.base import ToolContext

GOLD_PATH = paths.REPO_ROOT / "tests" / "gold" / "fda_pairs.yaml"


@dataclass(frozen=True)
class PairResult:
    name: str
    expect: str
    ok: bool
    lines: tuple[str, ...]  # matching lines: direction, match level, therapies, set ID


def load_pairs(path: Path = GOLD_PATH) -> list[dict[str, Any]]:
    pairs: list[dict[str, Any]] = yaml.safe_load(path.read_text(encoding="utf-8"))["pairs"]
    return pairs


def names_drug(match: Mapping[str, Any], drug: str) -> bool:
    d = drugs.normalize(drug)
    return any(d in drugs.split_entry(t) for t in match.get("therapies") or [])


def names_therapy(match: Mapping[str, Any], pair: Mapping[str, Any]) -> bool:
    """A pair names a `drug` (any entry containing it) or a `therapy` (one exact entry, e.g.
    vemurafenib alone, not vemurafenib + cobimetinib)."""
    if pair.get("therapy"):
        return drugs.combination(drugs.split_entry(str(pair["therapy"]))) in (
            match.get("therapies") or []
        )
    return names_drug(match, str(pair["drug"]))


def judge(pair: Mapping[str, Any], matches: Iterable[Mapping[str, Any]]) -> PairResult:
    expect = str(pair["expect"])
    wanted = "sensitivity" if expect == "none" else expect
    hits = [
        m
        for m in matches
        if m["direction"] == wanted
        and m["cancer_type_match"] in ("same", "any")
        and names_therapy(m, pair)
    ]
    lines = tuple(
        f"{m['direction']} {m['match_level']} {'/'.join(m['therapies'])} {m['set_id']}"
        for m in hits
    )
    ok = not hits if expect == "none" else bool(hits)
    return PairResult(str(pair["name"]), expect, ok, lines)


def evaluate(ctx: ToolContext, pairs: list[dict[str, Any]]) -> dict[str, Any]:
    results = []
    for pair in pairs:
        out = fda_labels.lookup(
            ctx, pair["gene"], str(pair["protein_change"]), str(pair["cancer_type"])
        )
        results.append(judge(pair, out.get("matches") or []))
    positives = [r for r in results if r.expect != "none"]
    negatives = [r for r in results if r.expect == "none"]
    return {
        "positives": len(positives),
        "found": sum(r.ok for r in positives),
        "recall": sum(r.ok for r in positives) / len(positives) if positives else None,
        "negatives": len(negatives),
        "false_matches": [r.name for r in negatives if not r.ok],
        "missed": [r.name for r in positives if not r.ok],
        "results": results,
    }
