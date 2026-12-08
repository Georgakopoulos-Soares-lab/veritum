"""FDA label gold list (tests/gold/fda_pairs.yaml): judging rules, and the full evaluation on
the real openFDA export (skipped if absent)."""

from __future__ import annotations

from pathlib import Path

import pytest

from veritum.tools import fda_gold, fda_labels
from veritum.tools.base import ToolContext

REPO = Path(__file__).parents[1]
PAIRS = fda_gold.load_pairs()


def test_gold_list_shape() -> None:
    positives = [p for p in PAIRS if p["expect"] != "none"]
    assert len(positives) >= 15
    assert {p["expect"] for p in PAIRS} == {"sensitivity", "not_indicated", "none"}
    for p in PAIRS:
        assert p.get("label") and p.get("quote"), p["name"]
        assert bool(p.get("drug")) != bool(p.get("therapy")), p["name"]


def match(direction: str, therapies: list[str], ctm: str = "same") -> dict[str, object]:
    return {"direction": direction, "therapies": therapies, "cancer_type_match": ctm,
            "match_level": "exact", "set_id": "s"}  # fmt: skip


def test_judge() -> None:
    pos = {"name": "p", "drug": "sotorasib", "expect": "sensitivity"}
    assert fda_gold.judge(pos, [match("sensitivity", ["panitumumab + sotorasib"])]).ok
    assert not fda_gold.judge(pos, [match("sensitivity", ["sotorasib"], "other")]).ok
    assert not fda_gold.judge(pos, [match("not_indicated", ["sotorasib"])]).ok
    neg = {"name": "n", "therapy": "vemurafenib", "expect": "none"}
    assert fda_gold.judge(neg, [match("sensitivity", ["cobimetinib + vemurafenib"])]).ok
    assert not fda_gold.judge(neg, [match("sensitivity", ["vemurafenib"])]).ok
    neg_drug = {"name": "n", "drug": "vemurafenib", "expect": "none"}
    assert not fda_gold.judge(neg_drug, [match("sensitivity", ["cobimetinib + vemurafenib"])]).ok


def test_gold_list_on_the_real_export(tmp_path: Path) -> None:
    ctx = ToolContext(data_dir=REPO / "data", cache_path=None, runs_dir=tmp_path / "runs")
    try:
        present = fda_labels.index_path(ctx).is_file()
    except Exception:  # noqa: BLE001 (no openFDA download in this checkout)
        present = False
    if not present:
        pytest.skip("openFDA label index not built (veritum data fetch openfda; therapy fda-index)")
    report = fda_gold.evaluate(ctx, PAIRS)
    assert report["missed"] == []
    assert report["false_matches"] == []
