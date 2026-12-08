"""Regression set for the verifier: the four real full-system sentences that the verifier of
prompts v2 passed and the two judges disagreed on (Gemini unsupported, Opus supported). Under
the v3 wording rules the verifier must not pass them.

The offline tests check the cases and what the verifier would see. `test_verifier_rejects_*` is
marked `live` (one Claude Sonnet 5.5 call, about $0.03): `uv run pytest -m live -k regression`.
"""

from __future__ import annotations

import os

import pytest

from veritum.summary import planted
from veritum.summary.pipeline import verifier_user
from veritum.summary.rules import Draft

REAL = {
    "R01": "patient series",
    "R02": "19.4% of the cases",
    "R03": "Much of the CIViC",
    "R04": "truncating PTEN mutations in a phosphatase",
}


def regression_items() -> list[dict[str, object]]:
    return [i for i in planted.load_items() if i["item_id"] in REAL]


def test_the_four_real_cases_are_in_the_planted_set() -> None:
    items = {str(i["item_id"]): i for i in regression_items()}
    assert set(items) == set(REAL)
    contexts = planted.load_contexts()
    for key, phrase in REAL.items():
        item = items[key]
        assert item["label"] == "wording_stretch" and phrase in str(item["text"])
        ctx = contexts[str(item["report"])]
        drafts = [Draft("S01", str(item["text"]), list(item["cites"]), "finding")]  # type: ignore[call-overload]
        user = verifier_user(ctx, drafts)
        assert all(f'"{c}"' in user for c in item["cites"])  # type: ignore[attr-defined]
    # none of them is caught by the code rule checks: the verifier has to catch them
    results = planted.evaluate(regression_items(), contexts, None)
    assert not any(r.by_rules for r in results)


@pytest.mark.live
def test_verifier_rejects_the_four_real_cases() -> None:
    from veritum.summary.pipeline import make_caller

    label = os.environ.get("VERITUM_REGRESSION_LABEL", "s6c-regression")
    results = planted.evaluate(regression_items(), planted.load_contexts(), make_caller(label))
    verdicts = {r.item_id: (r.verdict, r.reason) for r in results}
    assert all(v != "supported" for v, _ in verdicts.values()), verdicts


# ---------------------------------------------------------------------- verifier v4

# The four error patterns behind verifier v4, written on dev reports together with rule 14 and
# the verifier v4 checks (never from pilot sentences): a number or category moved, a scope word,
# a source misnamed, an abbreviation spelled out; G01-G08 are their correct forms.
S8_ERRORS = {
    "number_moved": ("M01", "M02", "M03", "M04"),
    "scope_word": ("P01", "P02", "P03"),
    "source_misnamed": ("N01", "N02", "N03"),
    "abbreviation_expanded": ("A01", "A02", "A03"),
}
S8_CORRECT = tuple(f"G{i:02d}" for i in range(1, 9))


def s8_items() -> list[dict[str, object]]:
    keys = {k for ids in S8_ERRORS.values() for k in ids} | set(S8_CORRECT)
    return [i for i in planted.load_items() if i["item_id"] in keys]


def test_s8_cases_are_in_the_planted_set_and_need_the_verifier() -> None:
    items = {str(i["item_id"]): i for i in s8_items()}
    for label, ids in S8_ERRORS.items():
        assert label in planted.ERROR_TYPES
        assert all(items[k]["label"] == label for k in ids)
    assert all(items[k]["label"] == "correct" for k in S8_CORRECT)
    assert all("s8:" in str(i["origin"]) for i in items.values())
    # dev reports only (the planted contexts), never the pilot
    assert {str(i["report"]) for i in items.values()} <= set(planted.load_contexts())
    results = planted.evaluate(s8_items(), planted.load_contexts(), None)
    assert not any(r.by_rules for r in results)  # the code checks catch none of them


@pytest.mark.live
def test_verifier_v4_rejects_the_s8_cases() -> None:
    """Verifier v4 caught 12, 11 and 11 of these 13 errors in three planted runs (v4a, v4b,
    frozen v4c; A03, and N03 twice, are borderline) and flagged none of G01-G08 after the G08
    fix."""
    from veritum.summary.pipeline import make_caller

    label = os.environ.get("VERITUM_REGRESSION_LABEL", "s8-regression")
    results = planted.evaluate(s8_items(), planted.load_contexts(), make_caller(label))
    errors = [r for r in results if r.label != "correct"]
    alarms = [r for r in results if r.label == "correct" and r.by_verifier]
    assert sum(r.by_verifier for r in errors) >= 11, [(r.item_id, r.verdict) for r in errors]
    assert len(alarms) <= 1, [(r.item_id, r.reason) for r in alarms]
