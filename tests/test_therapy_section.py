"""Therapy section: CIViC Predictive items and FDA label matches as therapy lines, with
fake tools (no data, no network), and its place in the collector (conflicts, renumbering)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from collector_fakes import KRAS, SNAP_CIVIC, FakeTools, civic_item, ctx_for

from veritum.collector import templates
from veritum.collector.collect import collect
from veritum.collector.therapy import civic_direction, therapy_section
from veritum.evidence_rules import banned_labels


@pytest.fixture
def fake(monkeypatch: pytest.MonkeyPatch) -> FakeTools:
    return FakeTools(monkeypatch)


def predictive(eid: str, significance: str, therapies: list[str], **extra: Any) -> dict[str, Any]:
    return civic_item(eid, "Predictive", "Supports", significance, therapies=therapies, **extra)


def civic_found(*items: dict[str, Any]) -> dict[str, Any]:
    return {"status": "found", "items": list(items), "snapshot": SNAP_CIVIC, "evidence": []}


def fda_match(**extra: Any) -> dict[str, Any]:
    match = {
        "set_id": "e0fa4bca",
        "version": "161",
        "label_id": "x",
        "effective_date": "2026-06-23",
        "generic_name": "PANITUMUMAB",
        "brand_name": "Vectibix",
        "application_number": "BLA125147",
        "labels_for_drug": 1,
        "sentence": "Vectibix is indicated for wild-type RAS metastatic colorectal cancer (mCRC).",
        "limitation": False,
        "biomarker": "wild-type RAS",
        "mention_kind": "wildtype",
        "match_level": "gene",
        "direction": "not_indicated",
        "therapies": ["panitumumab"],
        "disease_groups": ["colorectal"],
        "pan_cancer": False,
        "cancer_type_match": "same",
    }
    return match | extra


def fda_found(*matches: dict[str, Any]) -> dict[str, Any]:
    return {"status": "found", "matches": list(matches), "evidence": []}


def test_civic_direction() -> None:
    assert civic_direction(predictive("1", "Sensitivity/Response", []))[0] == "sensitivity"
    assert civic_direction(predictive("1", "Resistance", []))[0] == "resistance"
    assert civic_direction(predictive("1", "Reduced Sensitivity", []))[0] == "resistance"
    d, note = civic_direction(predictive("1", "Adverse Response", []))
    assert d == "not_assessed" and note and "not drug response" in note
    item = civic_item("1", "Predictive", "Does Not Support", "Resistance")
    assert civic_direction(item)[0] == "not_assessed"
    item = predictive("1", "Resistance", [], molecular_profile="BRAF V600E AND KRAS G12D")
    d, note = civic_direction(item)
    assert d == "not_assessed" and note and "complex molecular profile" in note


def test_civic_and_fda_lines(fake: FakeTools, tmp_path: Path) -> None:
    fake.answers["civic_lookup"] = civic_found(
        predictive("7", "Resistance", ["Cetuximab", "Panitumumab"],
                   therapy_interaction_type="Substitutes"),  # fmt: skip
        predictive("8", "Sensitivity/Response", ["Trametinib", "Dabrafenib"],
                   therapy_interaction_type="Combination", disease="Hairy Cell Leukemia"),
        civic_item("9", "Prognostic", "Supports", "Poor Outcome"),  # known section
    )  # fmt: skip
    fake.answers["fda_label_lookup"] = fda_found(fda_match())
    lines, not_covered = therapy_section(ctx_for(tmp_path), KRAS, "coadread")
    assert not_covered == []
    got = [(x.source, x.source_record_id, x.direction, x.cancer_type_match, x.therapies)
           for x in lines]  # fmt: skip
    assert got == [
        ("CIViC", "EID7", "resistance", "same", ["cetuximab", "panitumumab"]),
        ("CIViC", "EID8", "sensitivity", "other", ["dabrafenib + trametinib"]),
        ("FDA label (openFDA)", "e0fa4bca:v161", "not_indicated", "same", ["panitumumab"]),
    ]
    assert all(x.section == "therapy" and x.tool_call_id for x in lines)
    assert "disease not in the disease map" in lines[1].text  # Hairy Cell Leukemia
    assert lines[2].record_date.isoformat() == "2026-06-23"
    assert lines[2].text.startswith("FDA label (openFDA): Vectibix (PANITUMUMAB), set ID e0fa4bca")


def test_nothing_found(fake: FakeTools, tmp_path: Path) -> None:
    fake.answers["civic_lookup"] = civic_found(civic_item("9", "Prognostic", "Supports", "x"))
    lines, not_covered = therapy_section(ctx_for(tmp_path), KRAS, "COADREAD")
    assert lines == []
    assert [(n.source, n.reason) for n in not_covered] == [
        ("CIViC (therapy items)", "not_found"),
        ("FDA label (openFDA)", "not_found"),
    ]


def test_collector_flags_a_therapy_conflict(fake: FakeTools, tmp_path: Path) -> None:
    fake.answers["civic_lookup"] = civic_found(predictive("7", "Resistance", ["Cetuximab"]))
    fake.answers["fda_label_lookup"] = fda_found(
        fda_match(
            direction="sensitivity",
            mention_kind="exact",
            match_level="exact",
            therapies=["cetuximab"],
            biomarker="KRAS G12D",
        )  # fmt: skip
    )
    report = collect(KRAS, "COADREAD", ctx=ctx_for(tmp_path)).report
    therapy = [x for x in report.lines if x.section == "therapy"]
    assert [x.therapies for x in therapy] == [["cetuximab"], ["cetuximab"]]
    (conflict,) = [c for c in report.conflicts if c.kind == "therapy"]
    assert sorted(conflict.line_ids) == sorted(x.line_id for x in therapy)
    assert "(cetuximab)" in conflict.description
    call_ids = {c.id for c in report.tool_calls}
    assert all(x.tool_call_id in call_ids for x in therapy)


def test_therapy_texts_follow_the_wording_rules() -> None:
    item = predictive("7", "Resistance", ["Cetuximab"])
    text = templates.civic_therapy(item, SNAP_CIVIC, ["cetuximab"], None)
    assert "therapies: cetuximab" in text and "PMID 123" in text
    long = fda_match(sentence="x " * 400, direction="sensitivity", mention_kind="gene")
    for t in (text, templates.fda_label(long, released_after_cutoff=True),
              templates.fda_label(fda_match())):  # fmt: skip
        assert len(t) <= 600 and not banned_labels(t)
    assert "label served after the as_of date" in templates.fda_label(long, True)
    assert "does not list which variants qualify" in templates.fda_label(long)
    assert "not indicated: the indication requires 'wild-type RAS'" in templates.fda_label(
        fda_match()
    )
    limitation = fda_match(mention_kind="gene", biomarker="RAS-mutant", limitation=True)
    assert "Limitations of Use" in templates.fda_label(limitation)
