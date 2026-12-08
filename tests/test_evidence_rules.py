"""Evidence type from tool type and banned-label removal (the banned-label cases are adapted
from the agent tests of VERITUM's preliminary development to the text-level functions)."""

from __future__ import annotations

from typing import Any

import pytest

from veritum.evidence_rules import (
    banned_labels,
    evidence_type,
    for_variant,
    known_evidence,
    sentences,
    strip_labelled,
    verified_quote,
)
from veritum.schemas.evidence import ToolCall


def call(tool: str, outputs: dict[str, Any], inputs: dict[str, Any] | None = None) -> ToolCall:
    inputs = inputs or {}
    return ToolCall(
        id=f"tc-{tool}",
        tool=tool,
        tool_version="1",
        inputs=inputs,
        inputs_hash=ToolCall.hash_inputs(inputs),
        outputs=outputs,
        model_version=None,
        started_at="2026-11-21T12:00:00Z",  # type: ignore[arg-type]
        finished_at="2026-11-21T12:00:01Z",  # type: ignore[arg-type]
    )


# --------------------------------------------------------------------------- evidence type


def test_known_evidence_rules() -> None:
    assert known_evidence(call("hotspot_lookup", {"status": "found"}))
    assert not known_evidence(call("hotspot_lookup", {"status": "not_found"}))
    onc = {"status": "found", "records": [{"oncogenicity": {"classification": "Oncogenic"}}]}
    vus = {"status": "found", "records": [{"oncogenicity": {"classification": "Uncertain"}}]}
    assert known_evidence(call("clinvar_lookup", onc))
    assert not known_evidence(call("clinvar_lookup", vus))
    item = {"evidence_type": "Oncogenic", "evidence_direction": "Supports"}
    assert known_evidence(call("civic_lookup", {"status": "found", "items": [item]}))
    predictive = {**item, "evidence_type": "Predictive"}
    assert not known_evidence(call("civic_lookup", {"status": "found", "items": [predictive]}))


def test_verified_quote() -> None:
    assert verified_quote(call("verify_citation", {"status": "found", "verification": "verified"}))
    no = {"status": "found", "verification": "quote_not_found"}
    assert not verified_quote(call("verify_citation", no))


@pytest.mark.parametrize(
    ("tool", "outputs", "expected"),
    [
        ("hotspot_lookup", {"status": "found"}, "known"),
        ("verify_citation", {"status": "found", "verification": "verified"}, "known"),
        ("mavedb_lookup", {"status": "found"}, "measured"),
        ("gene_burden", {"status": "found"}, "measured"),
        ("alphamissense_score", {"status": "found"}, "predicted"),
        ("avi_score", {"status": "found"}, "predicted"),
        ("alphagenome_score", {"status": "found"}, "predicted"),
        ("alphamissense_score", {"status": "not_covered"}, None),
        ("clinvar_lookup", {"status": "found", "records": []}, None),
        ("intogen_driver", {"status": "found"}, None),
    ],
)
def test_evidence_type(tool: str, outputs: dict[str, Any], expected: str | None) -> None:
    assert evidence_type(call(tool, outputs)) == expected


def test_for_variant() -> None:
    inp = {"chrom": "chr12", "pos": 25245350, "gene": "KRAS", "protein_change": "p.G12D"}
    at = call("clinvar_lookup", {}, {"variant": {"chrom": "chr12", "pos": 25245350}})
    elsewhere = call("clinvar_lookup", {}, {"variant": {"chrom": "chr12", "pos": 1}})
    by_name = call("hotspot_lookup", {}, {"gene": "KRAS", "protein_change": "G12D"})
    other = call("hotspot_lookup", {}, {"gene": "KRAS", "protein_change": "G13D"})
    assert for_variant(at, inp) and not for_variant(elsewhere, inp)
    assert for_variant(by_name, inp) and not for_variant(other, inp)
    assert for_variant(call("intogen_driver", {}, {"gene": "KRAS"}), inp)


# --------------------------------------------------------------------------- banned labels


def test_negated_labels_are_not_banned() -> None:
    text = "No variant is labeled a driver or a passenger.\nKRAS is a passenger.\n"
    assert banned_labels(text) == ["passenger"]


@pytest.mark.parametrize(
    "text",
    [
        "IntOGen lists NUTM1 as a driver in ovary tumors [tc-r1-aaaa0003].",
        "PTPN11 G409W: Selection is weak. IntOGen lists the gene as a driver, but not in LUAD.",
        "It is a frameshift in an IntOGen driver gene, and that gene is a driver in BRCA.",
        "EGFR is an IntOGen driver gene. It is detected as a driver in LUAD cohorts.",
        "IntOGen lists GNAI2 as a driver gene in this cancer type.",
        "Selection levels in non-driver genes should be read with that in mind.",
    ],
)
def test_gene_level_intogen_wording_is_not_banned(text: str) -> None:
    assert banned_labels(text) == []


@pytest.mark.parametrize(
    ("text", "label"),
    [
        ("Impact scores for most non-driver variants are copied.", "non-driver"),
        (
            "- I made no ClinVar, CIViC (other than EZH2) or MaveDB calls.\n- Impact scores "
            "for most non-driver variants are copied from the selection_level output.",
            "non-driver",
        ),
        ("The remaining non-driver variants have no curated evidence.", "non-driver"),
        ("Nondriver mutations in TTN were not looked up.", "Nondriver"),
        ("BRAF V600E is a driver in this tumor.", "is a driver"),
        ("IntOGen lists BRAF; the V600E variant is a driver here.", "is a driver"),
        ("KRAS G12D is a known driver mutation.", "known driver mutation"),
        ("The TP53 call is a passenger.", "passenger"),
        ("In this gene, the mutation acts as a driver.", "as a driver"),
    ],
)
def test_variant_level_labels_are_still_banned(text: str, label: str) -> None:
    assert banned_labels(text) == [label]


def test_sentences_skip_headings_and_tables() -> None:
    assert sentences("# H\n| a | b |\n|---|---|\n- One. Two [tc-x].\n1. Three") == [
        "| a | b |",
        "One.",
        "Two [tc-x].",
        "Three",
    ]


def test_strip_labelled_drops_only_variant_labels() -> None:
    text, dropped = strip_labelled("Hotspot. It is a passenger in this tumor.")
    assert text == "Hotspot." and dropped == ["It is a passenger in this tumor."]
    gene_level = "IntOGen lists BRAF as a driver gene in COAD."
    assert strip_labelled(gene_level) == (gene_level, [])
    prose = (
        "BRAF is a driver gene in COAD (IntOGen) [tc-a].\n\n- V600E is a driver mutation [tc-b]."
    )
    text, dropped = strip_labelled(prose)
    assert "IntOGen" in text and "driver mutation" not in text and len(dropped) == 1
