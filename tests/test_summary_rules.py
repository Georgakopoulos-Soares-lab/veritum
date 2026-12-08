"""The number gate and each rule check, passing and failing."""

from __future__ import annotations

from typing import Any

import pytest
from summary_fakes import line, make_report

from veritum.schemas.report import Conflict, EvidenceLine
from veritum.summary.context import (
    ReportContext,
    drugs_named,
    line_drugs,
    line_table,
    report_input,
)
from veritum.summary.numbers import parse_numbers, strip_identifiers, untraced_numbers
from veritum.summary.rules import (
    Draft,
    check_sentence,
    check_summary,
    disease_words,
    matched_names,
)


@pytest.fixture
def ctx() -> ReportContext:
    return ReportContext.from_report(make_report())


def rules_failed(
    ctx: ReportContext, text: str, cites: list[str], kind: Any = "finding"
) -> set[str]:
    return {f.rule for f in check_sentence(Draft("S01", text, cites, kind), ctx).failures}


# ---------------------------------------------------------------------- numbers


def _line(text: str) -> EvidenceLine:
    return EvidenceLine.model_validate(line("L01", text=text))


def test_numbers_match_at_the_precision_shown() -> None:
    lines = [_line("pathogenicity 0.985; likelihood ratio 42.6; top 0.109% of SNVs")]
    assert untraced_numbers("pathogenicity 0.99, LR 43, top 0.1%", lines) == []
    assert untraced_numbers("pathogenicity 0.95", lines) == ["0.95"]
    assert untraced_numbers("likelihood ratio 42.7", lines) == ["42.7"]


def test_numbers_inside_identifiers() -> None:
    lines = [_line("CIViC item for NRAS Q61 (codon level)")]
    assert untraced_numbers("evidence for NRAS Q61K mutations at codon 61", lines) == []
    assert strip_identifiers("NRAS Q61K and EID1226 on 2026-11-07").split() == ["NRAS", "and", "on"]


def test_parse_numbers_percent_and_exponent() -> None:
    got = {n.text: n.value for n in parse_numbers("19.4% and 3.7e-82 and 1,024")}
    assert got["19.4%"] == pytest.approx(0.194)
    assert got["3.7e-82"] == pytest.approx(3.7e-82)
    assert got["1,024"] == 1024


# ---------------------------------------------------------------------- per sentence


def test_correct_sentence_passes(ctx: ReportContext) -> None:
    text = "Cancer Hotspots v2 lists NRAS Q61 as a hotspot, with 142 of 422 mutations Q61K."
    assert rules_failed(ctx, text, ["L01"]) == set()


def test_unknown_ids_are_fatal(ctx: ReportContext) -> None:
    check = check_sentence(Draft("S01", "Some text.", ["L01", "L99"], "finding"), ctx)
    assert check.fatal and check.failures[0].rule == "ids"
    assert check_sentence(Draft("S02", "Some text.", [], "finding"), ctx).fatal


def test_form(ctx: ReportContext) -> None:
    assert "form" in rules_failed(ctx, "A" * 601, ["L01"])
    two = "NRAS Q61 is a hotspot in Cancer Hotspots. It is listed there too."
    assert "form" in rules_failed(ctx, two, ["L01"])


def test_number_gate(ctx: ReportContext) -> None:
    assert "numbers" in rules_failed(ctx, "Hotspot with 152 Q61K mutations.", ["L01"])


def test_predicted(ctx: ReportContext) -> None:
    assert "predicted" in rules_failed(ctx, "Q61K is pathogenic (0.985).", ["L02"])
    assert rules_failed(ctx, "AlphaMissense predicts Q61K is pathogenic (0.985).", ["L02"]) == set()


def test_match_level(ctx: ReportContext) -> None:
    bad = "CIViC lists a diagnostic item for NRAS Q61K in melanoma."
    assert "match_level" in rules_failed(ctx, bad, ["L08"])
    for good in (
        "CIViC lists a diagnostic item for NRAS Q61 mutations in melanoma.",
        "CIViC lists a codon-level diagnostic item in melanoma.",
    ):
        assert "match_level" not in rules_failed(ctx, good, ["L08"])
    # mixed exact and codon lines: left to the verifier
    assert "match_level" not in rules_failed(ctx, "NRAS Q61K: CIViC therapy items.", ["L03", "L04"])


def test_cancer_type(ctx: ReportContext) -> None:
    bad = "CIViC lists a diagnostic item for NRAS Q61 mutations."
    assert "cancer_type" in rules_failed(ctx, bad, ["L08"])
    assert "cancer_type" not in rules_failed(ctx, bad.replace(".", " in melanoma."), ["L08"])
    assert "cancer_type" not in rules_failed(
        ctx, bad.replace(".", " in another cancer type."), ["L08"]
    )


def test_germline(ctx: ReportContext) -> None:
    bad = "ClinVar lists the change as a germline pathogenic, oncogenic variant."
    assert "germline" in rules_failed(ctx, bad, ["L06"])
    good = "ClinVar lists a germline Pathogenic record (Noonan syndrome 6)."
    assert rules_failed(ctx, good, ["L06"]) == set()


def test_resistance(ctx: ReportContext) -> None:
    bad = "CIViC reports sensitivity to cetuximab in non-small cell lung cancer."
    assert "resistance" in rules_failed(ctx, bad, ["L05"])
    good = (
        "CIViC reports sensitivity to cetuximab in non-small cell lung cancer, but resistance "
        "to cetuximab plus chemotherapy in colorectal cancer."
    )
    assert "resistance" not in rules_failed(ctx, good, ["L05", "L04"], "conflict")
    # naming the drug with a benefit word, without a sensitivity line, also counts
    assert "resistance" in rules_failed(ctx, "Cetuximab may be an effective option.", ["L07"])
    # "not indicated" is not benefit
    assert "resistance" not in rules_failed(ctx, "Cetuximab is not indicated.", ["L07"])


def test_not_covered_phrasing(ctx: ReportContext) -> None:
    assert "not_covered" in rules_failed(ctx, "MaveDB gives no evidence of function.", ["L01"])
    assert "not_covered" in rules_failed(ctx, "The variant looks benign in MaveDB.", ["L01"])
    benign = EvidenceLine.model_validate(line("L09", text="ClinVar: Benign (1★)."))
    ctx.lines["L09"] = benign
    assert "not_covered" not in rules_failed(ctx, "ClinVar lists a Benign record.", ["L09"])


def test_labels(ctx: ReportContext) -> None:
    assert "label" in rules_failed(ctx, "NRAS Q61K is a driver mutation at a hotspot.", ["L01"])


# ---------------------------------------------------------------------- per summary


def test_summary_must_cite_a_resistance_line(ctx: ReportContext) -> None:
    drafts = [Draft("S01", "Hotspot.", ["L01"], "finding")]
    assert [f.rule for f in check_summary(drafts, ctx)] == ["resistance_cited"]
    drafts.append(Draft("S02", "Resistance.", ["L04"], "finding"))
    assert check_summary(drafts, ctx) == []


def test_conflicts_must_be_stated() -> None:
    conflict = Conflict(line_ids=["L01", "L07"], description="Disagree.", kind="oncogenicity")
    ctx = ReportContext.from_report(make_report())
    ctx.conflicts = [conflict]
    drafts = [Draft("S01", "Resistance.", ["L04"], "finding")]
    assert "conflict_stated" in [f.rule for f in check_summary(drafts, ctx)]
    drafts.append(Draft("S02", "Two lines disagree.", ["L01", "L07"], "conflict"))
    assert check_summary(drafts, ctx) == []


# ---------------------------------------------------------------------- helpers


def test_helpers(ctx: ReportContext) -> None:
    assert matched_names(ctx.lines["L03"], "NRAS") == ["NRAS Q61", "Q61"]
    assert "melanoma" in disease_words(ctx.lines["L03"], ["colorectal", "colon"])
    assert line_drugs(ctx.lines["L04"]) == {"cetuximab"}  # chemotherapy is not a drug name
    assert drugs_named("anti-EGFR antibodies", {"cetuximab", "binimetinib"}) == {"cetuximab"}
    assert '"line_id": "L01"' in line_table(ctx)
    text = report_input(ctx)
    assert "<not_covered>\n- MaveDB: not_covered" in text and "COAD (colorectal, colon)" in text
    assert ReportContext.from_dict(ctx.to_dict()).lines.keys() == ctx.lines.keys()


def test_cancer_type_named_by_code() -> None:
    intogen = line(
        "L09",
        source="IntOGen 2024",
        source_record_id="IntOGen:NRAS",
        direction="not_assessed",
        cancer_type_match="other",
        text="IntOGen 2024 lists NRAS as a driver gene (role LoF) in 4 cohort(s) of 2 cancer "
        "type(s) (HCC, MEL); not listed in COAD. A gene-level record.",
    )
    ctx = ReportContext.from_report(make_report())
    ctx.lines["L09"] = EvidenceLine.model_validate(intogen)
    named = "IntOGen 2024 lists NRAS as a driver gene in HCC and MEL cohorts (gene level)."
    assert "cancer_type" not in rules_failed(ctx, named, ["L09"])
    assert "cancer_type" in rules_failed(ctx, "IntOGen 2024 lists NRAS as a driver gene.", ["L09"])


def test_cancer_type_named_by_any_other_term(ctx: ReportContext) -> None:
    gene_level = line(
        "L09",
        source="IntOGen 2024",
        source_record_id="IntOGen:ACKR3",
        direction="not_assessed",
        cancer_type_match="other",
        text="IntOGen 2024 lists ACKR3 as a driver gene in 1 cohort(s) of 1 cancer type(s) "
        "(OVT); not listed in COAD.",
    )
    ctx.lines["L09"] = EvidenceLine.model_validate(gene_level)
    ok = "IntOGen 2024 lists ACKR3 as a driver gene in one ovarian cohort, not in COAD."
    assert "cancer_type" not in rules_failed(ctx, ok, ["L09"])
    own = "IntOGen 2024 lists ACKR3 as a driver gene in one colorectal cohort."
    assert "cancer_type" in rules_failed(ctx, own, ["L09"])
