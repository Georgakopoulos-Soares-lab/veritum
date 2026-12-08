"""Evidence collector: section builders from fixture tool outputs, directions, the
germline rule, not-covered handling, stable line IDs, the therapy interface and the write
guard. No data, no network: every tool is faked (tests/collector_fakes.py)."""

from __future__ import annotations

import datetime as dt
import json
import time
from pathlib import Path
from typing import Any

import pytest
from collector_fakes import (
    KRAS,
    FakeTools,
    am_found,
    calibration_found,
    civic_found,
    civic_item,
    clinvar_found,
    clinvar_record,
    ctx_for,
    hotspot_found,
    mavedb_found,
)

from veritum import guard, paths
from veritum.collector import collect as collect_module
from veritum.collector import recorder, sections
from veritum.collector.collect import assign_ids, collect, report_id
from veritum.collector.recorder import NOTE_TOOL, with_timeout
from veritum.collector.sections import Draft, Inputs
from veritum.schemas.evidence import Variant
from veritum.schemas.report import EvidenceLine, NotCovered, VariantReport
from veritum.tools.base import ToolContext, ToolRefusedError
from veritum.tools.variants import VariantQuery


@pytest.fixture
def fake(monkeypatch: pytest.MonkeyPatch) -> FakeTools:
    return FakeTools(monkeypatch)


def _run(tmp_path: Path, variant: VariantQuery = KRAS, **kw: Any) -> VariantReport:
    return collect(variant, kw.pop("cancer_type", "COADREAD"), ctx=ctx_for(tmp_path), **kw).report


def _lines(report: VariantReport, source: str) -> list[EvidenceLine]:
    return [line for line in report.lines if line.source == source]


def _nc(report: VariantReport) -> dict[str, str]:
    return {n.source: n.reason for n in report.not_covered}


# --------------------------------------------------------------------------- whole report


def test_tools_run_in_the_fixed_order(fake: FakeTools, tmp_path: Path) -> None:
    fake.answers |= {
        "alphamissense_score": am_found(),
        "score_calibration": calibration_found("strong"),
    }
    _run(tmp_path, sample_id="TCGA-AA-0000-01")
    order = [
        "hotspot_lookup", "clinvar_lookup", "civic_lookup", "intogen_driver",
        "alphamissense_score", "score_calibration", "avi_score", "alphagenome_score",
        "mavedb_lookup", "measured_rna", "gnomad_lookup", "tumour_context", "selection_level",
        "litvar_lookup",
        "civic_lookup", "fda_label_lookup",  # therapy section
    ]  # fmt: skip
    assert fake.calls == order


def test_nothing_found_gives_not_covered_entries_and_no_lines(
    fake: FakeTools, tmp_path: Path
) -> None:
    report = _run(tmp_path)
    assert report.lines == [] and report.summary == [] and report.verdicts == []
    nc = _nc(report)
    assert nc["Cancer Hotspots v2"] == nc["ClinVar"] == nc["gnomAD v4.1"] == "not_found"
    # sample-dependent tools without a sample: logged notes, reason not_covered
    assert nc["PCAWG RNA-seq"] == nc["tumor context"] == nc["selection"] == "not_covered"
    ids = {c.id for c in report.tool_calls}
    assert all(n.tool_call_id in ids for n in report.not_covered)
    notes = [c for c in report.tool_calls if c.tool == NOTE_TOOL]
    assert {c.outputs["tool"] for c in notes} >= {"measured_rna", "tumour_context"}
    assert all("direction" not in n.model_dump() for n in report.not_covered)


def test_refusal_error_and_timeout_are_not_covered(
    fake: FakeTools, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake.answers["hotspot_lookup"] = ToolRefusedError("released after as_of")
    fake.answers["civic_lookup"] = ValueError("broken")

    def slow(*_a: Any, **_k: Any) -> dict[str, Any]:
        time.sleep(0.5)
        return {"status": "not_found", "reason": "late", "evidence": []}

    fake.answers["gnomad_lookup"] = slow
    monkeypatch.setattr(recorder, "timeout_s", lambda tool: 0.05 if tool == "gnomad_lookup" else 5)
    report = _run(tmp_path)
    nc = _nc(report)
    assert nc["Cancer Hotspots v2"] == "refused"
    assert nc["CIViC"] == "error"
    assert nc["gnomAD v4.1"] == "error"
    notes = {
        c.outputs["tool"]: c.outputs["reason"] for c in report.tool_calls if c.tool == NOTE_TOOL
    }
    assert notes["gnomad_lookup"].startswith("timeout")
    assert "released after as_of" in notes["hotspot_lookup"]


def test_tool_timeout_status_is_an_error(fake: FakeTools, tmp_path: Path) -> None:
    fake.answers["mavedb_lookup"] = {"status": "timeout", "reason": "slow", "evidence": []}
    assert _nc(_run(tmp_path))["MaveDB"] == "error"


def test_with_timeout_returns_and_raises() -> None:
    assert with_timeout(lambda: 3, 1) == 3
    with pytest.raises(recorder.CollectorTimeoutError):
        with_timeout(lambda: time.sleep(0.3), 0.01)
    with pytest.raises(KeyError):
        with_timeout(lambda: {}["x"], 1)


# --------------------------------------------------------------------------- known section


def test_known_lines_and_directions(fake: FakeTools, tmp_path: Path) -> None:
    fake.answers |= {
        "hotspot_lookup": hotspot_found(),
        "clinvar_lookup": clinvar_found(clinvar_record(oncogenicity="Oncogenic")),
        "civic_lookup": civic_found(
            civic_item("1", "Oncogenic", "Supports", "Oncogenicity"),
            civic_item("2", "Oncogenic", "Does Not Support", "Likely Oncogenic"),
            civic_item("3", "Prognostic", "Supports", "Poor Outcome", disease="Lung Cancer"),
            civic_item("4", "Predictive", "Supports", "Resistance", therapies=["Cetuximab"]),
        ),
    }
    report = _run(tmp_path)
    hot = _lines(report, "Cancer Hotspots v2")[0]
    assert (hot.section, hot.direction, hot.cancer_type_match) == (
        "known",
        "supports_oncogenic",
        "any",
    )
    onc = _lines(report, "ClinVar oncogenicity")[0]
    assert onc.direction == "supports_oncogenic" and onc.source_record_id == "VCV000012582"
    civ = {line.source_record_id: line for line in _lines(report, "CIViC")
           if line.section != "therapy"}  # fmt: skip
    assert civ["EID1"].direction == "supports_oncogenic"
    assert civ["EID2"].direction == "against_oncogenic"
    assert civ["EID3"].direction == "not_assessed" and civ["EID3"].cancer_type_match == "other"
    assert civ["EID1"].cancer_type_match == "same"
    assert "EID4" not in civ  # Predictive items belong to the therapy section
    assert [x.section for x in _lines(report, "CIViC") if x.source_record_id == "EID4"] == [
        "therapy"
    ]
    assert report.conflicts and report.conflicts[0].kind == "oncogenicity"


def test_clinvar_benign_is_against_and_vus_not_assessed() -> None:
    assert sections.clinvar_direction("Likely benign") == "against_oncogenic"
    assert sections.clinvar_direction("Oncogenic") == "supports_oncogenic"
    assert sections.clinvar_direction("Uncertain significance") == "not_assessed"
    assert sections.clinvar_direction(None) == "not_assessed"


def test_clinvar_without_somatic_assertion_is_listed_as_not_found(
    fake: FakeTools, tmp_path: Path
) -> None:
    fake.answers["clinvar_lookup"] = clinvar_found(
        clinvar_record(germline="Uncertain significance")
    )
    report = _run(tmp_path)
    assert _nc(report)["ClinVar somatic/oncogenicity"] == "not_found"
    assert not [line for line in report.lines if line.source.startswith("ClinVar")]


# --------------------------------------------------------------------------- germline rule


@pytest.mark.parametrize(
    ("classification", "conditions", "gene", "counted"),
    [
        ("Pathogenic", ("Hereditary cancer-predisposing syndrome",), "KRAS", True),
        ("Likely pathogenic", ("Lynch syndrome",), "KRAS", True),
        ("Pathogenic/Likely pathogenic", ("Noonan syndrome", "Juvenile myelomonocytic leukemia"),
         "KRAS", True),
        ("Pathogenic", ("Noonan syndrome",), "KRAS", False),  # no cancer condition
        ("Pathogenic", ("NF1-related disorder",), "KRAS", False),  # gene-named umbrella term
        ("Pathogenic", ("not provided",), "KRAS", False),
        ("Pathogenic", ("Lynch syndrome",), "TTN", False),  # not one of the cancer genes
        ("Uncertain significance", ("Lynch syndrome",), "KRAS", False),
        ("Conflicting classifications of pathogenicity", ("Lynch syndrome",), "KRAS", False),
    ],
)  # fmt: skip
def test_germline_rule(
    fake: FakeTools,
    tmp_path: Path,
    classification: str,
    conditions: tuple[str, ...],
    gene: str,
    counted: bool,
) -> None:
    fake.answers["clinvar_lookup"] = clinvar_found(
        clinvar_record(germline=classification, germline_conditions=conditions)
    )
    variant = KRAS.model_copy(update={"gene": gene})
    report = _run(tmp_path, variant)
    germ = [line for line in report.lines if line.section == "germline"]
    assert bool(germ) is counted
    for line in germ:
        assert line.direction != "supports_oncogenic"  # never somatic oncogenicity evidence
        assert "not somatic oncogenicity evidence" in line.text
    rejected = _nc(report).get("ClinVar germline (cancer condition rule)")
    plp = classification.lower() in {
        "pathogenic",
        "likely pathogenic",
        "pathogenic/likely pathogenic",
    }
    assert (rejected == "not_covered") is (plp and not counted)


def test_civic_germline_items_go_to_the_germline_section(fake: FakeTools, tmp_path: Path) -> None:
    fake.answers["civic_lookup"] = civic_found(
        civic_item(
            "9", "Predisposing", "Supports", "Predisposition", variant_origin="Rare Germline"
        )
    )
    line = _lines(_run(tmp_path), "CIViC")[0]
    assert line.section == "germline" and line.direction == "not_assessed"


# --------------------------------------------------------------------------- predictions, measured


@pytest.mark.parametrize(
    ("strength", "direction"), [("strong", "supports_oncogenic"), ("none", "not_assessed")]
)
def test_calibrated_prediction(
    fake: FakeTools, tmp_path: Path, strength: str, direction: str
) -> None:
    fake.answers |= {
        "alphamissense_score": am_found(),
        "score_calibration": calibration_found(strength),
    }
    report = _run(tmp_path)
    line = _lines(report, "AlphaMissense")[0]
    assert (line.direction, line.strength) == (direction, strength)
    cited = next(c for c in report.tool_calls if c.id == line.tool_call_id)
    assert cited.tool == "score_calibration"  # a calibrated line cites the calibration
    assert "alphamissense_score" in {c.tool for c in report.tool_calls}
    assert line.text.startswith("Predicted by AlphaMissense")


def test_uncalibrated_prediction_is_still_a_line(fake: FakeTools, tmp_path: Path) -> None:
    fake.answers |= {
        "alphamissense_score": am_found(),
        "score_calibration": {"status": "not_covered", "reason": "too few labels", "evidence": []},
    }
    report = _run(tmp_path)
    line = _lines(report, "AlphaMissense")[0]
    assert line.direction == "not_assessed" and line.strength is None
    assert "not calibrated for oncogenicity (too few labels)" in line.text
    assert _nc(report)["score calibration (alphamissense)"] == "not_covered"


def test_indel_skips_avi_with_a_logged_note(fake: FakeTools, tmp_path: Path) -> None:
    indel = VariantQuery(chrom="chr19", pos=1207066, ref="G", alt="-", gene="STK11")
    report = _run(tmp_path, indel, cancer_type="LUAD")
    assert "avi_score" not in fake.calls
    assert _nc(report)["AlphaGenome AVI"] == "not_covered"


def test_alphagenome_lines_are_predicted_and_tissue_matched(
    fake: FakeTools, tmp_path: Path
) -> None:
    item = {
        "source": "AlphaGenome",
        "source_record_id": "ENSG1:SPLICE_SITES",
        "evidence_type": "predicted",
        "description": "AlphaGenome splice sites score for KRAS: max |score| 0.99.",
        "value": 0.99,
        "unit": "score",
        "model_version": "AlphaGenome API",
        "tissue": "UBERON:0001157",
        "calibrated_strength": None,
    }
    fake.answers["alphagenome_score"] = {"status": "found", "evidence": [item]}
    line = _lines(_run(tmp_path), "AlphaGenome")[0]
    assert line.section == "predicted" and line.direction == "not_assessed"
    assert line.cancer_type_match == "same"
    assert line.text.startswith("Predicted by AlphaGenome") and "Not calibrated" in line.text


@pytest.mark.parametrize("cls", ["normal", "abnormal", None])
def test_mavedb_lines_are_measured_without_direction(
    fake: FakeTools, tmp_path: Path, cls: str | None
) -> None:
    fake.answers["mavedb_lookup"] = mavedb_found(cls)
    line = _lines(_run(tmp_path), "MaveDB")[0]
    assert line.section == "measured" and line.direction == "not_assessed"
    assert line.text.startswith("Measured")


def test_measured_rna_lines(fake: FakeTools, tmp_path: Path) -> None:
    fake.answers["measured_rna"] = {
        "status": "found",
        "expression": [
            {"gene_id": "ENSG2", "gene_name": "CCDC50", "zscore": -3.37, "pair_type": "outlier",
             "copy_number": 1.0, "fpkm_uq": 2.8, "fpkm_decile": 8, "tss_distance": 51432}
        ],
        "ase": [],
        "splicing": [{"gene_id": "ENSG2", "gene_name": "CCDC50", "outcome": None}],
        "evidence": [],
    }  # fmt: skip
    report = _run(tmp_path, cancer_type="PAAD", sample_id="DO33552")
    lines = _lines(report, "PCAWG RNA-seq")
    assert [line.source_record_id for line in lines] == ["DO33552:ENSG2:expression"]
    assert lines[0].direction == "not_assessed" and lines[0].cancer_type_match == "same"
    assert lines[0].text.startswith("Measured in DO33552")


# --------------------------------------------------------------------------- literature


def test_only_verified_quotes_become_lines(fake: FakeTools, tmp_path: Path) -> None:
    fake.answers["litvar_lookup"] = {
        "status": "found",
        "items": [{"id": "PMID:1", "date": "2020-01-02"}, {"id": "PMID:2", "date": "2021-01-01"}],
        "evidence": [],
    }

    def passages(_doc: str, _terms: Any, **_k: Any) -> dict[str, Any]:
        return {
            "status": "found",
            "items": [
                {"id": _doc, "date": "2020-01-02", "type": "article", "quote": f"{_doc} G12D.",
                 "quote_at": {"field": "abstract", "start": 5, "end": 15}}
            ],
            "documents": [{"source": "PubMed"}],
            "evidence": [],
        }  # fmt: skip

    def verify(identifier: str, _quote: str, **_k: Any) -> dict[str, Any]:
        if identifier == "PMID:1":
            return {"status": "found", "verification": "verified", "evidence": []}
        return {"status": "not_found", "verification": "retracted", "evidence": []}

    fake.answers |= {"extract_passages": passages, "verify_citation": verify}
    report = _run(tmp_path)
    lit = [line for line in report.lines if line.section == "literature"]
    assert len(lit) == 1
    line = lit[0]
    assert line.quote is not None and line.quote.verification == "verified"
    assert line.quote.sentence == "PMID:1 G12D." and line.direction == "not_assessed"
    assert _nc(report)["literature PMID:2"] == "not_covered"  # retracted


# --------------------------------------------------------------------------- IDs, therapy, guard


def test_line_ids_are_stable_and_ordered(fake: FakeTools, tmp_path: Path) -> None:
    fake.answers |= {
        "hotspot_lookup": hotspot_found(),
        "civic_lookup": civic_found(civic_item("20", "Oncogenic", "Supports", "Oncogenicity"),
                                    civic_item("3", "Prognostic", "Supports", "Poor Outcome")),
        "alphamissense_score": am_found(),
        "score_calibration": calibration_found("moderate"),
        "mavedb_lookup": mavedb_found("abnormal"),
    }  # fmt: skip
    first = _run(tmp_path / "a")
    second = _run(tmp_path / "b")
    sig = [(x.line_id, x.section, x.source_record_id, x.text) for x in first.lines]
    assert sig == [(x.line_id, x.section, x.source_record_id, x.text) for x in second.lines]
    assert [x.line_id for x in first.lines] == [f"L{i:02d}" for i in range(1, len(first.lines) + 1)]
    order = [sections.GROUPS.index(x.section) for x in first.lines]
    assert order == sorted(order)
    assert [x.source_record_id for x in first.lines if x.source == "CIViC"] == ["EID20", "EID3"]


def test_assign_ids_width_grows_past_99() -> None:
    drafts = [
        Draft("known", "S", f"R{i:03d}", None, dt.date(2026, 1, 1), "not_assessed", "any", "t")
        for i in range(120)
    ]  # fmt: skip
    ids = [lid for lid, _ in assign_ids(drafts)]
    assert ids[0] == "L001" and ids[-1] == "L120"


def test_therapy_section_lines_are_renumbered_and_cited(
    fake: FakeTools, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from collector_fakes import fake_result

    def therapy(ctx: ToolContext, variant: VariantQuery, cancer_type: str,
                sample_id: str | None = None, as_of: Any = None
                ) -> tuple[list[EvidenceLine], list[NotCovered]]:  # fmt: skip
        call = fake_result(ctx, "civic_therapy", {"status": "found", "evidence": []}).call
        line = EvidenceLine(
            line_id="L01", section="therapy", source="CIViC", source_record_id="EID4",
            tool_call_id=call.id, record_date="2026-11-07", direction="resistance",
            cancer_type_match="same", text="CIViC EID4: resistance to cetuximab.",
            therapies=["Cetuximab"],
        )  # fmt: skip
        return [line], [NotCovered(source="openFDA", tool_call_id=call.id, reason="not_found")]

    monkeypatch.setattr(collect_module, "therapy_section", therapy)
    fake.answers["hotspot_lookup"] = hotspot_found()
    report = _run(tmp_path)
    therapy_lines = [x for x in report.lines if x.section == "therapy"]
    assert [x.line_id for x in report.lines][-1] == therapy_lines[0].line_id == "L02"
    assert therapy_lines[0].tool_call_id in {c.id for c in report.tool_calls}
    assert therapy_lines[0].therapies == ["Cetuximab"]  # kept for the therapy conflict rule
    assert _nc(report)["openFDA"] == "not_found"


def test_therapy_section_without_data_gives_error_entries(tmp_path: Path) -> None:
    # Without data each source becomes a not-covered entry (error) that
    # cites a logged collector note; no line is written.
    from veritum.collector.therapy import therapy_section

    lines, not_covered = therapy_section(ctx_for(tmp_path), KRAS, "COADREAD")
    assert lines == []
    assert [(n.source, n.reason) for n in not_covered] == [
        ("CIViC", "error"),
        ("FDA label (openFDA)", "error"),
    ]


def test_report_id_is_deterministic() -> None:
    inp = Inputs(KRAS, "COADREAD", "TCGA-AA-0000-01", dt.date(2026, 7, 6))
    vcf = Variant(chrom="chr12", pos=25245350, ref="C", alt="T")
    assert report_id(inp, vcf) == "VR-chr12-25245350-C-T_COADREAD_TCGA-AA-0000-01_asof2026-07-06"


def test_indel_report_variant_is_vcf_style(
    fake: FakeTools, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    class Ref:
        def fetch(self, chrom: str, start: int, end: int) -> str:
            return "c"

    monkeypatch.setattr(collect_module.reference, "load_reference", lambda _ctx: Ref())
    deletion = VariantQuery(chrom="chr19", pos=1207066, ref="G", alt="-", gene="STK11")
    insertion = VariantQuery(chrom="chr5", pos=100, ref="-", alt="A", gene="APC")
    dr = _run(tmp_path / "d", deletion, cancer_type="LUAD")
    d, i = dr.variant, _run(tmp_path / "i", insertion).variant
    assert dr.report_id == "VR-chr19-1207065-CG-C_LUAD"
    assert (d.pos, d.ref, d.alt) == (1207065, "CG", "C")
    assert (i.pos, i.ref, i.alt) == (100, "C", "CA")


def test_collector_runs_with_the_write_guard_on(fake: FakeTools, tmp_path: Path) -> None:
    """The guard is on for every collector run; a tool that tries to write outside the repo
    (e.g. a derived file in a data folder elsewhere) is refused, and the refusal becomes a
    not-covered entry, not a write."""
    assert guard.installed()
    outside = paths.REPO_ROOT.parent / "veritum-collector-guard-probe.json"
    if guard.allowed(outside):
        pytest.skip("the repo's parent folder is inside an allowed folder")

    def writes_outside(*_a: Any, **_k: Any) -> dict[str, Any]:
        outside.write_text("{}")
        return {"status": "found", "evidence": []}

    fake.answers["gnomad_lookup"] = writes_outside
    report = _run(tmp_path)
    assert not outside.exists()
    assert _nc(report)["gnomAD v4.1"] == "error"
    note = next(c for c in report.tool_calls if c.outputs.get("tool") == "gnomad_lookup")
    assert "WriteRefusedError" in note.outputs["reason"]
    # the run log (inside the test's temp folder) was written
    assert (tmp_path / "runs" / "t" / "tool_calls.jsonl").is_file()


def test_report_round_trips_as_json(fake: FakeTools, tmp_path: Path) -> None:
    fake.answers["hotspot_lookup"] = hotspot_found()
    report = _run(tmp_path)
    again = VariantReport.model_validate_json(report.model_dump_json())
    assert again == report
    assert json.loads(report.model_dump_json())["models"] == []


def test_gnomad_line_is_in_the_population_section(fake: FakeTools, tmp_path: Path) -> None:
    fake.answers["gnomad_lookup"] = {
        "status": "found", "release": "4.1", "af_grpmax": 0.0004, "grpmax": "sas", "af": 0.0002,
        "ac": 255, "an": 1460106, "filter": "PASS", "evidence": [],
    }  # fmt: skip
    fake.answers["hotspot_lookup"] = hotspot_found()
    report = _run(tmp_path)
    (pop,) = _lines(report, "gnomAD v4.1")
    assert pop.section == "population" and pop.direction == "not_assessed"
    assert [x.section for x in report.lines] == ["known", "population"]


def test_query_block_keeps_the_input(fake: FakeTools, tmp_path: Path) -> None:
    deletion = VariantQuery(
        chrom="chr19", pos=1207066, ref="G", alt="-", gene="STK11", protein_change="D53Tfs*11"
    )
    report = _run(tmp_path, deletion, cancer_type="LUAD")
    assert report.query.model_dump() == {
        "chrom": "chr19", "pos": 1207066, "ref": "G", "alt": "-", "gene": "STK11",
        "protein_change": "D53Tfs*11",
    }  # fmt: skip
    assert (report.variant.pos, report.variant.alt) == (1207065, "A")  # VCF-style, anchored
    given = collect_module.query_of(KRAS, "p.Gly12Asp")
    assert given.protein_change == "p.Gly12Asp"  # as given, not normalized
