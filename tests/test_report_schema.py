"""Report schema v1: a valid report, one failing case per validator, the examples, the export."""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError
from typer.testing import CliRunner

from veritum.cli import SCHEMA_PATH, app, render_schema
from veritum.schemas.evidence import ToolCall
from veritum.schemas.report import REPORT_SCHEMA_VERSION, EvidenceLine, VariantReport

REPO_ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = sorted((REPO_ROOT / "examples").glob("example_*.json"))
INPUTS: dict[str, Any] = {"gene": "KRAS", "protein_change": "G12D"}


def _call(call_id: str, tool: str = "hotspot_lookup") -> dict[str, Any]:
    return {
        "id": call_id,
        "tool": tool,
        "tool_version": "1",
        "inputs": INPUTS,
        "inputs_hash": ToolCall.hash_inputs(INPUTS),
        "outputs": {"status": "found"},
        "model_version": None,
        "started_at": "2026-11-21T12:00:00Z",
        "finished_at": "2026-11-21T12:00:01Z",
    }


def _line(line_id: str, **overrides: Any) -> dict[str, Any]:
    line: dict[str, Any] = {
        "line_id": line_id,
        "section": "known",
        "source": "Cancer Hotspots v2",
        "source_record_id": "KRAS:G12",
        "tool_call_id": "tc-1",
        "record_date": "2018-12-14",
        "direction": "supports_oncogenic",
        "cancer_type_match": "any",
        "text": "Cancer Hotspots v2: KRAS G12 is a hotspot.",
    }
    line.update(overrides)
    return line


QUOTE: dict[str, Any] = {
    "identifier": "PMID:20619739",
    "sentence": "An exact sentence from the abstract.",
    "field": "abstract",
    "start": 10,
    "end": 46,
    "verification": "verified",
}


@pytest.fixture
def report() -> dict[str, Any]:
    return {
        "report_id": "TEST-1",
        "query": {
            "chrom": "chr12",
            "pos": 25245350,
            "ref": "C",
            "alt": "T",
            "gene": "KRAS",
            "protein_change": "G12D",
        },
        "variant": {"chrom": "chr12", "pos": 25245350, "ref": "C", "alt": "T"},
        "cancer_type": "COADREAD",
        "lines": [
            _line("L01"),
            _line(
                "L02",
                section="therapy",
                source="CIViC",
                source_record_id="EID2207",
                tool_call_id="tc-2",
                direction="resistance",
                cancer_type_match="same",
                text="CIViC EID2207: resistance to cetuximab in colorectal cancer.",
            ),
            _line(
                "L03",
                section="literature",
                source="PubMed",
                source_record_id="PMID:20619739",
                tool_call_id=None,
                quote=copy.deepcopy(QUOTE),
                direction="resistance",
                text="Verified quote on resistance.",
            ),
        ],
        "not_covered": [{"source": "MaveDB", "tool_call_id": "tc-3", "reason": "not_covered"}],
        "conflicts": [{"line_ids": ["L02", "L03"], "description": "Two lines.", "kind": "therapy"}],
        "summary": [
            {
                "sentence_id": "S01",
                "text": "CIViC records resistance to cetuximab in colorectal cancer.",
                "cites": ["L02"],
                "kind": "finding",
            }
        ],
        "verdicts": [
            {
                "sentence_id": "S01",
                "verdict": "supported",
                "checker_model": "test-model",
                "reason": "The cited line states it.",
                "action": "kept",
            }
        ],
        "tool_calls": [_call("tc-1"), _call("tc-2", "civic_lookup"), _call("tc-3", "mavedb")],
        "models": ["test-model"],
        "created_at": "2026-11-21T12:00:02Z",
    }


def test_valid_report(report: dict[str, Any]) -> None:
    r = VariantReport.model_validate(report)
    assert r.schema_version == REPORT_SCHEMA_VERSION == "1.2.0"
    assert r.query.gene == "KRAS" and r.query.protein_change == "G12D"
    assert [line.line_id for line in r.lines] == ["L01", "L02", "L03"]


# --------------------------------------------------------------------------- validators


def test_cited_line_must_exist(report: dict[str, Any]) -> None:
    report["summary"][0]["cites"] = ["L09"]
    with pytest.raises(ValidationError, match="cites unknown line IDs: L09"):
        VariantReport.model_validate(report)


def test_conflict_lines_must_exist(report: dict[str, Any]) -> None:
    report["conflicts"][0]["line_ids"] = ["L01", "L07"]
    with pytest.raises(ValidationError, match="conflict 1 names unknown line IDs: L07"):
        VariantReport.model_validate(report)


def test_line_tool_call_must_exist(report: dict[str, Any]) -> None:
    report["lines"][0]["tool_call_id"] = "tc-missing"
    with pytest.raises(ValidationError, match="which is not in tool_calls"):
        VariantReport.model_validate(report)


def test_line_without_tool_call_needs_verified_quote(report: dict[str, Any]) -> None:
    unverified = copy.deepcopy(report)
    unverified["lines"][2]["quote"]["verification"] = "quote_not_found"
    with pytest.raises(ValidationError, match="no tool_call_id and no verified quote"):
        VariantReport.model_validate(unverified)
    report["lines"][2]["quote"] = None
    with pytest.raises(ValidationError, match="no tool_call_id and no verified quote"):
        VariantReport.model_validate(report)


def test_not_covered_tool_call_must_exist(report: dict[str, Any]) -> None:
    report["not_covered"][0]["tool_call_id"] = "tc-missing"
    with pytest.raises(ValidationError, match="not-covered entry for 'MaveDB'"):
        VariantReport.model_validate(report)


def test_line_ids_unique(report: dict[str, Any]) -> None:
    report["lines"][1]["line_id"] = "L01"
    with pytest.raises(ValidationError, match="duplicate line IDs: L01"):
        VariantReport.model_validate(report)


def test_sentence_ids_unique(report: dict[str, Any]) -> None:
    report["summary"].append({**report["summary"][0]})
    with pytest.raises(ValidationError, match="duplicate sentence IDs: S01"):
        VariantReport.model_validate(report)


def test_not_covered_carries_no_direction(report: dict[str, Any]) -> None:
    report["not_covered"][0]["direction"] = "against_oncogenic"
    with pytest.raises(ValidationError, match="carries a direction"):
        VariantReport.model_validate(report)


@pytest.mark.parametrize(
    ("where", "text"),
    [
        ("line", "KRAS G12D is a driver mutation."),
        ("conflict", "The variant is a passenger here."),
        ("summary", "KRAS G12D is a known driver mutation in colorectal cancer."),
        ("verdict", "The sentence calls the variant a passenger."),
    ],
)
def test_no_banned_labels(report: dict[str, Any], where: str, text: str) -> None:
    target = {
        "line": (report["lines"][0], "text"),
        "conflict": (report["conflicts"][0], "description"),
        "summary": (report["summary"][0], "text"),
        "verdict": (report["verdicts"][0], "reason"),
    }[where]
    target[0][target[1]] = text
    with pytest.raises(ValidationError, match="driver/passenger label"):
        VariantReport.model_validate(report)


def test_gene_level_intogen_wording_and_negations_are_allowed(report: dict[str, Any]) -> None:
    report["lines"][0]["text"] = "IntOGen lists KRAS as a driver gene in COADREAD."
    report["summary"][0]["text"] = "No variant here is labeled a passenger."
    VariantReport.model_validate(report)


def test_verbatim_quotes_are_not_checked_for_labels(report: dict[str, Any]) -> None:
    report["lines"][2]["quote"]["sentence"] = "KRAS G12D is a known driver mutation."
    VariantReport.model_validate(report)


def test_germline_line_cannot_support_oncogenicity(report: dict[str, Any]) -> None:
    line = _line("L04", section="germline", source="ClinVar", direction="supports_oncogenic")
    with pytest.raises(ValidationError, match="germline line cannot support oncogenicity"):
        EvidenceLine.model_validate(line)
    EvidenceLine.model_validate({**line, "direction": "neutral"})  # shown, no direction


# --------------------------------------------------------------------------- field rules


@pytest.mark.parametrize(
    ("path", "value"),
    [
        (("lines", 0, "line_id"), "line1"),
        (("lines", 0, "section"), "clinical"),
        (("lines", 0, "direction"), "benign"),
        (("lines", 0, "cancer_type_match"), "similar"),
        (("not_covered", 0, "reason"), "benign"),
        (("summary", 0, "cites"), []),
        (("summary", 0, "kind"), "claim"),
        (("verdicts", 0, "action"), "ignored"),
        (("conflicts", 0, "line_ids"), ["L01"]),
        (("cancer_type",), "colorectal"),
        (("schema_version",), "0.4.0"),
        (("schema_version",), "1.0.0"),
        (("query", "ref"), "c"),
        (("query", "pos"), 0),
    ],
)
def test_field_rules(report: dict[str, Any], path: tuple[Any, ...], value: Any) -> None:
    target: Any = report
    for key in path[:-1]:
        target = target[key]
    target[path[-1]] = value
    with pytest.raises(ValidationError):
        VariantReport.model_validate(report)


def test_quote_offsets(report: dict[str, Any]) -> None:
    report["lines"][2]["quote"]["end"] = 5
    with pytest.raises(ValidationError, match="quote offsets"):
        VariantReport.model_validate(report)


def test_extra_fields_are_forbidden(report: dict[str, Any]) -> None:
    report["lines"][0]["comment"] = "not allowed"
    with pytest.raises(ValidationError):
        VariantReport.model_validate(report)


# --------------------------------------------------------------------------- examples, export


def test_three_examples_exist() -> None:
    assert len(EXAMPLES) == 3


@pytest.mark.parametrize("path", EXAMPLES, ids=lambda p: p.stem)
def test_example_validates(path: Path) -> None:
    r = VariantReport.model_validate_json(path.read_text(encoding="utf-8"))
    assert r.lines and r.summary and r.models == []  # no LLM in this report
    cited = {c for s in r.summary for c in s.cites}
    assert cited <= {line.line_id for line in r.lines}


def test_exported_schema_matches_committed_file() -> None:
    assert SCHEMA_PATH.read_text(encoding="utf-8") == render_schema(), (
        "schemas/variant_report.schema.json is stale; run `veritum schema export`"
    )


def test_cli_schema_export_and_validate(tmp_path: Path, report: dict[str, Any]) -> None:
    out = tmp_path / "schema.json"
    result = CliRunner().invoke(app, ["schema", "export", "--out", str(out)])
    assert result.exit_code == 0, result.output
    assert json.loads(out.read_text())["title"] == "VariantReport"
    good, bad = tmp_path / "good.json", tmp_path / "bad.json"
    good.write_text(json.dumps(report))
    report["summary"][0]["cites"] = ["L99"]
    bad.write_text(json.dumps(report))
    ok = CliRunner().invoke(app, ["schema", "validate", str(good)])
    assert ok.exit_code == 0, ok.output
    assert CliRunner().invoke(app, ["schema", "validate", str(good), str(bad)]).exit_code == 1


# --------------------------------------------------------------------------- 1.1.0 additions


def test_query_is_required(report: dict[str, Any]) -> None:
    del report["query"]
    with pytest.raises(ValidationError, match="query"):
        VariantReport.model_validate(report)


def test_query_keeps_maf_style_alleles(report: dict[str, Any]) -> None:
    report["query"] |= {"ref": "G", "alt": "-", "protein_change": "p.Asp53fs"}
    assert VariantReport.model_validate(report).query.alt == "-"


def test_population_section(report: dict[str, Any]) -> None:
    report["lines"][0] |= {"section": "population", "direction": "not_assessed"}
    VariantReport.model_validate(report)


def test_therapies_only_on_therapy_lines(report: dict[str, Any]) -> None:
    report["lines"][1]["therapies"] = ["Cetuximab"]  # L02 is a therapy line
    r = VariantReport.model_validate(report)
    assert r.lines[1].therapies == ["Cetuximab"]
    report["lines"][0]["therapies"] = ["Cetuximab"]  # L01 is a known line
    with pytest.raises(ValidationError, match="therapies are given only on therapy lines"):
        VariantReport.model_validate(report)


def test_therapy_names_are_not_empty(report: dict[str, Any]) -> None:
    report["lines"][1]["therapies"] = [""]
    with pytest.raises(ValidationError):
        VariantReport.model_validate(report)


# --------------------------------------------------------------------------- 1.2.0 additions


def test_match_level_is_optional(report: dict[str, Any]) -> None:
    report["lines"][1]["match_level"] = "codon"
    assert VariantReport.model_validate(report).lines[1].match_level == "codon"
    assert VariantReport.model_validate(report).lines[0].match_level is None


def test_match_level_values(report: dict[str, Any]) -> None:
    for level in ("exact", "codon", "exon", "class", "gene"):
        report["lines"][1]["match_level"] = level
        VariantReport.model_validate(report)
    report["lines"][1]["match_level"] = "residue"
    with pytest.raises(ValidationError):
        VariantReport.model_validate(report)
