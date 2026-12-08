"""Shared test data for the summary tests: a small NRAS Q61K colorectal report and a scripted
LLM caller."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

from veritum.schemas.evidence import ToolCall
from veritum.schemas.report import VariantReport
from veritum.summary.llm import LLMRequest, LLMResult

INPUTS: dict[str, Any] = {"gene": "NRAS", "protein_change": "Q61K"}


def _call(call_id: str) -> dict[str, Any]:
    return {
        "id": call_id,
        "tool": "civic_lookup",
        "tool_version": "1",
        "inputs": INPUTS,
        "inputs_hash": ToolCall.hash_inputs(INPUTS),
        "outputs": {"status": "found"},
        "model_version": None,
        "started_at": "2026-11-21T12:00:00Z",
        "finished_at": "2026-11-21T12:00:01Z",
    }


def line(line_id: str, **kw: Any) -> dict[str, Any]:
    out: dict[str, Any] = {
        "line_id": line_id,
        "section": "known",
        "source": "Cancer Hotspots v2",
        "source_record_id": "NRAS:Q61",
        "tool_call_id": "tc-1",
        "record_date": "2018-12-14",
        "direction": "supports_oncogenic",
        "cancer_type_match": "any",
        "text": "Cancer Hotspots v2: NRAS Q61 is a single residue hotspot (q = 0; 422 mutations "
        "at the residue in 24592 samples, 142 of them Q61K).",
    }
    out.update(kw)
    return out


LINES: list[dict[str, Any]] = [
    line("L01"),
    line(
        "L02",
        section="predicted",
        source="AlphaMissense",
        source_record_id="AlphaMissense:P01111:Q61K",
        direction="supports_oncogenic",
        strength="moderate",
        cancer_type_match="not_applicable",
        text="Predicted by AlphaMissense: pathogenicity 0.985 (class pathogenic) for Q61K; "
        "likelihood ratio 42.6, strength moderate.",
    ),
    line(
        "L03",
        section="therapy",
        source="CIViC",
        source_record_id="EID1226",
        direction="sensitivity",
        cancer_type_match="other",
        match_level="codon",
        therapies=["binimetinib"],
        text="CIViC EID1226 (NRAS Q61; CIViC item for NRAS Q61 (codon level), not this exact "
        "change): level B Predictive, Supports Sensitivity/Response in Skin Melanoma; "
        "therapies: binimetinib; PMID 23414587.",
    ),
    line(
        "L04",
        section="therapy",
        source="CIViC",
        source_record_id="EID2189",
        direction="resistance",
        cancer_type_match="same",
        match_level="exact",
        therapies=["cetuximab + chemotherapy"],
        text="CIViC EID2189 (NRAS Q61K; CIViC item for this exact variant): level C "
        "Predictive, Supports Resistance in Colorectal Cancer; therapies: cetuximab + "
        "chemotherapy (combination); PMID 20619739.",
    ),
    line(
        "L05",
        section="therapy",
        source="CIViC",
        source_record_id="EID9999",
        direction="sensitivity",
        cancer_type_match="other",
        match_level="exact",
        therapies=["cetuximab"],
        text="CIViC EID9999 (NRAS Q61K; CIViC item for this exact variant): level D "
        "Predictive, Supports Sensitivity/Response in Lung Non-small Cell Carcinoma; "
        "therapies: cetuximab.",
    ),
    line(
        "L06",
        section="germline",
        source="ClinVar germline",
        source_record_id="VCV000073058",
        direction="not_assessed",
        cancer_type_match="any",
        text="ClinVar germline: Pathogenic (1★), conditions: Noonan syndrome 6; germline "
        "evidence, not somatic oncogenicity evidence.",
    ),
    line(
        "L07",
        section="known",
        source="ClinVar oncogenicity",
        source_record_id="VCV000073058",
        direction="supports_oncogenic",
        cancer_type_match="any",
        text="ClinVar oncogenicity: Oncogenic (1★, criteria provided, single submitter), "
        "conditions: Neoplasm; VCV000073058, snapshot 20261101.",
    ),
    line(
        "L08",
        section="known",
        source="CIViC",
        source_record_id="EID10",
        direction="not_assessed",
        cancer_type_match="other",
        match_level="codon",
        text="CIViC EID10 (NRAS Q61; CIViC item for NRAS Q61 (codon level), not this exact "
        "change): level B Diagnostic, Supports Positive in Melanoma; PMID 23861977.",
    ),
]


def report_dict(**overrides: Any) -> dict[str, Any]:
    out: dict[str, Any] = {
        "report_id": "VR-TEST-NRAS",
        "query": {
            "chrom": "chr1",
            "pos": 114713909,
            "ref": "G",
            "alt": "T",
            "gene": "NRAS",
            "protein_change": "Q61K",
        },
        "variant": {"chrom": "chr1", "pos": 114713909, "ref": "G", "alt": "T"},
        "cancer_type": "COAD",
        "lines": [dict(x) for x in LINES],
        "not_covered": [{"source": "MaveDB", "tool_call_id": "tc-1", "reason": "not_covered"}],
        "conflicts": [],
        "tool_calls": [_call("tc-1")],
        "created_at": "2026-11-21T12:00:02Z",
    }
    out.update(overrides)
    return out


def make_report(**overrides: Any) -> VariantReport:
    return VariantReport.model_validate(report_dict(**overrides))


Responder = Callable[[LLMRequest], dict[str, Any] | None]


class ScriptedCaller:
    """Answers each request with `responders[role](request)` (None: an error result)."""

    def __init__(self, responders: dict[str, Responder]) -> None:
        self.responders = responders
        self.requests: list[LLMRequest] = []

    def call_many(self, requests: Sequence[LLMRequest]) -> dict[str, LLMResult]:
        out = {}
        for r in requests:
            self.requests.append(r)
            data = self.responders[r.role](r)
            out[r.custom_id] = LLMResult(
                r.custom_id,
                r.role,
                data,
                "claude-sonnet-5-5",
                {"input_tokens": 10, "output_tokens": 5},
                0.01,
                error=None if data is not None else "invalid JSON",
            )
        return out


def sentences(*items: tuple[str, list[str], str]) -> dict[str, Any]:
    return {"sentences": [{"text": t, "cites": c, "kind": k} for t, c, k in items]}


def all_supported(request: LLMRequest) -> dict[str, Any]:
    import re

    ids = re.findall(r'"sentence_id": "(S\d+)"', request.params["messages"][0]["content"])
    return {
        "verdicts": [{"sentence_id": i, "reason": "Stated.", "verdict": "supported"} for i in ids]
    }
