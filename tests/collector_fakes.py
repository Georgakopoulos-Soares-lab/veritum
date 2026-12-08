"""Fake tools for the collector tests: each tool answers fixed outputs through `run_tool`, so the
calls are logged like real ones (no data, no network)."""

from __future__ import annotations

import datetime as dt
import secrets
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from veritum.calibration import tool as calibration
from veritum.collector import sections
from veritum.schemas.evidence import EvidenceItem, ToolCall
from veritum.tools import (
    alphagenome,
    alphamissense,
    avi,
    civic,
    clinvar,
    context,
    fda_labels,
    hotspots,
    intogen,
    mavedb,
    population,
    reference,
    rna,
    selection,
)
from veritum.tools.base import ToolContext, ToolResult, check_outputs, evidence_draft
from veritum.tools.literature import tools as literature
from veritum.tools.variants import VariantQuery

KRAS = VariantQuery(
    chrom="chr12", pos=25245350, ref="C", alt="T", gene="KRAS", protein_change="G12D"
)
SNAP_CLINVAR = {"date": "2026-11-01", "release": "20261101"}
SNAP_CIVIC = {"date": "2026-11-07", "release": "nightly-2026-11-07"}

# Module, attribute and tool name of every tool the collector calls.
TOOLS: dict[str, tuple[Any, str]] = {
    "hotspot_lookup": (hotspots, "hotspot_lookup"),
    "clinvar_lookup": (clinvar, "clinvar_lookup"),
    "civic_lookup": (civic, "civic_lookup"),
    "intogen_driver": (intogen, "intogen_driver"),
    "alphamissense_score": (alphamissense, "alphamissense_score"),
    "score_calibration": (calibration, "score_calibration"),
    "avi_score": (avi, "avi_score"),
    "alphagenome_score": (alphagenome, "alphagenome_score"),
    "mavedb_lookup": (mavedb, "mavedb_lookup"),
    "measured_rna": (rna, "measured_rna"),
    "gnomad_lookup": (population, "gnomad_lookup"),
    "tumour_context": (context, "tumour_context"),
    "selection_level": (selection, "selection_level"),
    "litvar_lookup": (literature, "litvar_lookup"),
    "extract_passages": (literature, "extract_passages"),
    "verify_citation": (literature, "verify_citation"),
    "fda_label_lookup": (fda_labels, "fda_label_lookup"),  # therapy section
}

Answer = dict[str, Any] | Callable[..., dict[str, Any]] | BaseException


def not_found(tool: str) -> dict[str, Any]:
    return {"status": "not_found", "reason": f"{tool}: nothing (test)", "evidence": []}


class FakeTools:
    """Answers per tool: outputs (dict), a function of the call's arguments, or an exception."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self.answers: dict[str, Answer] = {}
        self.calls: list[str] = []
        for tool, (module, attr) in TOOLS.items():
            monkeypatch.setattr(module, attr, self._make(tool))
        monkeypatch.setattr(sections, "cancer_genes", lambda _d: frozenset({"KRAS", "BRCA1"}))
        monkeypatch.setattr(sections, "needs_alphagenome", lambda _r, _v: (True, "test"))
        monkeypatch.setattr(reference, "load_reference", lambda _ctx: _Reference())

    def _make(self, tool: str) -> Callable[..., ToolResult]:
        def fake(ctx: ToolContext, *args: Any, **kwargs: Any) -> ToolResult:
            self.calls.append(tool)
            answer = self.answers.get(tool, not_found(tool))
            if isinstance(answer, BaseException):
                raise answer
            outputs = answer(*args, **kwargs) if callable(answer) else dict(answer)
            return fake_result(ctx, tool, outputs)

        return fake


def fake_result(ctx: ToolContext, tool: str, outputs: dict[str, Any]) -> ToolResult:
    """A logged ToolResult with these outputs (as `run_tool` would build it, without the
    time-freeze registry, which needs real snapshot dates)."""
    check_outputs(outputs)
    outputs = outputs | {"cache": {"hit": False}}
    now = dt.datetime.now(dt.UTC)
    inputs = {"tool": tool}
    call = ToolCall(
        id=f"tc-{ctx.run_id}-{secrets.token_hex(4)}",
        tool=tool,
        tool_version=f"{tool}/test",
        inputs=inputs,
        inputs_hash=ToolCall.hash_inputs(inputs),
        outputs=outputs,
        model_version="test-model" if tool in MODELS else None,
        started_at=now,
        finished_at=now,
        data_release_date=dt.date(2024, 1, 1),
    )
    if ctx.run_log is not None:
        ctx.run_log.parent.mkdir(parents=True, exist_ok=True)
        with ctx.run_log.open("a", encoding="utf-8") as fh:
            fh.write(call.model_dump_json() + "\n")
    evidence = [EvidenceItem(**d, tool_call_id=call.id) for d in outputs.get("evidence", [])]
    return ToolResult(call, evidence)


MODELS = {"alphamissense_score", "avi_score", "alphagenome_score"}


class _Reference:
    """Anchor bases for MAF-style indels: always A."""

    def fetch(self, chrom: str, start: int, end: int) -> str:
        return "A" * (end - start + 1)


def ctx_for(tmp_path: Path) -> ToolContext:
    return ToolContext(
        data_dir=tmp_path / "data", cache_path=None, runs_dir=tmp_path / "runs", run_id="t"
    )


# --------------------------------------------------------------------------- outputs


def hotspot_found() -> dict[str, Any]:
    return {
        "status": "found",
        "gene": "KRAS",
        "protein_change": "G12D",
        "residue": "G12",
        "hotspot_type": "single residue",
        "qvalue": 0.0,
        "residue_mutation_count": 2175,
        "query_alt_count": 757,
        "cohort_samples": 24592,
        "reference_matches": True,
        "evidence": [],
    }


def clinvar_record(
    oncogenicity: str | None = None,
    germline: str | None = None,
    germline_conditions: tuple[str, ...] = ("Hereditary cancer-predisposing syndrome",),
    variation_id: str = "12582",
) -> dict[str, Any]:
    def assertion(cls: str, conditions: tuple[str, ...]) -> dict[str, Any]:
        return {
            "classification": cls,
            "conditions": list(conditions),
            "review_status": "criteria provided, single submitter",
            "stars": 1,
        }

    return {
        "variation_id": variation_id,
        "genes": ["KRAS"],
        "germline": assertion(germline, germline_conditions) if germline else None,
        "oncogenicity": assertion(oncogenicity, ("Neoplasm",)) if oncogenicity else None,
        "somatic_clinical_impact": None,
        "last_evaluated": None,
    }


def clinvar_found(*records: dict[str, Any]) -> dict[str, Any]:
    return {"status": "found", "records": list(records), "snapshot": SNAP_CLINVAR, "evidence": []}


def civic_item(
    eid: str, etype: str, direction: str, significance: str, **extra: Any
) -> dict[str, Any]:
    item = {
        "evidence_id": eid,
        "evidence_type": etype,
        "evidence_direction": direction,
        "significance": significance,
        "evidence_level": "B",
        "disease": "Colorectal Cancer",
        "molecular_profile": "KRAS G12D",
        "variant_origin": "Somatic",
        "rating": 3,
        "citation": "Someone et al., 2020",
        "citation_id": "123",
        "source_type": "PubMed",
        "therapies": [],
    }
    return item | extra


def civic_found(*items: dict[str, Any]) -> dict[str, Any]:
    return {"status": "found", "items": list(items), "snapshot": SNAP_CIVIC, "evidence": []}


def calibration_found(strength: str, model: str = "alphamissense") -> dict[str, Any]:
    return {
        "status": "found",
        "model": model,
        "role": "oncogene",
        "stratum": "oncogene",
        "likelihood_ratio": 12.5,
        "likelihood_ratio_lower": 3.1,
        "strength": strength,
        "evidence": [],
    }


def am_found(score: float = 0.998) -> dict[str, Any]:
    return {
        "status": "found",
        "score": score,
        "class": "pathogenic",
        "protein_variant": "G12D",
        "transcript_id": "ENST00000311936",
        "uniprot_id": "P01116",
        "evidence": [],
    }


def mavedb_found(cls: str | None) -> dict[str, Any]:
    calibrations = [{"variant_functional_classification": cls}] if cls else []
    return {
        "status": "found",
        "matches": [{"accession": "urn:mavedb:1#1", "calibrations": calibrations}],
        "mavedb_release_mismatch": False,
        "evidence": [
            evidence_draft(
                "MaveDB",
                "urn:mavedb:1#1",
                "measured",
                "MaveDB urn:mavedb:1 (a scan): KRAS p.Gly12Asp score 0.1",
                value=0.1,
                unit="score",
            )
        ],
    }


def today() -> dt.date:
    return dt.datetime.now(dt.UTC).date()
