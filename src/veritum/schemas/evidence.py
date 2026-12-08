"""Evidence data model for evidence reports.

Every claim in a report is an EvidenceItem typed as known / predicted / measured and
linked to the ToolCall that produced it. EvidenceReport checks that every referenced
tool call is present, so a report can be audited without an LLM.

Schema 0.3.0 separates two questions that the 0.2.0 verdict merged:
- `Impact`: how much a variant changes its gene's function or regulation (continuous; the
  tumor's mutation burden does not change it).
- `Selection`: whether the variant was positively selected, judged against the background
  expected from the tumor's burden and signatures.
They are never merged into a driver/passenger label, and no variant is discarded or downgraded
in impact because it lacks selection evidence: it still counts toward its gene's cumulative
disruption (`GeneBurden`).
"""

from __future__ import annotations

import hashlib
import json
from datetime import UTC, date, datetime
from typing import Annotated, Any, Literal, Self

from pydantic import (
    AfterValidator,
    AwareDatetime,
    BaseModel,
    ConfigDict,
    Field,
    model_validator,
)

SCHEMA_VERSION = "0.4.0"

Chromosome = Annotated[str, Field(pattern=r"^chr([1-9]|1[0-9]|2[0-2]|X|Y|M)$")]
Allele = Annotated[str, Field(pattern=r"^[ACGT]+$")]
TissueId = Annotated[str, Field(pattern=r"^(UBERON|CL):\d{7}$")]
UnitInterval = Annotated[float, Field(ge=0, le=1)]


def _to_utc(value: datetime) -> datetime:
    return value.astimezone(UTC)


UtcDatetime = Annotated[AwareDatetime, AfterValidator(_to_utc)]


def _no_driver_label(text: str) -> str:
    """Reject driver/passenger labels (case-insensitive); the word list lives in tools/base.py."""
    # Imported here: tools.base imports this module, so a top-level import would be circular.
    from veritum.tools.base import DRIVER_LABEL_WORDS

    lowered = text.lower()
    for word in DRIVER_LABEL_WORDS:
        if word in lowered:
            raise ValueError(
                f"reason must not contain {word!r}: impact and selection are reported "
                "separately, never as a driver/passenger label"
            )
    return text


# Reasons of impact, selection and gene burden: short, and never a driver/passenger label.
Reason = Annotated[str, Field(max_length=300), AfterValidator(_no_driver_label)]

EvidenceSource = Literal[
    "CIViC",
    "ClinVar",
    "CancerHotspots",
    "IntOGen",
    "MaveDB",
    "gnomAD",  # v1.1: population allele frequencies
    "AlphaMissense",
    "AlphaGenome",
    "TCGA",
    "PCAWG",
    "MSK-CHORD",
    "GTEx",
    "PubMed",
    "Europe PMC",
    "bioRxiv",
    "medRxiv",
    "computed",
]
EvidenceType = Literal["known", "predicted", "measured"]
CalibratedStrength = Literal["very_strong", "strong", "moderate", "supporting", "none"]
ConfounderTest = Literal[
    "tmb",
    "msi",
    "mutational_signature",
    "purity",
    "copy_number",
    "permutation",
    "replication",
    "predicted_vs_measured",
    "source_id_verification",
    "clonality",
]
# Falsifier checks that judge the tumor's background (burden, MSI, signatures). Their result
# can only change `Selection`, never `Impact`: a hypermutated tumor makes chance hits more
# likely, but does not make any single variant less damaging.
SELECTION_ONLY_CHECKS: tuple[ConfounderTest, ...] = ("tmb", "msi", "mutational_signature")
ImpactBasis = Literal["known", "predicted", "measured", "none"]
SelectionLevel = Literal["strong", "moderate", "weak", "none_beyond_background", "insufficient"]
GeneRole = Literal["tumour_suppressor", "oncogene", "ambiguous"]
RegionType = Literal[
    "coding", "splice", "promoter", "enhancer", "utr", "intronic", "intergenic", "other"
]
Endpoint = Literal["OS", "PFI", "DSS", "DFI"]
Clonality = Literal["clonal", "subclonal", "unknown"]
AdjustmentMethod = Literal["BH", "bonferroni", "none"]
# How a tool can be frozen in time for T1 (tools/timefreeze.py).
Freezable = Literal["snapshot", "static", "model"]
QuestionTemplateName = Literal["prioritise_variants", "test_biomarker", "explain_variant"]


class Variant(BaseModel):
    """A small variant on GRCh38, 1-based position."""

    model_config = ConfigDict(extra="forbid")

    chrom: Chromosome
    pos: int = Field(ge=1)
    ref: Allele
    alt: Allele
    build: Literal["GRCh38"] = "GRCh38"

    @property
    def key(self) -> str:
        return f"{self.chrom}:{self.pos}:{self.ref}>{self.alt}"


class ToolCall(BaseModel):
    """Log record for one tool invocation; reports cite these by `id`."""

    model_config = ConfigDict(extra="forbid")

    id: str
    tool: str
    tool_version: str
    inputs: dict[str, Any]
    inputs_hash: str
    outputs: dict[str, Any]
    model_version: str | None
    started_at: UtcDatetime
    finished_at: UtcDatetime
    # Time-freeze (docs/time-freeze.md). `as_of` and `released_after_cutoff` are set in
    # evaluation mode only; `data_release_date` and `freezable` for every declared tool.
    as_of: date | None = None
    data_release_date: date | None = None
    freezable: Freezable | None = None
    released_after_cutoff: bool | None = None

    @staticmethod
    def hash_inputs(inputs: dict[str, Any]) -> str:
        """sha256 of the canonical JSON of `inputs` (sorted keys, no whitespace)."""
        canonical = json.dumps(inputs, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()

    @model_validator(mode="after")
    def _check_hash_and_times(self) -> Self:
        expected = self.hash_inputs(self.inputs)
        if self.inputs_hash != expected:
            raise ValueError(
                f"inputs_hash does not match inputs for tool call {self.id!r} (expected {expected})"
            )
        if self.finished_at < self.started_at:
            raise ValueError(f"finished_at is before started_at for tool call {self.id!r}")
        if (self.as_of is None) != (self.released_after_cutoff is None):
            raise ValueError(
                f"tool call {self.id!r}: released_after_cutoff is set exactly when as_of is"
            )
        if (
            self.as_of is not None
            and self.data_release_date is not None
            and self.released_after_cutoff != (self.data_release_date > self.as_of)
        ):
            raise ValueError(
                f"tool call {self.id!r}: released_after_cutoff does not match "
                "data_release_date > as_of"
            )
        return self


class EvidenceItem(BaseModel):
    """One typed piece of evidence, linked to the tool call that produced it."""

    model_config = ConfigDict(extra="forbid")

    source: EvidenceSource
    source_record_id: str | None
    evidence_type: EvidenceType
    description: str
    value: float | int | str | None
    unit: str | None
    model_version: str | None
    tissue: TissueId | None
    calibrated_strength: CalibratedStrength | None
    tool_call_id: str

    @model_validator(mode="after")
    def _predicted_needs_model_version(self) -> Self:
        if self.evidence_type == "predicted" and not self.model_version:
            raise ValueError("predicted evidence requires model_version")
        return self


class ConfounderCheck(BaseModel):
    """Result of one falsifier check.

    The background checks `tmb`, `msi` and `mutational_signature` (`SELECTION_ONLY_CHECKS`)
    can only change a record's `selection`, never its `impact`: a failed background check
    never lowers or removes an impact score.
    """

    model_config = ConfigDict(extra="forbid")

    test: ConfounderTest
    result: str
    passed: bool
    tool_call_id: str


class Impact(BaseModel):
    """How much the variant changes its gene's function or regulation (0..1, continuous).

    `basis` says which kind of evidence the score rests on. Selection evidence and background
    checks (`SELECTION_ONLY_CHECKS`) never change it.
    """

    model_config = ConfigDict(extra="forbid")

    score: UnitInterval | None
    basis: ImpactBasis
    tool_call_ids: list[str]
    reason: Reason

    @model_validator(mode="after")
    def _check_basis_and_calls(self) -> Self:
        if self.basis == "none":
            if self.score is not None:
                raise ValueError("impact score requires a basis other than 'none'")
        elif not self.tool_call_ids:
            raise ValueError(f"impact with basis {self.basis!r} requires at least one tool_call_id")
        return self


class Selection(BaseModel):
    """Evidence that the variant was positively selected, judged against the tumor's background.

    `background_expected` is e.g. the expected number of comparable hits in this gene by chance
    given the tumor's burden and signatures. `none_beyond_background` means only that: it is
    not a statement about impact.
    """

    model_config = ConfigDict(extra="forbid")

    level: SelectionLevel
    background_expected: float | None = Field(ge=0)
    tool_call_id: str | None
    reason: Reason

    @model_validator(mode="after")
    def _check_tool_call(self) -> Self:
        if self.level != "insufficient" and self.tool_call_id is None:
            raise ValueError(f"selection level {self.level!r} requires a tool_call_id")
        return self


class VariantRecord(BaseModel):
    model_config = ConfigDict(extra="forbid")

    variant: Variant
    gene: str | None
    consequence: str | None
    region_type: RegionType
    vaf: UnitInterval | None
    ccf: UnitInterval | None = Field(description="Cancer cell fraction")
    clonality: Clonality = "unknown"
    evidence: list[EvidenceItem] = Field(min_length=1)
    confounder_checks: list[ConfounderCheck]
    impact: Impact
    selection: Selection


class BurdenComponent(BaseModel):
    """One contribution to a gene's cumulative disruption: a variant, or its copy number."""

    model_config = ConfigDict(extra="forbid")

    element: Variant | Literal["copy_number"]
    region_type: RegionType | None
    impact_score: UnitInterval | None
    impact_basis: ImpactBasis
    tool_call_id: str

    @model_validator(mode="after")
    def _check_component(self) -> Self:
        if self.element == "copy_number":
            if self.region_type is not None:
                raise ValueError("a copy_number component has no region_type")
        elif self.region_type is None:
            raise ValueError("a variant component requires a region_type")
        if self.impact_basis == "none" and self.impact_score is not None:
            raise ValueError("impact_score requires an impact_basis other than 'none'")
        return self


class GeneBurden(BaseModel):
    """Cumulative disruption of one gene in one sample, from all its variants and copy number.

    Every variant counts, whatever its selection evidence. `aggregate_score` and
    `aggregation_method` are set by the tool that computes them (method not yet specified).
    """

    model_config = ConfigDict(extra="forbid")

    sample_id: str
    gene: str
    components: list[BurdenComponent] = Field(min_length=1)
    copy_number: float | None = Field(ge=0)
    aggregate_score: float | None
    aggregation_method: str | None
    aggregate_tool_call_id: str | None
    measured_expression_z: float | None
    expression_tool_call_id: str | None
    role: GeneRole | None = Field(description="IntOGen role where known")
    role_tool_call_id: str | None
    reason: Reason

    @model_validator(mode="after")
    def _check_pairs(self) -> Self:
        pairs = {
            "aggregate_score": (self.aggregate_score, self.aggregate_tool_call_id),
            "aggregation_method": (self.aggregation_method, self.aggregate_tool_call_id),
            "measured_expression_z": (self.measured_expression_z, self.expression_tool_call_id),
            "role": (self.role, self.role_tool_call_id),
        }
        for name, (value, call_id) in pairs.items():
            if (value is None) != (call_id is None):
                raise ValueError(f"{name} and its tool_call_id must both be set or both None")
        has_cn_component = any(c.element == "copy_number" for c in self.components)
        if self.copy_number is not None and not has_cn_component:
            raise ValueError("copy_number requires a copy_number component citing its tool call")
        return self

    def tool_call_ids(self) -> set[str]:
        ids = {c.tool_call_id for c in self.components}
        for call_id in (
            self.aggregate_tool_call_id,
            self.expression_tool_call_id,
            self.role_tool_call_id,
        ):
            if call_id is not None:
                ids.add(call_id)
        return ids


class OutcomeAnalysis(BaseModel):
    """Survival analysis of one feature against baseline covariates."""

    model_config = ConfigDict(extra="forbid")

    cohort: str
    endpoint: Endpoint
    n_samples: int = Field(ge=1)
    n_events: int = Field(ge=0)
    baseline_covariates: list[str]
    feature: str
    baseline_c_index: float
    full_c_index: float
    delta_c_index_ci: tuple[float, float]
    hazard_ratio: float | None
    hr_ci: tuple[float, float] | None
    p_value: UnitInterval | None
    adjusted_p_value: UnitInterval | None
    adjustment_method: AdjustmentMethod | None
    permutation_p: float | None
    replication: dict[str, Any] | None
    tool_call_ids: list[str]

    @model_validator(mode="after")
    def _check_counts_and_adjustment(self) -> Self:
        if self.n_events > self.n_samples:
            raise ValueError(
                f"n_events ({self.n_events}) cannot exceed n_samples ({self.n_samples})"
            )
        if self.adjusted_p_value is not None and self.adjustment_method in (None, "none"):
            raise ValueError("adjusted_p_value requires an adjustment_method other than 'none'")
        return self


class EvidenceReport(BaseModel):
    model_config = ConfigDict(extra="forbid")

    report_id: str
    schema_version: Literal["0.4.0"]
    question_template: QuestionTemplateName
    sample_id: str | None
    cohort: str | None
    cancer_type: str = Field(description="OncoTree code")
    created_at: UtcDatetime
    records: list[VariantRecord]
    outcome_analyses: list[OutcomeAnalysis]
    gene_burden: list[GeneBurden]
    tool_calls: list[ToolCall]

    def referenced_tool_call_ids(self) -> set[str]:
        """All tool-call IDs cited by evidence, checks, impact, selection, outcome analyses
        and gene burden."""
        ids: set[str] = set()
        for record in self.records:
            ids.update(item.tool_call_id for item in record.evidence)
            ids.update(check.tool_call_id for check in record.confounder_checks)
            ids.update(record.impact.tool_call_ids)
            if record.selection.tool_call_id is not None:
                ids.add(record.selection.tool_call_id)
        for analysis in self.outcome_analyses:
            ids.update(analysis.tool_call_ids)
        for burden in self.gene_burden:
            ids.update(burden.tool_call_ids())
        return ids

    @model_validator(mode="after")
    def _check_tool_call_ids(self) -> Self:
        logged = [call.id for call in self.tool_calls]
        duplicates = sorted({i for i in logged if logged.count(i) > 1})
        if duplicates:
            raise ValueError(f"duplicate tool_call ids: {', '.join(duplicates)}")
        missing = sorted(self.referenced_tool_call_ids() - set(logged))
        if missing:
            raise ValueError(f"tool_call_id(s) not found in tool_calls: {', '.join(missing)}")
        return self
