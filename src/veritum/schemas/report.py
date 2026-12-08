"""VERITUM variant report, schema v1.1 (docs/report-schema.md).

A report lists every piece of evidence about one tumor variant as a cited line
(`EvidenceLine`), written by code from a logged tool call or from a verified quote. Sources that
had nothing to say are listed apart (`NotCovered`) and never carry a direction: "not covered" is
never evidence that a variant is benign. A short summary follows; every summary sentence cites
at least one line, and a verifier's verdict on each sentence is kept (`SentenceVerdict`).

Validators (all in `VariantReport` unless noted):
- line IDs are unique; every line ID cited by a summary sentence or a conflict exists;
- every line's `tool_call_id` (and every not-covered entry's) is in `tool_calls`, or the line
  has no tool call and carries a quote whose verification is `verified`;
- a `NotCovered` entry carries no direction (rejected on input);
- no driver/passenger label on a variant in any text field written by code or the LLM
  (`evidence_rules.banned_labels`; verbatim quotes are source text and are not checked);
- a `germline` line never has direction `supports_oncogenic` (germline evidence is shown, but
  it is not somatic oncogenicity evidence) (`EvidenceLine`);
- `therapies` is given only on `therapy` lines (`EvidenceLine`).

1.1.0 (2026-11-22): section `population`; the `query` block (the variant, gene and protein
change as given); optional `therapies` on therapy lines.
1.2.0 (2026-11-23): optional `match_level` on lines (set on CIViC and FDA label lines).
"""

from __future__ import annotations

from datetime import date
from typing import Annotated, Any, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

from veritum.evidence_rules import banned_labels
from veritum.schemas.evidence import ToolCall, UtcDatetime, Variant

REPORT_SCHEMA_VERSION: Literal["1.2.0"] = "1.2.0"

LineId = Annotated[str, Field(pattern=r"^L\d{2,}$", examples=["L01"])]
SentenceId = Annotated[str, Field(pattern=r"^S\d{2,}$", examples=["S01"])]
# OncoTree code, e.g. COADREAD, LUAD, SKCM.
OncoTreeCode = Annotated[str, Field(pattern=r"^[A-Z][A-Z0-9_]*$", examples=["COADREAD"])]
# MAF-style allele as given to the collector (`-` for an empty allele).
MafAllele = Annotated[str, Field(pattern=r"^([ACGTN]+|-)$")]
Text = Annotated[str, Field(min_length=1, max_length=600)]

Section = Literal[
    "known",
    "population",
    "predicted",
    "measured",
    "literature",
    "therapy",
    "tumor_context",
    "germline",
]
Direction = Literal[
    "supports_oncogenic",
    "against_oncogenic",
    "neutral",
    "sensitivity",
    "resistance",
    "not_indicated",
    "not_assessed",
]
# Evidence strength from score calibration (calibration/tool.py `score_calibration`).
Strength = Literal["none", "supporting", "moderate", "strong"]
CancerTypeMatch = Literal["same", "other", "any", "not_applicable"]
# verify_citation's verification values (tools/literature/tools.py).
QuoteVerification = Literal["verified", "id_not_found", "quote_not_found", "retracted"]
NotCoveredReason = Literal["not_found", "not_covered", "refused", "error"]
# How a curated record covers the variant: the exact change, its residue, its exon (with the
# change type), its mutation type, or (FDA labels only) the gene at gene level.
MatchLevel = Literal["exact", "codon", "exon", "class", "gene"]


def _check_labels(where: str, text: str) -> None:
    found = banned_labels(text)
    if found:
        raise ValueError(
            f"{where}: driver/passenger label {', '.join(repr(x) for x in found)}; VERITUM "
            "reports evidence, never a driver/passenger label on a variant"
        )


class Quote(BaseModel):
    """An exact sentence from a source record, with where it was found."""

    model_config = ConfigDict(extra="forbid")

    identifier: str = Field(min_length=1, examples=["PMID:12345678"])
    sentence: str = Field(min_length=1)
    field: str = Field(min_length=1, examples=["abstract"])
    start: int = Field(ge=0, description="Character offset of the sentence in the field.")
    end: int = Field(gt=0, description="Offset just after the sentence (exclusive).")
    verification: QuoteVerification

    @model_validator(mode="after")
    def _check_offsets(self) -> Self:
        if self.end <= self.start:
            raise ValueError(f"quote offsets: end ({self.end}) must be after start ({self.start})")
        return self


class EvidenceLine(BaseModel):
    """One piece of evidence, one line of text written by code from a tool output."""

    model_config = ConfigDict(extra="forbid")

    line_id: LineId
    section: Section
    source: str = Field(min_length=1, examples=["CIViC"])
    source_record_id: str = Field(min_length=1, examples=["EID:8075"])
    tool_call_id: str | None = None
    quote: Quote | None = None
    record_date: date = Field(description="Date of the record, or of the source release.")
    direction: Direction
    strength: Strength | None = None
    cancer_type_match: CancerTypeMatch
    text: Text
    therapies: list[Annotated[str, Field(min_length=1)]] | None = Field(
        default=None,
        description="Therapy names of a therapy line (read by the therapy conflict rule).",
    )
    match_level: MatchLevel | None = Field(
        default=None,
        description="How the record covers the variant (CIViC and FDA label lines): exact, "
        "codon, exon, class, or gene (FDA gene-level indications only).",
    )

    @model_validator(mode="after")
    def _check_therapies(self) -> Self:
        if self.therapies is not None and self.section != "therapy":
            raise ValueError(
                f"line {self.line_id}: therapies are given only on therapy lines "
                f"(section is {self.section!r})"
            )
        return self

    @model_validator(mode="after")
    def _check_germline(self) -> Self:
        if self.section == "germline" and self.direction == "supports_oncogenic":
            raise ValueError(
                f"line {self.line_id}: a germline line cannot support oncogenicity (germline "
                "evidence is shown, but it is not somatic oncogenicity evidence)"
            )
        return self


class Query(BaseModel):
    """The variant as given to the collector: MAF-style alleles (as in the lifted mutation
    tables), with the gene and protein change as given (None when not given)."""

    model_config = ConfigDict(extra="forbid")

    chrom: str = Field(pattern=r"^chr([1-9]|1[0-9]|2[0-2]|X|Y|M)$")
    pos: int = Field(ge=1)
    ref: MafAllele
    alt: MafAllele
    gene: str | None = None
    protein_change: str | None = None


class NotCovered(BaseModel):
    """A source that was asked and had nothing to say. Never a direction, never 'benign'."""

    model_config = ConfigDict(extra="forbid")

    source: str = Field(min_length=1)
    tool_call_id: str = Field(min_length=1)
    reason: NotCoveredReason

    @model_validator(mode="before")
    @classmethod
    def _no_direction(cls, data: Any) -> Any:
        if isinstance(data, dict) and "direction" in data:
            raise ValueError(
                f"not-covered entry for {data.get('source')!r} carries a direction: a source "
                "with nothing to say is never evidence for or against"
            )
        return data


class Conflict(BaseModel):
    """Lines that disagree, described by code."""

    model_config = ConfigDict(extra="forbid")

    line_ids: list[LineId] = Field(min_length=2)
    description: Text
    kind: Literal["oncogenicity", "therapy"]


class SummarySentence(BaseModel):
    """One summary sentence; it cites at least one evidence line."""

    model_config = ConfigDict(extra="forbid")

    sentence_id: SentenceId
    text: Text
    cites: list[LineId] = Field(min_length=1)
    kind: Literal["finding", "conflict", "uncertainty"]


class SentenceVerdict(BaseModel):
    """The verifier's check of one summary sentence against its cited lines."""

    model_config = ConfigDict(extra="forbid")

    sentence_id: SentenceId
    verdict: Literal["supported", "unsupported", "contradicted", "not_enough_information"]
    checker_model: str = Field(min_length=1)
    reason: Text
    action: Literal["kept", "revised", "dropped"]


class VariantReport(BaseModel):
    """The evidence report for one variant in one tumor."""

    model_config = ConfigDict(extra="forbid")

    report_id: str = Field(min_length=1)
    schema_version: Literal["1.2.0"] = REPORT_SCHEMA_VERSION
    query: Query = Field(description="The variant, gene and protein change as given.")
    variant: Variant = Field(description="The variant written VCF-style (GRCh38).")
    sample_id: str | None = None
    cancer_type: OncoTreeCode
    as_of: date | None = None
    lines: list[EvidenceLine]
    not_covered: list[NotCovered] = Field(default_factory=list)
    conflicts: list[Conflict] = Field(default_factory=list)
    summary: list[SummarySentence] = Field(default_factory=list)
    verdicts: list[SentenceVerdict] = Field(default_factory=list)
    tool_calls: list[ToolCall]
    models: list[str] = Field(
        default_factory=list, description="Model IDs as returned by the API (empty: no LLM)."
    )
    created_at: UtcDatetime

    @model_validator(mode="after")
    def _check_ids(self) -> Self:
        line_ids = [line.line_id for line in self.lines]
        duplicates = sorted({i for i in line_ids if line_ids.count(i) > 1})
        if duplicates:
            raise ValueError(f"duplicate line IDs: {', '.join(duplicates)}")
        sentence_ids = [s.sentence_id for s in self.summary]
        duplicates = sorted({i for i in sentence_ids if sentence_ids.count(i) > 1})
        if duplicates:
            raise ValueError(f"duplicate sentence IDs: {', '.join(duplicates)}")
        known = set(line_ids)
        for s in self.summary:
            missing = [c for c in s.cites if c not in known]
            if missing:
                raise ValueError(
                    f"sentence {s.sentence_id} cites unknown line IDs: {', '.join(missing)}"
                )
        for k, c in enumerate(self.conflicts, start=1):
            missing = [i for i in c.line_ids if i not in known]
            if missing:
                raise ValueError(f"conflict {k} names unknown line IDs: {', '.join(missing)}")
        return self

    @model_validator(mode="after")
    def _check_tool_calls(self) -> Self:
        call_ids = {c.id for c in self.tool_calls}
        for line in self.lines:
            if line.tool_call_id is None:
                if line.quote is None or line.quote.verification != "verified":
                    raise ValueError(
                        f"line {line.line_id} has no tool_call_id and no verified quote"
                    )
            elif line.tool_call_id not in call_ids:
                raise ValueError(
                    f"line {line.line_id} cites tool call {line.tool_call_id!r}, "
                    "which is not in tool_calls"
                )
        for nc in self.not_covered:
            if nc.tool_call_id not in call_ids:
                raise ValueError(
                    f"not-covered entry for {nc.source!r} cites tool call "
                    f"{nc.tool_call_id!r}, which is not in tool_calls"
                )
        return self

    @model_validator(mode="after")
    def _check_banned_labels(self) -> Self:
        for line in self.lines:
            _check_labels(f"line {line.line_id}", line.text)
        for k, c in enumerate(self.conflicts, start=1):
            _check_labels(f"conflict {k}", c.description)
        for s in self.summary:
            _check_labels(f"sentence {s.sentence_id}", s.text)
        for v in self.verdicts:
            _check_labels(f"verdict on {v.sentence_id}", v.reason)
        return self


def report_json_schema() -> dict[str, Any]:
    """JSON schema of VariantReport, as exported to schemas/variant_report.schema.json."""
    return VariantReport.model_json_schema()
