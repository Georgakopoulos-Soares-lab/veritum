"""What the summarizer, the rule checks and the verifier see of a report.

`ReportContext` holds the parts of a `VariantReport` that the summary pipeline reads: the query, the
cancer type, the lines by ID, the not-covered sources and the conflicts. The planted-error set
(tests/summary/planted_errors.jsonl) stores a context per item, so it can be rebuilt without the
report files.

The summarizer gets the line table (`line_table`): one JSON object per line with line_id,
section, source, direction, strength, match_level, cancer_type_match, text and, for lines with a
quote, the quote's identifier and sentence. The verifier gets, per sentence, the cited lines with
all their fields (`line_record`).
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from functools import cache
from typing import Any

import yaml

from veritum import paths
from veritum.schemas.report import Conflict, EvidenceLine, VariantReport
from veritum.tools.drugs import JOIN, drug_classes, normalize

# Same-cancer therapy lines that rule 7 is about.
RESISTANCE_DIRECTIONS = ("resistance", "not_indicated")
# Therapies entries that are not drugs (never matched in sentences).
GENERIC_THERAPIES = frozenset(
    {"chemotherapy", "radiation therapy", "radiotherapy", "surgery", "immunotherapy"}
)
SUMMARY_FIELDS = (
    "line_id",
    "section",
    "source",
    "direction",
    "strength",
    "match_level",
    "cancer_type_match",
    "text",
)


@cache
def cancer_type_terms() -> dict[str, list[str]]:
    """OncoTree/TCGA code -> its disease terms (configs/cancer_type_names.yaml)."""
    path = paths.REPO_ROOT / "configs" / "cancer_type_names.yaml"
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    return {str(k): [str(t) for t in v or []] for k, v in (data.get("codes") or {}).items()}


@dataclass(frozen=True)
class QueryInfo:
    gene: str | None
    protein_change: str | None
    cancer_type: str
    variant: str  # chrom:pos:ref:alt (MAF-style, as given)

    def label(self) -> str:
        change = self.protein_change or "(no protein change given)"
        return f"{self.gene or '(no gene given)'} {change} at {self.variant}"


@dataclass
class ReportContext:
    """The parts of a report that the summary pipeline reads."""

    report_id: str
    query: QueryInfo
    lines: dict[str, EvidenceLine]
    not_covered: list[tuple[str, str]] = field(default_factory=list)  # (source, reason)
    conflicts: list[Conflict] = field(default_factory=list)

    @classmethod
    def from_report(cls, report: VariantReport) -> ReportContext:
        q = report.query
        return cls(
            report_id=report.report_id,
            query=QueryInfo(
                gene=q.gene,
                protein_change=q.protein_change,
                cancer_type=report.cancer_type,
                variant=f"{q.chrom}:{q.pos}:{q.ref}:{q.alt}",
            ),
            lines={line.line_id: line for line in report.lines},
            not_covered=[(nc.source, nc.reason) for nc in report.not_covered],
            conflicts=list(report.conflicts),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "report_id": self.report_id,
            "query": self.query.__dict__,
            "lines": [line.model_dump(mode="json") for line in self.lines.values()],
            "not_covered": [list(x) for x in self.not_covered],
            "conflicts": [c.model_dump(mode="json") for c in self.conflicts],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ReportContext:
        lines = [EvidenceLine.model_validate(x) for x in data["lines"]]
        return cls(
            report_id=str(data["report_id"]),
            query=QueryInfo(**data["query"]),
            lines={line.line_id: line for line in lines},
            not_covered=[(str(a), str(b)) for a, b in data.get("not_covered") or []],
            conflicts=[Conflict.model_validate(c) for c in data.get("conflicts") or []],
        )

    # ------------------------------------------------------------------ rule 7

    def resistance_lines(self) -> list[EvidenceLine]:
        """Same-cancer therapy lines with direction resistance or not_indicated."""
        return [
            line
            for line in self.lines.values()
            if line.section == "therapy"
            and line.direction in RESISTANCE_DIRECTIONS
            and line.cancer_type_match == "same"
        ]

    def therapy_drugs(self) -> set[str]:
        """Every normalized drug named on the report's therapy lines (generic entries left out)."""
        out: set[str] = set()
        for line in self.lines.values():
            out |= line_drugs(line)
        return out


def line_drugs(line: EvidenceLine) -> set[str]:
    """Normalized single drugs of a therapy line (a combination gives each of its drugs)."""
    out: set[str] = set()
    for entry in line.therapies or []:
        for drug in entry.split(JOIN):
            name = normalize(drug)
            if name and name not in GENERIC_THERAPIES:
                out.add(name)
    return out


def _name_pattern(name: str) -> re.Pattern[str]:
    words = [re.escape(w) for w in name.split()]
    body = r"[\s-]+".join(words)
    if body.endswith("y"):
        body = body[:-1] + r"(?:y|ies)"
    return re.compile(rf"(?<![\w-]){body}(?:s|es)?(?![\w-])", re.I)


def drugs_named(text: str, candidates: set[str]) -> set[str]:
    """Drugs of `candidates` named in `text`, directly or through a drug class name
    (configs/drug_classes.yaml: "anti-EGFR antibodies" names cetuximab and panitumumab)."""
    found = {d for d in candidates if _name_pattern(d).search(text)}
    for cls in drug_classes().values():
        if _name_pattern(cls.name).search(text) or any(
            _name_pattern(n).search(text) for n in cls.civic_names
        ):
            found |= cls.members & candidates
    return found


# ---------------------------------------------------------------------- rendering


def line_summary_record(line: EvidenceLine) -> dict[str, Any]:
    """A line as the summarizer sees it."""
    out: dict[str, Any] = {k: getattr(line, k) for k in SUMMARY_FIELDS}
    if line.therapies:
        out["therapies"] = line.therapies
    if line.quote is not None:
        out["quote"] = {"identifier": line.quote.identifier, "sentence": line.quote.sentence}
    return {k: v for k, v in out.items() if v is not None}


def line_record(line: EvidenceLine) -> dict[str, Any]:
    """A line with all its fields (the verifier's view)."""
    return line.model_dump(mode="json", exclude_none=True)


def line_table(ctx: ReportContext) -> str:
    """One JSON object per line, in report order."""
    return "\n".join(
        json.dumps(line_summary_record(line), ensure_ascii=False) for line in ctx.lines.values()
    )


def query_block(ctx: ReportContext) -> str:
    q = ctx.query
    terms = cancer_type_terms().get(q.cancer_type)
    named = f" ({', '.join(terms)})" if terms else ""
    return (
        f"Gene: {q.gene or '(not given)'}\n"
        f"Protein change: {q.protein_change or '(not given)'}\n"
        f"Variant (GRCh38, MAF-style alleles): {q.variant}\n"
        f"Tumor cancer type: {q.cancer_type}{named}"
    )


def not_covered_block(ctx: ReportContext) -> str:
    if not ctx.not_covered:
        return "(none)"
    return "\n".join(f"- {source}: {reason}" for source, reason in ctx.not_covered)


def conflicts_block(ctx: ReportContext) -> str:
    if not ctx.conflicts:
        return "(none)"
    return "\n".join(
        f"- {c.kind} conflict between {', '.join(c.line_ids)}: {c.description}"
        for c in ctx.conflicts
    )


def report_input(ctx: ReportContext) -> str:
    """The summarizer's whole input about one report: query, lines, not covered, conflicts."""
    return (
        f"<query>\n{query_block(ctx)}\n</query>\n\n"
        f"<evidence_lines>\n{line_table(ctx)}\n</evidence_lines>\n\n"
        f"<not_covered>\n{not_covered_block(ctx)}\n</not_covered>\n\n"
        f"<conflicts>\n{conflicts_block(ctx)}\n</conflicts>"
    )
