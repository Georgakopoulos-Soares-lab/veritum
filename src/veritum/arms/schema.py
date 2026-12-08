"""What an arm run saves: one `ArmResult` per (arm, run, variant).

Arms 3-5 save a `VariantReport` (schema 1.2.0). Arms 1 and 2 have no bundle, so they write the
same shape where they can (`LLMReport`): evidence lines with section, source, record ID, direction
and cancer-type match, plus summary sentences citing those line IDs. Their lines also carry
`citations`: external source IDs for arm 1 (PMID:..., CIViC:EID..., ClinVar:VCV..., FDA:<drug>),
tool call IDs for arm 2. The LLM's output is kept as written: lines and sentences are not
validated against VERITUM's rules (the scorer measures those), only parsed.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from veritum.schemas.evidence import ToolCall
from veritum.schemas.report import Query, VariantReport

ArmNumber = Literal[1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]
ARMS: tuple[ArmNumber, ...] = (1, 2, 3, 4, 5)  # the main arms; arm 6 is exploratory
ARM_NAMES: dict[int, str] = {
    1: "no-tools LLM",
    2: "LLM + database tools",
    3: "bundle + summary, no verifier",
    4: "deterministic list",
    5: "full system",
    6: "multi-agent (exploratory)",
    7: "6+V: arm 6 summary through the summary verifier (post hoc)",
    8: "C+W: arm 4 lines through arm 6's writer (post hoc)",
    9: "selector: agent selects records, collector writes lines, summary with verifier (post hoc)",
    10: "9a: arm 9's first summary, before the verifier (post hoc)",
    11: "multi-agent selector: arm 6's specialists select, collector writes, summary (post hoc)",
    12: "11a: arm 11's first summary, before the verifier (post hoc)",
}
SUMMARY_ARMS = (1, 2, 3, 5, 6, 7, 8, 9, 10, 11, 12)
LLM_ARMS = (1, 2, 6, 7)  # arms whose output is an LLMReport (arm 8: arm 4's report shape)


class ArmLine(BaseModel):
    """An evidence line written by the LLM of arm 1 or 2."""

    model_config = ConfigDict(extra="forbid")

    line_id: str
    section: str
    source: str
    source_record_id: str
    citations: list[str] = Field(default_factory=list)
    direction: str
    cancer_type_match: str
    match_level: str | None = None
    therapies: list[str] = Field(default_factory=list)
    text: str


class ArmSentence(BaseModel):
    """A summary sentence of arm 1 or 2 (cites line IDs of the same output)."""

    model_config = ConfigDict(extra="forbid")

    sentence_id: str
    text: str
    cites: list[str] = Field(default_factory=list)
    kind: str = "finding"


class LLMReport(BaseModel):
    """Arm 1, 2 or 6 output in the report's shape."""

    model_config = ConfigDict(extra="forbid")

    report_id: str
    arm: int
    query: Query
    cancer_type: str
    lines: list[ArmLine] = Field(default_factory=list)
    summary: list[ArmSentence] = Field(default_factory=list)
    tool_calls: list[ToolCall] = Field(default_factory=list)  # arms 2 and 6: every logged call
    models: list[str] = Field(default_factory=list)
    errors: list[str] = Field(default_factory=list)


class UsageRow(BaseModel):
    """One LLM request's usage (from the Messages API or a Message Batch)."""

    model_config = ConfigDict(extra="forbid")

    role: str
    model: str | None = None
    input_tokens: int = 0
    output_tokens: int = 0
    cache_write_5m_tokens: int = 0
    cache_write_1h_tokens: int = 0
    cache_read_tokens: int = 0
    cost_usd: float = 0.0
    cached: bool = False
    batch: bool = False


class ArmResult(BaseModel):
    """One arm run on one variant."""

    model_config = ConfigDict(extra="forbid")

    arm: int
    run: int
    item_id: str
    name: str
    run_label: str | None = None
    status: Literal["ok", "error"] = "ok"
    report: dict[str, Any] | None = None
    usage: list[UsageRow] = Field(default_factory=list)
    seconds: float | None = None
    errors: list[str] = Field(default_factory=list)
    extra: dict[str, Any] = Field(default_factory=dict)

    def variant_report(self) -> VariantReport | None:
        if self.arm not in (3, 4, 5) or self.report is None:
            return None
        return VariantReport.model_validate(self.report)

    def llm_report(self) -> LLMReport | None:
        if self.arm not in LLM_ARMS or self.report is None:
            return None
        return LLMReport.model_validate(self.report)


def result_path(out_dir: Path, arm: int, run: int, name: str) -> Path:
    return out_dir / f"arm{arm}" / f"run{run}" / f"{name}.json"


def save_result(out_dir: Path, result: ArmResult) -> Path:
    path = result_path(out_dir, result.arm, result.run, result.name)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(result.model_dump_json(indent=1) + "\n", encoding="utf-8")
    return path


def load_results(out_dir: Path) -> list[ArmResult]:
    """Every saved ArmResult under `out_dir` (arm*/run*/*.json; batch_summary.json left out),
    sorted by arm, run, name."""
    out = [
        ArmResult.model_validate(json.loads(p.read_text(encoding="utf-8")))
        for p in sorted(out_dir.glob("arm*/run*/*.json"))
        if p.name != "batch_summary.json"
    ]
    return sorted(out, key=lambda r: (r.arm, r.run, r.name))
