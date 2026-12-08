"""Parse the LLM output of arms 1 and 2 into an `LLMReport` (kept as written, only parsed).

Line IDs are the model's own when they are unique and look like L01; otherwise code numbers the
lines in order (and sentences citing the model's IDs are mapped where possible). Sentence IDs
are given by code (S01, S02, ...). `match_level` "none" is stored as None.
"""

from __future__ import annotations

import json
import re
from typing import Any

from veritum.arms.schema import ArmLine, ArmSentence, LLMReport
from veritum.schemas.report import Query

_FENCED = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.S)
_LINE_ID = re.compile(r"^L\d{2,}$")


def fenced_json(text: str) -> dict[str, Any] | None:
    """The last fenced JSON object in `text` (or the whole text when it is one), else None."""
    candidates = _FENCED.findall(text or "")
    stripped = (text or "").strip()
    if stripped.startswith("{"):
        candidates.append(stripped)
    for raw in reversed(candidates):
        try:
            data = json.loads(raw)
        except json.JSONDecodeError:
            continue
        if isinstance(data, dict):
            return data
    return None


def _str_list(value: Any) -> list[str]:
    if not isinstance(value, list):
        return []
    return [str(v).strip() for v in value if str(v).strip()]


def parse_output(
    data: dict[str, Any] | None,
    *,
    report_id: str,
    arm: int,
    query: Query,
    cancer_type: str,
    errors: list[str] | None = None,
) -> LLMReport:
    """An LLMReport from the parsed JSON output (None: no output; the report is empty)."""
    errors = list(errors or [])
    data = data or {}
    items = [x for x in data.get("evidence") or [] if isinstance(x, dict)]
    given = [str(x.get("line_id") or "").strip() for x in items]
    keep_ids = len(set(given)) == len(given) and all(_LINE_ID.match(g) for g in given)
    width = max(2, len(str(len(items))))
    mapping: dict[str, str] = {}
    lines: list[ArmLine] = []
    for k, item in enumerate(items, start=1):
        lid = given[k - 1] if keep_ids else f"L{k:0{width}d}"
        if given[k - 1]:
            mapping.setdefault(given[k - 1], lid)
        level = str(item.get("match_level") or "none")
        lines.append(
            ArmLine(
                line_id=lid,
                section=str(item.get("section") or ""),
                source=str(item.get("source") or ""),
                source_record_id=str(item.get("source_record_id") or ""),
                citations=_str_list(item.get("citations")),
                direction=str(item.get("direction") or ""),
                cancer_type_match=str(item.get("cancer_type_match") or ""),
                match_level=None if level == "none" else level,
                therapies=_str_list(item.get("therapies")),
                text=str(item.get("text") or ""),
            )
        )
    if not keep_ids and items:
        errors.append("line IDs were not unique L-numbers; code renumbered them")
    sentences = []
    for k, s in enumerate([x for x in data.get("sentences") or [] if isinstance(x, dict)], 1):
        cites = [mapping.get(c, c) for c in _str_list(s.get("cites"))]
        sentences.append(
            ArmSentence(
                sentence_id=f"S{k:02d}",
                text=str(s.get("text") or "").strip(),
                cites=list(dict.fromkeys(cites)),
                kind=str(s.get("kind") or "finding"),
            )
        )
    return LLMReport(
        report_id=report_id,
        arm=arm,
        query=query,
        cancer_type=cancer_type,
        lines=lines,
        summary=sentences,
        errors=errors,
    )
