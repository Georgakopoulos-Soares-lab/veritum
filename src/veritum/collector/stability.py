"""Stability check and coverage table for collector reports.

Two reports of the same input must be identical apart from timestamps and run IDs. Tool call
IDs are made of the run ID and a random suffix, so they are replaced by their order of first
appearance; each tool output's `cache` block (hit or miss, the original call ID and when it
was stored) records how this run got the answer, not the answer, so it is set aside too.
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Iterable, Mapping
from typing import Any

TIMESTAMP = re.compile(r"^\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d(\.\d+)?(Z|[+-]\d\d:\d\d)$")
CALL_ID = re.compile(r"^tc-.+-[0-9a-f]{8}$")
RUN_FIELDS = {"created_at", "started_at", "finished_at"}


def normalized(report: Mapping[str, Any]) -> Any:
    """The report with run-specific values replaced: timestamps, call IDs (by order of first
    appearance) and the outputs' `cache` blocks."""
    ids: dict[str, str] = {}

    def walk(obj: Any, key: str | None = None) -> Any:
        if isinstance(obj, dict):
            return {
                k: ("<cache>" if k == "cache" and key == "outputs" else walk(v, k))
                for k, v in obj.items()
            }
        if isinstance(obj, list):
            return [walk(v) for v in obj]
        if isinstance(obj, str):
            if key in RUN_FIELDS or TIMESTAMP.match(obj):
                return "<timestamp>"
            if CALL_ID.match(obj):
                return ids.setdefault(obj, f"<call{len(ids)}>")
        return obj

    return walk(report)


def differences(a: Any, b: Any, path: str = "") -> list[str]:
    """Paths where two normalized reports differ (empty when identical)."""
    if isinstance(a, dict) and isinstance(b, dict):
        out = []
        for k in sorted(set(a) | set(b)):
            out += differences(a.get(k), b.get(k), f"{path}.{k}")
        return out
    if isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            return [f"{path}: {len(a)} vs {len(b)} items"]
        return [
            d
            for i, (x, y) in enumerate(zip(a, b, strict=True))
            for d in differences(x, y, f"{path}[{i}]")
        ]
    return [] if a == b else [path or "."]


SECTIONS = ("known", "germline", "predicted", "measured", "tumor_context", "literature", "therapy")


def coverage_row(name: str, report: Mapping[str, Any]) -> dict[str, Any]:
    """Lines per section and not-covered entries by reason for one report."""
    lines = Counter(str(line["section"]) for line in report["lines"])
    reasons = Counter(str(n["reason"]) for n in report["not_covered"])
    row: dict[str, Any] = {"variant": name}
    row |= {s: lines.get(s, 0) for s in SECTIONS}
    row["lines"] = len(report["lines"])
    row |= {f"nc_{r}": reasons.get(r, 0) for r in ("not_found", "not_covered", "refused", "error")}
    row["conflicts"] = len(report["conflicts"])
    return row


def not_covered_sources(reports: Iterable[Mapping[str, Any]]) -> Counter[tuple[str, str]]:
    """(source, reason) counts over reports (grouping per-paper literature sources)."""
    out: Counter[tuple[str, str]] = Counter()
    for report in reports:
        for n in report["not_covered"]:
            source = (
                "literature (per paper)"
                if str(n["source"]).startswith("literature ")
                else n["source"]
            )
            out[(str(source), str(n["reason"]))] += 1
    return out
