"""Stability comparison and coverage table (collector/stability.py)."""

from __future__ import annotations

import copy
from typing import Any

from veritum.collector.stability import (
    coverage_row,
    differences,
    normalized,
    not_covered_sources,
)


def _report(call_id: str, created: str, hit: bool, text: str = "t") -> dict[str, Any]:
    return {
        "created_at": created,
        "lines": [{"line_id": "L01", "section": "known", "tool_call_id": call_id, "text": text}],
        "not_covered": [
            {
                "source": "gnomAD v4.1",
                "tool_call_id": f"{call_id[:-8]}bbbbbbbb",
                "reason": "not_found",
            },
            {"source": "literature PMID:1", "tool_call_id": call_id, "reason": "not_covered"},
        ],
        "conflicts": [],
        "tool_calls": [
            {
                "id": call_id,
                "started_at": created,
                "outputs": {"status": "found", "cache": {"hit": hit}},
            }
        ],
    }


def test_run_specific_values_are_ignored() -> None:
    a = _report("tc-20261122T150000Z-aa11bb-0123abcd", "2026-11-22T15:00:00.1Z", False)
    b = _report("tc-20261122T151000Z-cc22dd-89abcdef", "2026-11-22T15:10:00Z", True)
    assert differences(normalized(a), normalized(b)) == []


def test_real_differences_are_reported() -> None:
    a = _report("tc-r1-0123abcd", "2026-11-22T15:00:00Z", True)
    b = copy.deepcopy(a)
    b["lines"][0]["text"] = "changed"
    assert differences(normalized(a), normalized(b)) == [".lines[0].text"]
    b["lines"].append(b["lines"][0])
    assert differences(normalized(a), normalized(b)) == [".lines: 1 vs 2 items"]


def test_call_ids_are_compared_by_order() -> None:
    a = _report("tc-r1-0123abcd", "2026-11-22T15:00:00Z", True)
    b = copy.deepcopy(a)
    b["lines"][0]["tool_call_id"] = "tc-r1-bbbbbbbb"  # now cites the other call
    assert differences(normalized(a), normalized(b)) != []


def test_coverage() -> None:
    report = _report("tc-r1-0123abcd", "2026-11-22T15:00:00Z", True)
    row = coverage_row("kras", report)
    assert row["known"] == 1 and row["lines"] == 1 and row["nc_not_found"] == 1
    assert row["nc_not_covered"] == 1 and row["conflicts"] == 0
    assert not_covered_sources([report]) == {
        ("gnomAD v4.1", "not_found"): 1,
        ("literature (per paper)", "not_covered"): 1,
    }
