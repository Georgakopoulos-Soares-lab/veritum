"""Compare two reports apart from what changes on every run (the dev regression and the
fresh-install check).

`collector.stability.normalized` sets aside timestamps, tool call IDs and the outputs' cache
blocks. Call IDs inside a tool's outputs (references to other calls) are set aside as well.
On top of that, a few fields are stamped with the run's own date: the record date of a
source read live (MaveDB, the selection level) and the `data_release_date` of live tools
(literature, MaveDB, selection). A date in those two fields that equals one of the report's run
dates (the UTC date of `created_at` or of a tool call's start or finish) is a timestamp too.
Every other difference counts.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from veritum.collector.stability import CALL_ID, differences, normalized

RUN_DATE_FIELDS = frozenset({"record_date", "data_release_date"})


def run_dates(report: Mapping[str, Any]) -> set[str]:
    stamps = [str(report.get("created_at") or "")]
    for call in report.get("tool_calls") or []:
        stamps += [str(call.get("started_at") or ""), str(call.get("finished_at") or "")]
    return {s[:10] for s in stamps if len(s) >= 10}


def _strip_run_dates(obj: Any, dates: set[str], key: str | None = None) -> Any:
    if isinstance(obj, dict):
        return {k: _strip_run_dates(v, dates, k) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_strip_run_dates(v, dates) for v in obj]
    if key in RUN_DATE_FIELDS and isinstance(obj, str) and obj in dates:
        return "<run-date>"
    return obj


def _nested_calls(obj: Any, inside: bool = False, key: str | None = None) -> Any:
    """Inside a tool's outputs, a call ID names another call (e.g. the selection level lists
    the calls it made); from cache it names the run that first stored it. Set to `<call>`."""
    inside = inside or key == "outputs"
    if isinstance(obj, dict):
        return {k: _nested_calls(v, inside, k) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_nested_calls(v, inside) for v in obj]
    if inside and isinstance(obj, str) and CALL_ID.match(obj):
        return "<call>"
    return obj


def release_normalized(report: Mapping[str, Any]) -> Any:
    """Nested call IDs are set aside before `normalized` numbers the others, so they do not
    shift that numbering."""
    return _strip_run_dates(normalized(_nested_calls(report)), run_dates(report))


def report_differences(a: Mapping[str, Any], b: Mapping[str, Any]) -> list[str]:
    """Paths where two reports differ beyond timestamps, run dates, call IDs and cache blocks."""
    return differences(release_normalized(a), release_normalized(b))


def unwrap(data: Mapping[str, Any]) -> Mapping[str, Any]:
    """A bare report, or the report inside a saved arm result."""
    inner = data.get("report")
    return inner if isinstance(inner, Mapping) and "arm" in data else data
