"""Size cap for tool results sent to agents, with paging.

No tool result sent to an agent may exceed `max_tokens` (run config `tool_output_max_tokens`,
default 8,000). Tokens are estimated from the compact JSON text of the result (what an agent
runtime passes to the model, and what the Messages API backend sends) at `CHARS_PER_TOKEN`
characters per token. Above the cap the agent gets a compact summary instead:

- every scalar field as is; strings longer than `MAX_STRING` characters cut;
- each long list (rendered above `LIST_KEEP_CHARS`) cut to its first `SUMMARY_ITEMS` items,
  in a documented order per tool (`ORDERS`; otherwise the tool's own order), each item with its
  nested lists of records replaced by a count, plus the list's length;
- a `paging` block: the number of pages and how to read them with
  `tool_output_page(tool_call_id, page)`.

Pages 1..N hold the full items of the cut lists (and the full value of any other field the
summary shortened), in the same order, each page under the cap; an item too large for one page
is split into text parts. The full output always stays in the ToolCall log; a page is a slice of
it, cited by the original tool_call_id (page views are not new ToolCalls).
"""

from __future__ import annotations

import json
import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from veritum.schemas.evidence import EvidenceItem, ToolCall

DEFAULT_MAX_TOKENS = 8000
# Compact tool-result JSON measured on 38 results of the 5b runs with the count-tokens endpoint
# (Sonnet 5.5, 2026-11-17): 2.07 characters per token overall, 1.65 at the lowest. 1.6 keeps
# the estimate above the true count, so a result under the cap is under it in tokens.
CHARS_PER_TOKEN = 1.6
SUMMARY_ITEMS = 5
LIST_KEEP_CHARS = 2000
MAX_STRING = 400
NESTED_SCALARS = 10
MAX_RECORD_LEVELS = 2  # a cut list's items (level 1) may keep one more level of records
PAGE_OVERHEAD_CHARS = 400
MAX_CATEGORIES = 8  # the page envelope (ids, counts, field names)

# How to cite what a paged result shows, where it is not the result's own id.
CITE_NOTE = {
    "knowledge_batch": "The pages list each lookup with its own tool_call_id: cite the "
    "tool_call_id of each lookup, not this batch's.",
}

_LEVELS = {level: i for i, level in enumerate("ABCDE")}


def _civic_key(item: dict[str, Any]) -> tuple[int, int, int]:
    level = _LEVELS.get(str(item.get("evidence_level") or ""), len(_LEVELS))
    rating = item.get("rating")
    eid = str(item.get("evidence_id") or "")
    return level, -(rating if isinstance(rating, int) else 0), int(eid) if eid.isdigit() else 0


def _mavedb_key(item: dict[str, Any]) -> tuple[int, int]:
    classified = any(c.get("variant_class") for c in item.get("calibrations") or [])
    size = item.get("num_variants")
    return (0 if classified else 1), -(size if isinstance(size, int) else 0)


def _intogen_key(outputs: dict[str, Any]) -> Callable[[dict[str, Any]], tuple[int, float]]:
    types = set((outputs.get("cancer_type") or {}).get("intogen_types") or [])

    def key(item: dict[str, Any]) -> tuple[int, float]:
        q = item.get("qvalue")
        return (0 if item.get("cancer_type") in types else 1), (
            float(q) if isinstance(q, int | float) else math.inf
        )

    return key


@dataclass(frozen=True)
class Order:
    """How a tool's main list is ordered in summaries and pages. `linked` lists (same length,
    same original order, e.g. the evidence items built from the records) follow its order."""

    field: str
    description: str
    key: Callable[[dict[str, Any]], Callable[[dict[str, Any]], Any]]
    linked: tuple[str, ...] = ("evidence",)


ORDERS: dict[str, Order] = {
    "civic_lookup": Order(
        "items",
        "CIViC evidence level A to E, then rating (highest first), then evidence ID",
        lambda outputs: _civic_key,
    ),
    "mavedb_lookup": Order(
        "matches",
        "score sets that place this variant in a calibration class first, then by number of "
        "variants scored (largest first)",
        lambda outputs: _mavedb_key,
    ),
    "intogen_driver": Order(
        "cohorts",
        "cohorts of the queried cancer type first, then by q-value (smallest first)",
        _intogen_key,
        linked=(),
    ),
}
TOOL_ORDER = "as the tool returns it"


def render(value: Any) -> str:
    """A result as the model reads it: compact JSON (an MCP result's structured content
    reaches the model in this form)."""
    return json.dumps(value, separators=(",", ":"), default=str, ensure_ascii=False)


def estimate_tokens(text: str) -> int:
    return math.ceil(len(text) / CHARS_PER_TOKEN)


def max_chars(max_tokens: int) -> int:
    return int(max_tokens * CHARS_PER_TOKEN)


def payload_of(call: ToolCall) -> dict[str, Any]:
    """What an agent gets for a tool call: ids, versions, outputs and the EvidenceItems that cite
    the call. Full literature records (`documents`) stay in the log, and the evidence drafts are
    sent once (as `evidence`, with tool_call_id), not twice."""
    outputs = {k: v for k, v in call.outputs.items() if k not in ("documents", "evidence")}
    evidence = [
        EvidenceItem(**d, tool_call_id=call.id).model_dump(mode="json")
        for d in call.outputs.get("evidence", [])
    ]
    return {
        "tool_call_id": call.id,
        "tool": call.tool,
        "tool_version": call.tool_version,
        "model_version": call.model_version,
        "outputs": outputs,
        "evidence": evidence,
    }


# --------------------------------------------------------------------------- ordering


def ordered(payload: dict[str, Any]) -> dict[str, Any]:
    """The payload with the tool's main list (and its linked lists) in the documented order."""
    order = ORDERS.get(str(payload.get("tool")))
    outputs = payload.get("outputs") or {}
    main = outputs.get(order.field) if order else None
    if order is None or not isinstance(main, list) or not main:
        return payload
    key = order.key(outputs)
    perm = sorted(range(len(main)), key=lambda i: key(main[i]) if isinstance(main[i], dict) else 0)
    new_outputs = {**outputs, order.field: [main[i] for i in perm]}
    out = {**payload, "outputs": new_outputs}
    for name in order.linked:
        linked = payload.get(name)
        if isinstance(linked, list) and len(linked) == len(main):
            out[name] = [linked[i] for i in perm]
    return out


def _order_text(tool: str, path: str) -> str:
    order = ORDERS.get(tool)
    if order and path in (f"outputs.{order.field}", *order.linked):
        return order.description
    return TOOL_ORDER


# --------------------------------------------------------------------------- summary


def _short(value: Any, level: int = 0) -> Any:
    """A compact copy of one value: long strings cut, long lists cut to NESTED_SCALARS entries,
    and lists of records nested more than MAX_RECORD_LEVELS deep replaced by their count
    (e.g. a MaveDB match keeps its calibrations, without each calibration's class table)."""
    if isinstance(value, str):
        return value if len(value) <= MAX_STRING else value[:MAX_STRING] + " …[cut]"
    if isinstance(value, dict):
        return {k: _short(v, level) for k, v in value.items()}
    if isinstance(value, list):
        records = any(isinstance(v, dict | list) for v in value)
        if records and level + 1 > MAX_RECORD_LEVELS:
            return f"[{len(value)} records: see tool_output_page]"
        inner = level + 1 if records else level
        out = [_short(v, inner) for v in value[:NESTED_SCALARS]]
        if len(value) > NESTED_SCALARS:
            out.append(f"… {len(value) - NESTED_SCALARS} more")
        return out
    return value


def value_counts(items: list[Any]) -> dict[str, dict[str, int]]:
    """Counts of each short text field with 2 to MAX_CATEGORIES distinct values across the
    records of a list (e.g. CIViC evidence level, type, direction, significance)."""
    records = [i for i in items if isinstance(i, dict)]
    out: dict[str, dict[str, int]] = {}
    for key in dict.fromkeys(k for r in records for k in r):
        values = [r.get(key) for r in records]
        if not all(isinstance(v, str) and len(v) <= 60 for v in values if v is not None):
            continue
        counts: dict[str, int] = {}
        for v in values:
            label = "null" if v is None else str(v)
            counts[label] = counts.get(label, 0) + 1
        if 2 <= len(counts) <= MAX_CATEGORIES:
            out[key] = dict(sorted(counts.items(), key=lambda kv: (-kv[1], kv[0])))
    return out


@dataclass
class _Plan:
    """The summary and the fields whose full values go to the pages."""

    summary: dict[str, Any]
    paged: list[tuple[str, Any]]  # (path, full value) in page order


def _plan(payload: dict[str, Any], keep: int) -> _Plan:
    tool = str(payload.get("tool"))
    paged: list[tuple[str, Any]] = []
    lists: dict[str, Any] = {}

    def field(path: str, value: Any) -> Any:
        if isinstance(value, list) and len(render(value)) > LIST_KEEP_CHARS:
            paged.append((path, value))
            lists[path] = {
                "count": len(value),
                "shown": min(keep, len(value)),
                "order": _order_text(tool, path),
            }
            counts = value_counts(value)
            if counts:
                lists[path]["value_counts"] = counts
            return [_short(v, 1) for v in value[:keep]]
        short = _short(value)
        if short != value:
            paged.append((path, value))
        return short

    outputs = payload.get("outputs") or {}
    summary_outputs = {k: field(f"outputs.{k}", v) for k, v in outputs.items()}
    summary: dict[str, Any] = {k: v for k, v in payload.items() if k not in ("outputs", "evidence")}
    summary["outputs"] = summary_outputs
    summary["evidence"] = field("evidence", payload.get("evidence", []))
    summary["paging"] = {"lists": lists}
    return _Plan(summary, paged)


# --------------------------------------------------------------------------- pages


def _units(paged: list[tuple[str, Any]], limit: int) -> list[dict[str, Any]]:
    """Page units: one per item of a cut list, one per other shortened field; a unit above
    `limit` characters is split into text parts."""
    units: list[dict[str, Any]] = []
    for path, value in paged:
        pieces = (
            [{"field": path, "index": i, "value": v} for i, v in enumerate(value)]
            if isinstance(value, list)
            else [{"field": path, "value": value}]
        )
        for unit in pieces:
            if len(render({"items": [unit]})) <= limit:
                units.append(unit)
                continue
            text = json.dumps(unit["value"], default=str, ensure_ascii=False)
            step = max(1, limit // 2)  # JSON-escaping in render can double the length
            parts = [text[i : i + step] for i in range(0, len(text), step)]
            for j, part in enumerate(parts):
                head = {k: v for k, v in unit.items() if k != "value"}
                units.append({**head, "part": j + 1, "parts": len(parts), "json_text": part})
    return units


def _pack(units: list[dict[str, Any]], limit: int) -> list[list[dict[str, Any]]]:
    pages: list[list[dict[str, Any]]] = []
    current: list[dict[str, Any]] = []
    size = 0
    for unit in units:
        n = len(render({"items": [unit]})) + 2  # as nested inside a page
        if current and size + n > limit:
            pages.append(current)
            current, size = [], 0
        current.append(unit)
        size += n
    if current:
        pages.append(current)
    return pages


@dataclass(frozen=True)
class Capped:
    """A payload under the cap: `sent` is what the agent gets; `pages` the further pages."""

    sent: dict[str, Any]
    pages: list[list[dict[str, Any]]]
    full_tokens: int
    sent_tokens: int

    @property
    def capped(self) -> bool:
        return bool(self.pages)


def cap_payload(payload: dict[str, Any], max_tokens: int | None) -> Capped:
    """The payload itself when it fits (or no cap is set), else its summary and pages."""
    full = render(payload)
    full_tokens = estimate_tokens(full)
    if max_tokens is None or full_tokens <= max_tokens:
        return Capped(payload, [], full_tokens, full_tokens)
    limit = max_chars(max_tokens)
    base = ordered(payload)
    plan = None
    for keep in (SUMMARY_ITEMS, 3, 1, 0):
        plan = _plan(base, keep)
        if len(render(plan.summary)) + PAGE_OVERHEAD_CHARS <= limit:
            break
    assert plan is not None
    pages = _pack(_units(plan.paged, limit - PAGE_OVERHEAD_CHARS), limit - PAGE_OVERHEAD_CHARS)
    summary = plan.summary
    if len(render(summary)) + PAGE_OVERHEAD_CHARS > limit:
        # Even the scalars do not fit: keep only ids and status; everything is in the pages.
        status = (payload.get("outputs") or {}).get("status")
        summary = {k: payload[k] for k in ("tool_call_id", "tool", "tool_version")}
        summary["outputs"] = {"status": status}
        summary["paging"] = {"lists": {}}
        everything = [(f"outputs.{k}", v) for k, v in (base.get("outputs") or {}).items()]
        everything.append(("evidence", base.get("evidence", [])))
        pages = _pack(_units(everything, limit - PAGE_OVERHEAD_CHARS), limit - PAGE_OVERHEAD_CHARS)
    summary["paging"].update(
        {
            "note": (
                f"Output above the {max_tokens:,}-token cap (about {full_tokens:,} tokens): this "
                "is a summary. The full output is in the run log; read it with "
                f"tool_output_page(tool_call_id, page) for page 1 to {len(pages)}. "
                + CITE_NOTE.get(
                    str(payload.get("tool")),
                    "Cite this tool_call_id for anything read from the pages.",
                )
            ),
            "pages": len(pages),
            "full_tokens_estimate": full_tokens,
        }
    )
    return Capped(summary, pages, full_tokens, estimate_tokens(render(summary)))


def page_payload(capped: Capped, tool_call_id: str, page: int) -> dict[str, Any]:
    """Page `page` (1-based) of a capped payload."""
    if not capped.pages:
        raise ValueError(f"{tool_call_id} was sent in full; it has no further pages")
    if not 1 <= page <= len(capped.pages):
        raise ValueError(f"{tool_call_id} has pages 1 to {len(capped.pages)}, not {page}")
    return {
        "tool_call_id": tool_call_id,
        "page": page,
        "pages": len(capped.pages),
        "items": capped.pages[page - 1],
        "note": "A slice of the logged output of tool_call_id; cite that id.",
    }
