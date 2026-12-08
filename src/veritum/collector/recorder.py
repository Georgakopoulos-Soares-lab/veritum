"""Runs the collector's tool calls: per-tool time limits, refusals and errors kept as logged
not-covered entries, and every call the report cites.

A tool that answers is logged by `run_tool` as usual. When there is no tool answer to cite (a
time-freeze refusal, an error, a timeout, or a tool that does not apply to this variant), the
collector logs a ToolCall of its own, tool `collector_note`, whose outputs say which tool and
why. Every NotCovered entry cites a logged call, so nothing is dropped silently.
"""

from __future__ import annotations

import datetime as dt
import secrets
import threading
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, TypeVar

from veritum.collector.settings import timeout_s
from veritum.schemas.evidence import ToolCall
from veritum.schemas.report import NotCovered, NotCoveredReason
from veritum.tools.base import ToolContext, ToolRefusedError, ToolResult
from veritum.tools.snapshots import SnapshotError
from veritum.tools.timefreeze import FreezeError

NOTE_TOOL = "collector_note"
NOTE_VERSION = f"{NOTE_TOOL}/1"
T = TypeVar("T")


class CollectorTimeoutError(TimeoutError):
    """A tool did not finish within its configured time limit."""


def with_timeout(fn: Callable[[], T], seconds: float) -> T:
    """Run `fn` in a worker thread; raise CollectorTimeoutError after `seconds`. A call that
    runs over is left to finish in the background (its result is not used)."""
    box: dict[str, Any] = {}

    def run() -> None:
        try:
            box["value"] = fn()
        except BaseException as exc:  # noqa: BLE001 (re-raised in the caller's thread)
            box["error"] = exc

    worker = threading.Thread(target=run, daemon=True)
    worker.start()
    worker.join(seconds)
    if worker.is_alive():
        raise CollectorTimeoutError(f"no answer within {seconds:g} s")
    if "error" in box:
        raise box["error"]
    return box["value"]  # type: ignore[no-any-return]


def note_call(
    ctx: ToolContext, tool: str, inputs: dict[str, Any], status: str, reason: str
) -> ToolCall:
    """Log a collector note (no tool answer to cite) and return it."""
    now = dt.datetime.now(dt.UTC)
    payload = {"tool": tool, "inputs": inputs}
    call = ToolCall(
        id=f"tc-{ctx.run_id}-{secrets.token_hex(4)}",
        tool=NOTE_TOOL,
        tool_version=NOTE_VERSION,
        inputs=payload,
        inputs_hash=ToolCall.hash_inputs(payload),
        outputs={"status": status, "tool": tool, "reason": reason, "evidence": []},
        model_version=None,
        started_at=now,
        finished_at=now,
        as_of=ctx.as_of,
    )
    if ctx.run_log is not None:
        ctx.run_log.parent.mkdir(parents=True, exist_ok=True)
        with ctx.run_log.open("a", encoding="utf-8") as fh:
            fh.write(call.model_dump_json() + "\n")
    return call


@dataclass
class Recorder:
    """The calls and not-covered entries of one report, in the order they were made."""

    ctx: ToolContext
    calls: list[ToolCall] = field(default_factory=list)
    not_covered: list[NotCovered] = field(default_factory=list)
    uncached: list[str] = field(default_factory=list)  # tools that computed (cache miss)

    def add(self, call: ToolCall) -> ToolCall:
        self.calls.append(call)
        if call.tool != NOTE_TOOL and not call.outputs.get("cache", {}).get("hit", False):
            self.uncached.append(call.tool)
        return call

    def skip(self, tool: str, source: str, inputs: dict[str, Any], reason: str) -> None:
        """The tool does not apply to this variant (e.g. no sample given): a logged note and a
        not-covered entry."""
        call = self.add(note_call(self.ctx, tool, inputs, "not_covered", reason))
        self.not_covered.append(
            NotCovered(source=source, tool_call_id=call.id, reason="not_covered")
        )

    def mark(self, source: str, call: ToolCall, reason: NotCoveredReason) -> None:
        self.not_covered.append(NotCovered(source=source, tool_call_id=call.id, reason=reason))

    def run(
        self, tool: str, source: str, inputs: dict[str, Any], fn: Callable[[], ToolResult]
    ) -> ToolResult | None:
        """Run one tool call. Returns its result (also when it found nothing: the caller turns
        that into lines or not-covered entries), or None after a refusal, an error or a
        timeout, which are recorded here as not-covered entries."""
        try:
            result = with_timeout(fn, timeout_s(tool))
        except (ToolRefusedError, FreezeError, SnapshotError) as exc:
            self._failed(tool, source, inputs, "refused", f"refused: {exc}")
            return None
        except CollectorTimeoutError as exc:
            self._failed(tool, source, inputs, "error", f"timeout: {exc}")
            return None
        except Exception as exc:  # noqa: BLE001 (any tool failure becomes a not-covered entry)
            self._failed(tool, source, inputs, "error", f"{type(exc).__name__}: {exc}")
            return None
        self.add(result.call)
        return result

    def _failed(
        self, tool: str, source: str, inputs: dict[str, Any], reason: NotCoveredReason, text: str
    ) -> None:
        call = self.add(note_call(self.ctx, tool, inputs, "not_covered", text[:500]))
        self.not_covered.append(NotCovered(source=source, tool_call_id=call.id, reason=reason))

    def status(self, source: str, result: ToolResult) -> bool:
        """True if the result was found; otherwise record it as not covered (its own status:
        not_found, not_covered; a tool timeout is an error)."""
        status = result.status
        if status == "found":
            return True
        reason: NotCoveredReason = (
            "not_found"
            if status == "not_found"
            else "error"
            if status == "timeout"
            else "not_covered"
        )
        self.mark(source, result.call, reason)
        return False
