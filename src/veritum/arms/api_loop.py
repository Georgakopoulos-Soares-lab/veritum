"""The agent loop of arm 2 on the Claude API: `messages` and lockstep `batch` backends.

Adapted from the agent loop of VERITUM's preliminary development for arm 2: a per-case turn cap
(`CaseState.max_turns`, default MAX_TURNS = 25, recorded with each case) instead of the fixed 80;
adaptive thinking and an explicit effort (`output_config.effort`) are sent, where the original sent
the model's defaults; the `messages` backend streams. Everything else is as in the original.

Each turn is one Messages request; tool_use blocks are executed locally through the in-process
MCP server and returned as one user message of tool_result blocks. Every request goes through
`llm/client.py` (request log and optional cost limit). Assistant content is appended unchanged
(thinking blocks included), so the history is append-only.

Prompt caching: breakpoints on the last tool definition, the system prompt, the first user
message (the task and input variants) and the last message (the growing conversation). TTL 5
minutes for `messages` (turns are seconds apart), 1 hour for `batch` (turns are minutes apart).

Lockstep batch: turn k of every unfinished case goes into one Message Batch; when it ends, its
results are charged (`collect_batch`), each case's tools run locally and turn k+1 is submitted.
The state (every case's messages, turns, the pending batch id) is saved after each step in
`runs/<group>/state.json`, so an interrupted run resumes where it stopped (an ended batch's
results stay readable).
"""

from __future__ import annotations

import asyncio
import datetime as dt
import json
import time
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal

from veritum.llm.prices import TokenUsage

Backend = Literal["messages", "batch"]
# Per-turn output cap (the request log reserves each turn's worst case).
MAX_TOKENS = 16000
MAX_TURNS = 25
EFFORT = "medium"


def _now() -> str:
    return dt.datetime.now(dt.UTC).isoformat()


def block_dict(block: Any) -> dict[str, Any]:
    """An SDK content block as the dict the API returned (fields it did not send left out)."""
    if isinstance(block, dict):
        return block
    out: dict[str, Any] = block.to_dict(mode="json")
    return out


def with_cache(block: dict[str, Any], ttl: str) -> dict[str, Any]:
    cc: dict[str, Any] = {"type": "ephemeral"}
    if ttl != "5m":
        cc["ttl"] = ttl
    return {**block, "cache_control": cc}


def request_params(
    model: str,
    system: str,
    tools: Sequence[dict[str, Any]],
    messages: Sequence[dict[str, Any]],
    ttl: str,
    max_tokens: int = MAX_TOKENS,
    effort: str | None = EFFORT,
) -> dict[str, Any]:
    """One turn's request: cache breakpoints on the last tool, the system prompt, the first
    user message and the last message (4, the API's maximum). The stored messages are not
    changed (breakpoints are added to copies)."""
    tools_c = [*tools[:-1], with_cache(dict(tools[-1]), ttl)] if tools else []
    msgs = [dict(m) for m in messages]
    for index in sorted({0, len(msgs) - 1}):
        content = msgs[index]["content"]
        blocks = [{"type": "text", "text": content}] if isinstance(content, str) else content
        msgs[index] = {**msgs[index], "content": [*blocks[:-1], with_cache(dict(blocks[-1]), ttl)]}
    params: dict[str, Any] = {
        "model": model,
        "max_tokens": max_tokens,
        "system": [with_cache({"type": "text", "text": system}, ttl)],
        "tools": tools_c,
        "messages": msgs,
        "thinking": {"type": "adaptive"},
    }
    if effort:
        params["output_config"] = {"effort": effort}
    return params


@dataclass
class Turn:
    index: int
    stop_reason: str | None
    usage: dict[str, int]
    tool_uses: int
    seconds: float | None = None  # request time (messages) or batch turnaround (batch)
    batch_id: str | None = None
    batch_created_at: str | None = None
    batch_ended_at: str | None = None


@dataclass
class CaseState:
    run_id: str
    case_id: str
    model: str
    prompt: str
    messages: list[dict[str, Any]] = field(default_factory=list)
    turns: list[Turn] = field(default_factory=list)
    done: bool = False
    answer: str = ""
    error: str | None = None
    started_at: str = field(default_factory=_now)
    finished_at: str | None = None
    # Multi-agent arm: a member's own system prompt, tool subset and runs directory
    # (None: the group's system prompt, all tools, runs/).
    system: str | None = None
    tools: list[str] | None = None
    runs_dir: str | None = None
    # A member's own output cap (None: MAX_TOKENS). The request log reserves each request's
    # worst case, so members with short answers can get a small cap.
    max_tokens: int | None = None
    max_turns: int = MAX_TURNS  # VERITUM arm 2: the turn cap, recorded with the case

    def __post_init__(self) -> None:
        if not self.messages:
            self.messages = [{"role": "user", "content": self.prompt}]

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> CaseState:
        turns = [Turn(**t) for t in d.pop("turns", [])]
        return cls(**d, turns=turns)


def usage_dict(usage: Any) -> dict[str, int]:
    u = TokenUsage.from_usage(usage)
    return {
        "input_tokens": u.input_tokens,
        "output_tokens": u.output_tokens,
        "cache_write_5m_tokens": u.cache_write_5m_tokens,
        "cache_write_1h_tokens": u.cache_write_1h_tokens,
        "cache_read_tokens": u.cache_read_tokens,
    }


def cache_hit_rate(turns: Sequence[Turn]) -> float | None:
    """Cache reads over all input-side tokens (uncached input + cache writes + reads)."""
    read = sum(t.usage["cache_read_tokens"] for t in turns)
    total = read + sum(
        t.usage["input_tokens"]
        + t.usage["cache_write_5m_tokens"]
        + t.usage["cache_write_1h_tokens"]
        for t in turns
    )
    return None if total == 0 else read / total


ToolRunner = Callable[[str, dict[str, Any]], tuple[str, bool]]


def member_tools(case: CaseState, defs: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """The tool definitions a member may use (its subset, in the server's order)."""
    if case.tools is None:
        return list(defs)
    return [d for d in defs if d["name"] in set(case.tools)]


def guarded(case: CaseState, run_tool: ToolRunner) -> ToolRunner:
    """A tool runner that refuses tools outside the member's subset."""

    def run(name: str, arguments: dict[str, Any]) -> tuple[str, bool]:
        if case.tools is not None and name not in case.tools:
            return f"Error: {name} is not one of your tools", True
        return run_tool(name, arguments)

    return run


def apply_response(state: CaseState, message: Any, run_tool: ToolRunner) -> Turn:
    """Append one assistant message to the case; run its tool_use blocks and append their
    results (one user message); mark the case done when the model ends its turn."""
    content = [block_dict(b) for b in message.content]
    state.messages.append({"role": "assistant", "content": content})
    uses = [b for b in content if b.get("type") == "tool_use"]
    stop = getattr(message, "stop_reason", None)
    turn = Turn(len(state.turns) + 1, stop, usage_dict(message.usage), len(uses))
    if stop == "tool_use" and uses:
        results = []
        for use in uses:
            text, is_error = run_tool(str(use["name"]), dict(use.get("input") or {}))
            block: dict[str, Any] = {
                "type": "tool_result",
                "tool_use_id": use["id"],
                "content": text,
            }
            if is_error:
                block["is_error"] = True
            results.append(block)
        state.messages.append({"role": "user", "content": results})
    else:
        state.done = True
        state.finished_at = _now()
        state.answer = "\n".join(b.get("text", "") for b in content if b.get("type") == "text")
        if stop not in ("end_turn", "stop_sequence"):
            state.error = f"stop_reason {stop}"
    state.turns.append(turn)
    if not state.done and len(state.turns) >= state.max_turns:
        state.done, state.error, state.finished_at = True, f"max_turns {state.max_turns}", _now()
    return turn


# --------------------------------------------------------------------------- MCP tools


class LocalTools:
    """Our MCP server in-process for one run id: tool definitions and calls."""

    def __init__(self, server: Any) -> None:
        self.server = server
        self.loop = asyncio.new_event_loop()

    def _run(self, coro: Any) -> Any:
        return self.loop.run_until_complete(coro)

    def definitions(self) -> list[dict[str, Any]]:
        from mcp import Client

        async def listed() -> list[Any]:
            async with Client(self.server) as client:
                return list((await client.list_tools()).tools)

        return [
            {"name": t.name, "description": t.description or "", "input_schema": t.input_schema}
            for t in self._run(listed())
        ]

    def call(self, name: str, arguments: dict[str, Any]) -> tuple[str, bool]:
        from mcp import Client

        async def called() -> Any:
            async with Client(self.server) as client:
                return await client.call_tool(name, arguments)

        try:
            result = self._run(called())
        except Exception as exc:  # noqa: BLE001 (any failure goes back to the model as an error)
            return f"Error: {type(exc).__name__}: {exc}", True
        if result.is_error or result.structured_content is None:
            text = " ".join(getattr(c, "text", "") for c in result.content)
            return text or "Error", bool(result.is_error)
        return json.dumps(result.structured_content, separators=(",", ":"), default=str), False

    def close(self) -> None:
        self.loop.close()


# --------------------------------------------------------------------------- state


@dataclass
class GroupState:
    group: str
    backend: Backend
    model: str
    system: str
    cases: list[CaseState]
    pending_batch: str | None = None
    pending_submitted_at: str | None = None
    batches: list[dict[str, Any]] = field(default_factory=list)

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(asdict(self), default=str) + "\n", encoding="utf-8")
        tmp.replace(path)

    @classmethod
    def load(cls, path: Path) -> GroupState:
        d = json.loads(path.read_text(encoding="utf-8"))
        cases = [CaseState.from_dict(c) for c in d.pop("cases")]
        return cls(**d, cases=cases)


def run_messages(
    group: GroupState,
    path: Path,
    client: Any,
    tools_for: Callable[[CaseState], LocalTools],
    step: str,
    stream: bool = True,
) -> None:
    """The `messages` backend: each case to the end, one request per turn."""
    for case in group.cases:
        if case.done:
            continue
        local = tools_for(case)
        defs = member_tools(case, local.definitions())
        try:
            while not case.done:
                params = request_params(
                    case.model,
                    case.system or group.system,
                    defs,
                    case.messages,
                    "5m",
                    case.max_tokens or MAX_TOKENS,
                )
                t0 = time.monotonic()
                try:
                    message = client.create_message(
                        params, step=step, case_id=case.case_id, stream=stream
                    )
                except Exception as exc:
                    case.done, case.error = True, f"{type(exc).__name__}: {str(exc)[:300]}"
                    case.finished_at = _now()
                    group.save(path)
                    raise
                turn = apply_response(case, message, guarded(case, local.call))
                turn.seconds = round(time.monotonic() - t0, 2)
                group.save(path)
        finally:
            local.close()


def run_batch_lockstep(
    group: GroupState,
    path: Path,
    client: Any,
    tools_for: Callable[[CaseState], LocalTools],
    step: str,
    poll_s: float = 20.0,
    sleep: Callable[[float], None] = time.sleep,
    log: Callable[[str], None] = print,
) -> None:
    """The lockstep `batch` backend; resumable from the saved state."""
    tools: dict[str, LocalTools] = {}
    defs: dict[str, list[dict[str, Any]]] = {}

    def local(case: CaseState) -> LocalTools:
        if case.run_id not in tools:
            tools[case.run_id] = tools_for(case)
            defs[case.run_id] = member_tools(case, tools[case.run_id].definitions())
        return tools[case.run_id]

    try:
        while True:
            if group.pending_batch is None:
                active = [c for c in group.cases if not c.done]
                if not active:
                    return
                requests = []
                for case in active:
                    local(case)
                    params = request_params(
                        case.model,
                        case.system or group.system,
                        defs[case.run_id],
                        case.messages,
                        "1h",
                        case.max_tokens or MAX_TOKENS,
                    )
                    requests.append({"custom_id": case.run_id, "params": params})
                case_ids = {c.run_id: c.case_id for c in active}
                group.pending_batch = client.submit_batch(requests, step=step, case_ids=case_ids)
                group.pending_submitted_at = _now()
                group.save(path)
                log(f"submitted {group.pending_batch} ({len(requests)} requests)")
            batch_id = group.pending_batch
            status = client.batch_status(batch_id)
            while str(status.processing_status) != "ended":
                sleep(poll_s)
                status = client.batch_status(batch_id)
            collected = client.collect_batch(batch_id)
            created = getattr(status, "created_at", None)
            ended = getattr(status, "ended_at", None)
            turnaround = (
                (ended - created).total_seconds()
                if isinstance(created, dt.datetime) and isinstance(ended, dt.datetime)
                else None
            )
            results = client.batch_messages(batch_id)
            for case in group.cases:
                if case.done or case.run_id not in results:
                    continue
                if any(t.batch_id == batch_id for t in case.turns):
                    continue  # already applied before an interruption
                result = results[case.run_id]
                if isinstance(result, str):
                    case.done, case.error, case.finished_at = True, f"batch {result}", _now()
                    continue
                turn = apply_response(case, result, guarded(case, local(case).call))
                turn.batch_id = batch_id
                turn.seconds = turnaround
                turn.batch_created_at = None if created is None else str(created)
                turn.batch_ended_at = None if ended is None else str(ended)
                group.save(path)
            group.batches.append(
                {
                    "batch_id": batch_id,
                    "requests": len(results),
                    "turnaround_s": turnaround,
                    "created_at": None if created is None else str(created),
                    "ended_at": None if ended is None else str(ended),
                    "cost_usd": collected.cost_usd,
                }
            )
            log(f"{batch_id}: turnaround {turnaround} s, ${collected.cost_usd:.4f}")
            group.pending_batch = None
            group.save(path)
    finally:
        for t in tools.values():
            t.close()
