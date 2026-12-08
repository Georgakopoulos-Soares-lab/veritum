"""Single-shot structured-output LLM calls for arm 1 and the judge (Messages or Message Batches).

Same pattern as the summary pipeline's callers (`summary/llm.py`): every request goes through
`GuardedClient` under a run label, answers are cached in `cache/llm.sqlite` by the hash of the whole
request (`use_cache=False` skips the read for fresh samples and stores the new answer), and every
call is one JSON line in `runs/<run_label>/llm_calls.jsonl`. The summary pipeline's callers are
typed to its roles, so this module holds the general version; it reuses their cache and message
parsing.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import re
import threading
import time
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

from veritum import paths
from veritum.arms.schema import UsageRow
from veritum.llm.prices import TokenUsage, cost_usd, load_prices
from veritum.summary.llm import ResponseCache, input_hash, message_entry, params_hash


def safe_id(text: str) -> str:
    """A Message Batches custom_id (1-64 of [A-Za-z0-9_-]) that stays unique for long text."""
    clean = re.sub(r"[^A-Za-z0-9_-]", "_", text)
    if len(clean) <= 64 and clean == text:
        return clean
    return clean[:51] + "-" + hashlib.sha256(text.encode("utf-8")).hexdigest()[:12]


@dataclass(frozen=True)
class Request:
    custom_id: str
    role: str  # arm1, judge, ...
    params: dict[str, Any]
    prompt_sha256: str
    case_id: str

    @property
    def key(self) -> str:
        return params_hash(self.params)


@dataclass
class Result:
    custom_id: str
    role: str
    data: dict[str, Any] | None
    model: str | None
    usage: dict[str, int] = field(default_factory=dict)
    cost_usd: float = 0.0
    cached: bool = False
    batch: bool = False
    stop_reason: str | None = None
    error: str | None = None

    def usage_row(self) -> UsageRow:
        return UsageRow(
            role=self.role,
            model=self.model,
            cost_usd=round(self.cost_usd, 6),
            cached=self.cached,
            batch=self.batch,
            **{k: int(v) for k, v in self.usage.items()},
        )


class Caller(Protocol):
    def call_many(self, requests: Sequence[Request]) -> dict[str, Result]: ...


def parse(request: Request, entry: dict[str, Any], *, cached: bool, batch: bool) -> Result:
    """A Result from a cached or fresh response entry (`summary.llm.message_entry` shape)."""
    usage = entry.get("usage") or {}
    model = entry.get("model") or str(request.params["model"])
    cost = 0.0
    if not cached:
        try:
            cost = cost_usd(load_prices(), model, TokenUsage(**usage), batch=batch)
        except Exception:  # pragma: no cover - a model missing from the price table
            cost = 0.0
    result = Result(
        request.custom_id,
        request.role,
        None,
        model,
        usage,
        cost,
        cached,
        batch,
        entry.get("stop_reason"),
    )
    if entry.get("stop_reason") in ("refusal", "max_tokens"):
        result.error = f"stop_reason {entry.get('stop_reason')}"
        return result
    try:
        data = json.loads(entry["content"])
    except (json.JSONDecodeError, TypeError) as exc:
        result.error = f"invalid JSON: {exc}"
        return result
    if not isinstance(data, dict):
        result.error = "output is not a JSON object"
        return result
    result.data = data
    return result


class CallLog:
    """runs/<run_label>/llm_calls.jsonl (one row per call; never the key or the prompt text)."""

    def __init__(self, path: Path | None) -> None:
        self.path = path
        self._lock = threading.Lock()

    def write(self, request: Request, result: Result) -> None:
        if self.path is None:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        content = request.params["messages"][0]["content"]
        row = {
            "at": dt.datetime.now(dt.UTC).isoformat(),
            "case_id": request.case_id,
            "custom_id": request.custom_id,
            "role": request.role,
            "request_key": request.key,
            "model_requested": request.params["model"],
            "model": result.model,
            "effort": (request.params.get("output_config") or {}).get("effort"),
            "prompt_sha256": request.prompt_sha256,
            "input_sha256": input_hash(
                content if isinstance(content, str) else json.dumps(content)
            ),
            "usage": result.usage,
            "cost_usd": round(result.cost_usd, 6),
            "cached": result.cached,
            "batch": result.batch,
            "stop_reason": result.stop_reason,
            "error": result.error,
        }
        with self._lock, self.path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(row) + "\n")


def _fatal(exc: BaseException) -> bool:
    return type(exc).__name__ in ("CostLimitExceeded", "OutOfCredit")


@dataclass
class MessagesCaller:
    """One Messages request per Request (up to `parallel` at a time), cache first."""

    client: Any  # GuardedClient (tests pass a fake with create_message)
    cache: ResponseCache
    log: CallLog
    use_cache: bool = True
    parallel: int = 4

    def one(self, request: Request) -> Result:
        entry = self.cache.get(request.key) if self.use_cache else None
        if entry is not None:
            result = parse(request, entry, cached=True, batch=False)
        else:
            try:
                message = self.client.create_message(
                    request.params, step=f"s6-{request.role}", case_id=request.case_id, stream=True
                )
            except Exception as exc:
                result = Result(request.custom_id, request.role, None, None, error=repr(exc)[:300])
                self.log.write(request, result)
                if _fatal(exc):
                    raise
                return result
            entry = message_entry(message)
            self.cache.put(request.key, entry)
            result = parse(request, entry, cached=False, batch=False)
        self.log.write(request, result)
        return result

    def call_many(self, requests: Sequence[Request]) -> dict[str, Result]:
        if not requests:
            return {}
        with ThreadPoolExecutor(max_workers=max(1, self.parallel)) as pool:
            results = list(pool.map(self.one, requests))
        return {r.custom_id: r for r in results}


@dataclass
class BatchCaller:
    """All uncached requests of one call_many in one Message Batch (50% price)."""

    client: Any
    cache: ResponseCache
    log: CallLog
    use_cache: bool = True
    poll_seconds: float = 30.0
    sleep: Callable[[float], None] = time.sleep
    progress: Callable[[str], None] = print

    def call_many(self, requests: Sequence[Request]) -> dict[str, Result]:
        out: dict[str, Result] = {}
        todo: list[Request] = []
        for request in requests:
            entry = self.cache.get(request.key) if self.use_cache else None
            if entry is None:
                todo.append(request)
                continue
            out[request.custom_id] = parse(request, entry, cached=True, batch=False)
            self.log.write(request, out[request.custom_id])
        if not todo:
            return out
        batch_id = self.client.submit_batch(
            [{"custom_id": r.custom_id, "params": r.params} for r in todo],
            step=f"s6-{todo[0].role}",
            case_ids={r.custom_id: r.case_id for r in todo},
        )
        self.progress(f"batch {batch_id}: {len(todo)} requests submitted")
        while str(self.client.batch_status(batch_id).processing_status) != "ended":
            self.sleep(self.poll_seconds)
        self.client.collect_batch(batch_id)
        messages = self.client.batch_messages(batch_id)
        for request in todo:
            message = messages.get(request.custom_id)
            if message is None or isinstance(message, str):
                result = Result(
                    request.custom_id,
                    request.role,
                    None,
                    None,
                    batch=True,
                    error=f"batch result {message or 'missing'}",
                )
            else:
                entry = message_entry(message)
                self.cache.put(request.key, entry)
                result = parse(request, entry, cached=False, batch=True)
            out[request.custom_id] = result
            self.log.write(request, result)
        return out


def guarded_client(run_label: str, max_usd: float | None = None) -> Any:
    """A GuardedClient for `run_label`; `max_usd` sets an optional per-run cost limit."""
    from veritum.llm.client import GuardedClient
    from veritum.llm.costs import Ledger, load_cost_config

    config = load_cost_config(max_usd)
    return GuardedClient(run_id=run_label, ledger=Ledger.default(config=config))


def make_caller(
    run_label: str,
    *,
    cache: bool = True,
    batch: bool = False,
    max_usd: float | None = None,
    client: Any = None,
) -> Caller:
    client = client or guarded_client(run_label, max_usd)
    log = CallLog(paths.runs_dir() / run_label / "llm_calls.jsonl")
    if batch:
        return BatchCaller(client, ResponseCache(), log, use_cache=cache)
    return MessagesCaller(client, ResponseCache(), log, use_cache=cache)
