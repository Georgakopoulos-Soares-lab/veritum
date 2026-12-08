"""LLM calls of the summary pipeline: cache, request log, single calls and Message Batches.

Every request goes through `GuardedClient` (llm/client.py), so it is reserved, charged and
listed in the request log under the run label. Responses are cached in `cache/llm.sqlite`
(gitignored) keyed by the sha256 of the request parameters (model, system prompt, output schema,
settings and the full input), so a rerun costs nothing; `use_cache=False` skips the read
(fresh samples for stability runs) and stores the new answer.

Each call is logged as one JSON line in `runs/<run_label>/llm_calls.jsonl`: role, case, request
key, model as returned, settings, prompt sha256, input sha256, usage, cost, whether it came from
the cache, timestamps, stop reason and any error.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import sqlite3
import threading
import time
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Protocol

from veritum import paths
from veritum.llm.prices import TokenUsage, cost_usd, load_prices
from veritum.summary.prompts import Role

CACHE_PATH = paths.REPO_ROOT / "cache" / "llm.sqlite"
_SCHEMA = """
CREATE TABLE IF NOT EXISTS responses (
    key TEXT PRIMARY KEY,
    model TEXT,
    content TEXT NOT NULL,
    usage TEXT NOT NULL,
    stop_reason TEXT,
    message_id TEXT,
    created_at TEXT NOT NULL
);
"""


def params_hash(params: dict[str, Any]) -> str:
    canonical = json.dumps(params, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def input_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class LLMRequest:
    custom_id: str  # unique within one call_many
    role: Role
    params: dict[str, Any]
    prompt_sha256: str
    case_id: str

    @property
    def key(self) -> str:
        return params_hash(self.params)

    @property
    def settings(self) -> dict[str, Any]:
        return {
            "max_tokens": self.params.get("max_tokens"),
            "thinking": self.params.get("thinking"),
            "effort": (self.params.get("output_config") or {}).get("effort"),
            "sampling": "API defaults (no temperature/top_p/top_k)",
        }


@dataclass
class LLMResult:
    custom_id: str
    role: Role
    data: dict[str, Any] | None
    model: str | None
    usage: dict[str, int] = field(default_factory=dict)
    cost_usd: float = 0.0
    cached: bool = False
    stop_reason: str | None = None
    error: str | None = None
    batch: bool = False


class Caller(Protocol):
    def call_many(self, requests: Sequence[LLMRequest]) -> dict[str, LLMResult]: ...


class ResponseCache:
    """sqlite cache of raw responses keyed by request hash."""

    def __init__(self, path: Path = CACHE_PATH) -> None:
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        with self._connect() as con:
            con.executescript(_SCHEMA)

    def _connect(self) -> sqlite3.Connection:
        con = sqlite3.connect(self.path, timeout=60)
        con.row_factory = sqlite3.Row
        return con

    def get(self, key: str) -> dict[str, Any] | None:
        with self._lock, self._connect() as con:
            row = con.execute("SELECT * FROM responses WHERE key = ?", (key,)).fetchone()
        if row is None:
            return None
        return {
            "model": row["model"],
            "content": row["content"],
            "usage": json.loads(row["usage"]),
            "stop_reason": row["stop_reason"],
            "message_id": row["message_id"],
        }

    def put(self, key: str, entry: dict[str, Any]) -> None:
        with self._lock, self._connect() as con:
            con.execute(
                "INSERT OR REPLACE INTO responses VALUES (?, ?, ?, ?, ?, ?, ?)",
                (
                    key,
                    entry.get("model"),
                    entry["content"],
                    json.dumps(entry.get("usage") or {}),
                    entry.get("stop_reason"),
                    entry.get("message_id"),
                    dt.datetime.now(dt.UTC).isoformat(),
                ),
            )


def _usage_dict(usage: Any) -> dict[str, int]:
    u = TokenUsage.from_usage(usage)
    return {
        "input_tokens": u.input_tokens,
        "output_tokens": u.output_tokens,
        "cache_write_5m_tokens": u.cache_write_5m_tokens,
        "cache_write_1h_tokens": u.cache_write_1h_tokens,
        "cache_read_tokens": u.cache_read_tokens,
    }


def message_entry(message: Any) -> dict[str, Any]:
    """The parts of an SDK Message the pipeline keeps (text of the output, model, usage)."""
    texts = [getattr(b, "text", "") for b in message.content if getattr(b, "type", None) == "text"]
    return {
        "model": getattr(message, "model", None),
        "content": "".join(texts),
        "usage": _usage_dict(message.usage),
        "stop_reason": getattr(message, "stop_reason", None),
        "message_id": getattr(message, "id", None),
    }


def parse_entry(
    request: LLMRequest, entry: dict[str, Any], *, cached: bool, batch: bool
) -> LLMResult:
    prices = load_prices()
    usage = entry.get("usage") or {}
    model = entry.get("model") or str(request.params["model"])
    cost = 0.0
    if not cached:
        try:
            cost = cost_usd(prices, model, TokenUsage(**usage), batch=batch)
        except Exception:  # pragma: no cover - unknown model in the price table
            cost = 0.0
    result = LLMResult(
        request.custom_id,
        request.role,
        None,
        model,
        usage,
        cost,
        cached,
        entry.get("stop_reason"),
        None,
        batch,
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
    """runs/<run_label>/llm_calls.jsonl."""

    def __init__(self, path: Path | None) -> None:
        self.path = path
        self._lock = threading.Lock()
        if path is not None:
            path.parent.mkdir(parents=True, exist_ok=True)

    def write(self, request: LLMRequest, result: LLMResult, **extra: Any) -> None:
        """One row; `extra` adds or replaces fields (the Gemini caller). Claude rows are
        unchanged."""
        if self.path is None:
            return
        user = request.params["messages"][0]["content"]
        row = {
            "at": dt.datetime.now(dt.UTC).isoformat(),
            "case_id": request.case_id,
            "custom_id": request.custom_id,
            "role": request.role,
            "request_key": request.key,
            "model_requested": request.params["model"],
            "model": result.model,
            "settings": request.settings,
            "prompt_sha256": request.prompt_sha256,
            "input_sha256": input_hash(user),
            "usage": result.usage,
            "cost_usd": round(result.cost_usd, 6),
            "cached": result.cached,
            "batch": result.batch,
            "stop_reason": result.stop_reason,
            "error": result.error,
        }
        row.update(extra)
        with self._lock, self.path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(row) + "\n")


@dataclass
class MessagesCaller:
    """One Messages request per LLMRequest (up to `parallel` at a time), cache first."""

    client: Any  # GuardedClient (tests pass a fake with create_message)
    cache: ResponseCache
    log: CallLog
    use_cache: bool = True
    parallel: int = 4

    def one(self, request: LLMRequest) -> LLMResult:
        key = request.key
        entry = self.cache.get(key) if self.use_cache else None
        if entry is not None:
            result = parse_entry(request, entry, cached=True, batch=False)
        else:
            try:
                message = self.client.create_message(
                    request.params, step=f"s5-{request.role}", case_id=request.case_id
                )
            except Exception as exc:
                result = LLMResult(
                    request.custom_id, request.role, None, None, error=type(exc).__name__
                )
                self.log.write(request, result)
                if type(exc).__name__ in ("CostLimitExceeded", "OutOfCredit"):
                    raise
                return result
            entry = message_entry(message)
            self.cache.put(key, entry)
            result = parse_entry(request, entry, cached=False, batch=False)
        self.log.write(request, result)
        return result

    def call_many(self, requests: Sequence[LLMRequest]) -> dict[str, LLMResult]:
        if not requests:
            return {}
        with ThreadPoolExecutor(max_workers=max(1, self.parallel)) as pool:
            results = list(pool.map(self.one, requests))
        return {r.custom_id: r for r in results}


@dataclass
class BatchCaller:
    """All uncached requests of one call_many in one Message Batch (50% price)."""

    client: Any  # GuardedClient
    cache: ResponseCache
    log: CallLog
    use_cache: bool = True
    poll_seconds: float = 30.0
    sleep: Callable[[float], None] = time.sleep
    progress: Callable[[str], None] = print

    def call_many(self, requests: Sequence[LLMRequest]) -> dict[str, LLMResult]:
        out: dict[str, LLMResult] = {}
        todo: list[LLMRequest] = []
        for request in requests:
            entry = self.cache.get(request.key) if self.use_cache else None
            if entry is None:
                todo.append(request)
                continue
            out[request.custom_id] = parse_entry(request, entry, cached=True, batch=False)
            self.log.write(request, out[request.custom_id])
        if not todo:
            return out
        batch_id = self.client.submit_batch(
            [{"custom_id": r.custom_id, "params": r.params} for r in todo],
            step=f"s5-{todo[0].role}",
            case_ids={r.custom_id: r.case_id for r in todo},
        )
        self.progress(f"batch {batch_id}: {len(todo)} requests submitted")
        while True:
            status = self.client.batch_status(batch_id)
            if str(status.processing_status) == "ended":
                break
            self.sleep(self.poll_seconds)
        self.client.collect_batch(batch_id)
        messages = self.client.batch_messages(batch_id)
        for request in todo:
            message = messages.get(request.custom_id)
            if message is None or isinstance(message, str):
                result = LLMResult(
                    request.custom_id,
                    request.role,
                    None,
                    None,
                    error=f"batch result {message or 'missing'}",
                    batch=True,
                )
            else:
                entry = message_entry(message)
                self.cache.put(request.key, entry)
                result = parse_entry(request, entry, cached=False, batch=True)
            out[request.custom_id] = result
            self.log.write(request, result)
        return out


def result_dict(result: LLMResult) -> dict[str, Any]:
    return asdict(result)
