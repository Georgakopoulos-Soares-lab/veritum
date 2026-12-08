"""Gemini as the citation-support judge: the primary judge; Claude Opus 5.5 is second.

Same prompt and output format as the Opus judge (`judge.JUDGE_SYSTEM`, `JUDGE_USER`,
`JUDGE_SCHEMA`, `judge_prompt_sha256`), sent through the Gemini request log
(`llm/gemini.py`, its own log and optional cost limit). Temperature 0, structured JSON output, the
model's default thinking. Every call is one JSON line in `runs/<run_label>/llm_calls.jsonl` with the
model ID as returned, the sampling settings and the prompt sha256; answers are cached in
`cache/llm.sqlite` by the hash of the whole request (never the key).

Batch with a deadline (`run_batch_with_deadline`): Gemini prices double on 2026-12-01 (UTC run
date, configs/llm_prices.yaml). A batch is submitted and polled; if it has not finished by the
deadline (default 12:00 America/Chicago on the day), the job is cancelled, whatever it finished
is collected, and what is left runs on the standard API, which never sends a request after the
stop time (default 15 minutes before the end of the UTC day) so nothing is priced on the next
day's table.

Chunks: with `batch_size` set, a label's requests go out as several batch jobs of
at most that many requests (about 80 in the main test runs), up to `max_parallel_batches` at a
time. The request log reserves each job's worst case before it is submitted; a job that does not
fit (charged cost + open reservations + its worst case over the per-run cost limit, when one is
set) waits until a running job of this judge
is collected and its reservation released, and is refused (CostLimitExceeded) when nothing of this
judge is running. Each job keeps the deadline rule above.
"""

from __future__ import annotations

import datetime as dt
import json
import threading
import time
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

from veritum import paths
from veritum.llm.prices import TokenUsage, cost_usd
from veritum.scoring.judge import (
    JUDGE_MAX_OUTPUT_TOKENS,
    JUDGE_SCHEMA,
    JUDGE_SYSTEM,
    JudgeRequest,
    JudgeResponse,
    judge_prompt_sha256,
    schema_problem,
)
from veritum.summary.llm import ResponseCache, input_hash, params_hash

GEMINI_JUDGE_MODEL = "gemini-4-carbon"
DEADLINE_TZ = "America/Chicago"
DEADLINE_LOCAL = dt.time(12, 0)
UTC_DAY_MARGIN = dt.timedelta(minutes=15)


def utc_now() -> dt.datetime:
    return dt.datetime.now(dt.UTC)


def deadline_on(day: dt.date, at: dt.time = DEADLINE_LOCAL, tz: str = DEADLINE_TZ) -> dt.datetime:
    """The batch deadline: local time `at` in `tz` on `day`, as an aware UTC datetime."""
    return dt.datetime.combine(day, at, tzinfo=ZoneInfo(tz)).astimezone(dt.UTC)


def utc_day_stop(now: dt.datetime, margin: dt.timedelta = UTC_DAY_MARGIN) -> dt.datetime:
    """Last moment a standard request may be sent: the end of `now`'s UTC day minus `margin`."""
    day = now.astimezone(dt.UTC).date()
    return dt.datetime.combine(day + dt.timedelta(days=1), dt.time(0), tzinfo=dt.UTC) - margin


def parse_deadline(
    text: str, *, tz: str = DEADLINE_TZ, now: dt.datetime | None = None
) -> dt.datetime:
    """`HH:MM` (today in `tz`) or an ISO datetime (naive = `tz`) as an aware UTC datetime."""
    zone = ZoneInfo(tz)
    now = now or utc_now()
    if len(text) <= 5 and ":" in text:
        hh, mm = text.split(":")
        return deadline_on(now.astimezone(zone).date(), dt.time(int(hh), int(mm)), tz)
    value = dt.datetime.fromisoformat(text)
    if value.tzinfo is None:
        value = value.replace(tzinfo=zone)
    return value.astimezone(dt.UTC)


SCHEMA_FIELDS = ("response_json_schema", "response_schema")


def gemini_request(
    user: str,
    model: str,
    max_output_tokens: int,
    temperature: float,
    schema_field: str = "response_json_schema",
) -> dict[str, Any]:
    """One generateContent request: the judge's system prompt, the user text, JSON output with
    the judge schema (as `response_json_schema` or `response_schema`), temperature as given."""
    if schema_field not in SCHEMA_FIELDS:
        raise ValueError(f"schema_field must be one of {SCHEMA_FIELDS}")
    schema = (
        JUDGE_SCHEMA if schema_field == "response_json_schema" else openapi_schema(JUDGE_SCHEMA)
    )
    return {
        "model": model,
        "contents": [{"role": "user", "parts": [{"text": user}]}],
        "config": {
            "system_instruction": JUDGE_SYSTEM,
            "temperature": temperature,
            "max_output_tokens": max_output_tokens,
            "response_mime_type": "application/json",
            schema_field: schema,
        },
    }


def openapi_schema(schema: Any) -> Any:
    """JUDGE_SCHEMA for `response_schema` (the OpenAPI subset): without `additionalProperties`,
    which the Batch API refuses there (the SDK sends it as `additional_properties`). Answers
    are checked against the full schema by `schema_problem` either way."""
    if isinstance(schema, dict):
        return {k: openapi_schema(v) for k, v in schema.items() if k != "additionalProperties"}
    if isinstance(schema, list):
        return [openapi_schema(v) for v in schema]
    return schema


TRANSIENT_CODES = frozenset({429, 500, 502, 503, 504})


def is_transient(exc: BaseException) -> bool:
    """An API error worth retrying: rate limited, overloaded or a server error."""
    code = getattr(exc, "code", None) or getattr(exc, "status_code", None)
    return isinstance(code, int) and code in TRANSIENT_CODES


def usage_dict(usage: TokenUsage) -> dict[str, int]:
    return {
        "input_tokens": usage.input_tokens,
        "output_tokens": usage.output_tokens,
        "cache_read_tokens": usage.cache_read_tokens,
    }


def parse_entry(
    custom_id: str, entry: dict[str, Any], *, cached: bool, batch: bool, cost: float
) -> JudgeResponse:
    """A JudgeResponse from a cached or fresh entry ({model, content, usage, stop_reason})."""
    res = JudgeResponse(
        custom_id,
        None,
        entry.get("model"),
        dict(entry.get("usage") or {}),
        cost,
        cached,
        batch,
    )
    reason = str(entry.get("stop_reason") or "")
    if reason and reason not in ("STOP", "FinishReason.STOP"):
        res.error = f"finish_reason {reason}"
        return res
    try:
        data = json.loads(entry.get("content") or "")
    except (json.JSONDecodeError, TypeError) as exc:
        res.error = f"invalid JSON: {exc}"
        return res
    problem = schema_problem(data)
    if problem is not None:
        res.error = f"output does not match the judge schema: {problem}"
        return res
    res.data = data
    return res


@dataclass
class GeminiCallLog:
    """runs/<run_label>/llm_calls.jsonl (one row per call; never the key or the prompt text)."""

    path: Path | None
    _lock: threading.Lock = field(default_factory=threading.Lock)

    def write(
        self, request: JudgeRequest, params: dict[str, Any], res: JudgeResponse, **extra: Any
    ) -> None:
        if self.path is None:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        config = params.get("config") or {}
        row = {
            "at": utc_now().isoformat(),
            "case_id": request.case_id,
            "custom_id": request.custom_id,
            "role": "judge",
            "request_key": params_hash(params),
            "model_requested": params["model"],
            "model": res.model,
            "temperature": config.get("temperature"),
            "max_output_tokens": config.get("max_output_tokens"),
            "thinking": "model default",
            "prompt_sha256": judge_prompt_sha256(),
            "input_sha256": input_hash(request.user),
            "usage": res.usage,
            "cost_usd": round(res.cost_usd, 6),
            "cached": res.cached,
            "batch": res.batch,
            "error": res.error,
            **extra,
        }
        with self._lock, self.path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(row) + "\n")


def gemini_client(run_label: str, max_usd: float | None = None) -> Any:
    """A GeminiGuardedClient for `run_label`; `max_usd` sets an optional per-run cost limit."""
    from veritum.llm import gemini as G

    config = G.cost_config(max_usd)
    return G.GeminiGuardedClient(run_id=run_label, ledger=G.default_ledger(config=config))


@dataclass
class GeminiJudge:
    """Gemini (default gemini-4-carbon) as the judge, through the Gemini request log.

    `batch=True` submits one Batch API job and, with `deadline` set, falls back to the standard
    API for what is left at the deadline (`run_batch_with_deadline`)."""

    run_label: str
    model: str = GEMINI_JUDGE_MODEL
    name: str = "gemini"
    max_output_tokens: int = JUDGE_MAX_OUTPUT_TOKENS
    temperature: float = 0.0
    schema_field: str = "response_schema"  # the Batch API ignores response_json_schema
    batch: bool = False
    cache: bool = True
    max_usd: float | None = None
    deadline: dt.datetime | None = None
    stop_at: dt.datetime | None = None  # default: utc_day_stop(now)
    parallel: int = 4
    batch_size: int | None = None  # split a label into jobs of at most this many requests
    max_parallel_batches: int = 1  # jobs of this judge running at once (room permitting)
    poll_seconds: float = 30.0
    retry_waits: tuple[float, ...] = (15.0, 60.0, 180.0)
    client: Any = None
    response_cache: ResponseCache | None = None
    clock: Callable[[], dt.datetime] = utc_now
    sleep: Callable[[float], None] = time.sleep
    progress: Callable[[str], None] = print
    report: dict[str, Any] = field(default_factory=dict)
    _lock: threading.Lock = field(default_factory=threading.Lock, init=False, repr=False)
    _running: int = field(default=0, init=False, repr=False)

    def params(self, user: str) -> dict[str, Any]:
        return gemini_request(
            user, self.model, self.max_output_tokens, self.temperature, self.schema_field
        )

    def _client(self) -> Any:
        if self.client is None:
            self.client = gemini_client(self.run_label, self.max_usd)
        return self.client

    def _cache(self) -> ResponseCache:
        if self.response_cache is None:
            self.response_cache = ResponseCache()
        return self.response_cache

    def _log(self) -> GeminiCallLog:
        return GeminiCallLog(paths.runs_dir() / self.run_label / "llm_calls.jsonl")

    def _price(self, model: str | None, usage: dict[str, int], *, batch: bool) -> float:
        client = self._client()
        priced = client._billed_model(model, self.model)
        return cost_usd(
            client.ledger.prices,
            priced,
            TokenUsage(
                input_tokens=usage.get("input_tokens", 0),
                output_tokens=usage.get("output_tokens", 0),
                cache_read_tokens=usage.get("cache_read_tokens", 0),
            ),
            batch=batch,
        )

    # ------------------------------------------------------------------ one standard request

    def _one(
        self,
        request: JudgeRequest,
        log: GeminiCallLog,
        retry_invalid: bool = True,
        is_retry: bool = False,
    ) -> JudgeResponse:
        """One standard request. An answer that is cut off or off-schema is sent once more
        when `retry_invalid` (the second answer stands, failed or not). `is_retry`
        marks the request itself as the retry of an invalid batch answer (logged)."""
        res = self._send(request, log, retry=is_retry)
        if retry_invalid and res.error is not None and res.model is not None:
            self.report["standard_retries"] = self.report.get("standard_retries", 0) + 1
            res = self._send(request, log, retry=True)
            res.retried = True
        return res

    def _send(
        self, request: JudgeRequest, log: GeminiCallLog, retry: bool = False
    ) -> JudgeResponse:
        """One standard request; a transient API error (429, 500, 502, 503, 504) is retried
        after `retry_waits` seconds (each attempt is its own request-log row; a failed one is not
        charged), never past the UTC-day stop. A cut-off or off-schema answer comes back with
        `error` set and `model` set (an API error leaves `model` None)."""
        from veritum.llm import gemini as G

        params = self.params(request.user)
        stop = self.stop_at or utc_day_stop(self.clock())
        waits = [0.0, *self.retry_waits]
        for attempt, wait in enumerate(waits):
            if wait:
                self.sleep(wait)
            if self.clock() >= stop:
                res = JudgeResponse(
                    request.custom_id, None, None, error="not sent: past the UTC-day stop"
                )
                log.write(request, params, res)
                return res
            try:
                reply = self._client().generate(params, step="s6b-judge", case_id=request.case_id)
                break
            except Exception as exc:
                res = JudgeResponse(request.custom_id, None, None, error=G.describe_error(exc))
                log.write(request, params, res, attempt=attempt + 1)
                if type(exc).__name__ in ("CostLimitExceeded", "OutOfCredit"):
                    raise
                if not is_transient(exc) or attempt == len(waits) - 1:
                    return res
        entry = {
            "model": reply.model_version or self.model,
            "content": reply.text,
            "usage": usage_dict(reply.usage),
            "stop_reason": reply.finish_reason,
            "message_id": reply.response_id,
        }
        res = parse_entry(request.custom_id, entry, cached=False, batch=False, cost=reply.cost_usd)
        if res.error is None:
            self._cache().put(params_hash(params), entry)
        log.write(request, params, res, **({"retry": True} if retry else {}))
        return res

    def _standard(
        self,
        requests: Sequence[JudgeRequest],
        log: GeminiCallLog,
        retry_invalid: bool = True,
        is_retry: bool = False,
    ) -> dict[str, JudgeResponse]:
        if not requests:
            return {}
        with ThreadPoolExecutor(max_workers=max(1, self.parallel)) as pool:
            results = list(pool.map(lambda r: self._one(r, log, retry_invalid, is_retry), requests))
        return {r.custom_id: r for r in results}

    # ------------------------------------------------------------------ batch

    def _submit(self, items: list[dict[str, Any]], requests: Sequence[JudgeRequest]) -> str | None:
        """Submit one job; while chunks of this judge are running, a job the guard refuses
        waits for room (None when the deadline passes while waiting)."""
        from veritum.llm.costs import CostLimitExceeded

        client = self._client()
        while True:
            try:
                name = client.submit_batch(
                    items,
                    step="s6b-judge",
                    case_ids={r.custom_id: r.case_id for r in requests},
                    display_name=self.run_label,
                )
            except CostLimitExceeded:
                with self._lock:
                    running = self._running
                if not running:
                    raise
                if self.deadline is not None and self.clock() >= self.deadline:
                    return None
                self.sleep(self.poll_seconds)
                continue
            with self._lock:
                self._running += 1
            return str(name)

    def _batch(
        self,
        requests: Sequence[JudgeRequest],
        log: GeminiCallLog,
        report: dict[str, Any] | None = None,
    ) -> dict[str, JudgeResponse]:

        report = self.report if report is None else report
        if self.deadline is not None and self.clock() >= self.deadline:
            self.progress("gemini: the batch deadline has passed; using the standard API")
            report.update(batch=None, standard_fallback=len(requests))
            return self._standard(requests, log)
        items = [{"custom_id": r.custom_id, "request": self.params(r.user)} for r in requests]
        submitted = self._submit(items, requests)
        if submitted is None:
            self.progress("gemini: the batch deadline passed while waiting; using the standard API")
            report.update(batch=None, standard_fallback=len(requests))
            return self._standard(requests, log)
        name = submitted
        try:
            return self._finish(name, requests, log, report)
        finally:
            with self._lock:
                self._running -= 1

    def _finish(
        self,
        name: str,
        requests: Sequence[JudgeRequest],
        log: GeminiCallLog,
        report: dict[str, Any],
    ) -> dict[str, JudgeResponse]:
        from veritum.llm import gemini as G

        client = self._client()
        report.update(batch=name, submitted=len(requests), submitted_at=self.clock().isoformat())
        self.progress(f"gemini batch {name}: {len(requests)} requests submitted")
        state = client.batch_state(name)
        while state not in G.BATCH_DONE:
            if self.deadline is not None and self.clock() >= self.deadline:
                self.progress(f"gemini batch {name}: deadline reached ({state}); cancelling")
                client._api().batches.cancel(name=name)
                report["cancelled_at_deadline"] = True
                for _ in range(20):  # wait for the cancellation to settle
                    state = client.batch_state(name)
                    if state in G.BATCH_DONE:
                        break
                    self.sleep(min(self.poll_seconds, 5.0))
                break
            self.sleep(self.poll_seconds)
            state = client.batch_state(name)
        report["batch_state"] = state
        out: dict[str, JudgeResponse] = {}
        if state in G.BATCH_DONE:
            _, results = client.collect_batch(name)
        else:  # cancellation never settled: release nothing here, run the rest standard
            results = {}
        by_id = {r.custom_id: r for r in requests}
        invalid: set[str] = set()
        for cid, response in results.items():
            request = by_id.get(cid)
            if request is None or isinstance(response, str):
                continue
            usage = usage_dict(G.usage_of(G._field(response, "usage_metadata")))
            model = G._field(response, "model_version") or self.model
            entry = {
                "model": str(model),
                "content": G.response_text(response),
                "usage": usage,
                "stop_reason": G.finish_reason(response),
                "message_id": G._field(response, "response_id"),
            }
            res = parse_entry(
                cid,
                entry,
                cached=False,
                batch=True,
                cost=self._price(str(model), usage, batch=True),
            )
            params = self.params(request.user)
            log.write(request, params, res, batch_id=name)
            if res.error is None:
                self._cache().put(params_hash(params), entry)
                out[cid] = res
            else:
                report["batch_invalid"] = report.get("batch_invalid", 0) + 1
                invalid.add(cid)
        left = [r for r in requests if r.custom_id not in out]
        report["batch_done"] = len(out)
        report["standard_fallback"] = len(left)
        if left:
            self.progress(
                f"gemini batch {name}: {len(left)} left; running them on the standard API"
            )
            # The standard request is the one retry of an invalid batch answer; requests the
            # batch did not finish get their own retry there.
            redo = self._standard([r for r in left if r.custom_id in invalid], log, False, True)
            for r in redo.values():
                r.retried = True
            out.update(redo)
            out.update(self._standard([r for r in left if r.custom_id not in invalid], log))
        return out

    def _chunked(
        self, requests: Sequence[JudgeRequest], log: GeminiCallLog
    ) -> dict[str, JudgeResponse]:
        """One job, or (with `batch_size`) jobs of at most `batch_size` requests, up to
        `max_parallel_batches` at once; each job's report is kept in `report["chunks"]`."""
        if not self.batch_size or len(requests) <= self.batch_size:
            return self._batch(requests, log)
        size = self.batch_size
        parts = [list(requests[i : i + size]) for i in range(0, len(requests), size)]
        reports: list[dict[str, Any]] = [{} for _ in parts]
        self.report["chunks"] = reports
        out: dict[str, JudgeResponse] = {}
        with ThreadPoolExecutor(max_workers=max(1, self.max_parallel_batches)) as pool:
            for part in pool.map(
                lambda i: self._batch(parts[i], log, reports[i]), range(len(parts))
            ):
                out.update(part)
        return out

    # ------------------------------------------------------------------ JudgeBackend

    def run(self, requests: Sequence[JudgeRequest]) -> dict[str, JudgeResponse]:
        log = self._log()
        out: dict[str, JudgeResponse] = {}
        todo: list[JudgeRequest] = []
        for request in requests:
            params = self.params(request.user)
            entry = self._cache().get(params_hash(params)) if self.cache else None
            res = (
                parse_entry(request.custom_id, entry, cached=True, batch=False, cost=0.0)
                if entry is not None
                else None
            )
            if res is None or res.error is not None:  # a miss, or an answer that is not valid
                todo.append(request)
                continue
            out[request.custom_id] = res
            log.write(request, params, res)
        # Identical requests (e.g. arm 3 sharing arm 5's summary) are sent once; the copies
        # get the same answer as cache hits (cost 0), as the Opus judge's cache gives them.
        first: dict[str, JudgeRequest] = {}
        copies: list[tuple[JudgeRequest, str]] = []
        for request in todo:
            key = params_hash(self.params(request.user))
            if key in first:
                copies.append((request, first[key].custom_id))
            else:
                first[key] = request
        unique = list(first.values())
        if unique:
            out.update(self._chunked(unique, log) if self.batch else self._standard(unique, log))
        for request, source in copies:
            sent = out[source]
            out[request.custom_id] = JudgeResponse(
                request.custom_id,
                sent.data,
                sent.model,
                dict(sent.usage),
                0.0,
                True,
                False,
                sent.error,
                sent.retried,
                source,
            )
            log.write(request, self.params(request.user), out[request.custom_id], copy_of=source)
        return out


def check_deadline(judge: GeminiJudge) -> dt.datetime:
    """Set `judge.deadline` to 12:00 America/Chicago today when unset, and refuse a deadline
    after the UTC-day stop (the standard fallback could not finish on the same prices)."""
    now = judge.clock()
    if judge.deadline is None:
        judge.deadline = deadline_on(now.astimezone(ZoneInfo(DEADLINE_TZ)).date())
    stop = judge.stop_at or utc_day_stop(now)
    if judge.deadline > stop:
        raise ValueError(
            f"deadline {judge.deadline.isoformat()} is after the UTC-day stop {stop.isoformat()}"
        )
    return judge.deadline


def run_batch_with_deadline(
    judge: GeminiJudge, requests: Sequence[JudgeRequest]
) -> dict[str, JudgeResponse]:
    """Submit a Gemini judge batch, poll, and at the deadline run what is left on the standard
    API (before the end of the UTC day). `judge.deadline` defaults to 12:00 America/Chicago
    today; a deadline after the UTC-day stop is refused."""
    judge.batch = True
    check_deadline(judge)
    return judge.run(requests)
