"""Gemini as the model of the summary pipeline (summary-model robustness check, post hoc).

The pipeline is not changed: it builds the same requests as for Claude (frozen v4 prompts,
`prompts.request_params`), and `GeminiCaller` translates each one into a generateContent request
when it is sent (`gemini_params`). Only the API plumbing differs:

- the system prompt goes in `config.system_instruction` and the user text in one user content
  part, both byte for byte as built for Claude;
- the output schema goes in `config.response_schema` with `response_mime_type`
  application/json; `additionalProperties` is removed (the OpenAPI subset: the Batch API ignores
  `response_json_schema` and refuses `additionalProperties`, as found for the Gemini judge);
- `max_tokens` 16,000 becomes `max_output_tokens` 16,000 (thinking counts in both);
- thinking is the model's default (Claude: adaptive thinking with effort medium, or high for
  the verifier; Gemini's thinking level is not set); sampling is the API default for both;
- an answer whose finish reason is not STOP, or that is not a JSON object, is an error, as a
  Claude answer that stops at max_tokens or refuses: no retry.

Requests go through the Gemini request log (`llm/gemini.py`: its own log and optional cost limit).
With `batch=True` all uncached requests of one stage are one Batch API job (50% price). At the
deadline the job is cancelled, what it finished is kept, and only what is left runs on the standard
API, never after the UTC-day stop (the frozen judge's late-batch fallback,
`scoring/gemini_judge.py`). Answers are cached in `cache/llm.sqlite` under the hash of the Gemini
request (never the same key as a Claude request) and logged in `runs/<run_label>/llm_calls.jsonl`
with the Gemini request key and the Claude request key it was translated from.
"""

from __future__ import annotations

import copy
import datetime as dt
import json
import time
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any

from veritum.llm.prices import TokenUsage, cost_usd
from veritum.scoring.gemini_judge import is_transient, openapi_schema, utc_day_stop, utc_now
from veritum.summary.llm import CallLog, LLMRequest, LLMResult, ResponseCache, params_hash

GEMINI_SUMMARY_MODEL = "gemini-4-carbon"
# Prices double at 00:00 UTC on 2026-12-01 (configs/llm_prices.yaml): nothing is sent after the
# UTC-day stop of Nov 30 (17:45 America/Chicago).
GEMINI_HARD_STOP = dt.datetime(2026, 11, 30, 23, 45, tzinfo=dt.UTC)
SETTINGS = {
    "api": "gemini",
    "max_output_tokens": 16000,
    "thinking": "model default",
    "sampling": "API defaults (no temperature/top_p/top_k)",
    "schema_field": "response_schema",
}


def gemini_params(params: dict[str, Any], model: str = GEMINI_SUMMARY_MODEL) -> dict[str, Any]:
    """The generateContent request for one pipeline request (Claude Messages parameters): same
    system prompt, user text and output schema (without `additionalProperties`)."""
    messages = params["messages"]
    if len(messages) != 1 or messages[0].get("role") != "user":
        raise ValueError("a pipeline request has exactly one user message")
    schema = ((params.get("output_config") or {}).get("format") or {}).get("schema")
    if schema is None:
        raise ValueError("a pipeline request has an output schema")
    return {
        "model": model,
        "contents": [{"role": "user", "parts": [{"text": messages[0]["content"]}]}],
        "config": {
            "system_instruction": params["system"],
            "max_output_tokens": int(params["max_tokens"]),
            "response_mime_type": "application/json",
            "response_schema": openapi_schema(schema),
        },
    }


def usage_dict(usage: TokenUsage) -> dict[str, int]:
    return {
        "input_tokens": usage.input_tokens,
        "output_tokens": usage.output_tokens,
        "cache_read_tokens": usage.cache_read_tokens,
    }


def response_entry(response: Any, model: str) -> dict[str, Any]:
    """The parts of a generateContent response the pipeline keeps (as `llm.message_entry`)."""
    from veritum.llm import gemini as G

    return {
        "model": str(G._field(response, "model_version") or model),
        "content": G.response_text(response),
        "usage": usage_dict(G.usage_of(G._field(response, "usage_metadata"))),
        "stop_reason": G.finish_reason(response),
        "message_id": G._field(response, "response_id"),
    }


def parse_entry(
    request: LLMRequest, entry: dict[str, Any], *, cached: bool, batch: bool, cost: float
) -> LLMResult:
    """An LLMResult from a Gemini answer: an error unless it stopped normally with a JSON
    object (the pipeline then treats it as it treats a failed Claude answer)."""
    result = LLMResult(
        request.custom_id,
        request.role,
        None,
        entry.get("model"),
        dict(entry.get("usage") or {}),
        0.0 if cached else cost,
        cached,
        entry.get("stop_reason"),
        None,
        batch,
    )
    reason = str(entry.get("stop_reason") or "")
    if reason not in ("STOP", "FinishReason.STOP"):
        result.error = f"finish_reason {reason or 'missing'}"
        return result
    try:
        data = json.loads(entry.get("content") or "")
    except (json.JSONDecodeError, TypeError) as exc:
        result.error = f"invalid JSON: {exc}"
        return result
    if not isinstance(data, dict):
        result.error = "output is not a JSON object"
        return result
    result.data = data
    return result


@dataclass
class GeminiCaller:
    """The pipeline's Caller for a Gemini model (cache first; one batch job per stage)."""

    client: Any  # GeminiGuardedClient (tests pass a fake)
    cache: ResponseCache
    log: CallLog
    run_label: str
    model: str = GEMINI_SUMMARY_MODEL
    use_cache: bool = True
    batch: bool = True
    deadline: dt.datetime | None = None
    stop_at: dt.datetime | None = None  # default: utc_day_stop(now), never after the hard stop
    poll_seconds: float = 30.0
    retry_waits: tuple[float, ...] = (15.0, 60.0, 180.0)
    parallel: int = 4
    clock: Callable[[], dt.datetime] = utc_now
    sleep: Callable[[float], None] = time.sleep
    progress: Callable[[str], None] = print
    report: list[dict[str, Any]] = field(default_factory=list)  # one entry per batch job
    # Robustness check only: also read answers cached under `sdk_processed_key`
    # (arm 5 of s10b-gemini).
    read_sdk_keys: bool = False

    def _stop(self) -> dt.datetime:
        return min(self.stop_at or utc_day_stop(self.clock()), GEMINI_HARD_STOP)

    def _write(
        self, request: LLMRequest, params: dict[str, Any], result: LLMResult, **extra: Any
    ) -> None:
        self.log.write(
            request,
            result,
            request_key=params_hash(params),
            claude_request_key=request.key,
            model_requested=self.model,
            settings=SETTINGS,
            **extra,
        )

    def _price(self, model: str | None, usage: dict[str, int], *, batch: bool) -> float:
        priced = self.client._billed_model(model, self.model)
        return cost_usd(
            self.client.ledger.prices,
            priced,
            TokenUsage(
                input_tokens=usage.get("input_tokens", 0),
                output_tokens=usage.get("output_tokens", 0),
                cache_read_tokens=usage.get("cache_read_tokens", 0),
            ),
            batch=batch,
        )

    # ------------------------------------------------------------------ standard API

    def _one(self, request: LLMRequest, params: dict[str, Any]) -> LLMResult:
        """One standard request; transient API errors are retried after `retry_waits` seconds,
        never past the stop time."""
        from veritum.llm import gemini as G

        waits = [0.0, *self.retry_waits]
        for attempt, wait in enumerate(waits):
            if wait:
                self.sleep(wait)
            if self.clock() >= self._stop():
                result = LLMResult(
                    request.custom_id, request.role, None, None, error="not sent: past the stop"
                )
                self._write(request, params, result)
                return result
            try:
                # A copy: the SDK edits the schema in place (see `sdk_processed_key`).
                reply = self.client.generate(
                    copy.deepcopy(params), step=f"s10b-{request.role}", case_id=request.case_id
                )
                break
            except Exception as exc:
                result = LLMResult(
                    request.custom_id, request.role, None, None, error=G.describe_error(exc)
                )
                self._write(request, params, result, attempt=attempt + 1)
                if type(exc).__name__ in ("CostLimitExceeded", "OutOfCredit"):
                    raise
                if not is_transient(exc) or attempt == len(waits) - 1:
                    return result
        entry = {
            "model": reply.model_version or self.model,
            "content": reply.text,
            "usage": usage_dict(reply.usage),
            "stop_reason": reply.finish_reason,
            "message_id": reply.response_id,
        }
        self.cache.put(params_hash(params), entry)
        result = parse_entry(request, entry, cached=False, batch=False, cost=reply.cost_usd)
        self._write(request, params, result)
        return result

    def _standard(self, todo: Sequence[tuple[LLMRequest, dict[str, Any]]]) -> list[LLMResult]:
        if not todo:
            return []
        with ThreadPoolExecutor(max_workers=max(1, self.parallel)) as pool:
            return list(pool.map(lambda t: self._one(*t), todo))

    # ------------------------------------------------------------------ batch

    def _batch(self, todo: Sequence[tuple[LLMRequest, dict[str, Any]]]) -> list[LLMResult]:
        from veritum.llm import gemini as G

        info: dict[str, Any] = {"role": todo[0][0].role, "requests": len(todo)}
        self.report.append(info)
        if self.deadline is not None and self.clock() >= self.deadline:
            self.progress("gemini: the batch deadline has passed; using the standard API")
            info.update(batch=None, standard_fallback=len(todo))
            return self._standard(todo)
        name = str(
            self.client.submit_batch(
                [{"custom_id": r.custom_id, "request": copy.deepcopy(p)} for r, p in todo],
                step=f"s10b-{todo[0][0].role}",
                case_ids={r.custom_id: r.case_id for r, _ in todo},
                display_name=self.run_label,
            )
        )
        info.update(batch=name, submitted_at=self.clock().isoformat())
        self.progress(f"gemini batch {name}: {len(todo)} {todo[0][0].role} requests submitted")
        state = self.client.batch_state(name)
        while state not in G.BATCH_DONE:
            if self.deadline is not None and self.clock() >= self.deadline:
                self.progress(f"gemini batch {name}: deadline reached ({state}); cancelling")
                self.client._api().batches.cancel(name=name)
                info["cancelled_at_deadline"] = True
                for _ in range(20):  # wait for the cancellation to settle
                    state = self.client.batch_state(name)
                    if state in G.BATCH_DONE:
                        break
                    self.sleep(min(self.poll_seconds, 5.0))
                break
            self.sleep(self.poll_seconds)
            state = self.client.batch_state(name)
        info.update(state=state, ended_at=self.clock().isoformat())
        results: dict[str, Any] = {}
        if state in G.BATCH_DONE:
            _, results = self.client.collect_batch(name)
        late = bool(info.get("cancelled_at_deadline")) or state not in G.BATCH_DONE
        out: list[LLMResult] = []
        left: list[tuple[LLMRequest, dict[str, Any]]] = []
        for request, params in todo:
            response = results.get(request.custom_id)
            if response is None or isinstance(response, str):
                if late:  # not finished by the deadline: the late-batch fallback
                    left.append((request, params))
                    continue
                result = LLMResult(
                    request.custom_id,
                    request.role,
                    None,
                    None,
                    error=f"batch result {response or 'missing'}",
                    batch=True,
                )
            else:
                entry = response_entry(response, self.model)
                self.cache.put(params_hash(params), entry)
                result = parse_entry(
                    request,
                    entry,
                    cached=False,
                    batch=True,
                    cost=self._price(entry["model"], entry["usage"], batch=True),
                )
            self._write(request, params, result, batch_id=name)
            out.append(result)
        info["standard_fallback"] = len(left)
        if left:
            self.progress(f"gemini batch {name}: {len(left)} left; standard API now")
            out += self._standard(left)
        return out

    # ------------------------------------------------------------------ Caller

    def call_many(self, requests: Sequence[LLMRequest]) -> dict[str, LLMResult]:
        out: dict[str, LLMResult] = {}
        todo: list[tuple[LLMRequest, dict[str, Any]]] = []
        for request in requests:
            params = gemini_params(request.params, self.model)
            entry = self.cache.get(params_hash(params)) if self.use_cache else None
            if entry is None and self.use_cache and self.read_sdk_keys:
                entry = self.cache.get(sdk_processed_key(params))
            if entry is None:
                todo.append((request, params))
                continue
            result = parse_entry(request, entry, cached=True, batch=False, cost=0.0)
            self._write(request, params, result)
            out[request.custom_id] = result
        if todo:
            if self.clock() >= self._stop():
                raise RuntimeError(f"past the Gemini stop time {self._stop().isoformat()}")
            done = self._batch(todo) if self.batch else self._standard(todo)
            out.update({r.custom_id: r for r in done})
        return out


def sdk_processed_key(params: dict[str, Any]) -> str:
    """The key under which the first Gemini summary caller cached an answer. The google-genai SDK
    (3.6.1, `_transformers.t_schema`) adds `property_ordering` to `response_schema` in place
    when a request is sent, and that caller hashed the request after sending it, so arm 5 of
    s10b-gemini (2026-11-28) is cached and logged under the hash of the processed request. The
    caller now hands the client a copy and hashes the request as built; this key lets arm 3
    read arm 5's answers, as in the main test runs. The schema actually sent was the processed one
    both times."""
    from google.genai import _transformers

    processed = copy.deepcopy(params)
    _transformers.t_schema(None, processed["config"]["response_schema"])
    return params_hash(processed)


def check_deadline(deadline: dt.datetime, now: dt.datetime | None = None) -> dt.datetime:
    """Refuse a batch deadline after the UTC-day stop of `now` or after the hard stop (the
    standard fallback must finish on the same day's prices)."""
    now = now or utc_now()
    stop = min(utc_day_stop(now), GEMINI_HARD_STOP)
    if now >= stop:
        raise ValueError(f"past the Gemini stop time {stop.isoformat()}")
    if deadline > stop:
        raise ValueError(f"deadline {deadline.isoformat()} is after the stop {stop.isoformat()}")
    return deadline
