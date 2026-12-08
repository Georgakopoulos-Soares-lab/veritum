"""The only place the repo calls the Gemini API (judge and summary-model robustness check).

A sibling of `client.py` with the same guarantees: every billable request reserves an upper
bound of its cost in a request log before it is sent (optional per-run cost limit), then is
charged its actual cost from `usage_metadata` (or the row is marked failed / released). The
Gemini log is its own file (`runs/costs/gemini.sqlite`) and uses the `gemini` section of
`configs/llm_prices.yaml`, at the prices in effect on the run date.

Paid tier only: the inputs contain AlphaGenome outputs, which may not be used to train models,
and the Gemini API terms exclude prompts and responses of Paid Services from product
improvement. The key is `GEMINI_API_KEY` (environment, else `.env`). The SDK client is always
built with that key passed explicitly, the Gemini Developer API (never Vertex AI, whatever the
environment says), the base URL pinned and the SDK's own retries off (one HTTP request per log
row). The key is never printed, logged or stored.

The API object is only built when a request is actually sent: dry runs never construct it.
"""

from __future__ import annotations

import datetime as dt
import json
import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from veritum.llm.client import BatchCollection, MissingKeyError, _env_value
from veritum.llm.costs import (
    CostConfig,
    CostLimitExceeded,
    Ledger,
    LedgerError,
    OutOfCredit,
    ReservationRequest,
    load_cost_config,
    redact,
    utc_now,
)
from veritum.llm.prices import (
    REPO_ROOT,
    TokenUsage,
    gemini_price_table,
    load_prices,
    upper_bound_usd,
)

KEY_NAME = "GEMINI_API_KEY"
API_BASE_URL = "https://generativelanguage.googleapis.com/"
GEMINI_LEDGER = Path("runs/costs/gemini.sqlite")
LABEL = "Gemini API"
# Batch states after which no result will change (google.genai.types.JobState).
BATCH_DONE = frozenset(
    {
        "JOB_STATE_SUCCEEDED",
        "JOB_STATE_FAILED",
        "JOB_STATE_CANCELLED",
        "JOB_STATE_EXPIRED",
        "JOB_STATE_PARTIALLY_SUCCEEDED",
    }
)
__all__ = [
    "KEY_NAME",
    "CostLimitExceeded",
    "GeminiGuardedClient",
    "GeminiReply",
    "MissingKeyError",
    "OutOfCredit",
    "build_api",
    "default_ledger",
    "load_api_key",
    "usage_of",
]


def load_api_key(env_file: Path = REPO_ROOT / ".env") -> str:
    """GEMINI_API_KEY from the environment, else `.env`. Never printed."""
    value = _env_value(KEY_NAME, env_file)
    if not value:
        raise MissingKeyError(f"{KEY_NAME} is not set (environment or .env)")
    return value


def build_api(env_file: Path = REPO_ROOT / ".env") -> Any:
    """The google-genai client: our key passed explicitly, the Developer API (not Vertex AI),
    the base URL pinned (an environment override must not redirect the key) and no SDK
    retries."""
    from google import genai
    from google.genai import types

    return genai.Client(
        api_key=load_api_key(env_file),
        vertexai=False,
        http_options=types.HttpOptions(
            base_url=API_BASE_URL, retry_options=types.HttpRetryOptions(attempts=1)
        ),
    )


def cost_config(max_usd: float | None = None) -> CostConfig:
    """Cost settings for a Gemini run: its own log file, the same optional per-run limit."""
    return load_cost_config(max_usd, ledger_path=GEMINI_LEDGER)


def default_ledger(on: dt.date | None = None, **kwargs: Any) -> Ledger:
    """The Gemini request log: its own file, Gemini prices in effect on `on` (default: today,
    UTC)."""
    config = kwargs.pop("config", None) or cost_config()
    prices = kwargs.pop("prices", None) or gemini_price_table(load_prices(), on or utc_now().date())
    path = kwargs.pop("path", None) or config.resolved_ledger_path()
    return Ledger(path=path, prices=prices, config=config, label=LABEL, **kwargs)


def _field(obj: Any, key: str) -> Any:
    if isinstance(obj, dict):
        return obj.get(key)
    return getattr(obj, key, None)


def usage_of(meta: Any) -> TokenUsage:
    """Billed tokens from a response's `usage_metadata` (SDK object or dict): prompt tokens
    not served from the cache (plus tool-use prompt tokens) as input, cached tokens as cache
    reads, and candidates + thoughts as output (thinking is billed as output)."""
    if meta is None:
        raise ValueError("the response has no usage_metadata: its cost is unknown")
    prompt = int(_field(meta, "prompt_token_count") or 0)
    cached = int(_field(meta, "cached_content_token_count") or 0)
    tool = int(_field(meta, "tool_use_prompt_token_count") or 0)
    output = int(_field(meta, "candidates_token_count") or 0)
    thoughts = int(_field(meta, "thoughts_token_count") or 0)
    return TokenUsage(
        input_tokens=max(prompt - cached, 0) + tool,
        output_tokens=output + thoughts,
        cache_read_tokens=cached,
    )


def is_out_of_credit(exc: BaseException) -> bool:
    """HTTP 402: a prepaid billing account's balance is used up (all keys stop)."""
    return getattr(exc, "code", None) == 402 or getattr(exc, "status_code", None) == 402


def describe_error(exc: BaseException) -> str:
    """Error type, HTTP code and status only (no message body, which could echo a request)."""
    parts = [type(exc).__name__]
    for name in ("code", "status"):
        value = getattr(exc, name, None)
        if value is not None and not callable(value):
            parts.append(str(value))
    return redact(" ".join(parts))


def request_text(request: dict[str, Any]) -> str:
    """The text of a request (system instruction and contents), for size bounds."""
    config = request.get("config") or {}
    return json.dumps(
        {"system": config.get("system_instruction"), "contents": request.get("contents")},
        ensure_ascii=False,
    )


def bytes_bound(request: dict[str, Any]) -> int:
    """Fallback input-token bound when counting fails: the request text's size in bytes."""
    return len(request_text(request).encode("utf-8"))


def response_text(response: Any) -> str:
    """The answer's text: the first candidate's parts that are not thoughts."""
    candidates = _field(response, "candidates") or []
    if not candidates:
        return ""
    content = _field(candidates[0], "content")
    parts = _field(content, "parts") or [] if content is not None else []
    return "".join(str(_field(p, "text") or "") for p in parts if not _field(p, "thought"))


def finish_reason(response: Any) -> str | None:
    candidates = _field(response, "candidates") or []
    if not candidates:
        return None
    reason = _field(candidates[0], "finish_reason")
    if reason is None:
        return None
    return str(getattr(reason, "value", reason))


@dataclass(frozen=True)
class GeminiReply:
    """One charged response."""

    response: Any
    text: str
    usage: TokenUsage
    cost_usd: float
    model_version: str | None
    response_id: str | None
    finish_reason: str | None
    ledger_uid: str


@dataclass
class GeminiGuardedClient:
    """Gemini API client that reserves, sends and charges through the Gemini ledger.

    `api` is a `google.genai.Client` (tests pass a fake with the same methods); it is built on
    first use, never by a dry run. Requests are plain dicts: {"model", "contents", "config"}
    (`config` a GenerateContentConfig dict), exactly what `models.generate_content` receives.
    """

    run_id: str
    ledger: Ledger = field(default_factory=default_ledger)
    api: Any = None
    runs_dir: Path = REPO_ROOT / "runs"
    stopped: bool = False

    def _api(self) -> Any:
        if self.api is None:
            self.api = build_api()
        return self.api

    # ------------------------------------------------------------------ helpers

    def _guard_stopped(self) -> None:
        if self.stopped:
            raise OutOfCredit(f"run {self.run_id} already stopped: the Gemini balance is used up")

    def _stop_out_of_credit(self, exc: BaseException) -> OutOfCredit:
        self.stopped = True
        message = (
            f"The Gemini API says the billing account's balance is used up "
            f"({describe_error(exc)}). Run {self.run_id} stopped cleanly; the failed request "
            "was not charged. It can be resumed once the balance is topped up."
        )
        status_path = self.runs_dir / self.run_id / "run_status.json"
        status_path.parent.mkdir(parents=True, exist_ok=True)
        status_path.write_text(
            json.dumps(
                {
                    "run_id": self.run_id,
                    "status": "stopped",
                    "reason": "out_of_credit",
                    "resumable": True,
                    "at": dt.datetime.now(dt.UTC).isoformat(),
                    "message": message,
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        return OutOfCredit(message)

    def _failed(self, uids: Sequence[str], exc: BaseException) -> BaseException:
        for uid in uids:
            self.ledger.fail(uid, describe_error(exc))
        if is_out_of_credit(exc):
            return self._stop_out_of_credit(exc)
        return exc

    @staticmethod
    def _check_request(request: dict[str, Any]) -> int:
        config = request.get("config") or {}
        if "model" not in request or "contents" not in request:
            raise ValueError("a request needs model and contents")
        max_out = config.get("max_output_tokens")
        if not isinstance(max_out, int) or max_out <= 0:
            raise ValueError("a request needs config.max_output_tokens (the cost bound)")
        for name in ("tools", "cached_content", "service_tier"):
            if config.get(name) is not None:
                raise ValueError(f"config.{name} is not supported: the ledger cannot price it")
        return max_out

    def _billed_model(self, returned: str | None, requested: str) -> str:
        """The model to price a response at: the returned id when the table lists it (or an
        alias), else the requested one (the returned id is still logged)."""
        if returned:
            try:
                return self.ledger.prices.lookup(returned)[0]
            except ValueError:
                pass
        return requested

    def count_tokens(self, request: dict[str, Any]) -> int:
        """Input tokens of a request (system instruction counted as a leading content)."""
        self._guard_stopped()
        config = request.get("config") or {}
        contents = list(request["contents"])
        system = config.get("system_instruction")
        if system:
            contents = [{"role": "user", "parts": [{"text": str(system)}]}, *contents]
        result = self._api().models.count_tokens(model=request["model"], contents=contents)
        return int(result.total_tokens)

    def input_bound(self, request: dict[str, Any], input_tokens: int | None = None) -> int:
        """Padded input-token count used for the reservation."""
        if input_tokens is None:
            try:
                input_tokens = self.count_tokens(request)
            except OutOfCredit:
                raise
            except Exception as exc:  # noqa: BLE001 - any API/network error: bytes bound
                if is_out_of_credit(exc):
                    raise self._stop_out_of_credit(exc) from None
                input_tokens = bytes_bound(request)
        config = self.ledger.config
        return math.ceil(input_tokens * (1 + config.count_margin)) + config.count_pad_tokens

    def reservation_usd(
        self,
        request: dict[str, Any],
        *,
        batch: bool = False,
        input_tokens: int | None = None,
    ) -> float:
        max_out = self._check_request(request)
        return upper_bound_usd(
            self.ledger.prices,
            str(request["model"]),
            self.input_bound(request, input_tokens),
            max_out,
            batch=batch,
        )

    def _reply(self, response: Any, requested: str, uid: str) -> GeminiReply:
        usage = usage_of(_field(response, "usage_metadata"))
        returned = _field(response, "model_version")
        response_id = _field(response, "response_id")
        cost = self.ledger.charge(
            uid,
            usage,
            model=self._billed_model(returned, requested),
            message_id=response_id,
        )
        return GeminiReply(
            response=response,
            text=response_text(response),
            usage=usage,
            cost_usd=cost,
            model_version=str(returned) if returned else None,
            response_id=str(response_id) if response_id else None,
            finish_reason=finish_reason(response),
            ledger_uid=uid,
        )

    # ------------------------------------------------------------------ one request

    def generate(
        self,
        request: dict[str, Any],
        *,
        step: str,
        case_id: str | None = None,
        input_tokens: int | None = None,
    ) -> GeminiReply:
        """Send one generateContent request through the guard. Raises CostLimitExceeded before
        sending when the reservation does not fit; OutOfCredit when the balance is used up."""
        self._guard_stopped()
        self._check_request(request)
        requested = str(request["model"])
        self.ledger.prices.lookup(requested)
        reserve = self.reservation_usd(request, input_tokens=input_tokens)
        uid = self.ledger.reserve(
            ReservationRequest(
                run_id=self.run_id,
                step=step,
                model=requested,
                mode="messages",
                max_usd=reserve,
                case_id=case_id,
            )
        )
        try:
            response = self._api().models.generate_content(
                model=requested, contents=request["contents"], config=request.get("config")
            )
        except BaseException as exc:
            raise self._failed([uid], exc) from None
        try:
            return self._reply(response, requested, uid)
        except ValueError as exc:  # no usage: fail the row rather than leave it reserved
            self.ledger.fail(uid, f"unpriced response: {exc}")
            raise

    # ------------------------------------------------------------------ batches

    def submit_batch(
        self,
        items: Sequence[dict[str, Any]],
        *,
        step: str,
        case_ids: dict[str, str] | None = None,
        input_tokens: dict[str, int] | None = None,
        display_name: str | None = None,
    ) -> str:
        """Reserve the whole batch (all or nothing, batch prices), then submit it as one Batch
        API job of inlined requests. Each item is {"custom_id": ..., "request": {...}}; all
        requests must use the same model. Returns the job name."""
        self._guard_stopped()
        if not items:
            raise ValueError("empty batch")
        ids = [str(i["custom_id"]) for i in items]
        if len(set(ids)) != len(ids):
            raise ValueError("custom_id values must be unique within a batch")
        models = {str(i["request"]["model"]) for i in items}
        if len(models) != 1:
            raise ValueError("a batch job runs one model")
        model = models.pop()
        self.ledger.prices.lookup(model)
        reservations = []
        for item in items:
            cid = str(item["custom_id"])
            reservations.append(
                ReservationRequest(
                    run_id=self.run_id,
                    step=step,
                    model=model,
                    mode="batch",
                    max_usd=self.reservation_usd(
                        item["request"], batch=True, input_tokens=(input_tokens or {}).get(cid)
                    ),
                    case_id=(case_ids or {}).get(cid),
                    custom_id=cid,
                )
            )
        uids = self.ledger.reserve_many(reservations)
        src = [
            {
                "contents": i["request"]["contents"],
                "config": i["request"].get("config"),
                "metadata": {"custom_id": str(i["custom_id"])},
            }
            for i in items
        ]
        config = {"display_name": display_name} if display_name else None
        try:
            job = self._api().batches.create(model=model, src=src, config=config)
        except BaseException as exc:
            raise self._failed(uids, exc) from None
        self.ledger.set_batch_id(uids, str(job.name))
        return str(job.name)

    def batch_state(self, name: str) -> str:
        job = self._api().batches.get(name=name)
        state = _field(job, "state")
        return str(getattr(state, "value", state))

    def collect_batch(self, name: str) -> tuple[BatchCollection, dict[str, Any]]:
        """Charge each finished request's actual usage (batch prices); release errored and
        missing ones. Returns the collection and {custom_id: response or an error string} for
        every result (readable again after an interruption: rows already charged are not
        charged twice). A job still running is left as is."""
        job = self._api().batches.get(name=name)
        state = _field(job, "state")
        state_s = str(getattr(state, "value", state))
        out = BatchCollection(batch_id=name, processing_status=state_s)
        if state_s not in BATCH_DONE:
            return out, {}
        out.processing_status = "ended"
        open_rows = {
            r["custom_id"]: r for r in self.ledger.batch_rows(name) if r["status"] == "reserved"
        }
        dest = _field(job, "dest")
        inlined = (_field(dest, "inlined_responses") if dest is not None else None) or []
        results: dict[str, Any] = {}
        for item in inlined:
            cid = str((_field(item, "metadata") or {}).get("custom_id"))
            error = _field(item, "error")
            response = _field(item, "response")
            results[cid] = response if error is None and response is not None else "errored"
            row = open_rows.pop(cid, None)
            if row is None:
                continue  # already collected, or not one of ours
            if results[cid] == "errored":
                self.ledger.release(row["uid"], "batch result errored")
                out.released += 1
                out.released_reasons["errored"] = out.released_reasons.get("errored", 0) + 1
                continue
            usage = usage_of(_field(response, "usage_metadata"))
            out.cost_usd += self.ledger.charge(
                row["uid"],
                usage,
                model=self._billed_model(_field(response, "model_version"), row["model"]),
                message_id=_field(response, "response_id"),
            )
            out.charged += 1
        for row in open_rows.values():
            try:
                self.ledger.release(row["uid"], f"missing from batch results ({state_s})")
            except LedgerError:  # pragma: no cover - collected concurrently
                continue
            out.released += 1
            out.released_reasons["missing"] = out.released_reasons.get("missing", 0) + 1
        return out, results
