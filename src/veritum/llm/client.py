"""The only place the repo calls the Claude API (Messages, Message Batches, count tokens).

Every billable request goes through the request log and the optional per-run cost limit
(`costs.py`): reserve an upper bound, send, then charge the actual cost from `usage` (or mark the
row failed).

The key is `ANTHROPIC_API_KEY` (environment, else `.env`). The client is always built with that
key passed explicitly, plus the `anthropic-workspace-id` header from `ANTHROPIC_WORKSPACE_ID`
when set (for a key that is not scoped to a workspace). The key is never printed, logged or
stored.
"""

from __future__ import annotations

import datetime as dt
import json
import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import anthropic

from veritum.llm.costs import (
    CostLimitExceeded,
    Ledger,
    LedgerError,
    OutOfCredit,
    ReservationRequest,
    redact,
)
from veritum.llm.prices import REPO_ROOT, TokenUsage, upper_bound_usd

KEY_NAME = "ANTHROPIC_API_KEY"
API_BASE_URL = "https://api.anthropic.com"
WORKSPACE_NAME = "ANTHROPIC_WORKSPACE_ID"
WORKSPACE_HEADER = "anthropic-workspace-id"
# Request fields the ledger cannot price (fast mode, server-side fallbacks, MCP connector,
# code-execution containers). Refused rather than under-counted.
UNPRICED_PARAMS = ("speed", "fallbacks", "mcp_servers", "container")
COUNT_PARAMS = ("model", "messages", "system", "tools", "tool_choice", "thinking")
__all__ = [
    "KEY_NAME",
    "BatchCollection",
    "CostLimitExceeded",
    "GuardedClient",
    "MissingKeyError",
    "OutOfCredit",
    "build_api",
    "is_out_of_credit",
    "load_api_key",
    "load_workspace_id",
]


class MissingKeyError(RuntimeError):
    pass


class UnpricedRequestError(ValueError):
    """The request uses something the price table cannot cost (e.g. a server tool)."""


def _env_value(name: str, env_file: Path) -> str | None:
    """`name` from the environment, else from `env_file`. Never printed."""
    import os

    value = os.environ.get(name)
    if not value and env_file.is_file():
        for line in env_file.read_text(encoding="utf-8").splitlines():
            key, _, raw = line.partition("=")
            if key.strip() == name:
                value = raw.strip().strip("'\"")
    return value or None


def load_api_key(env_file: Path = REPO_ROOT / ".env") -> str:
    """ANTHROPIC_API_KEY from the environment, else `.env`. Never printed."""
    value = _env_value(KEY_NAME, env_file)
    if not value:
        raise MissingKeyError(f"{KEY_NAME} is not set (environment or .env)")
    return value


def load_workspace_id(env_file: Path = REPO_ROOT / ".env") -> str | None:
    """ANTHROPIC_WORKSPACE_ID (environment, else `.env`), or None. A key that is not scoped
    to a workspace must send it as the `anthropic-workspace-id` header."""
    return _env_value(WORKSPACE_NAME, env_file)


def build_api(env_file: Path = REPO_ROOT / ".env") -> anthropic.Anthropic:
    """The SDK client: our key passed explicitly, the base URL pinned (an ANTHROPIC_BASE_URL in
    the environment must not redirect the key), and the workspace header when one is set."""
    workspace = load_workspace_id(env_file)
    headers = {WORKSPACE_HEADER: workspace} if workspace else None
    return anthropic.Anthropic(
        api_key=load_api_key(env_file), base_url=API_BASE_URL, default_headers=headers
    )


def is_out_of_credit(exc: BaseException) -> bool:
    """The API's answer when the organization's credits are exhausted: 402 `billing_error`
    (older responses: 400 with a 'credit balance is too low' message)."""
    if not isinstance(exc, anthropic.APIStatusError):
        return False
    if exc.status_code == 402 or getattr(exc, "type", None) == "billing_error":
        return True
    message = str(getattr(exc, "api_message", None) or exc).lower()
    return exc.status_code == 400 and "credit balance" in message


def describe_error(exc: BaseException) -> str:
    status = getattr(exc, "status_code", None)
    kind = getattr(exc, "type", None)
    parts = [type(exc).__name__]
    if status is not None:
        parts.append(str(status))
    if kind:
        parts.append(str(kind))
    request_id = getattr(exc, "request_id", None)
    if request_id:
        parts.append(f"request_id={request_id}")
    return redact(" ".join(parts))


def check_priceable(params: dict[str, Any]) -> None:
    for name in UNPRICED_PARAMS:
        if params.get(name) is not None:
            raise UnpricedRequestError(f"{name!r} is not supported: the ledger cannot price it")
    for tool in params.get("tools") or []:
        kind = tool.get("type") if isinstance(tool, dict) else getattr(tool, "type", None)
        if kind not in (None, "custom"):
            raise UnpricedRequestError(
                f"server tool {kind!r} is not supported: its per-use fees are not in the "
                "price table"
            )
    if "model" not in params or "max_tokens" not in params:
        raise ValueError("a request needs model and max_tokens")


def bytes_bound(params: dict[str, Any]) -> int:
    """Fallback input-token bound when counting fails: the request's JSON size in bytes
    (a token is at least one byte of text; images cost far fewer tokens than their base64)."""
    payload = {k: params[k] for k in COUNT_PARAMS if k in params}
    return len(json.dumps(payload, default=str).encode("utf-8"))


@dataclass
class BatchCollection:
    batch_id: str
    processing_status: str
    charged: int = 0
    released: int = 0
    cost_usd: float = 0.0
    released_reasons: dict[str, int] = field(default_factory=dict)

    @property
    def pending(self) -> bool:
        return self.processing_status != "ended"


@dataclass
class GuardedClient:
    """Claude API client that reserves, sends and charges through the request log.

    `api` is an `anthropic.Anthropic` client (tests pass a fake with the same methods).
    """

    run_id: str
    ledger: Ledger = field(default_factory=Ledger.default)
    api: Any = None
    runs_dir: Path = REPO_ROOT / "runs"
    stopped: bool = False

    def __post_init__(self) -> None:
        if self.api is None:
            self.api = build_api()

    # ------------------------------------------------------------------ helpers

    def _guard_stopped(self) -> None:
        if self.stopped:
            raise OutOfCredit(
                f"run {self.run_id} already stopped: the Claude API credit pool is exhausted"
            )

    def _stop_out_of_credit(self, exc: BaseException) -> OutOfCredit:
        self.stopped = True
        message = (
            "The Claude API says the lab's credit pool is used up "
            f"({describe_error(exc)}). Run {self.run_id} stopped cleanly; the failed request "
            "was not charged. It can be resumed once credits are topped up."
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

    def count_tokens(self, params: dict[str, Any]) -> int:
        """Input tokens of a request from the free count-tokens endpoint (an estimate)."""
        self._guard_stopped()
        payload = {k: params[k] for k in COUNT_PARAMS if k in params}
        try:
            result = self.api.messages.count_tokens(**payload)
        except anthropic.APIStatusError as exc:
            if is_out_of_credit(exc):
                raise self._stop_out_of_credit(exc) from None
            raise
        return int(result.input_tokens)

    def input_bound(self, params: dict[str, Any], input_tokens: int | None = None) -> int:
        """Padded input-token count used for the reservation."""
        if input_tokens is None:
            try:
                input_tokens = self.count_tokens(params)
            except (anthropic.APIStatusError, anthropic.APIConnectionError):
                input_tokens = bytes_bound(params)
        config = self.ledger.config
        return math.ceil(input_tokens * (1 + config.count_margin)) + config.count_pad_tokens

    def reservation_usd(
        self, params: dict[str, Any], *, batch: bool = False, input_tokens: int | None = None
    ) -> float:
        return upper_bound_usd(
            self.ledger.prices,
            str(params["model"]),
            self.input_bound(params, input_tokens),
            int(params["max_tokens"]),
            batch=batch,
            inference_geo=params.get("inference_geo"),
        )

    # ------------------------------------------------------------------ messages

    def create_message(
        self,
        params: dict[str, Any],
        *,
        step: str,
        case_id: str | None = None,
        input_tokens: int | None = None,
        stream: bool = False,
    ) -> Any:
        """Send one Messages request through the guard. Raises CostLimitExceeded before sending
        when the reservation does not fit; OutOfCredit when the credit pool is exhausted."""
        self._guard_stopped()
        check_priceable(params)
        self.ledger.prices.lookup(str(params["model"]))
        reserve = self.reservation_usd(params, input_tokens=input_tokens)
        uid = self.ledger.reserve(
            ReservationRequest(
                run_id=self.run_id,
                step=step,
                model=str(params["model"]),
                mode="messages",
                max_usd=reserve,
                case_id=case_id,
            )
        )
        try:
            if stream:
                with self.api.messages.stream(**params) as s:
                    response = s.get_final_message()
            else:
                response = self.api.messages.create(**params)
        except BaseException as exc:
            raise self._failed([uid], exc) from None
        self.ledger.charge(
            uid,
            TokenUsage.from_usage(response.usage),
            model=getattr(response, "model", None) or str(params["model"]),
            message_id=getattr(response, "id", None),
            request_id=getattr(response, "_request_id", None),
        )
        return response

    # ------------------------------------------------------------------ batches

    def submit_batch(
        self,
        requests: Sequence[dict[str, Any]],
        *,
        step: str,
        case_ids: dict[str, str] | None = None,
        input_tokens: dict[str, int] | None = None,
    ) -> str:
        """Reserve the whole batch (all or nothing), then submit it. Each request is
        {"custom_id": ..., "params": {...}}. Returns the batch id."""
        self._guard_stopped()
        if not requests:
            raise ValueError("empty batch")
        ids = [str(r["custom_id"]) for r in requests]
        if len(set(ids)) != len(ids):
            raise ValueError("custom_id values must be unique within a batch")
        reservations = []
        for r in requests:
            params = r["params"]
            check_priceable(params)
            self.ledger.prices.lookup(str(params["model"]))
            cid = str(r["custom_id"])
            reservations.append(
                ReservationRequest(
                    run_id=self.run_id,
                    step=step,
                    model=str(params["model"]),
                    mode="batch",
                    max_usd=self.reservation_usd(
                        params, batch=True, input_tokens=(input_tokens or {}).get(cid)
                    ),
                    case_id=(case_ids or {}).get(cid),
                    custom_id=cid,
                )
            )
        uids = self.ledger.reserve_many(reservations)
        try:
            batch = self.api.messages.batches.create(
                requests=[{"custom_id": r["custom_id"], "params": r["params"]} for r in requests]
            )
        except BaseException as exc:
            raise self._failed(uids, exc) from None
        self.ledger.set_batch_id(uids, str(batch.id))
        return str(batch.id)

    def batch_status(self, batch_id: str) -> Any:
        """The batch object (processing_status, created_at, ended_at, request_counts); free."""
        return self.api.messages.batches.retrieve(batch_id)

    def batch_messages(self, batch_id: str) -> dict[str, Any]:
        """{custom_id: Message or the result type ("errored", "expired", ...)} of an ended
        batch; free, charges nothing (use `collect_batch` for the ledger). Readable again after
        an interruption, so a lockstep run can resume."""
        out: dict[str, Any] = {}
        for item in self.api.messages.batches.results(batch_id):
            kind = str(item.result.type)
            out[str(item.custom_id)] = item.result.message if kind == "succeeded" else kind
        return out

    def collect_batch(self, batch_id: str) -> BatchCollection:
        """Charge each finished request's actual usage; release errored, canceled and expired
        ones. A batch still processing is left as is (its reservations stay open)."""
        batch = self.api.messages.batches.retrieve(batch_id)
        out = BatchCollection(batch_id=batch_id, processing_status=str(batch.processing_status))
        if out.pending:
            return out
        open_rows = {
            r["custom_id"]: r for r in self.ledger.batch_rows(batch_id) if r["status"] == "reserved"
        }
        for item in self.api.messages.batches.results(batch_id):
            row = open_rows.pop(str(item.custom_id), None)
            if row is None:
                continue  # already collected, or not one of ours
            kind = str(item.result.type)
            if kind == "succeeded":
                message = item.result.message
                out.cost_usd += self.ledger.charge(
                    row["uid"],
                    TokenUsage.from_usage(message.usage),
                    model=getattr(message, "model", None),
                    message_id=getattr(message, "id", None),
                )
                out.charged += 1
            else:
                self.ledger.release(row["uid"], f"batch result {kind}")
                out.released += 1
                out.released_reasons[kind] = out.released_reasons.get(kind, 0) + 1
        for row in open_rows.values():
            try:
                self.ledger.release(row["uid"], "missing from batch results")
            except LedgerError:  # pragma: no cover - collected concurrently
                continue
            out.released += 1
            out.released_reasons["missing"] = out.released_reasons.get("missing", 0) + 1
        return out
