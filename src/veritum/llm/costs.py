"""Optional per-run cost limit for paid LLM calls, with a local request log.

One SQLite row per API request (`runs/costs/claude.sqlite`, `runs/costs/gemini.sqlite`;
gitignored). Lifecycle:

    reserved --(response usage)--> charged
    reserved --(request failed)--> failed     (reservation no longer counts)
    reserved --(batch item errored / canceled / expired)--> released

Before a request is sent, an upper bound of its cost is reserved. When a per-run limit is set
(`--max-usd`, or the VERITUM_LLM_MAX_USD environment variable; off by default), the reservation
is refused with `CostLimitExceeded` if the run's charged cost + its open reservations + this one
would exceed the limit. The check and the insert happen in one `BEGIN IMMEDIATE` transaction,
so concurrent writers (threads or processes) cannot overshoot together.

Costs here are for the person running the code. The per-variant costs reported in the
manuscript are not read from this log: they are recomputed from the token usage saved with each
result and the price tables (`scoring/measures.py::cost_rows`).

Agent SDK runs signed in to a subscription (no API key) are not billed per request.
`record_usage(mode="subscription_estimate")` stores them with status `estimate` and their cost
at batch prices, for sizing only: they never count towards the run limit.
"""

from __future__ import annotations

import datetime as dt
import math
import os
import re
import secrets
import sqlite3
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from veritum.llm.prices import (
    REPO_ROOT,
    PriceTable,
    TokenUsage,
    cost_usd,
    load_prices,
)

MAX_USD_ENV = "VERITUM_LLM_MAX_USD"
CLAUDE_LEDGER = Path("runs/costs/claude.sqlite")

Status = Literal["reserved", "charged", "failed", "released", "estimate"]
Mode = Literal["messages", "batch", "agent_sdk", "subscription_estimate"]
# Anthropic-style keys (sk-...) and Google API keys (AIza..., the Gemini key).
_SECRET = re.compile(r"sk-[A-Za-z0-9_-]{8,}|AIza[0-9A-Za-z_-]{20,}")


class CostLimitExceeded(RuntimeError):
    """A request would take the run past its cost limit; it was not sent."""


class OutOfCredit(RuntimeError):
    """The API reports the account has no credit left; the run stopped and can be resumed."""


class LedgerError(RuntimeError):
    pass


class CostConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    max_run_usd: float | None = Field(default=None, gt=0)  # None: no limit
    count_margin: float = Field(default=0.1, ge=0)
    count_pad_tokens: int = Field(default=100, ge=0)
    ledger_path: Path = CLAUDE_LEDGER

    def resolved_ledger_path(self) -> Path:
        """Relative paths are relative to the repo, so every command shares one log."""
        return self.ledger_path if self.ledger_path.is_absolute() else REPO_ROOT / self.ledger_path


def env_max_usd() -> float | None:
    """The per-run limit from VERITUM_LLM_MAX_USD, or None when unset or empty."""
    value = os.environ.get(MAX_USD_ENV, "").strip()
    return float(value) if value else None


def load_cost_config(max_usd: float | None = None, ledger_path: Path = CLAUDE_LEDGER) -> CostConfig:
    """The cost settings for one run: `max_usd`, else VERITUM_LLM_MAX_USD, else no limit."""
    limit = max_usd if max_usd is not None else env_max_usd()
    return CostConfig(max_run_usd=limit, ledger_path=ledger_path)


def redact(text: str) -> str:
    """Remove anything that looks like an API key before it is stored or printed."""
    return _SECRET.sub("[redacted]", text)


def utc_now() -> dt.datetime:
    return dt.datetime.now(dt.UTC)


def _iso(t: dt.datetime) -> str:
    return t.astimezone(dt.UTC).isoformat(timespec="microseconds")


_SCHEMA = """
CREATE TABLE IF NOT EXISTS requests (
    uid TEXT PRIMARY KEY,
    created_at TEXT NOT NULL,
    charged_at TEXT,
    run_id TEXT NOT NULL,
    case_id TEXT,
    step TEXT NOT NULL,
    model TEXT NOT NULL,
    mode TEXT NOT NULL,
    batch_id TEXT,
    custom_id TEXT,
    status TEXT NOT NULL,
    reserved_usd REAL NOT NULL DEFAULT 0,
    input_tokens INTEGER NOT NULL DEFAULT 0,
    output_tokens INTEGER NOT NULL DEFAULT 0,
    cache_write_5m_tokens INTEGER NOT NULL DEFAULT 0,
    cache_write_1h_tokens INTEGER NOT NULL DEFAULT 0,
    cache_read_tokens INTEGER NOT NULL DEFAULT 0,
    inference_geo TEXT,
    cost_usd REAL,
    sdk_cost_usd REAL,
    prices_checked_on TEXT NOT NULL,
    message_id TEXT,
    request_id TEXT,
    error TEXT
);
CREATE INDEX IF NOT EXISTS requests_charged_at ON requests (charged_at);
CREATE INDEX IF NOT EXISTS requests_status ON requests (status);
CREATE INDEX IF NOT EXISTS requests_run ON requests (run_id);
CREATE INDEX IF NOT EXISTS requests_batch ON requests (batch_id);
"""

COLUMNS = (
    "uid",
    "created_at",
    "charged_at",
    "run_id",
    "case_id",
    "step",
    "model",
    "mode",
    "batch_id",
    "custom_id",
    "status",
    "reserved_usd",
    "input_tokens",
    "output_tokens",
    "cache_write_5m_tokens",
    "cache_write_1h_tokens",
    "cache_read_tokens",
    "inference_geo",
    "cost_usd",
    "sdk_cost_usd",
    "prices_checked_on",
    "message_id",
    "request_id",
    "error",
)


@dataclass(frozen=True)
class ReservationRequest:
    run_id: str
    step: str
    model: str
    mode: Mode
    max_usd: float
    case_id: str | None = None
    custom_id: str | None = None


@dataclass
class Ledger:
    """The request log plus the optional per-run cost limit."""

    path: Path
    prices: PriceTable
    config: CostConfig
    now: Callable[[], dt.datetime] = utc_now
    # Which API this log meters (message text only). The Gemini log is a separate file.
    label: str = "Claude API"

    def __post_init__(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        con = self._connect()
        try:
            con.execute("PRAGMA journal_mode=WAL")
            con.executescript(_SCHEMA)
        finally:
            con.close()

    @classmethod
    def default(cls, **kwargs: Any) -> Ledger:
        config: CostConfig = kwargs.pop("config", None) or load_cost_config()
        prices: PriceTable = kwargs.pop("prices", None) or load_prices()
        path: Path = kwargs.pop("path", None) or config.resolved_ledger_path()
        return cls(path=path, prices=prices, config=config, **kwargs)

    # ------------------------------------------------------------------ plumbing

    def _connect(self) -> sqlite3.Connection:
        con = sqlite3.connect(self.path, timeout=60, isolation_level=None)
        con.row_factory = sqlite3.Row
        con.execute("PRAGMA busy_timeout = 60000")
        return con

    @contextmanager
    def _write(self) -> Iterator[sqlite3.Connection]:
        """One immediate (write-locked) transaction."""
        con = self._connect()
        try:
            con.execute("BEGIN IMMEDIATE")
            try:
                yield con
            except BaseException:
                con.execute("ROLLBACK")
                raise
            con.execute("COMMIT")
        finally:
            con.close()

    @staticmethod
    def _open_reserved(con: sqlite3.Connection, run_id: str | None = None) -> float:
        sql = "SELECT COALESCE(SUM(reserved_usd), 0) FROM requests WHERE status = 'reserved'"
        args: tuple[str, ...] = ()
        if run_id is not None:
            sql += " AND run_id = ?"
            args = (run_id,)
        return float(con.execute(sql, args).fetchone()[0])

    @staticmethod
    def _run_charged(con: sqlite3.Connection, run_id: str) -> float:
        row = con.execute(
            "SELECT COALESCE(SUM(cost_usd), 0) FROM requests"
            " WHERE status = 'charged' AND run_id = ?",
            (run_id,),
        ).fetchone()
        return float(row[0])

    # ------------------------------------------------------------------ guard

    def reserve(self, request: ReservationRequest) -> str:
        return self.reserve_many([request])[0]

    def _check(
        self, con: sqlite3.Connection, requests: Sequence[ReservationRequest], now: dt.datetime
    ) -> None:
        """The limit check: CostLimitExceeded when the requests do not fit a run's limit."""
        limit = self.config.max_run_usd
        if limit is None:
            return
        for run_id in sorted({r.run_id for r in requests}):
            run_total = sum(r.max_usd for r in requests if r.run_id == run_id)
            used = self._run_charged(con, run_id) + self._open_reserved(con, run_id)
            if used + run_total > limit:
                raise CostLimitExceeded(
                    f"refused: run {run_id} would need up to ${used + run_total:.4f}, over "
                    f"its ${limit:.2f} limit (--max-usd)."
                )

    @staticmethod
    def _validate(requests: Sequence[ReservationRequest], prices: PriceTable) -> None:
        for r in requests:
            if r.max_usd < 0:
                raise LedgerError("a reservation cannot be negative")
            prices.lookup(r.model)  # unknown model: refuse before anything is stored

    def check_fits(self, requests: Sequence[ReservationRequest]) -> float:
        """The limit check on `requests` without reserving anything (dry runs): returns their
        total, or raises CostLimitExceeded exactly as `reserve_many` would now."""
        self._validate(requests, self.prices)
        con = self._connect()
        try:
            self._check(con, requests, self.now())
        finally:
            con.close()
        return sum(r.max_usd for r in requests)

    def reserve_many(self, requests: Sequence[ReservationRequest]) -> list[str]:
        """Reserve all requests or none (a batch is one decision). Raises CostLimitExceeded."""
        if not requests:
            return []
        self._validate(requests, self.prices)
        now = self.now()
        uids: list[str] = []
        with self._write() as con:
            self._check(con, requests, now)
            for r in requests:
                uid = secrets.token_hex(8)
                con.execute(
                    "INSERT INTO requests (uid, created_at, run_id, case_id, step, model, mode,"
                    " custom_id, status, reserved_usd, prices_checked_on)"
                    " VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'reserved', ?, ?)",
                    (
                        uid,
                        _iso(now),
                        r.run_id,
                        r.case_id,
                        r.step,
                        r.model,
                        r.mode,
                        r.custom_id,
                        r.max_usd,
                        self.prices.checked_on.isoformat(),
                    ),
                )
                uids.append(uid)
        return uids

    def _get(self, con: sqlite3.Connection, uid: str) -> sqlite3.Row:
        row = con.execute("SELECT * FROM requests WHERE uid = ?", (uid,)).fetchone()
        if row is None:
            raise LedgerError(f"no ledger row {uid}")
        return row  # type: ignore[no-any-return]

    def charge(
        self,
        uid: str,
        usage: TokenUsage,
        *,
        model: str | None = None,
        message_id: str | None = None,
        request_id: str | None = None,
    ) -> float:
        """Replace a reservation with the actual cost from `usage`. Returns the cost."""
        now = self.now()
        with self._write() as con:
            row = self._get(con, uid)
            if row["status"] != "reserved":
                raise LedgerError(f"ledger row {uid} is {row['status']}, not reserved")
            billed_model = model or row["model"]
            cost = cost_usd(self.prices, billed_model, usage, batch=row["mode"] == "batch")
            self._set_usage(con, uid, usage, cost, now, billed_model, message_id, request_id)
        return cost

    @staticmethod
    def _set_usage(
        con: sqlite3.Connection,
        uid: str,
        usage: TokenUsage,
        cost: float,
        now: dt.datetime,
        model: str,
        message_id: str | None,
        request_id: str | None,
    ) -> None:
        con.execute(
            "UPDATE requests SET status = 'charged', charged_at = ?, model = ?,"
            " input_tokens = ?, output_tokens = ?, cache_write_5m_tokens = ?,"
            " cache_write_1h_tokens = ?, cache_read_tokens = ?, inference_geo = ?,"
            " cost_usd = ?, message_id = ?, request_id = ? WHERE uid = ?",
            (
                _iso(now),
                model,
                usage.input_tokens,
                usage.output_tokens,
                usage.cache_write_5m_tokens,
                usage.cache_write_1h_tokens,
                usage.cache_read_tokens,
                usage.inference_geo,
                cost,
                message_id,
                request_id,
                uid,
            ),
        )

    def _close(self, uid: str, status: Status, error: str) -> None:
        with self._write() as con:
            row = self._get(con, uid)
            if row["status"] != "reserved":
                raise LedgerError(f"ledger row {uid} is {row['status']}, not reserved")
            con.execute(
                "UPDATE requests SET status = ?, cost_usd = 0, error = ? WHERE uid = ?",
                (status, redact(error)[:500], uid),
            )

    def fail(self, uid: str, error: str) -> None:
        """The request failed (not billed): its reservation stops counting."""
        self._close(uid, "failed", error)

    def release(self, uid: str, reason: str) -> None:
        """A batch item that will not be billed (errored, canceled, expired)."""
        self._close(uid, "released", reason)

    def set_batch_id(self, uids: Sequence[str], batch_id: str) -> None:
        with self._write() as con:
            con.executemany(
                "UPDATE requests SET batch_id = ? WHERE uid = ?", [(batch_id, u) for u in uids]
            )

    def batch_rows(self, batch_id: str) -> list[dict[str, Any]]:
        con = self._connect()
        try:
            rows = con.execute(
                "SELECT * FROM requests WHERE batch_id = ? ORDER BY created_at", (batch_id,)
            ).fetchall()
        finally:
            con.close()
        return [dict(r) for r in rows]

    def record_usage(
        self,
        *,
        run_id: str,
        step: str,
        model: str,
        usage: TokenUsage | dict[str, Any],
        case_id: str | None = None,
        sdk_cost_usd: float | None = None,
        mode: Mode = "agent_sdk",
        message_id: str | None = None,
    ) -> float:
        """Record usage that did not go through `GuardedClient` (e.g. an Agent SDK runner).

        `agent_sdk` (Agent SDK on the API key), `messages`, `batch`: charged at our prices; the
        SDK's own reported cost is kept alongside in `sdk_cost_usd`. Nothing is refused here (the
        cost has been incurred); check `room()` before starting such work.

        `subscription_estimate` (Agent SDK on a subscription, not billed per request): the row
        gets status `estimate` and its cost at batch prices (what the same tokens would cost on
        the Batch API), and never counts towards the run limit or `room()`."""
        tokens = usage if isinstance(usage, TokenUsage) else TokenUsage.from_usage(usage)
        now = self.now()
        estimate = mode == "subscription_estimate"
        cost = cost_usd(self.prices, model, tokens, batch=mode == "batch" or estimate)
        uid = secrets.token_hex(8)
        if estimate:
            self._insert_estimate(
                uid, now, run_id, case_id, step, model, tokens, cost, sdk_cost_usd
            )
            return cost
        with self._write() as con:
            con.execute(
                "INSERT INTO requests (uid, created_at, run_id, case_id, step, model, mode,"
                " status, reserved_usd, prices_checked_on, sdk_cost_usd)"
                " VALUES (?, ?, ?, ?, ?, ?, ?, 'reserved', 0, ?, ?)",
                (
                    uid,
                    _iso(now),
                    run_id,
                    case_id,
                    step,
                    model,
                    mode,
                    self.prices.checked_on.isoformat(),
                    sdk_cost_usd,
                ),
            )
            self._set_usage(con, uid, tokens, cost, now, model, message_id, None)
        return cost

    def _insert_estimate(
        self,
        uid: str,
        now: dt.datetime,
        run_id: str,
        case_id: str | None,
        step: str,
        model: str,
        usage: TokenUsage,
        cost: float,
        sdk_cost_usd: float | None,
    ) -> None:
        """An estimate row: never `charged` (so `charged_at` stays NULL; dated by created_at)."""
        with self._write() as con:
            con.execute(
                "INSERT INTO requests (uid, created_at, run_id, case_id, step, model, mode,"
                " status, reserved_usd, input_tokens, output_tokens, cache_write_5m_tokens,"
                " cache_write_1h_tokens, cache_read_tokens, inference_geo, cost_usd,"
                " sdk_cost_usd, prices_checked_on)"
                " VALUES (?, ?, ?, ?, ?, ?, 'subscription_estimate', 'estimate', 0,"
                " ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    uid,
                    _iso(now),
                    run_id,
                    case_id,
                    step,
                    model,
                    usage.input_tokens,
                    usage.output_tokens,
                    usage.cache_write_5m_tokens,
                    usage.cache_write_1h_tokens,
                    usage.cache_read_tokens,
                    usage.inference_geo,
                    cost,
                    sdk_cost_usd,
                    self.prices.checked_on.isoformat(),
                ),
            )

    def room(self, run_id: str | None = None) -> float:
        """Dollars that can still be reserved now for `run_id` (infinite without a limit)."""
        limit = self.config.max_run_usd
        if limit is None or run_id is None:
            return math.inf
        con = self._connect()
        try:
            used = self._run_charged(con, run_id) + self._open_reserved(con, run_id)
        finally:
            con.close()
        return max(limit - used, 0.0)

    # ------------------------------------------------------------------ reports

    def rows(
        self, start: dt.datetime | None = None, end: dt.datetime | None = None
    ) -> list[dict[str, Any]]:
        """Rows charged in [start, end), plus rows created then that were never charged (all
        rows when no window is given)."""
        con = self._connect()
        try:
            if start is None or end is None:
                found = con.execute("SELECT * FROM requests ORDER BY created_at").fetchall()
            else:
                s, e = _iso(start), _iso(end)
                found = con.execute(
                    "SELECT * FROM requests WHERE (charged_at >= ? AND charged_at < ?)"
                    " OR (charged_at IS NULL AND created_at >= ? AND created_at < ?)"
                    " ORDER BY COALESCE(charged_at, created_at)",
                    (s, e, s, e),
                ).fetchall()
        finally:
            con.close()
        return [dict(r) for r in found]

    def open_reservations(self) -> list[dict[str, Any]]:
        con = self._connect()
        try:
            found = con.execute(
                "SELECT * FROM requests WHERE status = 'reserved' ORDER BY created_at"
            ).fetchall()
        finally:
            con.close()
        return [dict(r) for r in found]


def record_usage(
    *,
    run_id: str,
    step: str,
    model: str,
    usage: TokenUsage | dict[str, Any],
    case_id: str | None = None,
    sdk_cost_usd: float | None = None,
    mode: Mode = "agent_sdk",
    ledger: Ledger | None = None,
) -> float:
    """Module-level shortcut to `Ledger.record_usage` on the default log."""
    target = ledger if ledger is not None else Ledger.default()
    return target.record_usage(
        run_id=run_id,
        step=step,
        model=model,
        usage=usage,
        case_id=case_id,
        sdk_cost_usd=sdk_cost_usd,
        mode=mode,
    )
