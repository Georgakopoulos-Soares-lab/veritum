"""llm/costs.py: request log and the optional per-run cost limit."""

from __future__ import annotations

import datetime as dt
import math
from pathlib import Path

import pytest

from veritum.llm import costs as C
from veritum.llm.prices import TokenUsage, load_prices

T0 = dt.datetime(2026, 11, 20, 12, tzinfo=dt.UTC)
MODEL = "claude-sonnet-5-5"


def ledger(tmp_path: Path, limit: float | None) -> C.Ledger:
    config = C.CostConfig(max_run_usd=limit, ledger_path=tmp_path / "costs.sqlite")
    return C.Ledger(
        path=config.resolved_ledger_path(), prices=load_prices(), config=config, now=lambda: T0
    )


def req(run: str, usd: float) -> C.ReservationRequest:
    return C.ReservationRequest(run_id=run, step="s", model=MODEL, mode="messages", max_usd=usd)


def test_no_limit_by_default(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(C.MAX_USD_ENV, raising=False)
    assert C.load_cost_config().max_run_usd is None
    lg = ledger(tmp_path, None)
    lg.reserve_many([req("r", 1_000.0)])  # anything fits
    assert lg.room("r") == math.inf


def test_limit_from_argument_or_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(C.MAX_USD_ENV, "2.5")
    assert C.load_cost_config().max_run_usd == 2.5
    assert C.load_cost_config(1.0).max_run_usd == 1.0
    monkeypatch.setenv(C.MAX_USD_ENV, "")
    assert C.load_cost_config().max_run_usd is None


def test_limit_refuses_before_sending_and_counts_reservations(tmp_path: Path) -> None:
    lg = ledger(tmp_path, 1.0)
    uid = lg.reserve(req("r", 0.6))
    with pytest.raises(C.CostLimitExceeded):
        lg.reserve(req("r", 0.5))  # 0.6 open + 0.5 > 1.0
    assert lg.check_fits([req("other", 0.9)]) == pytest.approx(0.9)  # other runs unaffected
    cost = lg.charge(uid, TokenUsage(input_tokens=1000, output_tokens=100))
    assert 0 < cost < 0.6
    assert lg.room("r") == pytest.approx(1.0 - cost)
    lg.reserve(req("r", 0.3))


def test_failed_and_released_rows_stop_counting(tmp_path: Path) -> None:
    lg = ledger(tmp_path, 1.0)
    a, b = lg.reserve_many([req("r", 0.5), req("r", 0.4)])
    lg.fail(a, "boom sk-ant-abcdefghijkl")
    lg.release(b, "expired")
    assert lg.room("r") == pytest.approx(1.0)
    rows = {r["uid"]: r for r in lg.rows()}
    assert rows[a]["status"] == "failed" and "sk-ant" not in rows[a]["error"]
    with pytest.raises(C.LedgerError):
        lg.charge(a, TokenUsage(input_tokens=1))


def test_subscription_estimates_never_count(tmp_path: Path) -> None:
    lg = ledger(tmp_path, 0.01)
    cost = lg.record_usage(
        run_id="r",
        step="s",
        model=MODEL,
        usage={"input_tokens": 10**6},
        mode="subscription_estimate",
    )
    assert cost > 0.01
    assert lg.room("r") == pytest.approx(0.01)


def test_redact() -> None:
    assert (
        C.redact("key sk-ant-api03-xyzxyzxyz and AIza" + "a" * 30)
        == "key [redacted] and [redacted]"
    )
