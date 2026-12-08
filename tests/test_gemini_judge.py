"""The Gemini judge, the batch deadline helper, two-judge measures, stop signals and the
scorer's judge wiring (no API calls: fake Gemini clients, synthetic data)."""

from __future__ import annotations

import datetime as dt
import json
from pathlib import Path
from typing import Any

import pytest
from test_scoring import ITEM, bench, judged_for, result

from veritum import paths
from veritum.llm.prices import TokenUsage, gemini_price_table, load_prices
from veritum.scoring import cli as SC
from veritum.scoring import gemini_judge as GJ
from veritum.scoring import measures as M
from veritum.scoring import pilot_check as PC
from veritum.scoring.judge import (
    JUDGE_SCHEMA,
    JUDGE_SYSTEM,
    JudgeRequest,
    SentenceItem,
    SummaryItem,
)
from veritum.scoring.projection import gemini_projections, projections
from veritum.scoring.resolve import Evidence
from veritum.summary.llm import ResponseCache, params_hash

ANSWER = {
    "verdicts": [{"sentence_id": "S01", "reason": "r", "verdict": "supported"}],
    "headline": {"reason": "r", "label": "not_stated"},
}
T0 = dt.datetime(2026, 11, 23, 17, 0, tzinfo=dt.UTC)  # 11:00 in Chicago (CST)


# ---------------------------------------------------------------------- fakes


class Clock:
    def __init__(self, start: dt.datetime) -> None:
        self.now = start

    def __call__(self) -> dt.datetime:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.now += dt.timedelta(seconds=seconds)


class FakeReply:
    def __init__(self, text: str) -> None:
        self.text = text
        self.usage = TokenUsage(input_tokens=1000, output_tokens=200)
        self.cost_usd = 0.004
        self.model_version = "gemini-4-carbon"
        self.response_id = "resp"
        self.finish_reason = "STOP"


class FakeBatches:
    def __init__(self) -> None:
        self.cancelled: list[str] = []

    def cancel(self, name: str) -> None:
        self.cancelled.append(name)


class FakeApi:
    def __init__(self) -> None:
        self.batches = FakeBatches()


class FakeClient:
    """GeminiGuardedClient's surface used by the judge. The batch never finishes on its own;
    after a cancel, it ends with `finished` custom IDs answered."""

    def __init__(self, finished: tuple[str, ...] = ()) -> None:
        self.api = FakeApi()
        self.finished = finished
        self.generated: list[str] = []
        self.submitted: list[dict[str, Any]] = []
        self.ledger = type("L", (), {"prices": gemini_price_table(load_prices(), T0.date())})()

    def _api(self) -> FakeApi:
        return self.api

    def _billed_model(self, returned: str | None, requested: str) -> str:
        return returned or requested

    def generate(self, request: dict[str, Any], *, step: str, case_id: str | None) -> FakeReply:
        self.generated.append(str(case_id))
        return FakeReply(json.dumps(ANSWER))

    def submit_batch(self, items: Any, **kw: Any) -> str:
        self.submitted += list(items)
        return "batches/x"

    def batch_state(self, name: str) -> str:
        return "JOB_STATE_CANCELLED" if self.api.batches.cancelled else "JOB_STATE_RUNNING"

    def collect_batch(self, name: str) -> tuple[Any, dict[str, Any]]:
        response = {
            "candidates": [
                {"content": {"parts": [{"text": json.dumps(ANSWER)}]}, "finish_reason": "STOP"}
            ],
            "usage_metadata": {"prompt_token_count": 1000, "candidates_token_count": 200},
            "model_version": "gemini-4-carbon",
        }
        return None, {cid: response for cid in self.finished}


def judge(tmp_path: Path, client: FakeClient, clock: Clock, **kw: Any) -> GJ.GeminiJudge:
    return GJ.GeminiJudge(
        run_label="t",
        client=client,
        response_cache=ResponseCache(tmp_path / "c.sqlite"),
        clock=clock,
        sleep=clock.sleep,
        progress=lambda s: None,
        poll_seconds=60,
        **kw,
    )


def reqs(n: int) -> list[JudgeRequest]:
    return [JudgeRequest(f"c{k}", f"case{k}", f"user {k}") for k in range(n)]


# ---------------------------------------------------------------------- request and parsing


def test_gemini_request_same_prompt_and_schema() -> None:
    params = GJ.GeminiJudge(run_label="x").params("u")
    config = params["config"]
    assert params["model"] == "gemini-4-carbon"
    assert config["system_instruction"] == JUDGE_SYSTEM
    assert config["response_schema"] == GJ.openapi_schema(JUDGE_SCHEMA)
    assert GJ.gemini_request("u", "m", 1, 0.0)["config"]["response_json_schema"] == JUDGE_SCHEMA
    assert config["temperature"] == 0.0 and config["max_output_tokens"] == 16000
    assert params["contents"][0]["parts"][0]["text"] == "u"


def test_schema_field_and_schema_problem() -> None:
    params = GJ.gemini_request("u", "gemini-4-carbon", 100, 0.0, "response_schema")
    schema = params["config"]["response_schema"]
    assert "response_json_schema" not in params["config"]
    assert "additionalProperties" not in json.dumps(schema)
    assert schema["required"] == ["verdicts", "headline"]
    with pytest.raises(ValueError):
        GJ.gemini_request("u", "m", 100, 0.0, "schema")
    assert GJ.schema_problem(ANSWER) is None
    assert "top-level" in str(GJ.schema_problem({"sentence_verdicts": [], "headline": "x"}))
    assert "headline" in str(GJ.schema_problem({"verdicts": [], "headline": "not_stated"}))
    bad_item = {"verdicts": ["S01"], "headline": {"reason": "r", "label": "not_stated"}}
    assert "verdict item" in str(GJ.schema_problem(bad_item))
    bad_label = {
        "verdicts": [{"sentence_id": "S01", "reason": "r", "verdict": "fine"}],
        "headline": {"reason": "r", "label": "not_stated"},
    }
    assert "verdict 'fine'" in str(GJ.schema_problem(bad_label))


def test_parse_entry() -> None:
    ok = GJ.parse_entry(
        "a",
        {"model": "m", "content": json.dumps(ANSWER), "stop_reason": "STOP"},
        cached=False,
        batch=True,
        cost=0.1,
    )
    assert ok.data == ANSWER and ok.error is None and ok.batch
    cut = GJ.parse_entry(
        "a", {"content": "{", "stop_reason": "MAX_TOKENS"}, cached=False, batch=False, cost=0.0
    )
    assert cut.data is None and cut.error == "finish_reason MAX_TOKENS"
    bad = GJ.parse_entry("a", {"content": "[1]"}, cached=False, batch=False, cost=0.0)
    assert str(bad.error).startswith("output does not match the judge schema")


# ---------------------------------------------------------------------- deadline


def test_deadline_times() -> None:
    noon = GJ.deadline_on(dt.date(2026, 11, 28))
    assert noon == dt.datetime(2026, 11, 28, 18, 0, tzinfo=dt.UTC)  # CST = UTC-6
    assert GJ.utc_day_stop(T0) == dt.datetime(2026, 11, 23, 23, 45, tzinfo=dt.UTC)
    assert GJ.parse_deadline("12:30", now=T0) == dt.datetime(2026, 11, 23, 18, 30, tzinfo=dt.UTC)
    assert GJ.parse_deadline("2026-11-28T09:00", now=T0).hour == 15
    assert GJ.parse_deadline("2026-11-28T09:00:00+00:00").hour == 9


def test_standard_run_caches_and_logs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(paths, "RUNS_DIR", tmp_path / "runs")
    client = FakeClient()
    j = judge(tmp_path, client, Clock(T0))
    out = j.run(reqs(2))
    assert {k: v.data for k, v in out.items()} == {"c0": ANSWER, "c1": ANSWER}
    assert sorted(client.generated) == ["case0", "case1"]
    again = j.run(reqs(2))
    assert all(r.cached for r in again.values()) and len(client.generated) == 2
    dup = [JudgeRequest("d1", "x1", "same"), JudgeRequest("d2", "x2", "same")]
    both = j.run(dup)
    assert client.generated[-1] == "x1" and len(client.generated) == 3
    assert both["d2"].data == ANSWER and both["d2"].cached and both["d2"].cost_usd == 0.0
    rows = [json.loads(x) for x in (tmp_path / "runs/t/llm_calls.jsonl").read_text().splitlines()]
    assert len(rows) == 6 and rows[0]["model"] == "gemini-4-carbon"
    assert rows[-1]["copy_of"] == "d1"
    assert rows[0]["temperature"] == 0.0 and len(rows[0]["prompt_sha256"]) == 64


def test_batch_deadline_falls_back_to_standard(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A short deadline (5 minutes): the batch never finishes, so it is cancelled at the
    deadline, its one finished answer is kept, and the other two run on the standard API."""
    monkeypatch.setattr(paths, "RUNS_DIR", tmp_path / "runs")
    clock = Clock(T0)
    client = FakeClient(finished=("c1",))
    j = judge(tmp_path, client, clock, deadline=T0 + dt.timedelta(minutes=5))
    out = GJ.run_batch_with_deadline(j, reqs(3))
    assert client.api.batches.cancelled == ["batches/x"]
    assert len(client.submitted) == 3
    assert out["c1"].batch and not out["c0"].batch and out["c0"].data == ANSWER
    assert sorted(client.generated) == ["case0", "case2"]
    assert j.report["cancelled_at_deadline"] and j.report["standard_fallback"] == 2
    assert out["c1"].cost_usd == pytest.approx((1000 * 1.0 + 200 * 5.0) / 1e6)
    assert T0 + dt.timedelta(minutes=5) <= clock.now < GJ.utc_day_stop(T0)


def test_invalid_batch_answers_rerun_on_standard(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A batch answer that does not match the schema is not kept or cached: it is re-sent on
    the standard API; an invalid cached answer counts as a miss."""
    monkeypatch.setattr(paths, "RUNS_DIR", tmp_path / "runs")

    class Mixed(FakeClient):
        def collect_batch(self, name: str) -> tuple[Any, dict[str, Any]]:
            _, good = FakeClient(finished=("c0",)).collect_batch(name)
            bad = {
                "candidates": [
                    {
                        "content": {"parts": [{"text": json.dumps({"sentence_verdicts": []})}]},
                        "finish_reason": "STOP",
                    }
                ],
                "usage_metadata": {"prompt_token_count": 10, "candidates_token_count": 5},
            }
            return None, {"c0": good["c0"], "c1": bad}

        def batch_state(self, name: str) -> str:
            return "JOB_STATE_SUCCEEDED"

    client = Mixed()
    j = judge(tmp_path, client, Clock(T0), batch=True)
    out = j.run(reqs(2))
    assert out["c0"].batch and not out["c1"].batch and out["c1"].data == ANSWER
    assert client.generated == ["case1"] and j.report["batch_invalid"] == 1
    assert out["c1"].retried and not out["c0"].retried  # the standard re-send is the retry
    logged = [json.loads(x) for x in (tmp_path / "runs/t/llm_calls.jsonl").read_text().splitlines()]
    assert [r["custom_id"] for r in logged if r.get("retry")] == ["c1"]
    cache = ResponseCache(tmp_path / "c.sqlite")
    params = j.params("user 9")
    cache.put(params_hash(params), {"model": "m", "content": "{}", "stop_reason": "STOP"})
    fresh = FakeClient()
    again = judge(tmp_path, fresh, Clock(T0))
    assert again.run([JudgeRequest("c9", "case9", "user 9")])["c9"].data == ANSWER
    assert fresh.generated == ["case9"]


def test_deadline_passed_and_day_stop(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(paths, "RUNS_DIR", tmp_path / "runs")
    client = FakeClient()
    late = judge(tmp_path, client, Clock(T0), batch=True, deadline=T0 - dt.timedelta(minutes=1))
    out = late.run(reqs(1))
    assert client.submitted == [] and client.generated == ["case0"] and out["c0"].data
    too_late = judge(
        tmp_path, FakeClient(), Clock(T0), deadline=dt.datetime(2026, 11, 24, 1, tzinfo=dt.UTC)
    )
    with pytest.raises(ValueError, match="UTC-day stop"):
        GJ.check_deadline(too_late)
    night = Clock(dt.datetime(2026, 11, 23, 23, 50, tzinfo=dt.UTC))
    blocked = judge(tmp_path, FakeClient(), night, cache=False)
    res = blocked.run(reqs(1))["c0"]
    assert res.data is None and "UTC-day stop" in str(res.error)
    default = judge(tmp_path, FakeClient(), Clock(T0))
    assert GJ.check_deadline(default) == dt.datetime(2026, 11, 23, 18, 0, tzinfo=dt.UTC)


class Overloaded(Exception):
    code = 503


def test_standard_retries_transient_errors(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(paths, "RUNS_DIR", tmp_path / "runs")

    class Flaky(FakeClient):
        def __init__(self, failures: int) -> None:
            super().__init__()
            self.failures = failures

        def generate(self, request: dict[str, Any], **kw: Any) -> FakeReply:
            if self.failures:
                self.failures -= 1
                raise Overloaded()
            return super().generate(request, **kw)

    clock = Clock(T0)
    ok = judge(tmp_path, Flaky(2), clock, cache=False).run(reqs(1))["c0"]
    assert ok.data == ANSWER and clock.now == T0 + dt.timedelta(seconds=75)
    down = judge(tmp_path, Flaky(9), Clock(T0), cache=False).run(reqs(1))["c0"]
    assert down.data is None and "503" in str(down.error)
    assert GJ.is_transient(Overloaded()) and not GJ.is_transient(ValueError())


# ---------------------------------------------------------------------- measures


def relabel(j: Any, name: str) -> Any:
    j.judge = name
    for v in j.verdicts:
        v.judge = name
    return j


def test_two_judge_agreement() -> None:
    g = relabel(judged_for(5, ["supported", "supported", "unsupported"]), "gemini")
    o = judged_for(5, ["supported", "unsupported", "unsupported"])
    agree = M.judge_agreement([g, o], "gemini", "opus")
    assert agree["judges"] == ["gemini", "opus"] and agree["agree"] == 2
    assert agree["by_label"]["supported"] == {"either": 2, "both": 1, "pct": 50.0}
    assert agree["by_label"]["unsupported"]["pct"] == 50.0
    assert agree["confusion"]["supported"]["unsupported"] == 1
    assert agree["by_arm"]["5"]["supported_pct_gemini"] == pytest.approx(66.7)
    (d,) = agree["disagreements"]
    assert d["gemini"] == "supported" and d["opus"] == "unsupported"


def test_gemini_costs_and_projection() -> None:
    table = gemini_price_table(load_prices(), dt.date(2026, 11, 28))
    assert M.priced_model(table, "gemini-4-carbon-001") == "gemini-4-carbon"
    usage = {"input_tokens": 1_000_000, "output_tokens": 0}
    nov = M.usage_cost(usage, "gemini-4-carbon", batch=True, on=dt.date(2026, 11, 28))
    dec = M.usage_cost(usage, "gemini-4-carbon", batch=True, on=dt.date(2026, 12, 1))
    assert nov == pytest.approx(1.0) and dec == pytest.approx(2.0)
    g = judged_for(5, ["supported", "supported"])
    relabel(g, "gemini").model = "gemini-4-carbon"
    rows = M.judge_cost_rows([g, judged_for(5, ["supported"])])
    gem = next(r for r in rows if r["judge"] == "gemini" and r["arm"] == "all")
    assert gem["sentences_per_summary"] == 2 and gem["batch_usd_per_sentence"] > 0
    proj = {(p["plan"], p["prices"], p["pricing"]): p for p in gemini_projections(rows)}
    full_nov = proj[("full", "november", "batch")]
    assert full_nov["summaries"] == 310 * 12
    assert proj[("full", "december", "batch")]["total_usd"] == pytest.approx(
        2 * full_nov["total_usd"], rel=0.01
    )
    claude = projections([result(1)], rows)
    assert all(p["judge_opus"] > 0 for p in claude)  # the Opus row, not Gemini's


# ---------------------------------------------------------------------- stop signals


def test_signals_with_two_judges(tmp_path: Path) -> None:
    folder = bench(tmp_path)
    results = [result(5, 1), result(3, 1)]
    proj = [
        {"plan": "full", "pricing": "batch", "total_usd": 50, "within_ceiling": True},
        {"plan": "full", "pricing": "standard", "total_usd": 90, "within_ceiling": True},
    ]
    gproj = [
        {
            "plan": "full",
            "prices": "november",
            "pricing": "batch",
            "total_usd": 20,
            "within_ceiling": True,
        },
        {
            "plan": "full",
            "prices": "december",
            "pricing": "batch",
            "total_usd": 40,
            "within_ceiling": True,
        },
    ]
    gem = [
        relabel(judged_for(5, ["supported"] * 20), "gemini"),
        relabel(judged_for(3, ["supported"] * 20), "gemini"),
    ]
    opus = [
        judged_for(5, ["supported"] * 18 + ["unsupported"] * 2),
        judged_for(3, ["supported"] * 20),
    ]
    signals = {
        s.number: s
        for s in PC.stop_signals(results, gem + opus, folder, proj, "gemini", "opus", gproj)
    }
    assert signals[2].judge == "gemini" and signals[2].passed
    assert "November" in signals[10].value and signals[10].passed
    cmp = PC.judge_comparison(results, gem + opus, "gemini", "opus")
    assert cmp.gap == 10.0 and cmp.flips == [2, 9] and cmp.stop
    text = PC.render(list(signals.values()), comparison=cmp)
    assert "Second judge (opus)" in text and "STOP: the judges differ" in text
    agreeing = [judged_for(5, ["supported"] * 20), judged_for(3, ["supported"] * 20)]
    same = PC.judge_comparison(results, gem + agreeing, "gemini", "opus")
    assert not same.stop and same.gap == 0.0
    over = PC.s10_cost(proj, [dict(gproj[0], within_ceiling=False)])
    assert over.passed is False
    alone = PC.judge_comparison(results, gem, "gemini", "opus")
    assert not alone.measurable and not alone.stop
    no_primary = PC.judge_comparison(results, opus, "gemini", "opus")
    assert not no_primary.measurable and not no_primary.stop


# ---------------------------------------------------------------------- scorer wiring


class LabelBackend:
    def __init__(self, name: str, label: str) -> None:
        self.name = name
        self.model = f"{name}-model"
        self.label = label

    def run(self, requests: Any) -> dict[str, Any]:
        from veritum.scoring.judge import JudgeResponse

        return {r.custom_id: JudgeResponse(r.custom_id, ANSWER, self.model) for r in requests}


def test_run_judges_reuse_and_split_labels(monkeypatch: pytest.MonkeyPatch) -> None:
    labels: list[str] = []

    def fake(name: str, label: str, opts: dict[str, Any]) -> LabelBackend:
        labels.append(label)
        return LabelBackend(name, label)

    monkeypatch.setattr(SC, "make_judge", fake)
    items = [
        SummaryItem(
            a, r, "V1", ITEM, "q", [SentenceItem("S01", "t", ["L01"], Evidence(items=[{}]))]
        )
        for a in (3, 5)
        for r in (1, 2)
    ]
    saved = [judged_for(5, ["unsupported"])]
    judged, models = SC.run_judges(
        items, ["gemini", "opus"], "s7-pilot-judge", {}, split=True, reuse=saved
    )
    # Within a run, arm 5 is judged before arm 3, whose identical summary reuses it.
    assert labels == [
        "s7-pilot-judge-gemini-arm5-r1",
        "s7-pilot-judge-gemini-arm3-r1",
        "s7-pilot-judge-gemini-arm5-r2",
        "s7-pilot-judge-gemini-arm3-r2",
    ]
    arm3 = [j for j in judged if j.judge == "gemini" and j.arm == 3]
    assert all(not j.requested and j.sentences_reused == 1 for j in arm3)
    assert arm3[0].verdicts[0].reused_from == "arm5-r1-V1:S01"
    assert arm3[0].headline_reused_from == "arm5-r1-V1"
    assert models == {"gemini": "gemini-model", "opus": "claude-opus-5-5"}
    assert [j.judge for j in judged].count("gemini") == 4 and judged[-1] is saved[0]
    assert SC.judge_label("p", "opus") == "p-opus"
