"""Summary-model robustness check (post hoc): the summary model switch (Gemini caller), the
frozen-request regression helpers and the resummarize runner (no API calls: fake Gemini clients,
synthetic data)."""

from __future__ import annotations

import datetime as dt
import json
from pathlib import Path
from typing import Any

import pytest
from summary_fakes import make_report

from veritum import paths
from veritum.arms import robustness as RB
from veritum.arms.runner import CostLimitReached
from veritum.arms.schema import ArmResult, load_results, save_result
from veritum.llm.prices import TokenUsage, gemini_price_table, load_prices
from veritum.summary import frozen_check as FC
from veritum.summary import gemini_caller as GC
from veritum.summary import pipeline
from veritum.summary.llm import CallLog, LLMRequest, MessagesCaller, ResponseCache
from veritum.summary.prompts import MODEL, SCHEMAS, SYSTEMS, request_params

T0 = dt.datetime(2026, 11, 28, 19, 0, tzinfo=dt.UTC)  # 13:00 in Chicago (CST)
SUMMARY = {"sentences": [{"text": "Hotspot.", "cites": ["L01"], "kind": "finding"}]}


class Clock:
    def __init__(self, start: dt.datetime) -> None:
        self.now = start

    def __call__(self) -> dt.datetime:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.now += dt.timedelta(seconds=seconds)


def response(text: str, reason: str = "STOP") -> dict[str, Any]:
    return {
        "candidates": [{"content": {"parts": [{"text": text}]}, "finish_reason": reason}],
        "usage_metadata": {"prompt_token_count": 1000, "candidates_token_count": 200},
        "model_version": "gemini-4-carbon",
        "response_id": "r",
    }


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


class FakeClient:
    """The GeminiGuardedClient surface the caller uses. `ends` False: the batch never finishes
    on its own (it ends when cancelled, with `finished` answered)."""

    def __init__(
        self,
        finished: tuple[str, ...] | None = None,
        ends: bool = True,
        answers: dict[str, dict[str, Any]] | None = None,
    ) -> None:
        self.batches = FakeBatches()
        self.finished = finished
        self.ends = ends
        self.answers = answers or {}
        self.generated: list[str] = []
        self.submitted: list[dict[str, Any]] = []
        self.ledger = type("L", (), {"prices": gemini_price_table(load_prices(), T0.date())})()

    def _api(self) -> Any:
        return self

    def _billed_model(self, returned: str | None, requested: str) -> str:
        return returned or requested

    def generate(self, request: dict[str, Any], *, step: str, case_id: str | None) -> FakeReply:
        self.generated.append(str(case_id))
        return FakeReply(json.dumps(SUMMARY))

    def submit_batch(self, items: Any, **kw: Any) -> str:
        self.submitted += list(items)
        return "batches/x"

    def batch_state(self, name: str) -> str:
        if self.ends:
            return "JOB_STATE_SUCCEEDED"
        return "JOB_STATE_CANCELLED" if self.batches.cancelled else "JOB_STATE_RUNNING"

    def collect_batch(self, name: str) -> tuple[Any, dict[str, Any]]:
        ids = [i["custom_id"] for i in self.submitted]
        done = ids if self.finished is None else list(self.finished)
        return None, {c: self.answers.get(c, response(json.dumps(SUMMARY))) for c in done}


def requests(n: int) -> list[LLMRequest]:
    return [
        LLMRequest(
            f"r{k}-summarizer", "summarizer", request_params("summarizer", f"u{k}"), "p", f"c{k}"
        )
        for k in range(n)
    ]


def caller(tmp_path: Path, client: FakeClient, clock: Clock, **kw: Any) -> GC.GeminiCaller:
    return GC.GeminiCaller(
        client=client,
        cache=ResponseCache(tmp_path / "c.sqlite"),
        log=CallLog(tmp_path / "runs/t/llm_calls.jsonl"),
        run_label="t",
        clock=clock,
        sleep=clock.sleep,
        progress=lambda s: None,
        poll_seconds=60,
        **kw,
    )


# ---------------------------------------------------------------------- translation


def test_gemini_params_same_prompt_and_schema() -> None:
    for role in ("summarizer", "revision", "verifier"):
        claude = request_params(role, "the user text")  # type: ignore[arg-type]
        g = GC.gemini_params(claude)
        assert g["model"] == "gemini-4-carbon"
        assert g["contents"] == [{"role": "user", "parts": [{"text": "the user text"}]}]
        assert g["config"]["system_instruction"] == SYSTEMS[role]  # type: ignore[index]
        assert g["config"]["max_output_tokens"] == 16000
        assert g["config"]["response_mime_type"] == "application/json"
        schema = g["config"]["response_schema"]
        assert "additionalProperties" not in json.dumps(schema)
        full = json.loads(json.dumps(SCHEMAS[role]).replace(', "additionalProperties": false', ""))  # type: ignore[index]
        assert schema == full
        assert "temperature" not in g["config"] and "thinking_config" not in g["config"]


def test_parse_entry_errors_without_retry() -> None:
    req = requests(1)[0]
    ok = GC.parse_entry(
        req,
        {"content": json.dumps(SUMMARY), "stop_reason": "STOP"},
        cached=False,
        batch=True,
        cost=1,
    )
    assert ok.data == SUMMARY and ok.error is None and ok.cost_usd == 1
    cut = GC.parse_entry(
        req, {"content": "{", "stop_reason": "MAX_TOKENS"}, cached=False, batch=True, cost=1
    )
    assert cut.error == "finish_reason MAX_TOKENS" and cut.data is None
    bad = GC.parse_entry(
        req, {"content": "[1]", "stop_reason": "STOP"}, cached=True, batch=False, cost=1
    )
    assert bad.error == "output is not a JSON object" and bad.cost_usd == 0.0


# ---------------------------------------------------------------------- caller


def test_batch_caches_logs_and_prices(tmp_path: Path) -> None:
    clock = Clock(T0)
    client = FakeClient(answers={"r1-summarizer": response("{", "MAX_TOKENS")})
    c = caller(tmp_path, client, clock, deadline=T0 + dt.timedelta(hours=4))
    out = c.call_many(requests(2))
    assert out["r0-summarizer"].data == SUMMARY and out["r0-summarizer"].batch
    assert out["r0-summarizer"].cost_usd == pytest.approx((1000 * 1.0 + 200 * 5.0) / 1e6)
    assert out["r1-summarizer"].error == "finish_reason MAX_TOKENS"
    assert client.generated == []  # an invalid answer is not re-sent
    assert c.report[0]["standard_fallback"] == 0
    rows = [json.loads(x) for x in (tmp_path / "runs/t/llm_calls.jsonl").read_text().splitlines()]
    assert {r["model_requested"] for r in rows} == {"gemini-4-carbon"}
    assert rows[0]["request_key"] != rows[0]["claude_request_key"]
    assert rows[0]["settings"]["api"] == "gemini" and rows[0]["batch_id"] == "batches/x"
    again = c.call_many(requests(2))  # cached (the failed answer too, as for Claude)
    assert all(r.cached for r in again.values()) and len(client.submitted) == 2


def test_deadline_cancels_and_runs_the_rest_standard(tmp_path: Path) -> None:
    clock = Clock(T0)
    client = FakeClient(finished=("r1-summarizer",), ends=False)
    c = caller(tmp_path, client, clock, deadline=T0 + dt.timedelta(minutes=5))
    out = c.call_many(requests(3))
    assert client.batches.cancelled == ["batches/x"]
    assert out["r1-summarizer"].batch and not out["r0-summarizer"].batch
    assert sorted(client.generated) == ["c0", "c2"]
    assert c.report[0]["cancelled_at_deadline"] and c.report[0]["standard_fallback"] == 2


def test_errored_batch_result_is_not_resent(tmp_path: Path) -> None:
    clock = Clock(T0)
    client = FakeClient(finished=("r0-summarizer",))
    out = caller(tmp_path, client, clock).call_many(requests(2))
    assert out["r1-summarizer"].error == "batch result missing" and client.generated == []


def test_nothing_sent_after_the_stop(tmp_path: Path) -> None:
    late = dt.datetime(2026, 11, 30, 23, 50, tzinfo=dt.UTC)
    with pytest.raises(RuntimeError, match="past the Gemini stop"):
        caller(tmp_path, FakeClient(), Clock(late)).call_many(requests(1))
    with pytest.raises(ValueError, match="after the stop"):
        GC.check_deadline(T0 + dt.timedelta(hours=6), now=T0)  # 19:00 Chicago > 17:45
    assert GC.check_deadline(T0 + dt.timedelta(hours=4), now=T0)


# ---------------------------------------------------------------------- model selection


def test_model_config_default_is_claude(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    assert pipeline.configured_model() == MODEL
    assert pipeline.configured_model(tmp_path / "missing.yaml") == MODEL
    cfg = tmp_path / "m.yaml"
    cfg.write_text("model: gemini-4-carbon\n")
    assert pipeline.configured_model(cfg) == "gemini-4-carbon"
    cfg.write_text("model: gpt-9\n")
    with pytest.raises(ValueError):
        pipeline.configured_model(cfg)
    from veritum.llm import client as LC
    from veritum.llm import costs as LS
    from veritum.scoring import gemini_judge as GJ

    monkeypatch.setattr(paths, "RUNS_DIR", tmp_path / "runs")
    monkeypatch.setattr(pipeline, "ResponseCache", lambda: ResponseCache(tmp_path / "c.sqlite"))
    monkeypatch.setattr(LC, "GuardedClient", lambda **kw: ("claude", kw["run_id"]))
    monkeypatch.setattr(LS.Ledger, "default", classmethod(lambda cls, config: None))
    monkeypatch.setattr(GJ, "gemini_client", lambda label, cap: ("gemini", label, cap))
    claude = pipeline.make_caller("t")
    assert isinstance(claude, MessagesCaller) and claude.client == ("claude", "t")
    g = pipeline.make_caller("t", model="gemini-4-carbon", batch=True, max_usd=1.0)
    assert isinstance(g, GC.GeminiCaller) and g.client == ("gemini", "t", 1.0) and g.batch


def test_pipeline_runs_on_the_gemini_caller(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Arm 3 end to end through GeminiCaller: the pipeline's requests are translated."""
    monkeypatch.setattr(paths, "RUNS_DIR", tmp_path / "runs")
    client = FakeClient()
    c = caller(tmp_path, client, Clock(T0))
    [(released, state)] = pipeline.summarize_reports(
        [make_report()], verify=False, run_label="t", caller=c
    )
    assert [s.text for s in released.summary] == ["Hotspot."]
    assert released.models[-1] == "gemini-4-carbon" or "gemini-4-carbon" in released.models
    sent = client.submitted[0]["request"]
    assert sent["config"]["system_instruction"] == SYSTEMS["summarizer"]


# ---------------------------------------------------------------------- frozen check


def test_frozen_check_cache_only(tmp_path: Path) -> None:
    report = make_report()
    cache = ResponseCache(tmp_path / "c.sqlite")
    out = FC.frozen_check([report], cache=cache, verify=False)
    assert not out["identical"] and out["misses"][0]["role"] == "summarizer"
    key = out["misses"][0]["key"]
    cache.put(key, {"model": MODEL, "content": json.dumps(SUMMARY), "usage": {}})
    log = tmp_path / "calls.jsonl"
    log.write_text(json.dumps({"role": "summarizer", "request_key": key}) + "\n")
    out = FC.frozen_check([report], cache=cache, verify=False, calls_logs=[log])
    assert out["cache_hits"] == {"summarizer": 1} and out["summarizer_keys_in_frozen_logs"] == "1/1"
    # The resistance line is not mentioned: the revision round runs; cache it too.
    assert [m["role"] for m in out["misses"]] == ["revision"]
    answer = {"revisions": [], "new_sentences": []}
    cache.put(out["misses"][0]["key"], {"model": MODEL, "content": json.dumps(answer), "usage": {}})
    out = FC.frozen_check([report], cache=cache, verify=False)
    assert out["identical"] and out["cache_hits"] == {"summarizer": 1, "revision": 1}


def test_scripted_request_keys_cover_every_stage(tmp_path: Path) -> None:
    seen = FC.scripted_request_keys([make_report()])
    roles = [(s["verify"], s["role"]) for s in seen]
    assert roles == [
        ("True", "summarizer"),
        ("True", "verifier"),
        ("True", "revision"),
        ("True", "verifier"),
        ("False", "summarizer"),
        ("False", "revision"),
    ]
    assert seen == FC.scripted_request_keys([make_report()])  # deterministic
    cache = ResponseCache(tmp_path / "c.sqlite")
    cache.put(seen[0]["key"], {"model": MODEL, "content": json.dumps(SUMMARY), "usage": {}})
    ro = FC.ReadOnlyCache(tmp_path / "c.sqlite")
    assert ro.get(seen[0]["key"])["content"] == json.dumps(SUMMARY)  # type: ignore[index]
    with pytest.raises(RuntimeError):
        ro.put("k", {})


# ---------------------------------------------------------------------- resummarize


def test_sample_names_seeded() -> None:
    names = [f"v{k:03d}" for k in range(310)]
    a = RB.sample_names(names, 50, 7)
    assert (
        a == RB.sample_names(list(reversed(names)), 50, 7) and a == sorted(a) and len(set(a)) == 50
    )
    assert a != RB.sample_names(names, 50, 8)
    with pytest.raises(ValueError):
        RB.sample_names(names[:3], 5, 1)


def arm4(name: str) -> ArmResult:
    report = make_report(report_id=f"VR-{name}").model_dump(mode="json")
    return ArmResult(
        arm=4, run=1, item_id=f"I-{name}", name=name, run_label="s9", status="ok", report=report
    )


def test_run_resummarize(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(paths, "RUNS_DIR", tmp_path / "runs")
    src = tmp_path / "s9"
    for k in range(6):
        save_result(src, arm4(f"v{k}"))
    client = FakeClient()
    made: list[tuple[str, dict[str, Any]]] = []
    spent = {"usd": 0.0}

    def fake_caller(label: str, **kw: Any) -> GC.GeminiCaller:
        made.append((label, kw))
        spent["usd"] += 1.0
        return caller(tmp_path, client, Clock(T0), use_cache=kw["cache"])

    opts = RB.Resummarize(
        from_dir=src,
        out_dir=tmp_path / "out",
        prefix="s10b-gemini",
        model="gemini-4-carbon",
        seed=3,
        n=4,
        max_usd=6.0,
        progress=lambda s: None,
        make_caller=fake_caller,
        cost_so_far=lambda p: spent["usd"],
    )
    summary = RB.run_resummarize(opts)
    assert [m[0] for m in made] == ["s10b-gemini-arm5-r1", "s10b-gemini-arm3-r1"]
    assert made[0][1]["max_usd"] == 6.0 and made[1][1]["max_usd"] == 5.0
    assert made[0][1]["cache"] is False and made[1][1]["cache"] is True
    sample = json.loads((tmp_path / "out/sample.json").read_text())
    assert sample["seed"] == 3 and sample["population"] == 6 and len(sample["names"]) == 4
    saved = load_results(tmp_path / "out")
    assert sorted({(r.arm, r.run) for r in saved}) == [(3, 1), (4, 1), (5, 1)]
    assert summary["arms"]["5"]["ok"] == 4 and summary["arms"]["3"]["ok"] == 4
    # Arm 3's first summary is arm 5's (one summarizer batch for both arms).
    assert sum(i["custom_id"].endswith("summarizer") for i in client.submitted) == 4
    spent["usd"] = 6.0
    with pytest.raises(CostLimitReached):
        RB.run_resummarize(opts)


class MutatingClient(FakeClient):
    """Edits what it is given in place, as the google-genai SDK edits response_schema."""

    def submit_batch(self, items: Any, **kw: Any) -> str:
        for i in items:
            i["request"]["config"]["response_schema"]["mutated"] = True
        return super().submit_batch(items, **kw)


def test_client_gets_a_copy_and_keys_are_of_the_request_as_built(tmp_path: Path) -> None:
    clock = Clock(T0)
    client = MutatingClient()
    c = caller(tmp_path, client, clock)
    c.call_many(requests(1))
    built = GC.gemini_params(requests(1)[0].params)
    rows = [json.loads(x) for x in (tmp_path / "runs/t/llm_calls.jsonl").read_text().splitlines()]
    assert rows[0]["request_key"] == GC.params_hash(built)
    assert c.cache.get(GC.params_hash(built)) is not None


def test_sdk_processed_key_lookup(tmp_path: Path) -> None:
    built = GC.gemini_params(requests(1)[0].params)
    key = GC.sdk_processed_key(built)
    assert key != GC.params_hash(built)
    assert "property_ordering" not in json.dumps(built)  # not edited
    cache = ResponseCache(tmp_path / "c.sqlite")
    cache.put(
        key, {"model": "gemini-4-carbon", "content": json.dumps(SUMMARY), "stop_reason": "STOP"}
    )
    client = FakeClient()
    plain = caller(tmp_path, client, Clock(T0))
    plain.cache = cache
    assert not plain.call_many(requests(1))["r0-summarizer"].cached  # sent
    fresh = ResponseCache(tmp_path / "d.sqlite")
    fresh.put(
        key, {"model": "gemini-4-carbon", "content": json.dumps(SUMMARY), "stop_reason": "STOP"}
    )
    reading = caller(tmp_path, FakeClient(), Clock(T0), read_sdk_keys=True)
    reading.cache = fresh
    res = reading.call_many(requests(1))["r0-summarizer"]
    assert res.cached and res.data == SUMMARY
