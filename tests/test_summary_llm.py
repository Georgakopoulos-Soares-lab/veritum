"""Response cache, call log, single and batch callers (fake clients, no API)."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from veritum.summary.llm import (
    BatchCaller,
    CallLog,
    LLMRequest,
    MessagesCaller,
    ResponseCache,
    parse_entry,
)
from veritum.summary.prompts import prompt_sha256, request_params


def _message(text: str, stop: str = "end_turn") -> Any:
    usage = SimpleNamespace(
        input_tokens=1000,
        output_tokens=200,
        cache_creation_input_tokens=0,
        cache_read_input_tokens=0,
        cache_creation=None,
        inference_geo=None,
    )
    return SimpleNamespace(
        content=[
            SimpleNamespace(type="thinking", thinking=""),
            SimpleNamespace(type="text", text=text),
        ],
        model="claude-sonnet-5-5",
        usage=usage,
        stop_reason=stop,
        id="msg_1",
    )


class FakeClient:
    def __init__(self) -> None:
        self.sent: list[dict[str, Any]] = []
        self.batches: list[list[dict[str, Any]]] = []

    def create_message(self, params: dict[str, Any], **_: Any) -> Any:
        self.sent.append(params)
        return _message(json.dumps({"sentences": []}))

    def submit_batch(self, requests: list[dict[str, Any]], **_: Any) -> str:
        self.batches.append(requests)
        return "batch_1"

    def batch_status(self, _id: str) -> Any:
        return SimpleNamespace(processing_status="ended")

    def collect_batch(self, _id: str) -> None:
        return None

    def batch_messages(self, _id: str) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for r in self.batches[-1]:
            out[r["custom_id"]] = (
                _message('{"sentences": []}') if r["custom_id"] != "bad" else "errored"
            )
        return out


def _request(cid: str = "r0000-summarizer", user: str = "report text") -> LLMRequest:
    return LLMRequest(
        cid, "summarizer", request_params("summarizer", user), prompt_sha256("summarizer"), "case-1"
    )


def test_request_params_have_no_sampling_parameters() -> None:
    params = request_params("verifier", "x")
    assert not {"temperature", "top_p", "top_k", "tool_choice"} & set(params)
    assert params["output_config"]["format"]["type"] == "json_schema"
    assert (
        len({prompt_sha256("summarizer"), prompt_sha256("revision"), prompt_sha256("verifier")})
        == 3
    )


def test_cache_and_log(tmp_path: Path) -> None:
    client = FakeClient()
    log_path = tmp_path / "calls.jsonl"
    caller = MessagesCaller(client, ResponseCache(tmp_path / "c.sqlite"), CallLog(log_path))
    first = caller.call_many([_request()])["r0000-summarizer"]
    second = caller.call_many([_request()])["r0000-summarizer"]
    assert len(client.sent) == 1 and not first.cached and second.cached
    assert first.data == {"sentences": []} and first.cost_usd > 0 and second.cost_usd == 0
    fresh = MessagesCaller(client, caller.cache, CallLog(log_path), use_cache=False)
    fresh.call_many([_request()])
    assert len(client.sent) == 2
    rows = [json.loads(x) for x in log_path.read_text().splitlines()]
    assert [r["cached"] for r in rows] == [False, True, False]
    assert rows[0]["prompt_sha256"] == prompt_sha256("summarizer")
    assert rows[0]["model"] == "claude-sonnet-5-5" and rows[0]["settings"]["effort"] == "medium"


def test_parse_entry_errors() -> None:
    req = _request()
    entry = {"content": "", "usage": {}, "stop_reason": "refusal", "model": "m"}
    assert parse_entry(req, entry, cached=True, batch=False).error == "stop_reason refusal"
    entry = {"content": "not json", "usage": {}, "stop_reason": "end_turn", "model": "m"}
    assert "invalid JSON" in str(parse_entry(req, entry, cached=True, batch=False).error)


def test_batch_caller(tmp_path: Path) -> None:
    client = FakeClient()
    cache = ResponseCache(tmp_path / "c.sqlite")
    caller = BatchCaller(
        client, cache, CallLog(None), sleep=lambda _s: None, progress=lambda _m: None
    )
    out = caller.call_many([_request("a", "one"), _request("bad", "two")])
    assert out["a"].data == {"sentences": []} and out["a"].batch
    assert out["bad"].error == "batch result errored"
    again = caller.call_many([_request("a", "one")])
    assert again["a"].cached and len(client.batches) == 1
