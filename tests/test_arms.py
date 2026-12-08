"""Arms: inputs, prompts, output parsing, callers, arms 1-5 and the runner (no API calls)."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from summary_fakes import ScriptedCaller, all_supported, make_report, sentences

from veritum.arms import api_loop as L
from veritum.arms import prompts as P
from veritum.arms.calls import BatchCaller, CallLog, MessagesCaller, Request, parse, safe_id
from veritum.arms.inputs import ArmVariant, SliceRefusedError, load_slice
from veritum.arms.notools import arm1_request, query_block, run_arm1
from veritum.arms.output import fenced_json, parse_output
from veritum.arms.runner import prefix_cost
from veritum.arms.schema import ArmResult, UsageRow, load_results, save_result
from veritum.arms.system_arms import batch_summary, run_summary_arm, usage_rows
from veritum.arms.tools_agent import logged_calls, tool_run_id, turn_usage
from veritum.collector.collect import query_of
from veritum.summary.llm import ResponseCache
from veritum.tools.base import ToolContext

MANIFEST_HEAD = "set\tslice\titem_id\tsample_id\tchrom\tstart\tref\talt\thgvsc\n"
TSV_HEAD = "id\tchrom\tpos\tref\talt\tcancer_type\tgene\tprotein_change\tsample_id\n"


def variant(name: str = "V1") -> ArmVariant:
    return ArmVariant(
        item_id=f"TCGA:S1:chr1:114713909:G:T:{name}",
        name=name,
        slice="dev",
        chrom="chr1",
        pos=114713909,
        ref="G",
        alt="T",
        cancer_type="COAD",
        gene="NRAS",
        protein_change="Q61K",
        sample_id="S1",
    )


def write_slice(folder: Path, manifest_slice: str = "dev") -> None:
    (folder / "manifest.tsv").write_text(
        MANIFEST_HEAD
        + f"dev\t{manifest_slice}\tTCGA:S1:chr1:5:G:T\tS1\tchr1\t5\tG\tT\tc.1G>T\n"
        + "report\tpilot\tTCGA:S2:chr2:7:C:A\tS2\tchr2\t7\tC\tA\t\n"
    )
    (folder / "dev.tsv").write_text(TSV_HEAD + "V1\tchr1\t5\tG\tT\tCOAD\tNRAS\tQ61K\tS1\n")
    (folder / "pilot.tsv").write_text(TSV_HEAD + "V2\tchr2\t7\tC\tA\tLUAD\tEGFR\tL858R\tS2\n")


# ---------------------------------------------------------------------- inputs


def test_load_slice_dev_and_refusals(tmp_path: Path) -> None:
    write_slice(tmp_path)
    (v,) = load_slice("dev", folder=tmp_path)
    assert (v.item_id, v.hgvsc, v.gene) == ("TCGA:S1:chr1:5:G:T", "c.1G>T", "NRAS")
    assert load_slice("dev", ["TCGA:S1:chr1:5:G:T"], folder=tmp_path) == [v]
    with pytest.raises(SliceRefusedError):
        load_slice("test", folder=tmp_path)
    with pytest.raises(SliceRefusedError):
        load_slice("pilot", folder=tmp_path)
    assert load_slice("pilot", folder=tmp_path, allow_pilot=True)[0].name == "V2"
    with pytest.raises(SliceRefusedError):
        load_slice("dev", ["nope"], folder=tmp_path)


def test_load_slice_refuses_a_row_of_another_slice(tmp_path: Path) -> None:
    write_slice(tmp_path, manifest_slice="test")
    with pytest.raises(SliceRefusedError, match="manifest slice"):
        load_slice("dev", folder=tmp_path)


# ---------------------------------------------------------------------- prompts and output


def test_prompts_share_s5_rules_and_avoid_kras_g12v() -> None:
    from veritum.summary import prompts as s5

    body = s5._RULES.split("\n", 1)[1]
    for system in (P.ARM1_SYSTEM, P.ARM2_SYSTEM):
        assert body in system
        assert "code checks rules" not in system
        assert "G12V" not in system
    assert P.prompt_sha256("arm1") != P.prompt_sha256("arm2")
    params = P.arm1_params("hi")
    assert params["output_config"]["effort"] == "medium"
    assert "temperature" not in params


def test_query_text_and_block() -> None:
    text = query_block(variant(), with_sample=True)
    assert "Gene: NRAS" in text and "Sample ID: S1" in text and "chr1:114713909:G:T" in text
    assert "Sample ID" not in query_block(variant(), with_sample=False)


def test_fenced_json_takes_the_last_block() -> None:
    text = 'x ```json\n{"a": 1}\n``` y ```json\n{"b": 2}\n```'
    assert fenced_json(text) == {"b": 2}
    assert fenced_json('{"c": 3}') == {"c": 3}
    assert fenced_json("no json") is None


def _item(lid: str, **kw: Any) -> dict[str, Any]:
    out = {
        "line_id": lid,
        "section": "known",
        "source": "CIViC",
        "source_record_id": "CIViC:EID1",
        "citations": ["CIViC:EID1"],
        "direction": "supports_oncogenic",
        "cancer_type_match": "same",
        "match_level": "none",
        "therapies": [],
        "text": "t",
    }
    out.update(kw)
    return out


def test_parse_output_keeps_or_renumbers_ids() -> None:
    q = query_of(L_variant_query(), "Q61K")
    data = {
        "evidence": [_item("L01"), _item("L02", match_level="codon")],
        "sentences": [{"text": "s", "cites": ["L02"], "kind": "finding"}],
    }
    rep = parse_output(data, report_id="r", arm=1, query=q, cancer_type="COAD")
    assert [x.line_id for x in rep.lines] == ["L01", "L02"]
    assert rep.lines[0].match_level is None and rep.lines[1].match_level == "codon"
    assert rep.summary[0].sentence_id == "S01" and rep.summary[0].cites == ["L02"]
    data["evidence"] = [_item("a"), _item("b")]
    data["sentences"] = [{"text": "s", "cites": ["b"], "kind": "finding"}]
    rep = parse_output(data, report_id="r", arm=1, query=q, cancer_type="COAD")
    assert [x.line_id for x in rep.lines] == ["L01", "L02"]
    assert rep.summary[0].cites == ["L02"] and rep.errors
    assert parse_output(None, report_id="r", arm=1, query=q, cancer_type="COAD").lines == []


def L_variant_query() -> Any:
    from veritum.arms.notools import variant_query

    return variant_query(variant())


# ---------------------------------------------------------------------- callers


def test_safe_id() -> None:
    assert safe_id("arm1-r1-V1") == "arm1-r1-V1"
    long = "arm1-r1-" + "x" * 80 + ":-"
    out = safe_id(long)
    assert len(out) == 64 and out != safe_id(long + "y")


class FakeMessage:
    def __init__(self, text: str) -> None:
        self.content = [SimpleNamespace(type="text", text=text)]
        self.model = "claude-sonnet-5-5"
        self.usage = SimpleNamespace(
            input_tokens=100,
            output_tokens=50,
            cache_creation_input_tokens=0,
            cache_read_input_tokens=0,
            cache_creation=None,
        )
        self.stop_reason = "end_turn"
        self.id = "msg_1"


class FakeClient:
    def __init__(self, text: str) -> None:
        self.text = text
        self.calls = 0

    def create_message(self, params: dict[str, Any], **kw: Any) -> FakeMessage:
        self.calls += 1
        return FakeMessage(self.text)

    def submit_batch(self, requests: list[dict[str, Any]], **kw: Any) -> str:
        self.ids = [r["custom_id"] for r in requests]
        return "b1"

    def batch_status(self, batch_id: str) -> Any:
        return SimpleNamespace(processing_status="ended")

    def collect_batch(self, batch_id: str) -> None:
        return None

    def batch_messages(self, batch_id: str) -> dict[str, Any]:
        return {i: FakeMessage(self.text) for i in self.ids}


def _request() -> Request:
    return Request("c1", "arm1", P.arm1_params("u"), "sha", "case")


def test_messages_caller_caches_and_logs(tmp_path: Path) -> None:
    client = FakeClient('{"evidence": [], "sentences": []}')
    log = CallLog(tmp_path / "calls.jsonl")
    caller = MessagesCaller(client, ResponseCache(tmp_path / "c.sqlite"), log)
    first = caller.call_many([_request()])["c1"]
    second = caller.call_many([_request()])["c1"]
    assert client.calls == 1 and first.cost_usd > 0 and second.cached and second.cost_usd == 0
    fresh = MessagesCaller(client, ResponseCache(tmp_path / "c.sqlite"), log, use_cache=False)
    fresh.call_many([_request()])
    assert client.calls == 2
    rows = [json.loads(x) for x in (tmp_path / "calls.jsonl").read_text().splitlines()]
    assert len(rows) == 3 and rows[0]["role"] == "arm1" and rows[0]["effort"] == "medium"


def test_batch_caller(tmp_path: Path) -> None:
    client = FakeClient('{"evidence": [], "sentences": []}')
    caller = BatchCaller(
        client, ResponseCache(tmp_path / "c.sqlite"), CallLog(None), progress=lambda s: None
    )
    res = caller.call_many([_request()])["c1"]
    assert res.batch and res.data == {"evidence": [], "sentences": []}


def test_parse_flags_bad_output() -> None:
    entry = {"content": "not json", "usage": {}, "model": "claude-sonnet-5-5"}
    assert parse(_request(), entry, cached=True, batch=False).error
    entry = {"content": "{}", "usage": {}, "stop_reason": "max_tokens"}
    assert "max_tokens" in (parse(_request(), entry, cached=True, batch=False).error or "")


# ---------------------------------------------------------------------- arm 1


class ArmCaller:
    def __init__(self, data: dict[str, Any] | None) -> None:
        self.data = data

    def call_many(self, requests: Any) -> dict[str, Any]:
        from veritum.arms.calls import Result

        return {
            r.custom_id: Result(
                r.custom_id,
                r.role,
                self.data,
                "claude-sonnet-5-5",
                {"input_tokens": 10, "output_tokens": 5},
                0.01,
            )
            for r in requests
        }


def test_run_arm1() -> None:
    data = {
        "evidence": [_item("L01")],
        "sentences": [{"text": "CIViC supports it.", "cites": ["L01"], "kind": "finding"}],
    }
    (res,) = run_arm1([variant()], ArmCaller(data), run=2, run_label="t-arm1-r2")
    assert res.arm == 1 and res.run == 2 and res.status == "ok"
    rep = res.llm_report()
    assert rep is not None and rep.lines[0].citations == ["CIViC:EID1"]
    assert res.usage[0].input_tokens == 10
    (bad,) = run_arm1([variant()], ArmCaller(None), run=1, run_label="t")
    assert bad.status == "error"
    assert arm1_request(variant(), 1).params["model"] == "claude-sonnet-5-5"


# ---------------------------------------------------------------------- arm 2


def test_api_loop_turn_cap_and_effort() -> None:
    case = L.CaseState(run_id="r", case_id="c", model="m", prompt="p", max_turns=1)
    msg = SimpleNamespace(
        content=[{"type": "tool_use", "id": "t1", "name": "x", "input": {}}],
        stop_reason="tool_use",
        usage=FakeMessage("").usage,
    )
    L.apply_response(case, msg, lambda name, args: ("{}", False))
    assert case.done and case.error == "max_turns 1"
    params = L.request_params("m", "s", [], [{"role": "user", "content": "u"}], "5m")
    assert params["output_config"] == {"effort": "medium"}
    assert params["thinking"] == {"type": "adaptive"}


def test_arm2_helpers(tmp_path: Path) -> None:
    ctx = ToolContext(data_dir=tmp_path, cache_path=None, runs_dir=tmp_path, run_id="run1")
    assert logged_calls(ctx) == []
    call = make_report().tool_calls[0]
    assert ctx.run_log is not None
    ctx.run_log.parent.mkdir(parents=True)
    ctx.run_log.write_text(call.model_dump_json() + "\n" + call.model_dump_json() + "\n")
    assert [c.id for c in logged_calls(ctx)] == ["tc-1"]
    turns = [
        L.Turn(
            1,
            "end_turn",
            {
                "input_tokens": 1000,
                "output_tokens": 100,
                "cache_write_5m_tokens": 0,
                "cache_write_1h_tokens": 0,
                "cache_read_tokens": 0,
            },
            0,
        )
    ]
    (row,) = turn_usage(turns, "claude-sonnet-5-5")
    assert row.cost_usd == pytest.approx(1000 * 2e-6 + 100 * 10e-6)
    assert len(tool_run_id("p" * 70, 1, variant())) == 64
    assert tool_run_id("s6-arm2-r1", 1, variant()) == "s6-arm2-r1-V1"


# ---------------------------------------------------------------------- arms 3-5


def collected(name: str = "V1") -> ArmResult:
    return ArmResult(
        arm=4, run=1, item_id=f"I-{name}", name=name, report=make_report().model_dump(mode="json")
    )


def test_run_summary_arm_with_and_without_verifier() -> None:
    summarizer = lambda r: sentences(  # noqa: E731
        ("A Cancer Hotspots v2 hotspot covers NRAS Q61.", ["L01"], "finding"),
        (
            "CIViC lists resistance to cetuximab plus chemotherapy in colorectal cancer.",
            ["L04"],
            "finding",
        ),
    )
    caller = ScriptedCaller(
        {"summarizer": summarizer, "verifier": all_supported, "revision": lambda r: None}
    )
    (five,) = run_summary_arm(
        5, [collected()], run=1, run_label="t5", cache=False, caller=caller, write_traces=False
    )
    assert five.status == "ok" and five.variant_report() is not None
    assert len((five.report or {})["summary"]) == 2 and five.extra["actions"]["kept"] == 2
    roles = [u.role for u in five.usage]
    assert roles.count("verifier") == 1
    caller3 = ScriptedCaller({"summarizer": summarizer, "revision": lambda r: None})
    (three,) = run_summary_arm(
        3, [collected()], run=1, run_label="t3", cache=True, caller=caller3, write_traces=False
    )
    assert "verifier" not in [u.role for u in three.usage]
    failed = ArmResult(arm=4, run=1, item_id="x", name="x", status="error")
    out = run_summary_arm(3, [failed], run=1, run_label="t3", cache=True, caller=caller3)
    assert out[0].status == "error"
    with pytest.raises(ValueError):
        run_summary_arm(4, [], run=1, run_label="t", cache=True, caller=caller3)


def test_usage_rows_and_batch_summary() -> None:
    from veritum.summary.llm import LLMResult

    (row,) = usage_rows([LLMResult("c", "summarizer", {}, "m", {"input_tokens": 3}, 0.5)])
    assert row.role == "summarizer" and row.input_tokens == 3
    a = collected()
    a.extra = {"uncached": {"litvar_lookup": 2, "fda_label_lookup": 1}, "outside_calls": 2}
    s = batch_summary([a])
    assert s["outside_calls"] == 2 and s["therapy_cache_misses"]["fda_label_lookup"] == 1


# ---------------------------------------------------------------------- results and runner


def test_save_and_load_results(tmp_path: Path) -> None:
    r = ArmResult(arm=1, run=1, item_id="I", name="V1", usage=[UsageRow(role="arm1")])
    save_result(tmp_path, r)
    assert load_results(tmp_path) == [r]


def test_prefix_cost(tmp_path: Path) -> None:
    db = tmp_path / "ledger.sqlite"
    con = sqlite3.connect(db)
    con.execute(
        "CREATE TABLE requests (run_id TEXT, status TEXT, reserved_usd REAL, cost_usd REAL)"
    )
    con.executemany(
        "INSERT INTO requests VALUES (?, ?, ?, ?)",
        [
            ("s6-dev-arm1-r1", "charged", 0.5, 0.2),
            ("s6-dev-arm2-r1", "reserved", 0.3, None),
            ("s6-devx", "charged", 9, 9),
            ("other", "charged", 9, 9),
        ],
    )
    con.commit()
    con.close()
    assert prefix_cost("s6-dev", db) == pytest.approx(0.5)
    assert prefix_cost("s6-dev", tmp_path / "none.sqlite") == 0.0
