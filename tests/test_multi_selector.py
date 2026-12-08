"""Arm 11 (post hoc): the specialist selector prompts, pooling and runner. No data, no
network, no model call."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from veritum.arms import multi_prompts as MP
from veritum.arms import multi_selector as M
from veritum.arms import multi_selector_prompts as MS
from veritum.arms import selector as S
from veritum.arms import selector_prompts as SP
from veritum.arms.inputs import ArmVariant
from veritum.arms.schema import ArmResult
from veritum.tools.base import ToolContext

V = ArmVariant(
    item_id="TCGA:S1:chr1:114713909:G:T",
    name="V1",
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

# --------------------------------------------------------------------------- prompts


@pytest.mark.parametrize("role", MS.ROLES)
def test_prompt_is_arm6_prefix_plus_arm9_answer(role: str) -> None:
    system = MS.SYSTEMS[role]
    prefix = MP.SYSTEMS[role].split("\n\nAnswer: when you are done", 1)[0]
    assert system.startswith(prefix)
    answer = system[len(prefix) :]
    assert answer.startswith("\n\nAnswer: you write no evidence lines and no summary.")
    assert "knowledge_batch" not in answer
    assert "Do every step of your task." in answer
    assert "Do not curate or shorten the list" in answer
    assert ("call score_calibration for every" in answer) == (role == "predictions")
    assert ("cite the score call" in answer) == (role == "predictions")
    assert ("For gnomad_lookup" in answer) == (role == "predictions")
    assert ("A literature line is written only" in answer) == (role == "literature")
    # the record format is arm 9's, word for word
    assert SP.ARM9_SYSTEM.split("- source: the database", 1)[1] in answer


def test_frozen_prompts_of_arms_6_and_9_are_unchanged() -> None:
    assert SP.prompt_sha256() == "a0deae86c4f2a8529592d4ca5e11c41800a8437ad546fb60f42d28fdc1a42c32"
    assert len(MS.prompt_hashes()) == 5 and len(set(MS.prompt_hashes().values())) == 5


# --------------------------------------------------------------------------- pool


def test_pool_dedups_records_across_specialists_in_role_order() -> None:
    a = S.Selection("tc-1", "CIViC", "EID1")
    b = S.Selection("tc-2", "CIViC", "1")  # the same record from another call
    c = S.Selection("tc-2", "CIViC", "EID2")
    d = S.Selection("tc-3", "tumor context", "S1")
    pooled, dropped = M.pool([("knowledge", [a]), ("therapy", [b, c]), ("tumor_context", [d])])
    assert pooled == [a, c, d] and dropped == 1
    assert M.record_key(a) == M.record_key(b) == "civic:EID1"


# --------------------------------------------------------------------------- runner


class _Message:
    def __init__(self, text: str) -> None:
        self.content = [{"type": "text", "text": text}]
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


class _Client:
    """Every specialist answers at once with one selection of a call never made."""

    def __init__(self) -> None:
        self.params: list[dict[str, Any]] = []

    def create_message(self, params: dict[str, Any], **kw: Any) -> _Message:
        self.params.append(params)
        sel = {"tool_call_id": "tc-none", "source": "CIViC", "source_record_id": "EID1"}
        return _Message("```json\n" + json.dumps({"records": [sel]}) + "\n```")


def test_run_arm11_lines_sends_each_specialist_its_prompt_and_tools(tmp_path: Path) -> None:
    base = ToolContext(data_dir=tmp_path, cache_path=None, runs_dir=tmp_path / "runs")
    client = _Client()
    (res,) = M.run_arm11_lines(
        [V], client, run=1, run_label="t-arm11sel-r1", base_ctx=base, state_dir=tmp_path / "s"
    )
    sent = {p["system"][0]["text"]: sorted(t["name"] for t in p["tools"]) for p in client.params}
    assert len(sent) == 5
    for role in MS.ROLES:
        assert sent[MS.SYSTEMS[role]] == sorted(MP.tools_of(role))
    assert res.arm == 11 and res.status == "ok"
    assert res.extra["selections_before_dedup"] == 5
    assert res.extra["duplicates_across_specialists"] == 4
    assert res.extra["dropped"][0]["reason"] == "tool call not logged"
    assert set(res.extra["agents"]) == set(MS.ROLES) and res.extra["cap_hits"] == 0
    assert {u.role for u in res.usage} == {f"arm11-{r}" for r in MS.ROLES}
    assert (res.report or {})["report_id"].startswith("arm11-VR-")


def test_relabel_marks_arm_11_and_11a() -> None:
    lines = [ArmResult(arm=11, run=1, item_id="a", name="a", extra={"turns": 9, "cap_hits": 0})]
    res = [ArmResult(arm=3, run=1, item_id="a", name="a", extra={})]
    out = M.relabel(res, M.ARM_FIRST, lines)
    assert out[0].arm == 12 and out[0].extra["arm_label"] == "11a"
    assert out[0].extra["selector"]["turns"] == 9


# ----------------------------------------------------------- analysis/posthoc_team_selector.py


def test_agent_rows_and_totals() -> None:
    from analysis import posthoc_team_selector

    agents = {
        role: {
            "turns": 2,
            "tool_uses": 3,
            "cap_hit": False,
            "stop": "end_turn",
            "selections": 1,
            "malformed_selections": 0,
            "cost_usd": 0.01,
        }
        for role in MS.ROLES
    }
    r = ArmResult(
        arm=11,
        run=1,
        item_id="a",
        name="a",
        report={"lines": [], "tool_calls": []},
        extra={"agents": agents, "turns": 10, "max_turns": 125, "stop": "end_turn",
               "selections": [], "duplicates_across_specialists": 2},
    )  # fmt: skip
    rows = {x["agent"]: x for x in posthoc_team_selector.agent_rows([r])}
    assert rows["therapy"]["turns_mean"] == 2 and rows["therapy"]["cost_usd"] == 0.01
    (t,) = posthoc_team_selector.compare_rows({"arm 11": [r]})
    assert t["duplicates_across_specialists"] == 2 and t["cap_hits"] == 0


def test_run_chunked_saves_chunks_and_skips_saved_ones(tmp_path: Path) -> None:
    base = ToolContext(data_dir=tmp_path, cache_path=None, runs_dir=tmp_path / "runs")
    w = ArmVariant(**{**V.__dict__, "item_id": "TCGA:S2:chr1:1:G:T", "name": "V2"})
    kw: dict[str, Any] = {
        "run": 1,
        "run_label": "t-arm11sel-r1",
        "base_ctx": base,
        "state_dir": tmp_path / "s",
    }
    client = _Client()
    out = M.run_chunked([V, w], client, tmp_path / "lines", chunk=1, progress=lambda _m: None, **kw)
    assert [r.name for r in out] == ["V1", "V2"] and len(client.params) == 10
    again = _Client()
    out2 = M.run_chunked([V, w], again, tmp_path / "lines", chunk=1, progress=lambda _m: None, **kw)
    assert again.params == [] and [r.name for r in out2] == ["V1", "V2"]


# --------------------------------------------------------------------------- frozen prompts

FROZEN = {
    "knowledge": "aa34c1dcb58622ee253534b1f73017210329b43deb6bc8f1c07dcd205ef40c72",
    "literature": "5608abc2b7af41881ccfe7e5f57bbc6eb74163165561df07063ec78626058a8c",
    "predictions": "a7bc8f71f698d9fb709e036584a602a0aa1a76356dd369868b28f1865e0e1e36",
    "therapy": "8b444b851b1ec4595a5146e5f9394574f72e8cc9f17b52fc93f7dc61f13028c8",
    "tumor_context": "f5b76868d95372ef5596ad0950c48f7fcadf936b31f3f38475c3f503335eb1a0",
}


def test_arm11_prompts_are_frozen() -> None:
    """Frozen on 2026-11-29, before the test runs."""
    assert MS.prompt_hashes() == FROZEN


def test_arms_11_and_11a_are_judged_like_arms_3_and_5() -> None:
    from veritum.arms.schema import SUMMARY_ARMS
    from veritum.scoring.resolve import evidence_for

    assert {11, 12} <= set(SUMMARY_ARMS)
    report = {
        "lines": [{"line_id": "L01", "text": "t", "tool_call_id": "tc-1"}],
        "tool_calls": [],
        "not_covered": [],
    }
    for arm in (11, 12):
        assert evidence_for(arm, report, ["L01"], None) == evidence_for(5, report, ["L01"], None)
