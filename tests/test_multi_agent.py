"""Arm 6 (multi-agent team): prompts, tool subsets, merge, writer request, both backends, scorer
dispatch (no API calls)."""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from veritum.arms import api_loop as L
from veritum.arms import multi_agent as M
from veritum.arms import multi_prompts as MP
from veritum.arms import prompts as P
from veritum.arms.calls import Result
from veritum.arms.inputs import ArmVariant
from veritum.arms.runner import plan_summary
from veritum.arms.schema import SUMMARY_ARMS, ArmLine, ArmResult
from veritum.arms.tools_agent import arm2_server
from veritum.scoring.resolve import evidence_for
from veritum.tools.base import ToolContext


def variant(sample: str | None = "S1") -> ArmVariant:
    return ArmVariant(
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
        sample_id=sample,
    )


def line(rid: str, lid: str = "L01", **kw: Any) -> ArmLine:
    d: dict[str, Any] = {
        "line_id": lid,
        "section": "known",
        "source": "CIViC",
        "source_record_id": rid,
        "citations": ["tc-1"],
        "direction": "supports_oncogenic",
        "cancer_type_match": "same",
        "match_level": None,
        "therapies": [],
        "text": "t",
    }
    d.update(kw)
    return ArmLine(**d)


# ---------------------------------------------------------------------- prompts and tools

# Frozen on 2026-11-28 (tag v1.1-multiagent), before the pilot: arm 6's prompts as tuned on dev.
FROZEN_V11 = {
    "knowledge": "5970e573f30457648e8232febb6114b280cd7ffab1b753f57be09c678195d1f4",
    "literature": "5e23dc331fe685efd4eb89e3e90042b72f77c0691c62564291e6f243667c0af2",
    "predictions": "5733456755ea3860616c33cd3c1296b992983825a35c13abf8cb705c7cbc6e40",
    "therapy": "c0360e42f960c8f0f5cb45e8408b4552104660c455f087b306182c91fe539147",
    "tumor_context": "62334041316c42348603c43331fac1642a42b6a8b54e3ff55f7ebe49f42ce936",
    "writer": "4f1cc9b0e32c46ef10fd6f45bbb2912c234ba77988a3500ca09a34ea20140a9b",
}


def test_arm6_prompts_frozen_at_v11() -> None:
    """Arm 6's prompts (system, user template, schema, tools) are frozen at v1.1-multiagent:
    the pilot and the test runs use exactly these."""
    assert MP.prompt_hashes() == FROZEN_V11
    assert (MP.MODEL, MP.EFFORT, MP.MAX_TOKENS, MP.MAX_TURNS) == (
        "claude-sonnet-5-5",
        "medium",
        16000,
        25,
    )


def test_tool_subsets_follow_d2_and_exist_on_arm2_server(tmp_path: Path) -> None:
    ctx = ToolContext(data_dir=tmp_path, cache_path=None, runs_dir=tmp_path, run_id="r")
    local = L.LocalTools(arm2_server(ctx))
    try:
        names = {d["name"] for d in local.definitions()}
    finally:
        local.close()
    for role in MP.ROLES:
        assert set(MP.tools_of(role)) <= names, role
        assert MP.tools_of(role)[-1] == "tool_output_page"
    assert (
        "civic_lookup" in MP.ROLE_TOOLS["knowledge"] and "civic_lookup" in MP.ROLE_TOOLS["therapy"]
    )
    assert MP.ROLE_TOOLS["therapy"] == ("civic_lookup", "fda_label_lookup")
    assert "gnomad_lookup" in MP.ROLE_TOOLS["predictions"]
    assert "knowledge_batch" not in {t for r in MP.ROLES for t in MP.tools_of(r)}


def test_prompts_reuse_arm2_rules_and_s5_summary_part() -> None:
    assert MP.EVIDENCE_RULES.startswith("Evidence rules (hard):\n1. Every number")
    assert MP.EVIDENCE_RULES in P.ARM2_SYSTEM
    assert "8. Literature" in MP.EVIDENCE_RULES and "Work plan" not in MP.EVIDENCE_RULES
    for role in MP.ROLES:
        system = MP.SYSTEMS[role]
        assert MP.EVIDENCE_RULES in system and P._LINE_FIELDS in system
        assert "not a selection" in system and "at most 25 turns" in system
        assert "{" not in system.replace('{"evidence": [...]}', "")
    assert MP.WRITER_SYSTEM.endswith(P.SUMMARY_PART)
    assert "14. Attachment" in MP.WRITER_SYSTEM
    hashes = MP.prompt_hashes()
    assert len(set(hashes.values())) == 6 and all(len(h) == 64 for h in hashes.values())


def test_writer_params() -> None:
    params = MP.writer_params("u")
    assert params["model"] == "claude-sonnet-5-5"
    assert params["thinking"] == {"type": "adaptive"}
    assert params["output_config"]["effort"] == "medium"
    assert params["output_config"]["format"]["schema"]["required"] == ["sentences"]


# ---------------------------------------------------------------------- merge


def test_merge_dedups_across_specialists_only_and_renumbers() -> None:
    lines, dropped = M.merge_lines(
        [
            ("knowledge", [line("CIViC:EID1"), line("ClinVar:7", section="known")]),
            ("knowledge", []),
            ("predictions", [line("ClinVar:7", section="germline")]),  # other specialist
            ("therapy", [line("civic:eid1 "), line("CIViC:EID2"), line("")]),
            ("literature", [line("PMID:1"), line("PMID:1", text="second quote")]),
        ]
    )
    assert dropped == 2
    assert [x.source_record_id for x in lines] == [
        "CIViC:EID1",
        "ClinVar:7",
        "CIViC:EID2",
        "",
        "PMID:1",
        "PMID:1",
    ]
    assert [x.line_id for x in lines] == ["L01", "L02", "L03", "L04", "L05", "L06"]


def test_writer_lines_leave_out_tool_call_ids() -> None:
    text = M.writer_lines([line("CIViC:EID1")])
    row = json.loads(text)
    assert "citations" not in row and row["match_level"] == "none" and row["line_id"] == "L01"
    req = M.writer_request(variant(), 1, [line("CIViC:EID1")])
    user = req.params["messages"][0]["content"]
    assert "<evidence_lines>" in user and "Sample ID" not in user and "tc-1" not in user
    assert req.role == "arm6-writer" and req.prompt_sha256 == MP.prompt_sha256("writer")


def test_roles_and_member_ids() -> None:
    assert M.roles_for(variant()) == MP.ROLES
    assert "tumor_context" not in M.roles_for(variant(None))
    rid = M.member_run_id("s13-dev-arm6-r1", variant(), "knowledge")
    assert rid == "s13-dev-arm6-r1-V1-kn"
    assert len(M.member_run_id("p" * 80, variant(), "knowledge")) == 64
    case = M.member_case(variant(), "therapy", rid, 25)
    assert case.tools == ["civic_lookup", "fda_label_lookup", "tool_output_page"]
    assert case.system == MP.SYSTEMS["therapy"] and "Sample ID: S1" in case.prompt
    text, err = L.guarded(case, lambda n, a: ("ok", False))("pubmed_search", {})
    assert err and "not one of your tools" in text


def test_specialist_lines_errors() -> None:
    case = L.CaseState(run_id="r", case_id="c", model="m", prompt="p")
    case.done, case.answer = True, "no json here"
    assert M.specialist_lines(case, variant(), "knowledge") == (
        [],
        "no JSON block in the final answer",
    )
    case.error = "max_turns 25"
    assert M.specialist_lines(case, variant(), "knowledge") == ([], "max_turns 25")


# ---------------------------------------------------------------------- run_arm6


class FakeMessage:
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


def answer(rid: str) -> str:
    item = line(rid).model_dump(mode="json")
    item["match_level"] = "exact"
    return "Done.\n```json\n" + json.dumps({"evidence": [item]}) + "\n```"


class FakeClient:
    """Every specialist answers at once with one line for CIViC:EID1, except the literature one
    (PMID:5)."""

    def __init__(self) -> None:
        self.params: list[dict[str, Any]] = []
        self.ids: list[str] = []

    def _text(self, params: dict[str, Any]) -> str:
        system = params["system"][0]["text"]
        return answer("PMID:5" if "literature specialist" in system else "CIViC:EID1")

    def create_message(self, params: dict[str, Any], **kw: Any) -> FakeMessage:
        self.params.append(params)
        return FakeMessage(self._text(params))

    def submit_batch(self, requests: list[dict[str, Any]], **kw: Any) -> str:
        self.ids = [r["custom_id"] for r in requests]
        self.params = [r["params"] for r in requests]
        return "b1"

    def batch_status(self, batch_id: str) -> Any:
        return SimpleNamespace(processing_status="ended")

    def collect_batch(self, batch_id: str) -> Any:
        return SimpleNamespace(cost_usd=0.0)

    def batch_messages(self, batch_id: str) -> dict[str, Any]:
        return {i: FakeMessage(self._text(p)) for i, p in zip(self.ids, self.params, strict=True)}


class Writer:
    def __init__(self) -> None:
        self.requests: list[Any] = []

    def call_many(self, requests: Any) -> dict[str, Result]:
        self.requests += list(requests)
        data = {"sentences": [{"text": "CIViC lists it.", "cites": ["L01"], "kind": "finding"}]}
        return {
            r.custom_id: Result(
                r.custom_id, r.role, data, "claude-sonnet-5-5", {"input_tokens": 10}, 0.01
            )
            for r in requests
        }


@pytest.mark.parametrize("batch", [False, True])
def test_run_arm6(tmp_path: Path, batch: bool) -> None:
    base = ToolContext(data_dir=tmp_path, cache_path=None, runs_dir=tmp_path / "runs")
    client, writer = FakeClient(), Writer()
    (res,) = M.run_arm6(
        [variant()],
        client,
        writer,
        run=1,
        run_label="t-arm6-r1",
        batch=batch,
        base_ctx=base,
        state_dir=tmp_path / "state",
    )
    assert res.arm == 6 and res.status == "ok" and res.errors == []
    rep = res.llm_report()
    assert rep is not None
    assert [x.source_record_id for x in rep.lines] == ["CIViC:EID1", "PMID:5"]
    assert rep.summary[0].cites == ["L01"]
    assert res.extra["lines_dropped_duplicate"] == 3  # predictions, therapy, tumor context
    assert set(res.extra["agents"]) == set(MP.ROLES)
    assert res.extra["agents"]["knowledge"]["turns"] == 1
    assert res.extra["cap_hits"] == 0 and res.extra["turns"] == 5
    roles = [u.role for u in res.usage]
    assert roles.count("arm6-writer") == 1 and "arm6-knowledge" in roles
    assert all(u.batch == batch for u in res.usage if u.role != "arm6-writer")
    # every specialist got its own system prompt and only its own tools
    sent = {p["system"][0]["text"]: [t["name"] for t in p["tools"]] for p in client.params}
    for role in MP.ROLES:
        assert sorted(sent[MP.SYSTEMS[role]]) == sorted(MP.tools_of(role))
    assert len(writer.requests) == 1
    assert "PMID:5" in writer.requests[0].params["messages"][0]["content"]
    if batch:
        assert len(list((tmp_path / "state" / "stage1").glob("state-*.json"))) == 1


def test_run_arm6_resumes_finished_members(tmp_path: Path) -> None:
    base = ToolContext(data_dir=tmp_path, cache_path=None, runs_dir=tmp_path / "runs")
    kw: dict[str, Any] = {
        "run": 1,
        "run_label": "t-arm6-r1",
        "base_ctx": base,
        "state_dir": tmp_path / "state",
    }
    M.run_arm6([variant()], FakeClient(), Writer(), **kw)
    again = FakeClient()
    M.run_arm6([variant()], again, Writer(), **kw)
    assert again.params == []  # every specialist was done: no request sent


def test_arm6_is_scored_like_arm2() -> None:
    assert 6 in SUMMARY_ARMS
    report = {
        "lines": [{"line_id": "L01", "citations": ["tc-9"]}],
        "tool_calls": [],
    }
    ev = evidence_for(6, report, ["L01"], None)
    assert ev.unresolved == ["tc-9 (cited by L01; not a logged tool call of this run)"]
    r = ArmResult(arm=6, run=1, item_id="i", name="n", report=None)
    assert r.llm_report() is None and r.variant_report() is None


def test_plan_summary_lists_arm6() -> None:
    plan = plan_summary([variant()], "s13-dev", {1: (6,)}, batch=True, arm6_batch=True)
    (step,) = plan["runs"]["1"]
    assert step["arm"] == 6 and step["label"] == "s13-dev-arm6-r1"
    assert step["mode"] == "lockstep_batches" and step["writer_mode"] == "message_batches"
    assert plan["calls_made"] == 0


# ---------------------------------------------------------------------- analysis/team.py


def _refs(folder: Path) -> None:
    refs = {
        "civic": [{"source_record_id": "EID1", "match_level": "exact"}],
        "clinvar": [{"variation_id": "7", "assertions": [{"expected_section": "known"}]}],
    }
    (folder / "references.jsonl").write_text(
        json.dumps({"item_id": "TCGA:S1:chr1:114713909:G:T", "references": refs}) + "\n"
    )


def _result(arm: int, lines: list[dict[str, Any]], calls: list[dict[str, Any]]) -> ArmResult:
    from veritum.arms.schema import UsageRow

    report = {
        "lines": lines,
        "summary": [
            {"sentence_id": "S01", "text": "x", "cites": ["L01"], "kind": "finding"},
            {"sentence_id": "S02", "text": "y", "cites": ["L09"], "kind": "finding"},
        ],
        "tool_calls": calls,
    }
    extra: dict[str, Any] = {}
    usage = [UsageRow(role=f"arm{arm}", cost_usd=0.1)]
    if arm == 6:
        extra = {
            "agents": {
                "knowledge": {
                    "turns": 3,
                    "tool_uses": 4,
                    "cap_hit": False,
                    "stop": "end_turn",
                    "lines": 1,
                }
            },
            "writer": {"stop": "end_turn"},
        }
        usage = [
            UsageRow(role="arm6-knowledge", input_tokens=100, cost_usd=0.2),
            UsageRow(role="arm6-writer", output_tokens=10, cost_usd=0.05),
        ]
    return ArmResult(
        arm=arm,
        run=1,
        item_id="TCGA:S1:chr1:114713909:G:T",
        name="V1",
        report=report,
        usage=usage,
        extra=extra,
    )


def test_s13_analysis(tmp_path: Path) -> None:
    from analysis import team

    _refs(tmp_path)
    civic_call = {
        "id": "tc-1",
        "tool": "civic_lookup",
        "outputs": {"evidence": [{"source": "CIViC", "source_record_id": "EID1"}]},
    }
    clinvar_call = {
        "id": "tc-2",
        "tool": "clinvar_lookup",
        "outputs": {
            "evidence": [{"source": "ClinVar", "source_record_id": "7", "description": "ClinVar 7"}]
        },
    }
    lit_call = {"id": "tc-3", "tool": "litvar_lookup", "outputs": {"items": []}}
    one = {"line_id": "L01", "source": "CIViC", "source_record_id": "EID1", "citations": ["tc-1"]}
    results = [
        _result(2, [one], [civic_call, clinvar_call]),
        _result(6, [one], [civic_call, clinvar_call, lit_call]),
    ]
    assert team.tool_output_keys({"tool_calls": [civic_call, clinvar_call]}) >= {
        "civic:EID1",
        "clinvar:7",
    }
    data = team.analyse(results, tmp_path)
    pres = {(r["arm"], r["source"]): r for r in data["presence"]}
    assert pres[(6, "all")]["records"] == 2 and pres[(6, "all")]["in_tool_outputs"] == 2
    assert pres[(6, "all")]["in_report"] == 1 and pres[(2, "clinvar")]["in_report"] == 0
    lit = {r["arm"]: r for r in data["literature"]}
    assert (
        lit[6]["literature_calls_per_variant"] == 1 and lit[2]["literature_calls_per_variant"] == 0
    )
    unres = {r["arm"]: r for r in data["unresolved"]}
    assert unres[6]["sentences"] == 2 and unres[6]["sentences_with_unresolved"] == 1
    agents = {r["agent"]: r for r in data["agents"]}
    assert agents["knowledge"]["turns_mean"] == 3 and agents["knowledge"]["input_tokens"] == 100
    assert agents["writer"]["cost_usd"] == 0.05
    cost = {r["arm"]: r for r in data["cost"]}
    assert cost[6]["cost_per_variant_run"] == 0.25
    assert "Completeness by source" in team.tables(data)


def test_arm6_chunks_and_saved_results(tmp_path: Path) -> None:
    from veritum.arms.runner import arm6_chunks, saved_results
    from veritum.arms.schema import save_result

    vs = [dataclasses.replace(variant(), name=f"V{k}", item_id=f"I{k}") for k in range(5)]
    assert [len(c) for c in arm6_chunks(vs, 2)] == [2, 2, 1]
    assert [len(c) for c in arm6_chunks(vs, None)] == [5]
    assert arm6_chunks([], 2) == []
    assert saved_results(tmp_path, 6, 1, vs[:2]) is None
    for v in vs[:2]:
        save_result(tmp_path, ArmResult(arm=6, run=1, item_id=v.item_id, name=v.name))
    got = saved_results(tmp_path, 6, 1, vs[:2])
    assert got is not None and [r.name for r in got] == ["V0", "V1"]
    assert saved_results(tmp_path, 6, 1, vs[1:3]) is None


def test_state_path_differs_by_chunk(tmp_path: Path) -> None:
    def group(ids: list[str]) -> L.GroupState:
        cases = [L.CaseState(run_id=i, case_id=i, model="m", prompt="p") for i in ids]
        return L.GroupState(group="g", backend="batch", model="m", system="", cases=cases)

    a, b = M.state_path(tmp_path, group(["x", "y"])), M.state_path(tmp_path, group(["y", "x"]))
    assert a == b and a != M.state_path(tmp_path, group(["z"]))


def test_subset_rule(tmp_path: Path) -> None:
    from analysis import team

    rows = [
        {"item_id": "A", "references": {"civic": [{"source_record_id": "EID1"}]}},
        {"item_id": "B", "references": {"literature": [{"pmid": "5"}]}},
        {
            "item_id": "C",
            "references": {"mavedb": {"status": "found", "sets": ["urn:mavedb:1-a-1"]}},
        },
        {"item_id": "D", "references": {"gnomad": {"status": "not_found"}}},
    ]
    (tmp_path / "references.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    assert team.subset_ids(["A", "B", "C", "D", "E"], tmp_path) == ["A", "C"]


def test_visible() -> None:
    from analysis import team

    shown = '{"source_record_id": "EID12", "x": "BRAF:V600", "clinvar": 13971, "pmid": "777"}'
    assert team._visible("civic:EID12", shown) and not team._visible("civic:EID1", shown)
    assert team._visible("hotspot:BRAF:600", shown) and not team._visible("hotspot:BRAF:60", shown)
    assert team._visible("clinvar:13971", shown) and not team._visible("clinvar:1397", shown)
    assert team._visible("pmid:777", shown) and not team._visible("gnomad:found", shown)


def test_cut_record_sentences_and_secondary_support() -> None:
    from analysis import team

    big = [{"source": "CIViC", "source_record_id": f"EID{k}"} for k in range(1, 3000)]
    call = {"id": "tc-1", "tool": "civic_lookup", "inputs": {}, "outputs": {"evidence": big}}
    lines = [
        {"line_id": "L01", "source": "CIViC", "source_record_id": "EID1", "citations": ["tc-1"]},
        {"line_id": "L02", "source": "CIViC", "source_record_id": "EID2999", "citations": ["tc-1"]},
        {
            "line_id": "L03",
            "source": "CIViC",
            "source_record_id": "EID99999",
            "citations": ["tc-1"],
        },
    ]
    summary = [
        {"sentence_id": "S01", "text": "a", "cites": ["L01"], "kind": "finding"},
        {"sentence_id": "S02", "text": "b", "cites": ["L01", "L02"], "kind": "finding"},
        {"sentence_id": "S03", "text": "c", "cites": ["L03"], "kind": "finding"},
    ]
    report = {"lines": lines, "summary": summary, "tool_calls": [call]}
    r = ArmResult(arm=6, run=1, item_id="i", name="n", report=report)
    cut = team.cut_record_sentences([r])
    assert cut == {(6, 1, "n", "S02")}  # EID2999 is past the cut; EID99999 is in no output
    judgments = [
        {
            "judge": "opus",
            "arm": 6,
            "run": 1,
            "name": "n",
            "verdicts": [
                {"sentence_id": "S01", "verdict": "supported"},
                {"sentence_id": "S02", "verdict": "unsupported"},
                {"sentence_id": "S03", "verdict": "judge_failed"},
            ],
        }
    ]
    (row, _) = team.secondary_support_rows(judgments, cut)
    assert row["sentences"] == 2 and row["supported_pct"] == 50.0
    assert row["cut_record_sentences"] == 1 and row["supported_pct_without_cut"] == 100.0


def _judged(arm: int, run: int, verdicts: list[str], judge: str = "gemini") -> Any:
    from veritum.scoring.judge import JudgedSummary, Verdict

    vs = [
        Verdict(arm, run, "V1", f"S0{i + 1}", "t", v, "why", judge) for i, v in enumerate(verdicts)
    ]
    return JudgedSummary(arm, run, "V1", "X1", judge, None, vs, "", "", {}, 0.0, len(vs))


def test_s13_results_rows_tables_and_unsupported() -> None:
    from analysis import team_results as R

    obs = {
        R.MEASURES[0]: {6: {"a": (1.0, 2.0), "b": (2.0, 2.0)}, 2: {"a": (2.0, 2.0)}},
        R.MEASURES[10]: {6: {"a": (3.0, 1.0)}},
    }
    rows = R.per_arm_rows(obs)
    six = next(r for r in rows if r["measure"] == R.MEASURES[0] and r["arm"] == 6)
    assert six["variants"] == 2 and six["value"] == 0.75
    paired = R.paired_rows(obs)
    assert len(paired) == 1 and paired[0]["b"] == "arm2" and paired[0]["n_units"] == 1
    assert paired[0]["diff"] == -0.5
    table = R.view_table(rows)
    assert "75.0" in table and "3.0" in table  # percent; per-summary counts unscaled
    assert "-50.0" in R.paired_table(paired)
    res = _result(6, [{"line_id": "L01", "section": "known", "source": "CIViC", "text": "z"}], [])
    judged = [_judged(6, 1, ["supported", "unsupported"]), _judged(2, 1, ["unsupported"])]
    unsup = R.unsupported_rows([*judged, judged[0]], [res])  # duplicate judgment counted once
    assert [u["sentence_id"] for u in unsup] == ["S02"]
    assert "### Run 1" in R.unsupported_md(unsup)
    raw = R.raw_judgments(judged, {"X1"})
    assert len(raw) == 2 and R.raw_judgments(judged, {"other"}) == []


def test_s13_figures(tmp_path: Path) -> None:
    from analysis import team_results as R

    def per_arm(measure: str) -> list[dict[str, Any]]:
        return [
            {"measure": measure, "arm": a, "variants": 3, "value": 0.5, "low": 0.4, "high": 0.6}
            for a in (2, 6)
        ]

    view = {"per_arm": per_arm(R.MEASURES[0]) + per_arm(R.MEASURES[2]) + per_arm(R.MEASURES[3])}
    out = {"view1_all_310": view, "view2_subset_139": view}
    rows = R.figure_rows(out, R.FIG_GROUPS)
    assert len(rows) == 8 and rows[0]["value"] == 50.0 and rows[0]["group"].startswith("All")
    written = R.write_figures(out, tmp_path)
    names = sorted(p.name for p in written)
    assert names == [
        "s13_citation_support.csv",
        "s13_citation_support.png",
        "s13_completeness.csv",
        "s13_completeness.png",
    ]
    assert all(p.stat().st_size > 0 for p in written)
