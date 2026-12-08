"""Judge prompt v2 (scope rule), 16,000 output tokens, one retry then `judge_failed`,
identical sentences judged once, per-arm projections, and the v3 summary/verifier wording rules
(no API calls: fake judges and callers)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from test_gemini_judge import ANSWER, T0, Clock, FakeClient, FakeReply, judge, reqs
from test_scoring import ITEM, result

from veritum import paths
from veritum.arms import cli as arms_cli
from veritum.arms import prompts as arm_prompts
from veritum.arms.calls import Request, Result
from veritum.scoring import measures as M
from veritum.scoring import pilot_check as PC
from veritum.scoring.judge import (
    JUDGE_FAILED,
    JUDGE_MAX_OUTPUT_TOKENS,
    JUDGE_PROMPT_VERSION,
    JUDGE_SYSTEM,
    ClaudeJudge,
    JudgeRequest,
    JudgeResponse,
    ReuseIndex,
    SentenceItem,
    SummaryItem,
    judge_prompt_sha256,
    judge_summaries,
)
from veritum.scoring.projection import gemini_projections, projections
from veritum.scoring.resolve import Evidence
from veritum.summary import prompts as S

JUDGE_V1_SHA = "7af10db8acce698e280db3dda4c59eb6159cd1363f78a18b1a6ce8db7d627334"


def sentence(sid: str, text: str, line: str = "L01", content: str = "c") -> SentenceItem:
    return SentenceItem(
        sid, text, [line], Evidence(items=[{"id": line, "kind": "report line", "content": content}])
    )


class Backend:
    """Answers every sentence ID found in the request with `verdict`; records the requests."""

    def __init__(self, name: str = "gemini", verdict: str = "supported", fail: bool = False):
        self.name = name
        self.model = f"{name}-model"
        self.verdict = verdict
        self.fail = fail
        self.requests: list[JudgeRequest] = []

    def run(self, requests: Any) -> dict[str, JudgeResponse]:
        out = {}
        for r in requests:
            self.requests.append(r)
            ids = [
                json.loads(line)["sentence_id"]
                for line in r.user.split("<sentences_to_judge>\n", 1)[1]
                .split("\n</sentences_to_judge>", 1)[0]
                .splitlines()
                if line.startswith("{")
            ]
            data = {
                "verdicts": [
                    {"sentence_id": i, "reason": "r", "verdict": self.verdict} for i in ids
                ],
                "headline": {"reason": "r", "label": "uncertain"},
            }
            out[r.custom_id] = JudgeResponse(
                r.custom_id,
                None if self.fail else data,
                self.model,
                {"input_tokens": 1000, "output_tokens": 100},
                0.01,
                error="finish_reason MAX_TOKENS" if self.fail else None,
            )
        return out


# ---------------------------------------------------------------------- judge prompt v2


def test_judge_prompt_v2_scope_rule() -> None:
    assert JUDGE_PROMPT_VERSION == "v2" and judge_prompt_sha256() != JUDGE_V1_SHA
    assert "Level, scope and kind are read from the cited items" in JUDGE_SYSTEM
    assert "match_level" in JUDGE_SYSTEM and "cancer_type_match" in JUDGE_SYSTEM
    assert '"neither is specific to Q61K" is unsupported' in JUDGE_SYSTEM
    assert ClaudeJudge(run_label="x").params("u")["max_tokens"] == JUDGE_MAX_OUTPUT_TOKENS == 16000


# ---------------------------------------------------------------------- reuse


def test_identical_sentences_judged_once_within_a_run() -> None:
    a5 = SummaryItem(5, 1, "V1", ITEM, "q", [sentence("S01", "x"), sentence("S02", "y")])
    a3 = SummaryItem(
        3, 1, "V1", ITEM, "q", [sentence("S01", "x"), sentence("S02", "y2"), sentence("S03", "y")]
    )
    other_ev = SummaryItem(2, 1, "V1", ITEM, "q", [sentence("S01", "x", content="other")])
    other_run = SummaryItem(5, 2, "V1", ITEM, "q", [sentence("S01", "x")])
    b = Backend()
    out = judge_summaries([a3, other_ev, a5, other_run], b)  # input order kept in the output
    sent = {r.case_id: r for r in b.requests}
    assert len(b.requests) == 4
    users = {r.custom_id: r.user for r in b.requests}
    assert '"S01"' not in users["arm3-r1-V1"] and '"S02"' in users["arm3-r1-V1"]
    assert '"S03"' not in users["arm3-r1-V1"]  # same text and evidence as arm 5's S02
    assert sent and out[0].arm == 3 and out[2].arm == 5
    v3 = {v.sentence_id: v for v in out[0].verdicts}
    assert v3["S01"].reused_from == "arm5-r1-V1:S01" and v3["S03"].reused_from == "arm5-r1-V1:S02"
    assert v3["S02"].reused_from is None and out[0].sentences_reused == 2
    assert out[0].sentences_sent == 1 and out[0].headline == "uncertain"
    assert out[1].sentences_reused == 0 and out[3].sentences_reused == 0  # other evidence, run


def test_whole_summary_reused_needs_no_request_and_index_spans_calls() -> None:
    index = ReuseIndex()
    a5 = SummaryItem(5, 1, "V1", ITEM, "q", [sentence("S01", "x")])
    a3 = SummaryItem(3, 1, "V1", ITEM, "q", [sentence("S01", "x")])
    b5, b3 = Backend(), Backend()
    judge_summaries([a5], b5, index)
    (j3,) = judge_summaries([a3], b3, index)
    assert b3.requests == [] and not j3.requested and j3.usage == {}
    assert j3.headline == "uncertain" and j3.headline_reused_from == "arm5-r1-V1"
    assert j3.verdicts[0].verdict == "supported" and j3.verdicts[0].judge == "gemini"


def test_failed_verdicts_are_not_reused_across_calls() -> None:
    index = ReuseIndex()
    a5 = SummaryItem(5, 1, "V1", ITEM, "q", [sentence("S01", "x")])
    a3 = SummaryItem(3, 1, "V1", ITEM, "q", [sentence("S01", "x")])
    (j5,) = judge_summaries([a5], Backend(fail=True), index)
    assert j5.verdicts[0].verdict == JUDGE_FAILED and j5.headline == JUDGE_FAILED
    assert j5.error == "finish_reason MAX_TOKENS" and j5.failed == 1
    again = Backend()
    (j3,) = judge_summaries([a3], again, index)
    assert len(again.requests) == 1 and j3.verdicts[0].verdict == "supported"


# ---------------------------------------------------------------------- judge_failed


def test_judge_failed_left_out_of_rates_agreement_and_signal_2() -> None:
    items = [SummaryItem(5, 1, "V1", ITEM, "q", [sentence("S01", "x"), sentence("S02", "y")])]
    ok = judge_summaries(items, Backend("opus"))
    failed = judge_summaries(items, Backend("gemini", fail=True))
    fine = judge_summaries(
        [SummaryItem(5, 2, "V1", ITEM, "q", [sentence("S01", "z")])], Backend("gemini")
    )
    judged = ok + failed + fine
    rows = {(r["judge"], r["run"]): r for r in M.support_rows(judged) if r["arm"] == 5}
    gem = rows[("gemini", "all")]
    assert gem["sentences"] == 1 and gem["judge_failed"] == 2 and gem["supported_pct"] == 100.0
    assert gem["not_enough_information"] == 0 and gem["unsupported"] == 0
    agree = M.judge_agreement(judged, "gemini", "opus")
    assert agree["sentences"] == 0 and agree["judge_failed"] == {"gemini": 2, "opus": 0}
    s2 = PC.s2_unsupported(judged, "gemini")
    assert s2.passed and "2 judge_failed left out" in s2.value
    cost = {(r["judge"], r["arm"]): r for r in M.judge_cost_rows(judged)}
    assert cost[("gemini", 5)]["judge_failed_sentences"] == 2
    assert cost[("gemini", 5)]["judge_failed_summaries"] == 1
    stab = M.stability_rows([result(5)], judged)
    assert JUDGE_FAILED not in json.dumps(stab)


class FakeCaller:
    def __init__(self, answers: list[dict[str, Any] | None]) -> None:
        self.answers = answers
        self.calls: list[list[str]] = []

    def call_many(self, requests: Any) -> dict[str, Result]:
        self.calls.append([r.custom_id for r in requests])
        out = {}
        for r in requests:
            data = self.answers.pop(0)
            out[r.custom_id] = Result(
                r.custom_id,
                "judge",
                data,
                "claude-opus-5-5",
                {"input_tokens": 10, "output_tokens": 5},
                error=None if data is not None else "stop_reason max_tokens",
            )
        return out


def test_claude_judge_retries_once_on_messages() -> None:
    first = FakeCaller([None, ANSWER, {"verdicts": []}])
    retry = FakeCaller([ANSWER, None])
    j = ClaudeJudge(run_label="x", caller=first, retry_caller=retry)
    out = j.run(reqs(3))
    assert retry.calls == [["c0", "c2"]]  # cut off, and off-schema (no headline)
    assert out["c0"].data == ANSWER and out["c0"].retried and out["c0"].error is None
    assert not out["c1"].retried and out["c1"].error is None
    assert out["c2"].retried and out["c2"].error == "stop_reason max_tokens"
    assert isinstance(Request("a", "judge", {}, "p", "c"), Request)


def test_gemini_standard_retries_a_cut_off_answer_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(paths, "RUNS_DIR", tmp_path / "runs")

    class CutOff(FakeClient):
        def __init__(self, bad: int) -> None:
            super().__init__()
            self.bad = bad

        def generate(self, request: dict[str, Any], *, step: str, case_id: str | None) -> Any:
            self.generated.append(str(case_id))
            reply = FakeReply(json.dumps(ANSWER))
            if self.bad > 0:
                self.bad -= 1
                reply.finish_reason = "MAX_TOKENS"
                reply.text = '{"verdicts": ['
            return reply

    once = CutOff(bad=1)
    j = judge(tmp_path, once, Clock(T0))
    out = j.run(reqs(1))
    assert out["c0"].data == ANSWER and out["c0"].retried and len(once.generated) == 2
    twice = CutOff(bad=5)
    j2 = judge(tmp_path, twice, Clock(T0), cache=False)
    out2 = j2.run([JudgeRequest("d0", "case-d", "other user")])
    assert out2["d0"].error == "finish_reason MAX_TOKENS" and len(twice.generated) == 2
    rows = [json.loads(x) for x in (tmp_path / "runs/t/llm_calls.jsonl").read_text().splitlines()]
    assert sum(bool(r.get("retry")) for r in rows) == 2
    assert j.max_output_tokens == 16000


# ---------------------------------------------------------------------- projections


def test_projection_counts_reused_summaries_as_free() -> None:
    index = ReuseIndex()
    a5 = SummaryItem(5, 1, "V1", ITEM, "q", [sentence("S01", "x"), sentence("S02", "y")])
    a3 = SummaryItem(3, 1, "V1", ITEM, "q", [sentence("S01", "x"), sentence("S02", "y")])
    judged = judge_summaries([a5, a3], Backend("gemini"), index)
    for j in judged:
        j.model = "gemini-4-carbon"
    rows = {r["arm"]: r for r in M.judge_cost_rows(judged)}
    assert rows[3]["requests_needed"] == 0 and rows[3]["batch_usd_per_summary_all"] == 0.0
    assert rows[5]["requests_needed"] == 1 and rows[5]["batch_usd_per_summary_all"] > 0
    assert rows["all"]["sentences_reused"] == 2 and rows["all"]["headlines_reused"] == 1
    g = {(p["plan"], p["prices"], p["pricing"]): p for p in gemini_projections(list(rows.values()))}
    per5 = M.usage_cost(
        {"input_tokens": 1000, "output_tokens": 100}, "gemini-4-carbon", batch=True, on=None
    )
    assert g[("full", "november", "batch")]["total_usd"] > 0
    assert g[("pilot", "november", "batch")]["total_usd"] < 20 * 5 * per5 * 1.01
    opus = [dict(r, judge="opus") for r in rows.values()]
    claude = {(p["plan"], p["pricing"]): p for p in projections([result(1)], opus)}
    # arm 3 reused (0), arms 1 and 2 fall back to the all-arms mean per summary
    assert claude[("full", "batch")]["judge_opus"] > 0


# ---------------------------------------------------------------------- summary prompts v3


def test_v3_wording_rules_in_every_summary_prompt_and_the_verifier() -> None:
    assert S.PROMPT_VERSION == "v4"  # v4 keeps the v3 rules and adds rule 14
    for text in (S.SUMMARIZER_SYSTEM, arm_prompts.ARM1_SYSTEM, arm_prompts.ARM2_SYSTEM):
        assert "13. Wording" in text and '"19.4% of those", not "19.4% of the cases"' in text
        for word in ("pan-cancer", "much of", "truncating", "the majority", "in vivo"):
            assert word in text
        # rule 14 (v4): attachment, scope words, sources, abbreviations
        assert "14. Attachment, scope, sources and abbreviations" in text
        for word in ('"and others"', '"only"', "disease map", "abbreviations"):
            assert word in text
    for word in ("pan-cancer", "much of", "truncating", "denominator", "in vivo"):
        assert word in S.VERIFIER_SYSTEM
    for word in ("moved from what the cited text", '"and others"', "disease map", "abbreviation"):
        assert word in S.VERIFIER_SYSTEM
    frozen_v2 = {
        "summarizer": "10cbd3bb02cdbb74abb790fb993d17bd1551aafdc57307ed30aa6b51a707cead",
        "verifier": "d2165d5ebb6d6ace5117a9699a691ae0a07b3797fa009d99d8d68b2c7e27ee89",
    }
    assert all(S.prompt_sha256(r) != h for r, h in frozen_v2.items())  # type: ignore[arg-type]


def test_heldout_plan() -> None:
    assert arms_cli.PLANS["heldout"] == {1: (3, 4, 5), 2: (3, 4, 5)}


def test_arm3_in_every_run_of_every_plan() -> None:
    """Arm 3 (arm 5's first summary, before the verifier) runs wherever arm 5 does."""
    for plan in arms_cli.PLANS.values():
        assert all(3 in arms for arms in plan.values() if 5 in arms)
    assert arms_cli.PLANS["pilot"] == {1: (1, 2, 3, 4, 5), 2: (3, 4, 5)}


# ---------------------------------------------------------------------- frozen prompts

FROZEN = {
    "judge": "7d506dc43d5f4dab98977f44a6374619e411d892cb4283f5a639e01079fe8839",
    "summarizer": "2a00b6c40a697ca2d2ae0bc24ac4e30c8393ec76f3dbdebe70f7674fb3ea2db0",
    "revision": "fc327164cb1701b3a9224a49e7312b8fce459b60c7331b3a0a0109d20b38f81e",
    "verifier": "02cf02bddc8dcebcd634d9ee1a9c8f6b0abc6aac8b5aef8f379ec0da84d49033",
    "arm1": "14c725eaa0064bdd22e734a7a625cb20f9e0ecdb16258ff5c079160c2b7bbbf6",
    "arm2": "607e4ef8482fbefaf1dc8d4c9a029edd92c2150e152c7521accb7056456025bc",
}


def test_prompts_frozen() -> None:
    """Judge v2 and summary/verifier/arm 1-2 v4 are frozen: the test runs use exactly these;
    no change after the freeze."""
    now = {
        "judge": judge_prompt_sha256(),
        **{r: S.prompt_sha256(r) for r in ("summarizer", "revision", "verifier")},
        "arm1": arm_prompts.prompt_sha256("arm1"),
        "arm2": arm_prompts.prompt_sha256("arm2"),
    }
    assert now == FROZEN


def test_run_judges_parallel_runs_keep_reuse(monkeypatch: pytest.MonkeyPatch) -> None:
    from test_gemini_judge import LabelBackend

    from veritum.scoring import cli as SC

    labels: list[str] = []
    monkeypatch.setattr(
        SC, "make_judge", lambda n, label, o: labels.append(label) or LabelBackend(n, label)
    )
    items = [
        SummaryItem(a, r, "V1", ITEM, "q", [sentence("S01", "x")])
        for a in (3, 5)
        for r in (1, 2, 3)
    ]
    judged, _ = SC.run_judges(
        items, ["gemini"], "p", {"parallel_runs": True}, split=True, reuse=None
    )
    assert len(judged) == 6 and len(labels) == 6
    for run in (1, 2, 3):
        assert labels.index(f"p-gemini-arm5-r{run}") < labels.index(f"p-gemini-arm3-r{run}")
    arm3 = [j for j in judged if j.arm == 3]
    assert all(not j.requested and j.sentences_reused == 1 for j in arm3)
