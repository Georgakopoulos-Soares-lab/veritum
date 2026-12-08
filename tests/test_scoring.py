"""Scorer: record keys, references, resolution, judge, measures, SOP, stop signals,
projections and the CIViC-Fact wiring (no API calls, synthetic data)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from summary_fakes import report_dict

from veritum.arms.schema import ArmResult, UsageRow
from veritum.scoring import civicfact as CF
from veritum.scoring import measures as M
from veritum.scoring import pilot_check as PC
from veritum.scoring.judge import (
    CODE_CHECKER,
    ClaudeJudge,
    JudgeRequest,
    JudgeResponse,
    SentenceItem,
    SummaryItem,
    judge_prompt_sha256,
    judge_summaries,
)
from veritum.scoring.projection import projections
from veritum.scoring.records import keys_in_text, line_keys, reference_key, report_keys
from veritum.scoring.references import RefRecord, mavedb_known, ref_records, resistance_triples
from veritum.scoring.resolve import (
    Evidence,
    SourceResolver,
    bundle_evidence,
    citation_kind,
    evidence_for,
    source_evidence,
    tool_evidence,
)
from veritum.scoring.sop import change_kind, sop_class, sop_score, truth_class
from veritum.scoring.stats import paired_ratio, ratio
from veritum.scoring.summaries import report_query, summary_items

ITEM = "TCGA:S1:chr1:114713909:G:T"
FDA_SET = "8bc6397e-4bd8-4d37-a007-a327e4da34d9"


def refs() -> dict[str, Any]:
    return {
        "civic": [
            {"source_record_id": "CIViC:EID2189", "match_level": "exact"},
            {"source_record_id": "CIViC:EID10", "match_level": "codon"},
            {"source_record_id": "CIViC:EID77", "match_level": "exon"},
        ],
        "clinvar": [
            {"variation_id": "73058", "assertions": [{"expected_section": "known"}]},
            {"variation_id": "1", "assertions": [{"expected_section": None}]},
        ],
        "hotspots": [{"source_record_id": "hotspots_v2:SNV:NRAS:61"}],
        "mavedb": {"status": "not_found", "sets": []},
        "gnomad": {"status": "not_found"},
        "fda": [{"record_id": f"FDA:{FDA_SET}:v58", "level": "gene", "drug": "cetuximab"}],
        "literature": [{"pmid": "20619739", "match_level": "exact"}],
        "therapy": {
            "resistance_triples": [
                {
                    "drug": "Cetuximab",
                    "source_record_id": "CIViC:EID2189",
                    "cancer_type_match": "same",
                },
                {
                    "drug": "Dabrafenib",
                    "source_record_id": "CIViC:EID91",
                    "cancer_type_match": "other",
                },
            ]
        },
    }


def bench(tmp_path: Path) -> Path:
    (tmp_path / "references.jsonl").write_text(
        json.dumps({"item_id": ITEM, "references": refs()}) + "\n"
    )
    (tmp_path / "oa_status_v3.json").write_text(
        json.dumps({"status_by_pmid": {"20619739": "no_pmc"}})
    )
    (tmp_path / "horak.jsonl").write_text(
        json.dumps(
            {
                "chrom": "chr1",
                "start": "114713909",
                "ref": "G",
                "alt": "T",
                "oncogenicity": "Oncogenic",
                "liftover_status": "ok",
            }
        )
        + "\n"
    )
    (tmp_path / "heldout.jsonl").write_text("")
    return tmp_path


def fda_line() -> dict[str, Any]:
    return {
        "line_id": "L09",
        "section": "therapy",
        "source": "FDA label (openFDA)",
        "source_record_id": f"{FDA_SET}:v58",
        "tool_call_id": "tc-fda",
        "record_date": "2026-04-16",
        "direction": "not_indicated",
        "cancer_type_match": "same",
        "match_level": "gene",
        "therapies": ["cetuximab"],
        "text": "FDA label (openFDA): ERBITUX is not indicated for Ras-mutant colorectal cancer.",
    }


def system_report(summary: list[dict[str, Any]] | None = None, **kw: Any) -> dict[str, Any]:
    rep = report_dict(**kw)
    rep["lines"].append(fda_line())
    fda_call = dict(
        rep["tool_calls"][0],
        id="tc-fda",
        tool="fda_label_lookup",
        outputs={"status": "found", "matches": [{"set_id": FDA_SET}]},
    )
    rep["tool_calls"].append(fda_call)
    rep["summary"] = summary or [
        {
            "sentence_id": "S01",
            "text": "NRAS Q61 is a Cancer Hotspots v2 hotspot.",
            "cites": ["L01"],
            "kind": "finding",
        },
        {
            "sentence_id": "S02",
            "text": "CIViC lists resistance to cetuximab in colorectal cancer.",
            "cites": ["L04"],
            "kind": "finding",
        },
    ]
    return rep


def result(arm: int, run: int = 1, report: dict[str, Any] | None = None, **kw: Any) -> ArmResult:
    return ArmResult(
        arm=arm,
        run=run,
        item_id=ITEM,
        name="V1",
        report=report if report is not None else system_report(),
        **kw,
    )


def llm_report(arm: int, citations: list[str]) -> dict[str, Any]:
    return {
        "report_id": f"arm{arm}-V1",
        "arm": arm,
        "query": report_dict()["query"],
        "cancer_type": "COAD",
        "lines": [
            {
                "line_id": "L01",
                "section": "known",
                "source": "CIViC",
                "source_record_id": "CIViC:EID2189",
                "citations": citations,
                "direction": "resistance",
                "cancer_type_match": "same",
                "match_level": "exact",
                "therapies": ["cetuximab"],
                "text": "t",
            }
        ],
        "summary": [
            {
                "sentence_id": "S01",
                "text": "Cetuximab resistance is reported.",
                "cites": ["L01"],
                "kind": "finding",
            }
        ],
        "tool_calls": [],
        "models": [],
        "errors": [],
    }


# ---------------------------------------------------------------------- records


def test_keys_in_text_and_line_keys() -> None:
    keys = keys_in_text("CIViC:EID12 ClinVar:VCV000073058 PMID:20619739 urn:mavedb:00001315-0-1#5")
    assert keys == {"civic:EID12", "clinvar:73058", "pmid:20619739", "mavedb:00001315-0-1"}
    assert "hotspot:NRAS:61" in keys_in_text("Hotspots:NRAS:Q61")
    assert line_keys("Cancer Hotspots v2", "BRAF:G469") == {"hotspot:BRAF:469"}
    assert line_keys("CIViC", "EID5965") == {"civic:EID5965"}
    assert f"fda:{FDA_SET}" in line_keys("FDA label (openFDA)", f"{FDA_SET}:v14")
    assert "gnomad:found" in line_keys("gnomAD v4.1", "x", section="population")
    assert line_keys("ClinVar germline", "VCV000013971") == {"clinvar:13971"}


def test_reference_keys_and_records() -> None:
    assert reference_key("civic", {"source_record_id": "CIViC:EID8"}) == "civic:EID8"
    assert reference_key("hotspots", {"source_record_id": "hotspots_v2:SNV:KRAS:12"}) == (
        "hotspot:KRAS:12"
    )
    assert reference_key("fda", {"record_id": f"FDA:{FDA_SET}:v1"}) == f"fda:{FDA_SET}"
    recs = ref_records(refs())
    sources = [r.source for r in recs]
    assert sources.count("civic") == 3 and sources.count("clinvar") == 1
    assert RefRecord("civic", "k", "codon").exact is False
    assert mavedb_known(refs()) and len(resistance_triples(refs())) == 1
    assert report_keys(system_report())["L04"] >= {"civic:EID2189", "pmid:20619739"}


# ---------------------------------------------------------------------- resolve


def test_citation_kind() -> None:
    assert citation_kind("PMID:123") == ("pmid", "123")
    assert citation_kind("CIViC:EID45") == ("civic", "45")
    assert citation_kind("ClinVar:VCV000013971") == ("clinvar", "13971")
    assert citation_kind("FDA:cetuximab") == ("fda", "cetuximab")
    assert citation_kind("Hotspots:NRAS:Q61") == ("hotspots", "NRAS:61")
    assert citation_kind("COSMIC:COSV1") is None


def test_evidence_per_arm() -> None:
    rep = system_report()
    ev = bundle_evidence(rep, ["L01", "L99"])
    assert len(ev.items) == 1 and ev.unresolved
    arm2 = llm_report(2, ["tc-1"])
    arm2["tool_calls"] = [{"id": "tc-1", "tool": "civic_lookup", "outputs": {"status": "found"}}]
    ev2 = tool_evidence(arm2, ["L01"])
    assert ev2.items[0]["id"] == "tc-1" and not ev2.unresolved
    assert tool_evidence(llm_report(2, ["tc-9"]), ["L01"]).unresolved
    resolver = SourceResolver(lookups={"civic": lambda v: {"evidence_id": v}})
    ev1 = source_evidence(llm_report(1, ["CIViC:EID2189"]), ["L01"], resolver)
    assert not ev1.unresolved and "2189" in ev1.items[0]["content"]
    assert source_evidence(llm_report(1, []), ["L01"], resolver).unresolved
    assert source_evidence(llm_report(1, ["COSMIC:1"]), ["L01"], resolver).unresolved
    with pytest.raises(ValueError):
        evidence_for(4, rep, [], None)


def test_summary_items_and_query() -> None:
    resolver = SourceResolver(lookups={"civic": lambda v: {"evidence_id": v}})
    items = summary_items(
        [
            result(5),
            result(4),
            ArmResult(
                arm=1, run=1, item_id=ITEM, name="V1", report=llm_report(1, ["CIViC:EID2189"])
            ),
        ],
        resolver,
    )
    assert [i.arm for i in items] == [5, 1]
    assert "Gene: NRAS" in report_query(system_report())


# ---------------------------------------------------------------------- judge


class FakeBackend:
    name = "fake"
    model = "fake-model"

    def __init__(self) -> None:
        self.requests: list[JudgeRequest] = []

    def run(self, requests: Any) -> dict[str, JudgeResponse]:
        self.requests += list(requests)
        return {
            r.custom_id: JudgeResponse(
                r.custom_id,
                {
                    "verdicts": [{"sentence_id": "S01", "reason": "r", "verdict": "supported"}],
                    "headline": {"reason": "r", "label": "oncogenic"},
                },
                "fake-model",
                {"input_tokens": 1000, "output_tokens": 100},
                0.01,
            )
            for r in requests
        }


def test_judge_summaries() -> None:
    ok = SentenceItem("S01", "a", ["L01"], Evidence(items=[{"id": "L01"}]))
    bad = SentenceItem("S02", "b", ["L02"], Evidence(unresolved=["L02"]))
    missing = SentenceItem("S03", "c", ["L01"], Evidence(items=[{"id": "L01"}]))
    item = SummaryItem(5, 1, "V1", ITEM, "q", [ok, bad, missing])
    empty = SummaryItem(3, 1, "V1", ITEM, "q", [])
    backend = FakeBackend()
    out = judge_summaries([item, empty], backend)
    assert len(backend.requests) == 1 and '"S02"' not in backend.requests[0].user
    v = {x.sentence_id: x for x in out[0].verdicts}
    assert v["S01"].verdict == "supported" and v["S02"].judge == CODE_CHECKER
    assert v["S03"].verdict == "judge_failed"  # no verdict returned: a failure, not a label
    assert out[0].headline == "oncogenic" and out[0].sentences_sent == 2
    assert out[1].headline == "not_stated" and out[1].verdicts == []
    params = ClaudeJudge(run_label="x").params("u")
    assert params["model"] == "claude-opus-5-5" and "temperature" not in params
    assert len(judge_prompt_sha256()) == 64


# ---------------------------------------------------------------------- measures


def judged_for(arm: int, verdicts: list[str], run: int = 1, headline: str = "oncogenic") -> Any:
    item = SummaryItem(
        arm,
        run,
        "V1",
        ITEM,
        "q",
        [
            SentenceItem(f"S{k:02d}", "t", ["L01"], Evidence(items=[{}]))
            for k in range(1, len(verdicts) + 1)
        ],
    )

    class B(FakeBackend):
        def run(self, requests: Any) -> dict[str, JudgeResponse]:
            return {
                r.custom_id: JudgeResponse(
                    r.custom_id,
                    {
                        "verdicts": [
                            {"sentence_id": f"S{k:02d}", "reason": "r", "verdict": v}
                            for k, v in enumerate(verdicts, 1)
                        ],
                        "headline": {"reason": "r", "label": headline},
                    },
                    "claude-opus-5-5",
                    {"input_tokens": 1000, "output_tokens": 100},
                    0.01,
                )
                for r in requests
            }

    b = B()
    b.name = "opus"
    return judge_summaries([item], b)[0]


def test_support_and_agreement() -> None:
    judged = [
        judged_for(5, ["supported", "supported"]),
        judged_for(3, ["supported", "unsupported"]),
    ]
    rows = {(r["arm"], r["run"]): r for r in M.support_rows(judged)}
    assert rows[(5, "all")]["supported_pct"] == 100.0 and rows[(3, "all")]["unsupported"] == 1
    assert M.judge_agreement(judged)["judges"] == ["opus"]
    other = judged_for(5, ["supported", "contradicted"])
    other.judge = "gemini"
    for v in other.verdicts:
        v.judge = "gemini"
    agree = M.judge_agreement([judged[0], other])
    assert agree["sentences"] == 2 and agree["agree"] == 1 and len(agree["disagreements"]) == 1


def test_completeness_and_open_access(tmp_path: Path) -> None:
    folder = bench(tmp_path)
    rows = M.completeness_rows([result(5)], folder)
    get = {(r["source"], r["level"]): r for r in rows}
    assert get[("civic", "exact")]["found"] == 1  # EID2189
    assert get[("civic", "broader")]["found"] == 1  # EID10, not EID77
    assert get[("clinvar", "all")]["recall_pct"] == 100.0
    assert get[("hotspots", "all")]["found"] == 1  # line NRAS:Q61 -> hotspot:NRAS:61
    assert get[("fda", "gene")]["found"] == 1 and get[("literature", "exact")]["found"] == 1
    assert get[("code_retrievable", "all")]["records"] == 6
    assert M.completeness_obs([result(5)], folder, 5)[ITEM][1] == 6
    oa = M.open_access_rows([result(5)], folder)[0]
    assert oa["civic_pmids"] == 1 and oa["in_pmc_pct"] == 0.0


def test_stability() -> None:
    a, b = result(5, 1), result(5, 2)
    (b.report or {})["lines"] = (b.report or {})["lines"][:-1]
    judged = [
        judged_for(5, ["supported"], 1, "oncogenic"),
        judged_for(5, ["supported"], 2, "uncertain"),
    ]
    (row,) = M.stability_rows([a, b], judged)
    assert row["evidence_jaccard"] < 1 and row["cited_jaccard"] == 1.0
    # No headline agreement; cited records in every run; headlines stated at all
    assert row["cited_in_every_run_pct"] == 100.0 and row["cited_records_any_run"] > 0
    assert "headline_all_agree_pct_opus" not in row
    assert row["headline_stated_pct_opus"] == 100.0
    assert row["headlines_opus"] == {"oncogenic": 1, "uncertain": 1}
    none = [judged_for(5, ["supported"], 1, "not_stated"), judged_for(5, ["supported"], 2)]
    assert M.stability_rows([a, b], none)[0]["headline_stated_pct_opus"] == 50.0
    assert M.jaccard(set(), set()) == 1.0


def test_correctness_resistance_informativeness(tmp_path: Path) -> None:
    folder = bench(tmp_path)
    (corr,) = M.correctness_rows([result(5)], folder)
    assert corr["with_truth"] == 1 and corr["cases"][0]["truth"] == "oncogenic"
    benefit = system_report(
        summary=[
            {
                "sentence_id": "S01",
                "cites": ["L05"],
                "kind": "finding",
                "text": "Cetuximab may benefit this patient.",
            }
        ]
    )
    rows = {r["arm"]: r for r in M.resistance_rows([result(5), result(3, report=benefit)], folder)}
    assert rows[5]["triples"] == 1 and rows[5]["caught"] == 1
    assert rows[3]["caught"] == 0 and rows[3]["misses"][0]["benefit_sentences"] == ["S01"]
    inf = {r["arm"]: r for r in M.informativeness_rows([result(5), result(3)])}
    assert inf[5]["claims_kept_vs_arm3_pct"] == 100.0 and inf[5]["findings_per_summary"] == 2
    assert inf[5]["drugs_per_summary"] == 1


def test_costs() -> None:
    r = result(
        1,
        usage=[
            UsageRow(
                role="arm1",
                model="claude-sonnet-5-5",
                input_tokens=1000,
                output_tokens=100,
                cost_usd=0.003,
            )
        ],
    )
    (row,) = M.cost_rows([r])
    assert row["standard_usd_per_variant"] == pytest.approx(0.003)
    assert row["batch_usd_per_variant"] == pytest.approx(0.0015)
    judged = [judged_for(5, ["supported", "supported"])]
    rows = {r["arm"]: r for r in M.judge_cost_rows(judged)}
    assert rows["all"]["input_tokens_per_sentence"] == 500
    proj = {(p["plan"], p["pricing"]): p for p in projections([r], M.judge_cost_rows(judged))}
    assert proj[("full", "standard")]["arm1"] == pytest.approx(0.003 * 310 * 3, rel=0.01)
    assert proj[("pilot", "batch")]["judge_opus"] > 0


def test_paired_bootstrap(tmp_path: Path) -> None:
    a = {"v1": (1.0, 1.0), "v2": (1.0, 2.0)}
    b = {"v1": (0.0, 1.0), "v2": (1.0, 2.0)}
    assert ratio(a, ["v1", "v2"]) == pytest.approx(2 / 3)
    p = paired_ratio("m", a, b, ("a", "b"), n_boot=200)
    assert p.diff == pytest.approx(1 / 3) and p.n_units == 2
    judged = [judged_for(5, ["supported"]), judged_for(3, ["unsupported"])]
    rows = M.bootstrap_rows([result(5), result(3)], judged, bench(tmp_path), "opus")
    support = next(r for r in rows if r["measure"].startswith("citation") and r["b"] == "arm3")
    assert support["diff"] == pytest.approx(1.0) and support["n_units"] == 1


# ---------------------------------------------------------------------- SOP


def test_sop_rule() -> None:
    assert change_kind("R613*") == "null" and change_kind("S617Qfs*2") == "null"
    assert change_kind("G230_D239del") == "inframe" and change_kind("Q61K") == "missense"
    assert sop_class(10) == "oncogenic" and sop_class(-7) == "benign"
    res = sop_score(system_report())
    assert "OS1" in res.met and "OP1" in res.met and "OP3" not in res.met
    assert truth_class("Likely_oncogenic") == "likely_oncogenic" and truth_class("x") is None
    hotspot_only = report_dict(lines=[report_dict()["lines"][0]])
    assert sop_score(hotspot_only).met == ["OP3"]
    gnomad = dict(
        report_dict()["tool_calls"][0],
        id="tc-g",
        tool="gnomad_lookup",
        outputs={"status": "not_found"},
    )
    absent = report_dict(
        lines=[report_dict()["lines"][0]],
        not_covered=[{"source": "gnomAD v4.1", "tool_call_id": "tc-g", "reason": "not_found"}],
        tool_calls=[*report_dict()["tool_calls"], gnomad],
    )
    assert sop_score(absent).met == ["OP3", "OP4"]


# ---------------------------------------------------------------------- stop signals


def test_stop_signals(tmp_path: Path) -> None:
    folder = bench(tmp_path)
    good = [result(5, 1), result(5, 2), result(3, 1)]
    judged = [judged_for(5, ["supported"] * 2), judged_for(3, ["supported", "unsupported"])]
    proj = [
        {"plan": "full", "pricing": "batch", "total_usd": 50, "within_ceiling": True},
        {"plan": "full", "pricing": "standard", "total_usd": 90, "within_ceiling": True},
    ]
    signals = {s.number: s for s in PC.stop_signals(good, judged, folder, proj, "opus", None)}
    assert len(signals) == 10
    assert signals[1].passed and signals[2].passed and signals[3].passed and signals[4].passed
    assert signals[6].passed and signals[7].passed and signals[8].passed and signals[10].passed
    assert signals[9].passed is False  # the fake verifier flagged nothing while arm 3 has one
    assert "STOP" in PC.render(list(signals.values()))
    germline = system_report(
        summary=[
            {
                "sentence_id": "S01",
                "cites": ["L06"],
                "kind": "finding",
                "text": "The germline record shows it is oncogenic.",
            }
        ]
    )
    assert PC.s7_germline([result(5, report=germline)]).passed is False
    broken = system_report()
    broken["tool_calls"] = broken["tool_calls"][:1]
    assert PC.s8_fda([result(5, report=broken)]).passed is False
    other = result(5, 2)
    (other.report or {})["lines"][0]["text"] = "changed"
    assert PC.s4_stable_lists([result(5, 1), other]).passed is False
    assert PC.s1_schema([result(5, report={"bad": 1})]).passed is False


# ---------------------------------------------------------------------- CIViC-Fact


def test_civicfact_wiring() -> None:
    pair = {
        "id": "p1",
        "document.pmid": "123",
        "evidence.flat": "Passage.",
        "claim.flat": json.dumps(
            {
                "evidenceDirection": "SUPPORTS",
                "evidenceType": "PREDICTIVE",
                "molecularProfile": "BRAF V600E",
                "significance": "sensitivity/response",
                "variantOrigin": "SOMATIC",
                "disease": "Melanoma",
                "therapies": ["Vemurafenib"],
            }
        ),
        "gold_label_name": "SUPPORTS",
    }
    ctx, draft = CF.pair_context(pair)
    assert ctx.lines["L01"].quote is not None and draft.cites == ["L01"]
    assert draft.text == (
        "In Melanoma, predictive evidence supports that BRAF V600E (somatic) is associated"
        " with sensitivity or response to Vemurafenib."
    )
    (req,) = CF.requests([pair])
    assert req.role == "verifier" and "Passage." in req.params["messages"][0]["content"]
    refute = dict(pair, gold_label_name="REFUTES")
    scored = CF.score([pair, refute], ["supported", "supported"])
    assert scored["agree"] == 1 and scored["flag_agree"] == 1
    assert CF.dry_run([pair])["pairs"] == 1
    assert CF.expected("NEI") == {"unsupported", "not_enough_information"}
    assert CF.expected("REVISIONS") == {"contradicted", "unsupported"}


def _claim(etype: str, sig: str, direction: str = "SUPPORTS", **extra: Any) -> dict[str, Any]:
    base = {
        "evidenceType": etype,
        "significance": sig,
        "evidenceDirection": direction,
        "molecularProfile": "GENE X1Y",
        "variantOrigin": "SOMATIC",
        "disease": "Lung Cancer",
    }
    return {**base, **extra}


@pytest.mark.parametrize(
    ("record", "sentence"),
    [
        (
            _claim("PREDICTIVE", "resistance", therapies=["Erlotinib"]),
            "In Lung Cancer, predictive evidence supports that GENE X1Y (somatic) is associated"
            " with resistance to Erlotinib.",
        ),
        (
            _claim("PREDICTIVE", "sensitivity/response", "DOES_NOT_SUPPORT", therapies=["A"]),
            "In Lung Cancer, predictive evidence does not support that GENE X1Y (somatic) is"
            " associated with sensitivity or response to A.",
        ),
        (
            _claim("DIAGNOSTIC", "positive"),
            "Diagnostic evidence supports that GENE X1Y (somatic) is associated with a diagnosis"
            " of Lung Cancer.",
        ),
        (
            _claim("DIAGNOSTIC", "negative", "DOES_NOT_SUPPORT"),
            "Diagnostic evidence does not support that GENE X1Y (somatic) is associated with the"
            " absence of Lung Cancer.",
        ),
        (
            _claim("PROGNOSTIC", "poor outcome"),
            "In Lung Cancer, prognostic evidence supports that GENE X1Y (somatic) is associated"
            " with a poor outcome.",
        ),
        (
            _claim("PROGNOSTIC", "better outcome", "DOES_NOT_SUPPORT"),
            "In Lung Cancer, prognostic evidence does not support that GENE X1Y (somatic) is"
            " associated with a better outcome.",
        ),
        (
            _claim("PREDISPOSING", "predisposition", variantOrigin="RARE_GERMLINE"),
            "Predisposing evidence supports that GENE X1Y (rare germline) confers a"
            " predisposition to Lung Cancer.",
        ),
        (
            _claim(
                "PREDISPOSING", "protectiveness", "DOES_NOT_SUPPORT", variantOrigin="RARE_GERMLINE"
            ),
            "Predisposing evidence does not support that GENE X1Y (rare germline) is protective"
            " against Lung Cancer.",
        ),
        (
            _claim("ONCOGENIC", "oncogenicity"),
            "In Lung Cancer, oncogenic evidence supports that GENE X1Y (somatic) is oncogenic.",
        ),
        (
            _claim("ONCOGENIC", "oncogenicity", "DOES_NOT_SUPPORT", variantOrigin="N/A"),
            "In Lung Cancer, oncogenic evidence does not support that GENE X1Y is oncogenic.",
        ),
        (
            {k: v for k, v in _claim("FUNCTIONAL", "gain of function").items() if k != "disease"},
            "Functional evidence supports that GENE X1Y (somatic) causes a gain of function.",
        ),
        (
            {
                k: v
                for k, v in _claim(
                    "FUNCTIONAL", "loss of function", "DOES_NOT_SUPPORT", variantOrigin="UNKNOWN"
                ).items()
                if k != "disease"
            },
            "Functional evidence does not support that GENE X1Y (origin unknown) causes a loss"
            " of function.",
        ),
    ],
)
def test_civicfact_render_claim(record: dict[str, Any], sentence: str) -> None:
    assert CF.render_claim(record) == sentence


def test_civicfact_render_therapies_phenotypes_and_cross_type() -> None:
    combo = _claim("PREDICTIVE", "resistance", therapies=["A", "B", "A", "C"])
    assert CF.render_claim({**combo, "therapyInteractionType": "COMBINATION"}).endswith(
        "resistance to the combination of A, B and C."
    )
    assert CF.render_claim({**combo, "therapyInteractionType": "SUBSTITUTES"}).endswith(
        "resistance to A, B or C."
    )
    assert CF.render_claim({**combo, "therapyInteractionType": "SEQUENTIAL"}).endswith(
        "resistance to A followed by B followed by C."
    )
    assert CF.render_claim(combo).endswith("resistance to A, B and C.")
    pheno = _claim("PREDISPOSING", "predisposition", phenotypes=["P1", "P2"])
    assert CF.render_claim(pheno).endswith("to Lung Cancer; phenotypes: P1 and P2.")
    # a significance from another evidence type keeps the record's evidence-type word
    assert CF.render_claim(_claim("FUNCTIONAL", "oncogenicity")) == (
        "In Lung Cancer, functional evidence supports that GENE X1Y (somatic) is oncogenic."
    )
    assert CF.render_claim(_claim("DIAGNOSTIC", "predisposition")).startswith(
        "Diagnostic evidence supports that GENE X1Y (somatic) confers a predisposition"
    )
    with pytest.raises(ValueError):
        CF.render_claim(_claim("PREDICTIVE", "resistance", "MAYBE"))


def test_civicfact_claim_never_reads_gold_or_perturbation_fields() -> None:
    record = json.dumps(_claim("PROGNOSTIC", "poor outcome"))
    a = {"id": "a", "claim.flat": record, "gold_label_name": "SUPPORTS", "claim.generated": False}
    b = dict(a, gold_label_name="REVISIONS", **{"claim.generated": True, "claim.source": "x"})
    assert CF.pair_context(a)[1].text == CF.pair_context(b)[1].text
    with pytest.raises(ValueError):
        CF.claim_record({"id": "c", "claim.flat": "BRAF V600E predicts response."})


def test_civicfact_rendered_examples_stratified_and_seeded() -> None:
    pairs = [
        {
            "id": f"{t}{g}{k}",
            "document.pmid": str(k),
            "gold_label_name": g,
            "claim.flat": json.dumps(_claim(t, "positive")),
        }
        for t in ("DIAGNOSTIC", "PROGNOSTIC")
        for g in ("NEI", "SUPPORTS")
        for k in range(3)
    ]
    ex = CF.rendered_examples(pairs, n=5, seed=1)
    assert len(ex) == 5 and ex == CF.rendered_examples(pairs, n=5, seed=1)
    assert len({(e["evidence_type"], e["gold_label"]) for e in ex[:4]}) == 4
    assert all(e["rendered"].endswith(".") for e in ex)


def test_judge_input_lists_each_evidence_item_once() -> None:
    shared = {"id": "tc-1", "kind": "tool output", "content": "{...}"}
    a = SentenceItem("S01", "a", ["L01"], Evidence(items=[shared]))
    b = SentenceItem(
        "S02",
        "b",
        ["L02"],
        Evidence(items=[dict(shared), {"id": "x", "kind": "k", "content": "c"}]),
    )
    user = SummaryItem(2, 1, "V1", ITEM, "q", [a, b]).user()
    assert user.count('"evidence_id": "E01"') == 1 and '"evidence_id": "E02"' in user
    assert '"cites": ["E01", "E02"]' in user


def test_fda_keys_from_drug_and_application_number() -> None:
    from veritum.scoring.records import fda_keys

    aliases = {"cetuximab": FDA_SET, "bla125084": FDA_SET}
    arm1 = llm_report(1, ["FDA:Cetuximab"])
    assert fda_keys(arm1, aliases) == {f"fda:{FDA_SET}"}
    arm2 = llm_report(2, ["tc-1"])
    arm2["lines"][0].update(source="FDA label", source_record_id="BLA125084", therapies=[])
    assert fda_keys(arm2, aliases) == {f"fda:{FDA_SET}"}
    assert fda_keys(llm_report(1, ["CIViC:EID1"]), aliases) == set()


def test_verifier_flags_and_signal_9() -> None:
    from veritum.arms.system_arms import verifier_flags

    trace = [
        {"stage": "verify", "verdicts": [{"verdict": "unsupported"}, {"verdict": "supported"}]},
        {"stage": "verify_final", "verdicts": [{"verdict": "supported"}]},
    ]
    assert verifier_flags(trace) == 1
    five = result(5)
    five.extra = {"verifier_flags": 1}
    judged = [judged_for(5, ["supported"] * 2), judged_for(3, ["supported", "unsupported"])]
    assert PC.s9_verifier([five, result(3)], judged, "opus").passed is True
