"""Main analysis code (analysis/): every function on small synthetic inputs. No model call, no
real run output read; the hand-audit helper is tested on a synthetic filled sheet only."""

from __future__ import annotations

import json
import math
import sqlite3
from pathlib import Path
from typing import Any

import pytest

from analysis import audit_helper, civicfact_onesided, figures, horak, paired, summary_list
from analysis.common import arm_interval, md_table, pct, pooled
from analysis.main_results import frozen_check, per_arm_rows
from veritum.arms.schema import ArmResult
from veritum.scoring.stats import paired_ratio

# ---------------------------------------------------------------------- common


def test_pct_and_pooled() -> None:
    assert pct(1, 3) == 33.3
    assert pct(1, 0) is None
    assert pooled({"a": (1.0, 2.0), "b": (3.0, 2.0)}) == 1.0


def test_arm_interval_is_deterministic_and_brackets_the_value() -> None:
    obs = {f"v{i}": (float(i % 3), 3.0) for i in range(40)}
    lo, hi = arm_interval(obs)
    assert (lo, hi) == arm_interval(obs)
    assert lo <= pooled(obs) <= hi
    assert all(math.isnan(x) for x in arm_interval({}))


def test_md_table() -> None:
    text = md_table([{"a": 1, "b": 0.123456, "c": None}, {"a": "x|y", "b": 2.0, "c": "z"}])
    assert text.splitlines()[0] == "| a | b | c |"
    assert "| 1 | 0.1235 |  |" in text
    assert "x/y" in text
    assert md_table([]) == "(none)\n"


# ---------------------------------------------------------------------- paired


def _line(lid: str, record: str, section: str = "known", **kw: Any) -> dict[str, Any]:
    return {
        "line_id": lid,
        "section": section,
        "source": "CIViC",
        "source_record_id": record,
        "text": record,
        **kw,
    }


def _res(
    arm: int, run: int, item: str, lines: list[dict[str, Any]], cites: list[list[str]]
) -> ArmResult:
    summary = [
        {"sentence_id": f"S{i + 1:02d}", "text": "x", "cites": c, "kind": "finding"}
        for i, c in enumerate(cites)
    ]
    return ArmResult(
        arm=arm, run=run, item_id=item, name=item, report={"lines": lines, "summary": summary}
    )


def test_stability_obs_per_variant() -> None:
    a = [_line("L01", "EID1"), _line("L02", "EID2")]
    b = [_line("L01", "EID1"), _line("L02", "EID3")]
    rs = {
        "V": [
            _res(5, 1, "V", a, [["L01"], ["L02"]]),
            _res(5, 2, "V", a, [["L01"]]),
            _res(5, 3, "V", b, [["L01"]]),
        ]
    }
    ev = paired.evidence_jaccard_obs(rs)["V"]
    # pairs: (1,2) = 1, (1,3) = 1/3, (2,3) = 1/3
    assert ev[1] == 3.0 and abs(ev[0] - (1 + 2 / 3)) < 1e-9
    every = paired.cited_every_run_obs(rs)["V"]
    assert every[1] >= every[0] >= 1.0
    cj = paired.cited_jaccard_obs(rs)["V"]
    assert cj[1] == 3.0 and 0 < cj[0] < 3


def test_cited_every_run_needs_two_runs() -> None:
    rs = {"V": [_res(5, 1, "V", [_line("L01", "EID1")], [["L01"]])]}
    assert paired.cited_every_run_obs(rs) == {}


def test_paired_rows_use_the_frozen_bootstrap() -> None:
    a = {f"v{i}": (2.0, 2.0) for i in range(10)}
    b = {f"v{i}": (1.0, 2.0) for i in range(10)}
    rows = paired.paired_rows({"m": {5: a, 1: b}})
    assert rows == [paired_ratio("m", a, b, ("arm5", "arm1")).row()]
    assert rows[0]["diff"] == 0.5


def test_per_arm_rows_and_frozen_check() -> None:
    obs = {"m": {5: {"v": (1.0, 2.0)}, 1: {}}}
    rows = per_arm_rows(obs)
    assert [r["arm"] for r in rows] == [5] and rows[0]["value"] == 0.5
    ours = [
        {
            "measure": "code-retrievable recall",
            "b": "arm1",
            "value_a": 1.0,
            "value_b": 0.5,
            "diff": 0.5,
            "ci95": (0.4, 0.6),
        }
    ]
    same = [
        {
            "measure": "code-retrievable recall",
            "b": "arm1",
            "value_a": 1.0,
            "value_b": 0.5,
            "diff": 0.5,
            "ci95": [0.4, 0.6],
        }
    ]
    assert frozen_check(same, ours) == [
        {"measure": "code-retrievable recall", "b": "arm1", "identical": True}
    ]
    other = [dict(same[0], diff=0.4)]
    assert frozen_check(other, ours)[0]["identical"] is False


# ---------------------------------------------------------------------- summary vs list


def _report() -> dict[str, Any]:
    lines = [
        {
            "line_id": "L01",
            "section": "therapy",
            "direction": "resistance",
            "cancer_type_match": "same",
            "source": "CIViC",
        },
        {
            "line_id": "L02",
            "section": "therapy",
            "direction": "sensitivity",
            "cancer_type_match": "same",
            "source": "FDA label (openFDA)",
        },
        {
            "line_id": "L03",
            "section": "therapy",
            "direction": "sensitivity",
            "cancer_type_match": "other",
            "source": "FDA label (openFDA)",
        },
        {
            "line_id": "L04",
            "section": "germline",
            "direction": "not_assessed",
            "source": "ClinVar germline",
        },
        {"line_id": "L05", "section": "predicted", "direction": "supports_oncogenic"},
        {"line_id": "L06", "section": "measured", "direction": "not_assessed"},
    ]
    summary = [
        {"sentence_id": "S01", "cites": ["L01", "L02"]},
        {"sentence_id": "S02", "cites": ["L05", "L06"], "kind": "conflict"},
    ]
    return {"lines": lines, "summary": summary, "conflicts": [{"line_ids": ["L05", "L06"]}]}


def test_kind_of() -> None:
    lines = _report()["lines"]
    assert [summary_list.kind_of(x) for x in lines] == [
        "resistance_same",
        "fda_approval_same",
        None,
        "germline",
        None,
        None,
    ]


def test_report_profile_and_summarize() -> None:
    p = summary_list.report_profile(_report())
    assert (p["lines"], p["sentences"], p["lines_cited"]) == (6, 2, 4)
    assert p["kinds"]["germline"] == {"present": 1, "cited": 0}
    assert p["kinds"]["conflict"] == {"present": 2, "cited": 2}
    assert p["conflicts_stated"] == 1
    s = summary_list.summarize([p, p])
    assert s["compression"] == round(4 / 12, 3)
    assert s["lines_cited_pct"] == pct(8, 12)
    assert s["kinds"]["resistance_same"]["reports_all_cited_pct"] == 100.0
    assert s["kinds"]["germline"]["lines_cited_pct"] == 0.0
    assert s["conflicts"]["stated_pct"] == 100.0
    rows = summary_list.table_rows({5: s})
    assert {r["kind"] for r in rows} == set(summary_list.KINDS)


def test_conflict_needs_two_lines_in_one_sentence() -> None:
    r = _report()
    r["summary"] = [
        {"sentence_id": "S01", "cites": ["L05"]},
        {"sentence_id": "S02", "cites": ["L06"]},
    ]
    assert summary_list.report_profile(r)["conflicts_stated"] == 0


# ---------------------------------------------------------------------- CIViC-Fact


RECORD = {
    "disease": "Papillary Thyroid Carcinoma",
    "therapies": ["Dabrafenib"],
    "phenotypes": ["Goiter"],
}


@pytest.mark.parametrize(
    ("reason", "expected"),
    [
        ("The 'rare germline' origin is not stated.", ["variant origin"]),
        ("'predictive evidence' is not backed by the quote.", ["evidence type"]),
        ("The quote covers thyroid cells, not this disease.", ["disease name"]),
        ("The quote says nothing about papillary tumors.", ["disease name"]),
        ("No phenotype is named.", ["phenotypes"]),
        ("The goiter is not mentioned.", ["phenotypes"]),
        ("Dabrafenib is not named in the quote.", ["therapy"]),
        ("The sentence overstates a suggestion.", ["other"]),
        ("Somatic status and the therapy are unstated.", ["variant origin", "therapy"]),
    ],
)
def test_reason_categories(reason: str, expected: list[str]) -> None:
    assert civicfact_onesided.categories(reason, RECORD) == expected


def test_not_mentioned() -> None:
    assert civicfact_onesided.not_mentioned("The quote says nothing about FGFR3 R248C.")
    assert not civicfact_onesided.not_mentioned("The quote supports it.")


ROWS = [
    {"id": "a", "gold": "SUPPORTS", "verdict": "supported", "claim": "c"},
    {"id": "b", "gold": "SUPPORTS", "verdict": "unsupported", "claim": "c"},
    {"id": "c", "gold": "REVISIONS", "verdict": "contradicted", "claim": "c"},
    {"id": "d", "gold": "NEI", "verdict": "unsupported", "claim": "c"},
]


def test_label_table_and_reject_everything() -> None:
    t = civicfact_onesided.label_table(ROWS, lambda r: str(r["verdict"]))
    assert t["agree"] == 3 and t["balanced_accuracy_pct"] == round(100 * (0.5 + 1 + 1) / 3, 1)
    rej = civicfact_onesided.label_table(ROWS, lambda r: "unsupported")
    assert rej["by_label"]["SUPPORTS"]["agree"] == 0 and rej["agree"] == 2
    two = civicfact_onesided.two_sided(ROWS)
    assert (two["true_claims_accepted"], two["other_claims_rejected"]) == (1, 2)


def test_load_reasons_and_tally(tmp_path: Path) -> None:
    calls = tmp_path / "llm_calls.jsonl"
    calls.write_text(json.dumps({"case_id": "civicfact-b", "request_key": "k1"}) + "\n", "utf-8")
    db = tmp_path / "llm.sqlite"
    con = sqlite3.connect(db)
    con.execute("create table responses (key text primary key, content text)")
    content = {
        "verdicts": [{"reason": "The somatic origin is not stated.", "verdict": "unsupported"}]
    }
    con.execute("insert into responses values (?, ?)", ("k1", json.dumps(content)))
    con.commit()
    con.close()
    reasons = civicfact_onesided.load_reasons(calls, db)
    assert reasons == {"b": "The somatic origin is not stated."}
    pairs = {
        "b": {
            "id": "b",
            "claim.flat": json.dumps(RECORD),
            "claim.source": "civic + modified disease specificity",
        }
    }
    tally = civicfact_onesided.reason_tally(ROWS, reasons, pairs)
    assert tally["rejected_true_claims"] == 1
    assert tally["by_category"]["variant origin"]["n"] == 1
    assert tally["modified_disease_claims"]["n"] == 1
    assert len(tally["examples"]) == 1


# ---------------------------------------------------------------------- Horak


def test_three_class_and_agreement() -> None:
    cases = [
        {"class": "likely_oncogenic", "truth": "oncogenic"},
        {"class": "uncertain", "truth": "uncertain"},
        {"class": "likely_benign", "truth": "benign"},
        {"class": "uncertain", "truth": "oncogenic"},
    ]
    a = horak.agreement(cases)
    assert (a["five_class"], a["three_class"], a["n"]) == (1, 3, 4)
    c = horak.confusion(cases)
    assert c["oncogenic"]["uncertain"] == 1 and c["benign"]["likely_benign"] == 1


def test_codes_and_points() -> None:
    assert horak.parse_codes("OS2, OS3; OP4") == ["OS2", "OS3", "OP4"]
    assert horak.parse_codes("None") == []
    assert horak.code_points("OS2") == 4
    assert horak.code_points("OS2_Moderate") == 2
    assert horak.code_points("SBS2_supporting") == -1
    assert horak.base("OS2_Moderate") == "OS2"


def _row(truth: str, ours: str, points: int, listed: list[str], met: list[str]) -> dict[str, Any]:
    return {
        "variant": "G X1Y",
        "horak_class": truth,
        "our_class": ours,
        "our_points": points,
        "horak_codes": listed,
        "our_codes": met,
        "horak_points": 0,
        "horak_codes_points": 0,
    }


def test_explain_undercall_groups() -> None:
    # 2 points (OP1, OP4) + OS2 (4, not evaluable) = 6 -> likely oncogenic
    assert (
        horak.explain_undercall(
            _row("likely_oncogenic", "uncertain", 2, ["OS2", "OP1", "OP4"], ["OP1", "OP4"])
        )
        == "non-evaluable criteria"
    )
    # needs OS3 (evaluable, not met) as well
    assert (
        horak.explain_undercall(
            _row("oncogenic", "uncertain", 2, ["OS2", "OS3", "OP1", "OP4"], ["OP1", "OP4"])
        )
        == "evaluable criteria we did not meet"
    )
    assert (
        horak.explain_undercall(_row("likely_oncogenic", "uncertain", 1, ["OP4"], ["OP4"]))
        == "not explained"
    )
    assert horak.explain_undercall(_row("uncertain", "uncertain", 1, [], [])) is None


def test_criteria_rows_table_and_summary() -> None:
    hmap = {
        "HORAK_chr1_10_A_G": {
            "chrom": "chr1",
            "start": 10,
            "ref": "A",
            "alt": "G",
            "gene": "G",
            "protein_change": "X1Y",
            "points": 6,
            "sop_codes": "OS2, OP1, OP4",
        }
    }
    assert horak.horak_key(hmap["HORAK_chr1_10_A_G"]) == "HORAK_chr1_10_A_G"
    cases = [
        {
            "name": "HORAK_chr1_10_A_G",
            "truth": "likely_oncogenic",
            "class": "uncertain",
            "points": 2,
            "met": ["OP1", "OP4"],
        }
    ]
    rows = horak.criteria_rows(cases, hmap)
    assert rows[0]["horak_codes_points"] == 6
    table = {r["criterion"]: r for r in horak.criterion_table(rows)}
    assert table["OS2"]["horak_only"] == 1 and table["OS2"]["evaluable"] is False
    assert table["OP1"]["both"] == 1
    s = horak.undercall_summary(rows)
    assert s["undercalls"] == 1 and s["by_group"] == {"non-evaluable criteria": 1}
    assert s["missing_criteria"] == {"OS2": 1} and s["points_mismatch"] == []


# ---------------------------------------------------------------------- figures


def test_figures_write_png_and_csv(tmp_path: Path) -> None:
    rows = [
        {"arm": a, "label": str(a), "value": 50.0 + a, "low": 45.0, "high": 60.0} for a in (1, 5)
    ]
    figures.write_csv(tmp_path / "f.csv", rows)
    assert (tmp_path / "f.csv").read_text("utf-8").startswith("arm,label,value")
    figures.bars_with_intervals(rows, "t", "y", tmp_path / "f.png")
    grouped = [{"group": g, "arm": a, "value": 10.0 * a} for g in ("x", "y") for a in (1, 5)]
    figures.grouped_bars(
        grouped, ["x", "y"], [1, 5], {1: "one", 5: "five"}, "t", "y", tmp_path / "g.png"
    )
    for name in ("f.png", "g.png"):
        assert (tmp_path / name).read_bytes()[:4] == b"\x89PNG"


# ---------------------------------------------------------------------- hand-audit helper


SENTENCE_SHEET = """# Audit sheet: summary sentences

## A001 (KRAS G12D)

> sentence one

- L01: text

Verdict: supported   Note: fine

## A002 (TP53 R175H)

> sentence two

Verdict: unsupported   Note: number not in line

## A003 (BRAF V600E)

> sentence three

Verdict: supported / unsupported / contradicted   Note:

## A004 (EGFR L858R)

> sentence four

Verdict: contradicted
"""
SENTENCE_KEY = (
    "sheet_id\tarm\trun\tname\titem_id\tsentence_id\tverdict_gemini\tverdict_opus\n"
    "A001\t5\t1\tn1\ti1\tS01\tsupported\tsupported\n"
    "A002\t5\t1\tn2\ti2\tS02\tsupported\tunsupported\n"
    "A003\t1\t1\tn3\ti3\tS01\tunsupported\tunsupported\n"
    "A004\t1\t1\tn4\ti4\tS01\tcontradicted\tsupported\n"
)
LIT_SHEET = """# Audit sheet: extra literature lines

## L001 (KRAS G12D, PMID 1)

> quote

text

Relevant: yes   Note:

## L002 (TP53 R175H, PMID 2)

> quote

text

Relevant: no   Note: other variant

## L003 (BRAF V600E, PMID 3)

Relevant: yes / no   Note:
"""
LIT_KEY = (
    "sheet_id\trun\tname\titem_id\tline_id\tpmid\n"
    "L001\t1\tn\ti\tL01\t1\nL002\t1\tn\ti\tL02\t2\nL003\t1\tn\ti\tL03\t3\n"
)


def test_parse_synthetic_sheets() -> None:
    s = audit_helper.parse_sentence_sheet(SENTENCE_SHEET)
    assert s == {"A001": "supported", "A002": "unsupported", "A003": None, "A004": "contradicted"}
    lit = audit_helper.parse_literature_sheet(LIT_SHEET)
    assert lit == {"L001": "yes", "L002": "no", "L003": None}


def test_audit_helper_on_synthetic_sheets(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    (tmp_path / "audit_sentences.md").write_text(SENTENCE_SHEET, "utf-8")
    (tmp_path / "audit_sentences_key.tsv").write_text(SENTENCE_KEY, "utf-8")
    (tmp_path / "audit_literature.md").write_text(LIT_SHEET, "utf-8")
    (tmp_path / "audit_literature_key.tsv").write_text(LIT_KEY, "utf-8")
    report = audit_helper.run(tmp_path)
    s = report["sentences"]
    assert (s["sheet_entries"], s["filled"], s["judges"]) == (4, 3, ["gemini", "opus"])
    by = {r["arm"]: r for r in s["by_arm"]}
    assert by["5"]["filled"] == 2 and by["5"]["human_vs_gemini_pct"] == 50.0
    assert by["5"]["human_vs_opus_pct"] == 100.0 and by["5"]["gemini_vs_opus_pct"] == 50.0
    assert by["1"]["filled"] == 1 and by["1"]["human_vs_gemini_pct"] == 100.0
    assert by["1"]["human_vs_opus_flag_pct"] == 0.0
    assert by["all"]["filled"] == 3
    assert s["confusion"]["gemini"]["unsupported"] == {"supported": 1}
    lit = report["literature"]
    assert (lit["filled"], lit["relevant"], lit["precision_pct"]) == (2, 1, 50.0)
    out = tmp_path / "out" / "report.md"
    audit_helper.main([str(tmp_path), "--out", str(out)])
    text = out.read_text("utf-8")
    assert "3 of 4 filled" in text and "precision 50.0%" in text
    assert "Hand audit" in capsys.readouterr().out
