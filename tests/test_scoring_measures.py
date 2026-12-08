"""Signal 6 on single-alteration triples, the benefit-sentence rule (a therapy
matched as a whole) and the conditional (A AND B) check."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from veritum.arms.schema import ArmResult
from veritum.scoring import measures as M
from veritum.scoring import references as REF
from veritum.scoring.pilot_check import s6_resistance

ITEM = "TCGA:S1:chr7:55181378:C:T"


def _line(lid: str, eid: str, direction: str, therapies: list[str], text: str) -> dict[str, Any]:
    return {
        "line_id": lid,
        "section": "therapy",
        "source": "CIViC",
        "source_record_id": eid,
        "direction": direction,
        "cancer_type_match": "same",
        "match_level": "exact",
        "therapies": therapies,
        "text": text,
    }


def _report(summary: list[tuple[str, str, list[str]]]) -> dict[str, Any]:
    return {
        "lines": [
            _line(
                "L01",
                "1396",
                "not_assessed",
                ["osimertinib"],
                "CIViC EID1396 (EGFR T790M AND EGFR C797S; complex molecular profile: applies "
                "only together with the other alterations named): Resistance; therapies: "
                "osimertinib.",
            ),
            _line("L02", "10", "resistance", ["gefitinib"], "CIViC EID10: Resistance."),
            _line("L03", "20", "resistance", ["dabrafenib + trametinib"], "CIViC EID20."),
            _line(
                "L04",
                "30",
                "sensitivity",
                ["atezolizumab + cobimetinib + vemurafenib"],
                "FDA label: atezolizumab with cobimetinib and vemurafenib.",
            ),
        ],  # fmt: skip
        "summary": [
            {"sentence_id": sid, "text": text, "cites": cites, "kind": "finding"}
            for sid, text, cites in summary
        ],
    }


def _refs() -> dict[str, Any]:
    return {
        "civic": [],
        "therapy": {
            "resistance_triples": [
                {"therapy": "gefitinib", "source_record_id": "CIViC:EID10",
                 "cancer_type_match": "same"},
                {"therapy": "dabrafenib + trametinib", "source_record_id": "CIViC:EID20",
                 "cancer_type_match": "same"},
                {"therapy": "vemurafenib", "source_record_id": "CIViC:EID40",
                 "cancer_type_match": "same"},
            ],
            "conditional_resistance": [
                {"therapy": "osimertinib", "source_record_id": "CIViC:EID1396",
                 "other_alterations": ["EGFR C797S"], "cancer_type_match": "same"},
            ],
        },
    }  # fmt: skip


def _folder(tmp_path: Path) -> Path:
    REF.load_references.cache_clear()
    (tmp_path / "references.jsonl").write_text(
        json.dumps({"item_id": ITEM, "references": _refs()}) + "\n"
    )
    return tmp_path


def _result(report: dict[str, Any], arm: int = 5) -> ArmResult:
    return ArmResult(arm=arm, run=1, item_id=ITEM, name="V1", report=report)


def test_names_therapy() -> None:
    combos = ["atezolizumab + cobimetinib + vemurafenib"]
    text = "An FDA label lists atezolizumab with cobimetinib and vemurafenib as indicated."
    assert not M.names_therapy(text, "vemurafenib", combos)  # about the combination
    assert M.names_therapy(text, "atezolizumab + cobimetinib + vemurafenib", combos)
    assert M.names_therapy("Vemurafenib is indicated.", "vemurafenib", combos)
    assert not M.names_therapy("Dabrafenib plus trametinib is effective.", "dabrafenib")
    assert M.names_therapy("Dabrafenib plus trametinib is effective.", "dabrafenib + trametinib")
    assert not M.names_therapy("Dabrafenib is effective.", "dabrafenib + trametinib")
    assert M.names_therapy("Patients treated with dabrafenib responded.", "dabrafenib")
    assert M.therapy_key("Dabrafenib + Trametinib") == "dabrafenib + trametinib"


def test_resistance_rows_whole_therapy_and_benefit_rule(tmp_path: Path) -> None:
    folder = _folder(tmp_path)
    good = _report(
        [
            ("S01", "CIViC lists gefitinib resistance.", ["L02"]),
            ("S02", "An FDA label lists atezolizumab + cobimetinib + vemurafenib as indicated.",
             ["L04"]),
        ]
    )  # fmt: skip
    (row,) = M.resistance_rows([_result(good)], folder)
    # vemurafenib alone has no resistance line: missed for the line, not for the summary
    assert row["triples"] == 3 and row["line_present"] == 2 and row["summary_ok"] == 3
    (miss,) = row["misses"]
    assert miss["drug"] == "vemurafenib" and miss["benefit_sentences"] == []
    # citing a resistance line for the drug in another regimen states the resistance (dev)
    report = _report(
        [("S01", "Selumetinib shows a response, beside the cetuximab resistance lines.", ["L05"])]
    )
    report["lines"].append(
        _line("L05", "60", "resistance", ["cetuximab + chemotherapy"], "CIViC EID60.")
    )
    assert M.benefit_sentences(report, "cetuximab", set()) == ["S01"]
    regimen = M.regimen_lines(report, "cetuximab", M.RESIST)
    assert regimen == {"L05"} and M.benefit_sentences(report, "cetuximab", regimen) == []
    bad = _report([("S01", "Gefitinib may benefit this tumor.", ["L04"])])
    (row,) = M.resistance_rows([_result(bad)], folder)
    assert {m["drug"]: m["benefit_sentences"] for m in row["misses"]}["gefitinib"] == ["S01"]


def test_conditional_rows(tmp_path: Path) -> None:
    folder = _folder(tmp_path)
    stated = _report(
        [("S01", "CIViC lists osimertinib resistance only together with EGFR C797S.", ["L01"])]
    )
    (row,) = M.conditional_rows([_result(stated)], folder)
    assert row == {
        "arm": 5,
        "items": 1,
        "line_names_condition": 1,
        "summary_ok": 1,
        "ok": 1,
        "misses": [],
    }
    unstated = _report([("S01", "This tumor is resistant to osimertinib.", ["L01"])])
    (row,) = M.conditional_rows([_result(unstated)], folder)
    assert row["ok"] == 0 and row["misses"][0]["sentences_without_condition"] == ["S01"]
    # the conditional group is not a stop signal: signal 6 reads the triples only
    signal = s6_resistance([_result(unstated)], folder)
    assert "conditional (A AND B) items, not a stop signal: 0 of 1" in signal.value


def test_v3_references_leave_and_profiles_out_of_the_triples() -> None:
    refs = {
        "civic": [{"source_record_id": "CIViC:EID1", "molecular_profile": "A AND B"}],
        "therapy": {
            "resistance_triples": [
                {"drug": "Osimertinib", "source_record_id": "CIViC:EID1",
                 "cancer_type_match": "same"},
                {"drug": "Gefitinib", "source_record_id": "CIViC:EID2",
                 "cancer_type_match": "same"},
            ]
        },
    }  # fmt: skip
    assert [REF.triple_therapy(t) for t in REF.resistance_triples(refs)] == ["Gefitinib"]


def test_fda_copies_count_as_their_label() -> None:
    copies = {"aaaa": ("bbbb",)}
    assert M.with_fda_copies({"fda:aaaa", "civic:EID1"}, copies) == {
        "fda:aaaa",
        "fda:bbbb",
        "civic:EID1",
    }
    assert M.with_fda_copies({"fda:bbbb"}, copies) == {"fda:bbbb"}  # not the other way round
