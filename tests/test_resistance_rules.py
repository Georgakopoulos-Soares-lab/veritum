"""Resistance rule table (veritum.collector.resistance): generation from CIViC items and FDA
statements, conflicts, class matching, and the four hand-check cases on the committed table."""

from __future__ import annotations

from typing import Any

import pandas as pd
import pytest

from veritum.collector import resistance as rr


def evidence(*rows: dict[str, Any]) -> pd.DataFrame:
    base = {"evidence_type": "Predictive", "evidence_direction": "Supports", "doid": "9256",
            "disease": "Colorectal Cancer", "therapy_interaction_type": None}  # fmt: skip
    return pd.DataFrame([base | r for r in rows])


def test_civic_rows_directions_and_conflicts() -> None:
    table = rr.Table()
    rr.add_civic(
        table,
        evidence(
            {"evidence_id": "1", "molecular_profile": "KRAS G12D", "therapies": "Cetuximab",
             "significance": "Resistance"},
            {"evidence_id": "2", "molecular_profile": "KRAS G13D", "therapies": "Cetuximab",
             "significance": "Resistance"},
            {"evidence_id": "3", "molecular_profile": "KRAS G13D", "therapies": "Cetuximab",
             "significance": "Sensitivity/Response"},
            {"evidence_id": "4", "molecular_profile": "KRAS G12 OR KRAS G13",
             "therapies": "Panitumumab", "significance": "Resistance", "doid": "14175",
             "disease": "Von Hippel-Lindau Disease"},
            {"evidence_id": "5", "molecular_profile": "BRAF V600E AND KRAS G12D",
             "therapies": "Vemurafenib", "significance": "Resistance"},
            {"evidence_id": "6", "molecular_profile": "KRAS G12D", "therapies": "Cetuximab",
             "significance": "Resistance", "evidence_direction": "Does Not Support"},
        ),
    )  # fmt: skip
    assert table.skipped_and_profiles == 1 and table.civic_items == 4
    rows = {k: r for k, r in table.rows.items()}
    g12d = rows[("KRAS", "G12D", "colorectal", "cetuximab")]
    assert g12d.status == "resistance" and g12d.sources["resistance"] == {"CIViC:EID1"}
    assert rows[("KRAS", "G13D", "colorectal", "cetuximab")].status == "conflict"
    assert rows[("KRAS", "G12", "other: Von Hippel-Lindau Disease", "panitumumab")].status == (
        "resistance"
    )
    assert ("KRAS", "G13", "other: Von Hippel-Lindau Disease", "panitumumab") in rows
    d = g12d.to_dict()
    assert d["drug_classes"] == ["anti-egfr antibody"] and d["variant_class"] == "exact"


def test_fda_rows() -> None:
    index = {
        "vocabulary": ["sotorasib"],
        "labels": [
            {"set_id": "s", "version": "2", "drugs": ["panitumumab"], "sentences": [
                {"text": "wild-type RAS metastatic colorectal cancer", "limitation": False,
                 "mentions": [{"gene": "KRAS", "kind": "wildtype", "start": 11}]},
                {"text": "in combination with sotorasib for KRAS G12C-mutated mCRC",
                 "limitation": False,
                 "mentions": [{"gene": "KRAS", "kind": "exact", "changes": ["G12C"],
                               "start": 34}]},
                {"text": "not indicated for wild-type BRAF melanoma", "limitation": True,
                 "mentions": [{"gene": "BRAF", "kind": "wildtype", "start": 30}]},
            ]},
        ],
    }  # fmt: skip
    table = rr.Table()
    rr.add_fda(table, index)
    keys = sorted(table.rows)
    assert keys == [
        ("KRAS", "G12C", "colorectal", "panitumumab + sotorasib"),
        ("KRAS", "mutation (gene-level)", "colorectal", "panitumumab"),
    ]
    row = table.rows[("KRAS", "mutation (gene-level)", "colorectal", "panitumumab")]
    assert row.status == "not_indicated" and row.sources["not_indicated"] == {"FDA:s:v2"}
    assert table.rows[keys[0]].status is None  # sensitivity only: not a rule row


@pytest.mark.parametrize(
    ("variant", "cls"),
    [("G12D", "exact"), ("E746_A750del", "exact"), ("V600", "codon"), ("Exon 19 Deletion", "exon"),
     ("Mutation", "gene"), ("mutation (gene-level)", "gene"), ("Amplification", "other")],
)  # fmt: skip
def test_variant_class(variant: str, cls: str) -> None:
    assert rr.variant_class(variant) == cls


def test_render_is_yaml_and_round_trips() -> None:
    import yaml

    rules = {"inputs": {"a": 1}, "counts": {"rows": 1}, "rows": [
        {"gene": "KRAS", "variant": "G12D", "variant_class": "exact", "cancer_type": "colorectal",
         "drug": "cetuximab", "drug_classes": ["anti-egfr antibody"], "status": "resistance",
         "sensitivity": [], "resistance": ["CIViC:EID1"], "not_indicated": []}]}  # fmt: skip
    text = rr.render(rules)
    assert text.startswith("# Resistance rule table")
    assert yaml.safe_load(text)["rows"] == rules["rows"]


RULES = rr.load_rules()

HAND_CHECKS = [
    ("KRAS", "G12D", "cetuximab", ["colorectal"], {"CIViC:EID2207", "CIViC:EID6316"}),
    ("KRAS", "G12D", "panitumumab", ["colorectal"],
     {"CIViC:EID2193", "CIViC:EID2236", "CIViC:EID6316"}),
    ("KRAS", "mutation (gene-level)", "cetuximab", ["colorectal"],
     {"FDA:8bc6397e-4bd8-4d37-a007-a327e4da34d9:v58"}),
    ("KRAS", "mutation (gene-level)", "panitumumab", ["colorectal"],
     {"FDA:e0fa4bca-f245-4d92-ae29-b0c630a315c2:v161"}),
    ("EGFR", "T790M", "erlotinib", ["nsclc"], {"CIViC:EID238", "CIViC:EID1667", "CIViC:EID2158"}),
    ("EGFR", "T790M", "gefitinib", ["nsclc"],
     {"CIViC:EID239", "CIViC:EID1667", "CIViC:EID2158", "CIViC:EID2159"}),
    ("PDGFRA", "D842V", "imatinib", ["gist"],
     {"CIViC:EID15", "CIViC:EID16", "CIViC:EID651", "CIViC:EID738", "CIViC:EID2478"}),
    ("ESR1", "Y537S", "aromatase inhibitor", ["breast"], {"CIViC:EID246"}),
    ("ESR1", "Y537S", "letrozole", ["breast"], {"CIViC:EID246"}),
]  # fmt: skip


@pytest.mark.parametrize(("gene", "variant", "drug", "cancers", "sources"), HAND_CHECKS)
def test_hand_check_cases_have_rule_rows(
    gene: str, variant: str, drug: str, cancers: list[str], sources: set[str]
) -> None:
    rows = rr.rows_for(RULES, gene, variant, drug, cancers)
    assert rows, (gene, variant, drug)
    assert all(r["status"] in ("resistance", "not_indicated") for r in rows)
    assert sources <= {s for r in rows for s in r["resistance"] + r["not_indicated"]}


def test_committed_table_counts_match_rows() -> None:
    rows = RULES["rows"]
    assert RULES["counts"]["rows"] == len(rows)
    assert RULES["counts"]["conflict"] == sum(r["status"] == "conflict" for r in rows)
    assert all(r["status"] in ("resistance", "not_indicated", "conflict") for r in rows)
    assert RULES["inputs"]["civic_release"] == "nightly-2026-11-07"
