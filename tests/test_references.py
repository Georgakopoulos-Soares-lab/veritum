"""Reference set v4 (complex profiles in a conditional group, therapy entries
matched as a whole, FDA drug identity and the qualifier rule, per-slice counts)."""

from __future__ import annotations

from typing import Any

import pandas as pd

from veritum.benchmarks import build as build_mod
from veritum.benchmarks.fda import (
    VariantInfo,
    match_sentence,
    one_label_per_drug,
    qualifier_exclusions,
)
from veritum.benchmarks.heldout import (
    conditional_resistance,
    is_conditional_profile,
    other_alterations,
    resistance_triples,
)
from veritum.benchmarks.references import VariantRow
from veritum.benchmarks.sources import Label
from veritum.benchmarks.variants import Key


def _row(**kw: Any) -> VariantRow:
    base: dict[str, Any] = dict(
        item_id="TCGA:S:chr7:55181378:C:T", cohort="TCGA", sample_id="S", cancer_type="LUAD",
        oncotree="LUAD", gene="EGFR", protein_change="T790M", variant_class="Missense_Mutation",
        exon=20, key=Key("chr7", 55181378, "C", "T"),
    )  # fmt: skip
    return VariantRow(**(base | kw))


def _items(rows: list[tuple[str, str, str, str | None]]) -> pd.DataFrame:
    """(evidence ID, profile, therapies, interaction) -> resistance items in lung cancer."""
    return pd.DataFrame(
        [
            {"evidence_id": eid, "evidence_type": "Predictive", "significance": "Resistance",
             "evidence_direction": "Supports", "therapies": ther,
             "therapy_interaction_type": inter, "doid": "3910",
             "disease": "Lung Adenocarcinoma", "molecular_profile": profile,
             "match_level": "exact", "matched_variant": "EGFR T790M"}
            for eid, profile, ther, inter in rows
        ]
    )  # fmt: skip


def test_conditional_profiles() -> None:
    assert is_conditional_profile("EGFR T790M AND EGFR C797S")
    assert is_conditional_profile("EGFR L858R AND NOT EGFR T790M")
    assert not is_conditional_profile("KRAS G12 OR KRAS G13")
    assert not is_conditional_profile("EGFR T790M")
    assert other_alterations(
        "EGFR T790M AND EGFR C797S AND EGFR Exon 19 Deletion", "EGFR T790M"
    ) == ["EGFR C797S", "EGFR Exon 19 Deletion"]
    assert other_alterations("BRAF V600 AND BRAF Amplification", "BRAF V600") == [
        "BRAF Amplification"
    ]


def test_v4_triples_leave_out_and_profiles_and_keep_combinations_whole() -> None:
    items = _items(
        [
            ("1", "EGFR T790M", "Gefitinib", None),
            ("2", "EGFR T790M AND EGFR C797S", "Osimertinib", None),
            ("3", "EGFR T790M", "Dabrafenib,Trametinib", "Combination"),
            ("4", "EGFR T790M", "Erlotinib,Gefitinib", "Substitutes"),
            ("5", "KRAS G12 OR EGFR T790M", "Cetuximab", None),
        ]
    )
    row = _row()
    civic = [t for t in resistance_triples(row, items) if t["source"] == "CIViC"]
    got = {(t["source_record_id"], t["therapy"]) for t in civic}
    assert got == {
        ("CIViC:EID1", "gefitinib"),
        ("CIViC:EID3", "dabrafenib + trametinib"),  # a combination as a whole
        ("CIViC:EID4", "erlotinib"),  # substitutes: one entry each
        ("CIViC:EID4", "gefitinib"),
        ("CIViC:EID5", "cetuximab"),  # an OR profile is an ordinary item
    }
    assert all(t["drug"] == t["therapy"] for t in civic)
    assert all(t["cancer_type_match"] == "same" for t in civic)
    (cond,) = conditional_resistance(row, items)
    assert cond["source_record_id"] == "CIViC:EID2" and cond["therapy"] == "osimertinib"
    assert cond["other_alterations"] == ["EGFR C797S"]
    assert cond["cancer_type_match"] == "same"


def test_slice_counts() -> None:
    refs = {
        "a": {
            "civic": [{}],
            "clinvar": [],
            "hotspots": [],
            "mavedb": {"status": "found", "sets": ["x", "y"]},
            "gnomad": {"status": "not_found"},
            "fda": [{"level": "codon"}],
            "literature": [],
            "therapy": {
                "resistance_triples": [
                    {"cancer_type_match": "same"},
                    {"cancer_type_match": "other"},
                ],
                "conditional_resistance": [{"cancer_type_match": "same"}],
            },
        }
    }
    out = build_mod.slice_counts(refs, {"a": "pilot", "b": "test"})
    pilot = out["pilot"]
    assert pilot["records"]["mavedb"] == 2 and pilot["fda_by_level"] == {"codon": 1}
    assert pilot["resistance_triples"] == 2 and pilot["resistance_triples_same_cancer_type"] == 1
    assert pilot["conditional_resistance_same_cancer_type"] == 1
    assert pilot["mavedb_found_variants"] == 1 and set(out) == {"pilot"}


def _label(set_id: str, name: str, eff: str, app: str = "BLA761034") -> Label:
    return Label(set_id, "1", eff, name, name.upper(), app, "BRAF V600 melanoma", "")


def test_one_label_per_active_drug() -> None:
    labels = [
        _label("b-hybreza", "atezolizumab and hyaluronidase-tqjs", "20261013"),
        _label("a-iv", "atezolizumab", "20261013"),
        _label("c-old", "nivolumab", "20250101"),
        _label("d-qvantig", "nivolumab and hyaluronidase-nvhy", "20260512"),
        _label("e-generic", "erlotinib hydrochloride", "20260101", "ANDA1"),
        _label("f-nda", "erlotinib", "20240101", "NDA021743"),
    ]
    kept = {lab.set_id for lab in one_label_per_drug(labels)}
    # same date: the smaller set ID (as the tool's index); else the newest; NDA/BLA first
    assert kept == {"a-iv", "d-qvantig", "f-nda"}


def test_non_resistant_qualifier() -> None:
    assert qualifier_exclusions() == {"non-resistant": {"EGFR": ["T790M", "C797S"]}}
    sentence = (
        "1.1 EGFR Mutation-Positive, Metastatic Non-Small Cell Lung Cancer GILOTRIF is "
        "indicated for the first-line treatment of patients with metastatic NSCLC whose tumors "
        "have non-resistant epidermal growth factor receptor (EGFR) mutations as detected by "
        "an FDA-approved test"
    )
    t790m = VariantInfo("EGFR", "T790M", "Missense_Mutation", 20)
    l861q = VariantInfo("EGFR", "L861Q", "Missense_Mutation", 21)
    assert match_sentence(sentence, t790m, {}) is None
    assert match_sentence(sentence, l861q, {}) == "gene"
    plain = "NSCLC whose tumors have EGFR mutations"
    assert match_sentence(plain, t790m, {}) == "gene"
