"""Drug name normalization and classes (veritum.tools.drugs; configs/drug_names.yaml)."""

from __future__ import annotations

import pytest

from veritum.tools import drugs


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("Imatinib Mesylate", "imatinib"),
        ("IMATINIB MESYLATE", "imatinib"),
        ("Regorafenib Anhydrous", "regorafenib"),
        ("Pictilisib Bismesylate", "pictilisib"),
        ("ERLOTINIB HYDROCHLORIDE", "erlotinib"),
        ("Niraparib Tosylate Monohydrate", "niraparib"),
        ("fam-trastuzumab deruxtecan-nxki", "trastuzumab deruxtecan"),
        ("Ado-Trastuzumab Emtansine", "trastuzumab emtansine"),
        ("TRASTUZUMAB-ANNS", "trastuzumab"),
        ("amivantamab-vmjw", "amivantamab"),
        ("cemiplimab-rwlc", "cemiplimab"),
        ("Tafinlar", "dabrafenib"),
        ("Osimertinib", "osimertinib"),
        ("  Vemurafenib ", "vemurafenib"),
        ("Akt Inhibitor MK2206", "akt inhibitor mk2206"),
        ("Hormone Therapy", "hormone therapy"),
        ("sodium", "sodium"),  # a salt word alone is kept
        ("amivantamab and hyaluronidase-lpuj (human recombinant)", "amivantamab and hyaluronidase"),
    ],
)
def test_normalize(raw: str, expected: str) -> None:
    assert drugs.normalize(raw) == expected


def test_civic_and_fda_spellings_match() -> None:
    civic = drugs.civic_therapies(["Imatinib Mesylate"], None)
    fda = drugs.product_drugs("IMATINIB MESYLATE")
    assert civic == fda == ["imatinib"]


def test_civic_combination_is_one_sorted_entry() -> None:
    assert drugs.civic_therapies(["Trametinib", "Dabrafenib"], "Combination") == [
        "dabrafenib + trametinib"
    ]
    assert drugs.civic_therapies(["Gefitinib", "Multikinase Inhibitor AEE788"], "Sequential") == [
        "gefitinib + multikinase inhibitor aee788"
    ]


def test_civic_substitutes_are_separate_entries() -> None:
    assert drugs.civic_therapies(["Panitumumab", "Cetuximab"], "Substitutes") == [
        "cetuximab",
        "panitumumab",
    ]
    assert drugs.civic_therapies([], None) == []
    assert drugs.civic_therapies(["Cetuximab"], None) == ["cetuximab"]


def test_combination_dedupes_and_sorts() -> None:
    assert drugs.combination(["sotorasib", "Panitumumab", "panitumumab"]) == (
        "panitumumab + sotorasib"
    )
    assert drugs.split_entry("panitumumab + sotorasib") == ["panitumumab", "sotorasib"]


@pytest.mark.parametrize(
    ("generic", "expected"),
    [
        ("pertuzumab, trastuzumab, and hyaluronidase-zzxf", ["pertuzumab", "trastuzumab"]),
        ("NIVOLUMAB AND HYALURONIDASE-NVHY", ["nivolumab"]),
        ("TRIFLURIDINE AND TIPIRACIL", ["trifluridine", "tipiracil"]),
        ("AVUTOMETINIB POTASSIUM AND DEFACTINIB HYDROCHLORIDE", ["avutometinib", "defactinib"]),
        ("PEMBROLIZUMAB AND BERAHYALURONIDASE ALFA-PMPH", ["pembrolizumab"]),
    ],
)
def test_product_drugs(generic: str, expected: list[str]) -> None:
    assert drugs.product_drugs(generic) == expected


def test_drug_classes() -> None:
    classes = drugs.drug_classes()
    assert classes["anti-egfr antibody"].members >= {"cetuximab", "panitumumab"}
    assert "aromatase inhibitor" in drugs.classes_of("Letrozole")
    assert "endocrine therapy" in drugs.classes_of("letrozole")
    assert drugs.class_for_name("Hormone Therapy") == "endocrine therapy"
    assert drugs.class_for_name("Aromatase Inhibitor") == "aromatase inhibitor"
    assert drugs.class_for_name("Imatinib") is None
    assert drugs.classes_of("cetuximab") == ["anti-egfr antibody"]


def test_class_members_are_normalized_names() -> None:
    for c in drugs.drug_classes().values():
        for m in c.members:
            assert drugs.normalize(m) == m
