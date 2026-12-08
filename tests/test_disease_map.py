"""Disease map: CIViC DOIDs and FDA label phrases vs the report's cancer type."""

from __future__ import annotations

import pytest

from veritum.collector import disease_map as dmap

TCGA = (
    "ACC BLCA BRCA CESC CHOL COAD DLBC ESCA GBM HNSC KICH KIRC KIRP LAML LGG LIHC LUAD LUSC "
    "MESO OV PAAD PCPG PRAD READ SARC SKCM STAD TGCT THCA THYM UCEC UCS UVM"
).split()


def test_every_tcga_type_and_the_extra_types_are_in_a_group() -> None:
    codes = dmap.codes_of(dmap.disease_map().groups)
    for code in [*TCGA, "COADREAD", "GIST", "NSCLC", "MEL"]:
        assert code in codes, code


@pytest.mark.parametrize(
    ("doid", "cancer_type", "expected"),
    [
        ("9256", "COAD", "same"),  # colorectal cancer
        ("9256", "COADREAD", "same"),
        ("219", "READ", "other"),  # colon cancer is not rectal
        ("3908", "LUAD", "same"),  # NSCLC contains LUAD
        ("3910", "NSCLC", "other"),  # LUAD does not contain every NSCLC
        ("3910", "LUAD", "same"),
        ("1909", "SKCM", "same"),
        ("1909", "UVM", "other"),
        ("9253", "GIST", "same"),
        ("1612", "BRCA", "same"),
        ("0060079", "BRCA", "same"),
        ("9119", "LAML", "same"),
        ("162", "PAAD", "any"),  # "Cancer"
        ("DOID:9256", "COAD", "same"),
        ("14175", "KIRC", "other"),  # Von Hippel-Lindau disease: not mapped
        ("", "COAD", "other"),
    ],
)
def test_match_doid(doid: str, cancer_type: str, expected: str) -> None:
    assert dmap.match_doid(doid, cancer_type) == expected


def test_unmapped_doid_is_other_not_dropped() -> None:
    assert dmap.doid_groups("99999999") is None
    assert dmap.match_doid("99999999", "BRCA") == "other"


@pytest.mark.parametrize(
    ("text", "cancer_type", "expected"),
    [
        ("unresectable or metastatic melanoma with BRAF V600E mutation", "SKCM", "same"),
        ("metastatic uveal melanoma", "SKCM", "other"),
        ("metastatic uveal melanoma", "UVM", "same"),
        ("metastatic non-small cell lung cancer (NSCLC) whose tumors have", "LUAD", "same"),
        ("RAS-mutant mCRC", "COAD", "same"),
        ("RAS-mutant mCRC", "LUAD", "other"),
        ("solid tumors that have a BRAF V600E mutation", "THCA", "any"),
        ("patients with a susceptible mutation", "BRCA", "not_applicable"),
        ("wild-type BRAF melanoma, wild-type BRAF CRC, or wild-type BRAF NSCLC", "READ", "same"),
    ],
)
def test_match_label_text(text: str, cancer_type: str, expected: str) -> None:
    assert dmap.match_label_text(text, cancer_type) == expected


def test_parse_rejects_unknown_groups() -> None:
    with pytest.raises(ValueError, match="unknown groups"):
        dmap.parse({"groups": {"a": ["X"]}, "doids": {"1": {"name": "n", "groups": ["b"]}}})


def test_match_disease_name() -> None:
    assert dmap.doid_of_name("Colorectal Cancer") == "9256"
    assert dmap.doid_of_name("colorectal  cancer") == "9256"
    assert dmap.match_disease_name("Colorectal Cancer", "COAD") == "same"
    assert dmap.match_disease_name("Cancer", "COAD") == "any"
    assert dmap.match_disease_name("Hairy Cell Leukemia", "COAD") == "other"
    assert dmap.match_disease_name(None, "COAD") == "other"


def test_doid_names_are_unique() -> None:
    names = [name.lower() for name, _ in dmap.disease_map().doids.values()]
    assert len(names) == len(set(names))
