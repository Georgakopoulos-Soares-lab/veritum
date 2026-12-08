"""Deterministic FDA label parsing (veritum.tools.fda_parse). Sentences are taken from (or
written like) real Indications and Usage text of the openFDA export of 2026-11-20."""

from __future__ import annotations

from typing import Any

import pytest

from veritum.tools import fda_parse as fp

GENES = frozenset(
    {"BRAF", "EGFR", "ALK", "ROS1", "KRAS", "NRAS", "PIK3CA", "AKT1", "PTEN", "IDH1", "IDH2",
     "PDGFRA", "ESR1", "FLT3", "ERBB2", "KIT", "MET", "FGFR3", "BRCA1", "BRCA2"}
)  # fmt: skip
CFG = fp.ParseConfig(
    genes=GENES,
    aliases={
        "RAS": ("KRAS", "NRAS"),
        "Ras": ("KRAS", "NRAS"),
        "K-Ras": ("KRAS",),
        "HER2": ("ERBB2",),
        "BRCA": ("BRCA1", "BRCA2"),
        "gBRCAm": ("BRCA1", "BRCA2"),
        "Kit": ("KIT",),
    },  # fmt: skip
    skip_phrases=(
        "should have disease progression on fda-approved therapy",
        "not established",
        "if ras wild-type",
        "status is unknown",
    ),  # fmt: skip
    not_indicated_phrases=("not indicated",),
    exclusions={"non-resistant": {"EGFR": ("T790M", "C797S")}},
)


def mentions(sentence: str) -> list[dict[str, Any]]:
    found, _ = fp.parse_sentence(sentence, CFG)
    return [
        {k: v for k, v in m.to_dict().items() if k in ("gene", "kind", "changes", "codon", "exon")}
        for m in found
    ]


def kinds(sentence: str) -> list[tuple[str, str]]:
    return [(m["gene"], m["kind"]) for m in mentions(sentence)]


def test_exact_changes_and_lists() -> None:
    assert mentions("melanoma with BRAF V600E mutation as detected by an FDA-approved test") == [
        {"gene": "BRAF", "kind": "exact", "changes": ["V600E"], "codon": None, "exon": None}
    ]
    m = mentions("melanoma with BRAF V600E or V600K mutations")
    assert m[0]["changes"] == ["V600E", "V600K"]
    assert mentions("with BRAF V600E/K mutations")[0]["changes"] == ["V600E", "V600K"]
    assert mentions("adult patients with KRAS G12C- mutated mCRC")[0]["changes"] == ["G12C"]


def test_codon_and_exon_classes() -> None:
    assert mentions("BRAF V600 mutation-positive unresectable melanoma")[0]["codon"] == 600
    m = mentions(
        "NSCLC whose tumors have epidermal growth factor receptor (EGFR) exon 19 deletions or "
        "exon 21 (L858R) substitution mutations as detected by an FDA-approved test."
    )
    assert m == [
        {"gene": "EGFR", "kind": "exon", "changes": [], "codon": None, "exon": 19},
        {"gene": "EGFR", "kind": "exact", "changes": ["L858R"], "codon": None, "exon": 21},
    ]
    assert kinds("NSCLC with EGFR exon 20 insertion mutations") == [("EGFR", "exon")]
    assert kinds("patients with MET exon 14 skipping") == [("MET", "exon")]


def test_gene_level_mentions_and_shared_qualifiers() -> None:
    assert kinds("HR-positive, HER2-negative, PIK3CA-mutated, advanced breast cancer") == [
        ("PIK3CA", "gene")
    ]
    assert kinds(
        "with a susceptible isocitrate dehydrogenase-1 (IDH1) or isocitrate dehydrogenase-2 "
        "(IDH2) mutation, as detected by an FDA-approved test"
    ) == [("IDH1", "gene"), ("IDH2", "gene")]
    assert kinds("with one or more PIK3CA/AKT1/PTEN-alterations") == [
        ("PIK3CA", "gene"),
        ("AKT1", "gene"),
        ("PTEN", "gene"),
    ]
    assert kinds("activating HER2 (ERBB2) mutations") == [("ERBB2", "gene")]
    assert kinds("deleterious germline BRCA-mutated (gBRCAm) breast cancer") == [
        ("BRCA1", "gene"),
        ("BRCA2", "gene"),
    ]


def test_fusions_and_expression_are_not_mutations() -> None:
    assert mentions("NSCLC whose tumors are anaplastic lymphoma kinase (ALK) or ROS1-positive") == (
        []
    )
    assert mentions("HER2-overexpressing metastatic breast cancer") == []
    assert mentions("Kit (CD117) positive unresectable GIST") == []
    assert mentions("RET fusion-positive thyroid cancer") == []


def test_wild_type_and_absence() -> None:
    assert kinds(
        "Adult patients with wild-type RAS (defined as wild-type in both KRAS and NRAS as "
        "determined by an FDA-approved test) metastatic colorectal cancer"
    ) == [("KRAS", "wildtype"), ("NRAS", "wildtype")]
    assert kinds("the treatment of K-Ras wild-type, EGFR-expressing, mCRC") == [
        ("KRAS", "wildtype")
    ]
    assert kinds(
        "metastatic non-squamous NSCLC with no EGFR or ALK genomic tumor aberrations."
    ) == [("EGFR", "absence"), ("ALK", "absence")]
    assert kinds("NSCLC and no known EGFR mutations or ALK rearrangements, for neoadjuvant") == [
        ("EGFR", "absence")
    ]
    assert kinds("breast cancer without a PIK3CA mutation detected following progression") == [
        ("PIK3CA", "absence")
    ]


def test_limitations_and_skips() -> None:
    found, limitation = fp.parse_sentence(
        "Limitations of Use: Vectibix is not indicated for the treatment of patients with "
        "RAS-mutant mCRC unless used in combination with sotorasib in KRAS G12C-mutated mCRC.",
        CFG,
    )
    assert limitation
    assert [(m.gene, m.kind) for m in found] == [("KRAS", "gene"), ("NRAS", "gene")]  # no G12C
    assert (
        mentions(
            "Patients with EGFR or ALK genomic tumor aberrations should have disease "
            "progression on FDA-approved therapy for these aberrations prior to receiving "
            "TECENTRIQ."
        )
        == []
    )
    assert mentions("previously treated with an anti-VEGF therapy, and, if RAS wild-type, an "
                    "anti-EGFR therapy.") == []  # fmt: skip
    assert mentions("not indicated for patients with mCRC for whom RAS mutation status is "
                    "unknown") == []  # fmt: skip


def test_heading_gene_level_yields_to_the_specific_pattern() -> None:
    assert kinds(
        "1.2 EGFR Mutation-Positive NSCLC TAGRISSO is indicated for patients whose tumors have "
        "EGFR exon 19 deletions or exon 21 L858R mutations"
    ) == [("EGFR", "exon"), ("EGFR", "exact")]


def test_qualifier_exclusions() -> None:
    found, _ = fp.parse_sentence(
        "1.1 EGFR Mutation-Positive NSCLC GILOTRIF is indicated for patients whose tumors have "
        "non-resistant epidermal growth factor receptor (EGFR) mutations",
        CFG,
    )
    assert {m.kind for m in found} == {"gene"}
    assert all(m.excluded == ["C797S", "T790M"] for m in found)
    m = found[0].to_dict()
    assert fp.match_mention(m, "L858R", 21) == "gene"
    assert fp.match_mention(m, "T790M", 20) is None


def test_split_sentences() -> None:
    text = (
        "1 INDICATIONS AND USAGE X is indicated for A. 1.1 Melanoma X is indicated for B "
        "Limitations of Use: not for C. in combination with Y for D. • E"
    )
    assert fp.split_sentences(text) == [
        "1 INDICATIONS AND USAGE X is indicated for A.",
        "1.1 Melanoma X is indicated for B",
        "Limitations of Use: not for C.",
        "in combination with Y for D.",
        "E",
    ]


@pytest.mark.parametrize(
    ("change", "kind", "pos"),
    [
        ("V600E", "substitution", 600),
        ("p.V600E", "substitution", 600),
        ("E746_A750del", "deletion", 746),
        ("L747_P753delinsS", "delins", 747),
        ("D770_N771insSVD", "insertion", 770),
        ("A767_V769dup", "duplication", 767),
        ("D53Tfs*11", "frameshift", 53),
        ("Q245*", "nonsense", 245),
        ("V600=", "synonymous", 600),
        (None, "other", None),
        ("c.35G>T", "other", None),
    ],
)
def test_variant_shape(change: str | None, kind: str, pos: int | None) -> None:
    shape = fp.variant_shape(change)
    assert (shape.kind, shape.pos) == (kind, pos)


def test_match_mention_levels() -> None:
    exact = {"kind": "exact", "changes": ["V600E"]}
    codon = {"kind": "codon", "codon": 600}
    exon19 = {"kind": "exon", "exon": 19, "exon_type": "deletion"}
    exon20 = {"kind": "exon", "exon": 20, "exon_type": "insertion"}
    skipping = {"kind": "exon", "exon": 14, "exon_type": "skipping"}
    gene = {"kind": "gene"}
    wildtype = {"kind": "wildtype"}
    assert fp.match_mention(exact, "V600E", 15) == "exact"
    assert fp.match_mention(exact, "V600K", 15) is None
    assert fp.match_mention(codon, "V600K", 15) == "codon"
    assert fp.match_mention(codon, "V601E", 15) is None
    assert fp.match_mention(exon19, "E746_A750del", 19) == "exon"
    assert fp.match_mention(exon19, "L747_P753delinsS", 19) == "exon"
    assert fp.match_mention(exon19, "L858R", 21) is None
    assert fp.match_mention(exon19, "E746_A750del", None) is None
    assert fp.match_mention(exon20, "D770_N771insSVD", 20) == "exon"
    assert fp.match_mention(exon20, "T790M", 20) is None
    assert fp.match_mention(skipping, "D1010N", 14) is None
    assert fp.match_mention(gene, "Q245*", 7) == "gene"
    assert fp.match_mention(gene, "V600=", 15) is None  # synonymous: not protein-altering
    assert fp.match_mention(gene, None, None) is None
    assert fp.match_mention(wildtype, "G12D", 2) == "gene"
    assert fp.match_mention({"kind": "itd"}, "D600_L601insFREYEYD", 14) == "class"
    assert fp.best_level(["gene", "exact", "exon"]) == "exact"


VOCAB = ["sotorasib", "panitumumab", "abemaciclib", "palbociclib", "ribociclib", "camizestrant",
         "azacitidine", "ivosidenib", "fulvestrant", "imlunestrant", "tremelimumab",
         "carboplatin", "paclitaxel", "bevacizumab", "pertuzumab", "trastuzumab"]  # fmt: skip


def test_regimens() -> None:
    assert fp.regimens("Vectibix, in combination with sotorasib, is indicated for KRAS G12C",
                       ["panitumumab"], VOCAB) == [["panitumumab", "sotorasib"]]  # fmt: skip
    assert fp.regimens(
        "ETCAMAH in combination with a CDK4/6 inhibitor (abemaciclib, palbociclib, or "
        "ribociclib) is indicated for ESR1 mutation",
        ["camizestrant"],
        VOCAB,
    ) == [
        ["camizestrant", "abemaciclib"],
        ["camizestrant", "palbociclib"],
        ["camizestrant", "ribociclib"],
    ]
    assert fp.regimens(
        "TIBSOVO is indicated in combination with azacitidine or as monotherapy for IDH1",
        ["ivosidenib"],
        VOCAB,
    ) == [["ivosidenib", "azacitidine"], ["ivosidenib"]]
    assert fp.regimens("IMFINZI, in combination with tremelimumab-actl and platinum-based "
                       "chemotherapy, is indicated", ["durvalumab"], VOCAB) == [
        ["durvalumab", "tremelimumab"]
    ]  # fmt: skip
    assert fp.regimens(
        "in combination with trastuzumab, with or without pertuzumab, and endocrine therapy",
        ["palbociclib"],
        VOCAB,
    ) == [["palbociclib", "trastuzumab"]]
    assert fp.regimens("X is indicated for BRAF V600E", ["vemurafenib"], VOCAB) == [["vemurafenib"]]
    text = (
        "VERZENIO is indicated: in combination with fulvestrant for HR-positive breast cancer. "
        "in combination with imlunestrant for ESR1-mutated breast cancer"
    )
    at = text.index("ESR1")
    assert fp.regimens(text, ["abemaciclib"], VOCAB, at) == [["abemaciclib", "imlunestrant"]]
