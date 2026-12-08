"""Coding consequence classes for the AVI strata. Synthetic CDS, both strands."""

from __future__ import annotations

import numpy as np

from veritum.calibration import consequence as cq

CODE = {b: i for i, b in enumerate("ACGT")}


def _codes(seq: str) -> np.ndarray:
    return np.array([CODE[b] for b in seq])


def _revcomp(seq: str) -> str:
    return seq.translate(str.maketrans("ACGT", "TGCA"))[::-1]


def test_classify_rules() -> None:
    assert cq.classify("E", "*", 1, True) == "truncating"
    assert cq.classify("E", "K", 1, True) == "missense"
    assert cq.classify("E", "E", 1, True) == "other"  # synonymous
    assert cq.classify("M", "I", 0, True) == "other"  # start lost
    assert cq.classify("?", "?", 3, False) == "other"  # incomplete codon


def test_plus_strand_table() -> None:
    cds = "ATGGAATGGCC"  # M E W + 2 bases of an incomplete codon
    pos = np.arange(101, 101 + len(cds))
    t = cq.consequence_table(_codes(cds), pos, "+")
    assert len(t) == 3 * len(cds)
    get = {(r.pos, r.alt): r for r in t.itertuples()}
    assert get[(104, "T")].consequence == "truncating"  # GAA -> TAA, E2*
    assert get[(106, "G")].consequence == "other"  # GAA -> GAG, synonymous
    assert get[(104, "A")].consequence == "missense"  # GAA -> AAA, E2K
    assert get[(101, "G")].consequence == "other"  # ATG -> GTG, start lost
    assert get[(109, "A")].consequence == "truncating"  # TGG -> TGA
    assert get[(110, "A")].consequence == "other"  # incomplete codon
    assert (get[(104, "T")].aa_ref, get[(104, "T")].aa_alt, get[(104, "T")].codon) == ("E", "*", 2)


def test_minus_strand_matches_plus_strand_biology() -> None:
    cds = "ATGGAATGG"
    genomic = _revcomp(cds)  # + strand bases, low to high
    low = np.arange(201, 201 + len(cds))
    positions = low[::-1]  # transcript order runs high -> low
    codes = _codes(genomic)[::-1]
    t = cq.consequence_table(codes, positions, "-")
    # Coding base 4 (G of GAA) is genomic position low[-4]; coding G>T is genomic C>A.
    row = t[(t["pos"] == low[-4]) & (t["alt"] == "A")].iloc[0]
    assert (row["ref"], row["aa_ref"], row["aa_alt"], row["consequence"]) == (
        "C",
        "E",
        "*",
        "truncating",
    )
    counts = t["consequence"].value_counts().to_dict()
    plus = cq.consequence_table(_codes(cds), np.arange(1, 10), "+")
    assert counts == plus["consequence"].value_counts().to_dict()


def test_vectorised_table_agrees_with_classify() -> None:
    rng = np.random.default_rng(4)
    cds = "ATG" + "".join(rng.choice(list("ACGT"), 300))
    t = cq.consequence_table(_codes(cds), np.arange(1, len(cds) + 1), "+")
    for r in t.itertuples():
        assert r.consequence == cq.classify(r.aa_ref, r.aa_alt, r.codon - 1, r.aa_ref != "?")


def test_codons_with_n_are_skipped() -> None:
    codes = np.array([0, 3, 2, 4, 0, 0])  # ATG NAA
    t = cq.consequence_table(codes, np.arange(1, 7), "+")
    assert set(t["pos"]) == {1, 2, 3}
