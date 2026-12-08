"""Variant keys and protein-change spelling for the benchmark (own code, no tool imports).

Keys are MAF-style on GRCh38: (chrom with "chr", start, ref, alt), "-" for an empty allele, as in
the lifted TCGA and PCAWG tables. VCF records (ClinVar, gnomAD) are converted to this form by
dropping the shared anchor base.
"""

from __future__ import annotations

import re
from typing import NamedTuple

AA3 = {
    "A": "Ala",
    "R": "Arg",
    "N": "Asn",
    "D": "Asp",
    "C": "Cys",
    "Q": "Gln",
    "E": "Glu",
    "G": "Gly",
    "H": "His",
    "I": "Ile",
    "L": "Leu",
    "K": "Lys",
    "M": "Met",
    "F": "Phe",
    "P": "Pro",
    "S": "Ser",
    "T": "Thr",
    "W": "Trp",
    "Y": "Tyr",
    "V": "Val",
    "*": "Ter",
}
AA1 = {v: k for k, v in AA3.items()}
MISSENSE = re.compile(r"^([A-Z*])(\d+)([A-Z*])$")


class Key(NamedTuple):
    chrom: str
    start: int
    ref: str
    alt: str

    def text(self) -> str:
        return f"{self.chrom}:{self.start}:{self.ref}:{self.alt}"


def chrom_name(chrom: object) -> str:
    """'chr'-prefixed chromosome name ('MT' -> 'chrM')."""
    c = str(chrom)
    c = c[3:] if c.startswith("chr") else c
    return "chrM" if c in ("M", "MT") else f"chr{c}"


def maf_key(chrom: object, start: object, ref: object, alt: object) -> Key:
    return Key(chrom_name(chrom), int(str(start)), str(ref) or "-", str(alt) or "-")


def vcf_to_maf(chrom: object, pos: int, ref: str, alt: str) -> Key:
    """A VCF record as a MAF-style key: the shared leading base of an indel is dropped (and a
    shared prefix of an MNV-like record is trimmed the same way)."""
    i = 0
    while i < min(len(ref), len(alt)) and ref[i] == alt[i]:
        i += 1
    if i == 0:
        return Key(chrom_name(chrom), pos, ref, alt)
    r, a = ref[i:], alt[i:]
    if not r:  # insertion: MAF start is the base before the inserted bases
        return Key(chrom_name(chrom), pos + i - 1, "-", a)
    return Key(chrom_name(chrom), pos + i, r, a or "-")


def short_protein(hgvsp_short: object) -> str:
    """'p.G12D' -> 'G12D'; '' for none."""
    s = str(hgvsp_short or "")
    if s in ("nan", "None", "<NA>"):
        return ""
    return s[2:] if s.startswith("p.") else s


def hgvs_pro_three(protein_change: str) -> str | None:
    """'G12D' -> 'p.Gly12Asp' (missense and nonsense only); None otherwise."""
    m = MISSENSE.match(protein_change)
    if not m:
        return None
    ref, pos, alt = m.groups()
    if ref == "*":
        return None
    return f"p.{AA3[ref]}{pos}{AA3[alt]}"


def residue(protein_change: str) -> tuple[str, int] | None:
    """('G', 12) for 'G12D', 'G12', 'G12fs', 'G12_A13del' and similar; None without one."""
    m = re.match(r"^([A-Z*])(\d+)", protein_change)
    return (m.group(1), int(m.group(2))) if m else None
