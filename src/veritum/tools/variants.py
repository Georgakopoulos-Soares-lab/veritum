"""Variant input for the lookups, and the allele / protein-change normalization they share.

Positions and alleles follow the lifted mutation tables (MAF style, GRCh38, 1-based): `pos` is
`start_38`; an empty allele is `-`; an insertion's `pos` is the base before the inserted
sequence. VCF records (ClinVar) are converted to the same form with `vcf_to_maf`.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field, field_validator

Chrom = Annotated[str, Field(pattern=r"^chr([1-9]|1[0-9]|2[0-2]|X|Y|M)$")]
MafAllele = Annotated[str, Field(pattern=r"^([ACGTN]+|-)$")]

CHROM_INDEX = {f"chr{c}": i for i, c in enumerate([*map(str, range(1, 23)), "X", "Y", "M"], 1)}

THREE_TO_ONE = {
    "Ala": "A",
    "Arg": "R",
    "Asn": "N",
    "Asp": "D",
    "Cys": "C",
    "Gln": "Q",
    "Glu": "E",
    "Gly": "G",
    "His": "H",
    "Ile": "I",
    "Leu": "L",
    "Lys": "K",
    "Met": "M",
    "Phe": "F",
    "Pro": "P",
    "Ser": "S",
    "Thr": "T",
    "Trp": "W",
    "Tyr": "Y",
    "Val": "V",
    "Ter": "*",
    "Sec": "U",
}


class VariantQuery(BaseModel):
    """GRCh38 small variant (MAF-style alleles), with optional gene and protein change."""

    model_config = ConfigDict(extra="forbid")

    chrom: Chrom = Field(description="GRCh38 chromosome with chr prefix, e.g. chr7")
    pos: int = Field(ge=1, description="1-based GRCh38 start (start_38 in the lifted tables)")
    ref: MafAllele = Field(description="Reference allele, '-' for an insertion")
    alt: MafAllele = Field(description="Alternate allele, '-' for a deletion")
    gene: str | None = Field(default=None, description="HGNC gene symbol, e.g. BRAF")
    protein_change: str | None = Field(
        default=None, description="Protein change, one-letter code, e.g. V600E (p. optional)"
    )

    @field_validator("protein_change")
    @classmethod
    def _normalise_protein(cls, value: str | None) -> str | None:
        return normalise_protein_change(value)

    @property
    def key(self) -> int:
        return position_key(self.chrom, self.pos)

    @property
    def is_snv(self) -> bool:
        return len(self.ref) == 1 and len(self.alt) == 1 and "-" not in (self.ref, self.alt)

    def label(self) -> str:
        return f"{self.chrom}:{self.pos} {self.ref}>{self.alt}"


def position_key(chrom: str, pos: int) -> int:
    """Sortable int64 key: chromosome index in the high bits, position in the low 32."""
    return (CHROM_INDEX[chrom] << 32) + pos


def normalise_protein_change(value: str | None) -> str | None:
    """`p.Val600Glu` / `p.V600E` / `V600E` -> `V600E`; empty or `p.?` -> None."""
    if value is None:
        return None
    text = value.strip().removeprefix("p.").strip("()")
    if not text or text in ("?", "=", "nan"):
        return None
    for three, one in THREE_TO_ONE.items():
        text = text.replace(three, one)
    return text


MISSENSE = re.compile(r"^([A-Z*])(\d+)([A-Z*])$")


def parse_missense(protein_change: str | None) -> tuple[str, int, str] | None:
    """(ref aa, position, alt aa) for a single-residue substitution, else None."""
    if not protein_change:
        return None
    match = MISSENSE.match(protein_change)
    if match is None:
        return None
    return match.group(1), int(match.group(2)), match.group(3)


def vcf_to_maf(pos: int, ref: str, alt: str) -> tuple[int, str, str]:
    """VCF (pos, ref, alt) -> MAF-style (start, ref, alt) by trimming shared bases.

    Shared trailing bases are trimmed first, then shared leading bases (moving `pos` right).
    A deletion keeps the deleted bases with alt `-`; an insertion gets ref `-` and the start
    of the base before the inserted sequence.
    """
    while len(ref) > 1 and len(alt) > 1 and ref[-1] == alt[-1]:
        ref, alt = ref[:-1], alt[:-1]
    while ref and alt and ref[0] == alt[0]:
        ref, alt, pos = ref[1:], alt[1:], pos + 1
    if not ref:
        return pos - 1, "-", alt
    if not alt:
        return pos, ref, "-"
    return pos, ref, alt


def maf_to_vcf(
    chrom: str, pos: int, ref: str, alt: str, fetch: Callable[[str, int, int], str]
) -> tuple[int, str, str]:
    """MAF-style (start, ref, alt) -> VCF (pos, ref, alt), the inverse of `vcf_to_maf`.

    A deletion (alt `-`) and an insertion (ref `-`, start = the base before the inserted
    sequence) get the anchor base from the reference: `fetch(chrom, start, end)`, 1-based
    inclusive. Substitutions are returned unchanged.
    """
    if alt == "-":
        anchor = fetch(chrom, pos - 1, pos - 1).upper()
        return pos - 1, anchor + ref, anchor
    if ref == "-":
        anchor = fetch(chrom, pos, pos).upper()
        return pos, anchor, anchor + alt
    return pos, ref, alt
