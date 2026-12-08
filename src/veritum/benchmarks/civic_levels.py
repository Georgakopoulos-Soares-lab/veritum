"""CIViC variants written for a residue, an exon or a mutation type, for the reference records.
Own code: it does not import the system's matcher (`tools.civic_scope`).

The query side comes from the source MAF: its Variant_Classification, protein change
(HGVSp_Short) and exon number (Exon_Number, VEP's transcript). Levels:

- `codon`: a bare residue name ("V600") covers missense changes of that residue with the same
  reference amino acid; "E13fs" covers frameshifts starting at that residue;
- `exon`: "Exon N Mutation" (or "Exon N-M Mutation") any protein-altering change in the exon(s);
  "Exon N Deletion" an in-frame deletion when CIViC types the variant `inframe_deletion`;
  "Exon N Insertion" an in-frame insertion or duplication; "Exon N Frameshift" a frameshift;
- `class`: "Truncating Mutation" (nonsense, frameshift), "Frameshift" and "Frameshift
  Truncation", "Nonsense", "ITD" and "Internal Duplication" (an in-frame duplication).

Gene-wide names ("Mutation", "Loss", "Wildtype", expression, ...) are not references.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

LEVEL_ORDER = ("exact", "codon", "exon", "class")
ALTERING = frozenset({"missense", "nonsense", "frameshift", "inframe_del", "inframe_ins", "dup"})
MAF_KINDS = {
    "Missense_Mutation": "missense",
    "Nonsense_Mutation": "nonsense",
    "Frame_Shift_Del": "frameshift",
    "Frame_Shift_Ins": "frameshift",
    "In_Frame_Del": "inframe_del",
    "In_Frame_Ins": "inframe_ins",
}
CLASS_NAMES = {
    "truncating mutation": frozenset({"nonsense", "frameshift"}),
    "frameshift": frozenset({"frameshift"}),
    "frameshift truncation": frozenset({"frameshift"}),
    "nonsense": frozenset({"nonsense"}),
    "itd": frozenset({"dup"}),
    "internal duplication": frozenset({"dup"}),
}


@dataclass(frozen=True)
class NameScope:
    level: str
    kinds: frozenset[str]
    residue: tuple[str, int] | None = None
    exons: tuple[int, int] | None = None


def name_scope(name: str, variant_types: str = "") -> NameScope | None:
    """The scope of a CIViC variant name, or None (exact, gene-wide or not a small variant)."""
    text = " ".join(name.split())
    m = re.fullmatch(r"([A-Z])(\d+)", text)
    if m:
        return NameScope("codon", frozenset({"missense"}), (m.group(1), int(m.group(2))))
    m = re.fullmatch(r"([A-Za-z])(\d+)fs", text, re.IGNORECASE)
    if m:
        return NameScope("codon", frozenset({"frameshift"}), (m.group(1).upper(), int(m.group(2))))
    m = re.fullmatch(
        r"exon (\d+)(?: ?- ?(\d+))? (mutation|deletion|del|insertion|frameshift)", text, re.I
    )
    if m:
        first, last = int(m.group(1)), int(m.group(2) or m.group(1))
        what = m.group(3).lower()
        if what == "mutation":
            return NameScope("exon", ALTERING, exons=(first, last))
        if first != last:
            return None
        if what in ("deletion", "del"):
            types = {t.strip() for t in variant_types.split(",")}
            return (
                NameScope("exon", frozenset({"inframe_del"}), exons=(first, first))
                if "inframe_deletion" in types
                else None
            )
        if what == "insertion":
            return NameScope("exon", frozenset({"inframe_ins", "dup"}), exons=(first, first))
        return NameScope("exon", frozenset({"frameshift"}), exons=(first, first))
    kinds = CLASS_NAMES.get(text.lower())
    return NameScope("class", kinds) if kinds else None


def query_kinds(maf_class: str, protein_change: str) -> set[str]:
    """Change kinds of a MAF call: from Variant_Classification, plus `dup` for a duplication."""
    kind = MAF_KINDS.get(maf_class)
    if kind is None or not protein_change:
        return set()
    out = {kind}
    if kind == "inframe_ins" and protein_change.endswith("dup"):
        out.add("dup")
    return out


def covered(scope: NameScope, maf_class: str, protein_change: str, exon: int | None) -> bool:
    """Whether a MAF call falls under a CIViC variant's scope (same gene checked by caller)."""
    if not query_kinds(maf_class, protein_change) & scope.kinds:
        return False
    if scope.level == "codon":
        m = re.match(r"([A-Z*])(\d+)", protein_change)
        return m is not None and scope.residue == (m.group(1), int(m.group(2)))
    if scope.level == "exon":
        lo, hi = scope.exons or (0, -1)
        return exon is not None and lo <= exon <= hi
    return True


def best_level(levels: list[str]) -> str:
    return min(levels, key=LEVEL_ORDER.index)
