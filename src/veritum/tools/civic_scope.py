"""Which query variants a broader CIViC variant covers.

A CIViC variant is usually one exact change, but some are written for a residue ("BRAF V600"),
an exon ("EGFR Exon 19 Deletion") or a mutation type ("TP53 Truncating Mutation"). `scope_of`
reads such a name into a `Scope`; `covers` says whether a query variant (its protein change
and the exon of its first residue on the GENCODE canonical transcript) falls under it. Levels:

- `codon`: same gene and residue. A bare residue ("V600", "G12") covers missense substitutions
  of that residue (same reference amino acid); a residue frameshift with no new residue
  ("E13fs", "P968FS") covers frameshifts starting at that residue.
- `exon`: same gene, the query's exon, and a matching change type: "Exon N Mutation" (also
  "Exon N-M Mutation") any protein-altering coding change; "Exon N Deletion" an in-frame
  deletion (or a deletion-insertion that removes residues) when CIViC types the variant
  `inframe_deletion`; "Exon N Insertion" an in-frame insertion, duplication or a
  deletion-insertion that adds residues; "Exon N Frameshift" a frameshift.
- `class`: a mutation type that follows from the consequence by definition: "Truncating
  Mutation" (nonsense, frameshift), "Frameshift" / "Frameshift Truncation", "Nonsense", and
  "ITD" / "Internal Duplication" (an in-frame duplication).

Gene-wide names ("Mutation", "Loss", "Loss-of-function", "Wildtype", expression, amplification)
and names that are not small-variant consequences (multi-exon deletions, whole-exon losses,
exon skipping, "Rare ...") have no scope. `variant_class` (the therapy rule table's coarse class,
used by `collector.resistance`) lives here so both read CIViC names the same way.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Literal

from veritum.tools.fda_parse import VariantShape, variant_shape
from veritum.tools.variants import normalise_protein_change

ScopeLevel = Literal["codon", "exon", "class"]
CivicLevel = Literal["exact", "codon", "exon", "class"]
LEVELS: tuple[CivicLevel, ...] = ("exact", "codon", "exon", "class")
PROTEIN_ALTERING = frozenset(
    {"substitution", "nonsense", "frameshift", "deletion", "insertion", "duplication", "delins"}
)
_RESIDUE = re.compile(r"^(?P<ref>[A-Z])(?P<pos>\d+)$")
_RESIDUE_FS = re.compile(r"^(?P<ref>[A-Z])(?P<pos>\d+)fs$", re.IGNORECASE)
_EXON = re.compile(
    r"^exon\s+(?P<a>\d{1,2})(?:\s*-\s*(?P<b>\d{1,2}))?\s+(?P<type>mutation|deletion|del|"
    r"insertion|frameshift)$",
    re.IGNORECASE,
)
_CLASSES: dict[str, frozenset[str]] = {
    "truncating mutation": frozenset({"nonsense", "frameshift"}),
    "frameshift": frozenset({"frameshift"}),
    "frameshift truncation": frozenset({"frameshift"}),
    "nonsense": frozenset({"nonsense"}),
    "itd": frozenset({"duplication"}),
    "internal duplication": frozenset({"duplication"}),
}


def variant_class(variant: str) -> str:
    """exact / codon / exon / gene / other, from a CIViC variant name or an FDA pattern (the
    therapy rule table's coarse class)."""
    v = variant.strip()
    if re.fullmatch(r"[A-Z]\d+[A-Z*]", v) or re.search(r"\d+_?[A-Z]?\d*(del|ins|dup|fs)", v):
        return "exact"
    if re.fullmatch(r"[A-Z]\d+", v) or v.lower().startswith("codon"):
        return "codon"
    if v.lower().startswith("exon"):
        return "exon"
    if v.lower() in {"mutation", "mutations", "loss-of-function", "mutation (gene-level)"}:
        return "gene"
    return "other"


@dataclass(frozen=True)
class Scope:
    """The query variants a broader CIViC variant covers."""

    level: ScopeLevel
    kinds: frozenset[str]  # effective change kinds covered (see `effective_kind`)
    residue: tuple[str, int] | None = None  # codon level: reference amino acid and position
    exons: tuple[int, int] | None = None  # exon level: first and last exon (inclusive)
    rule: str = ""  # the mapping rule, for the docs table


def scope_of(name: str, variant_types: str | None = None) -> Scope | None:
    """The scope of a CIViC variant name (None: exact, gene-wide or not a small variant).
    `variant_types` is CIViC's comma-separated Sequence Ontology types for the variant."""
    v = " ".join(name.split())
    types = {t.strip() for t in (variant_types or "").split(",") if t.strip()}
    cls = variant_class(v)
    m = _RESIDUE.match(v)
    if cls == "codon" and m:
        return Scope(
            "codon",
            frozenset({"substitution"}),
            residue=(m.group("ref"), int(m.group("pos"))),
            rule="missense substitutions of this residue",
        )
    m = _RESIDUE_FS.match(v)
    if m:
        return Scope(
            "codon",
            frozenset({"frameshift"}),
            residue=(m.group("ref").upper(), int(m.group("pos"))),
            rule="frameshifts starting at this residue",
        )
    m = _EXON.match(v)
    if cls == "exon" and m:
        a, b = int(m.group("a")), int(m.group("b") or m.group("a"))
        kind = m.group("type").lower()
        if kind == "mutation":
            return Scope("exon", PROTEIN_ALTERING, exons=(a, b), rule="any protein-altering change")
        if b != a:
            return None  # a multi-exon deletion is a structural change
        if kind in ("deletion", "del"):
            if "inframe_deletion" not in types:
                return None  # a whole-exon loss (exon_loss_variant) or untyped
            return Scope("exon", frozenset({"deletion"}), exons=(a, a), rule="in-frame deletion")
        if kind == "insertion":
            return Scope("exon", frozenset({"insertion"}), exons=(a, a), rule="in-frame insertion")
        return Scope("exon", frozenset({"frameshift"}), exons=(a, a), rule="frameshift")
    kinds = _CLASSES.get(v.lower())
    if kinds is not None:
        return Scope("class", kinds, rule="mutation type: " + ", ".join(sorted(kinds)))
    return None


def _delins_balance(protein_change: str) -> int | None:
    """Residues added (+) or removed (-) by a deletion-insertion ("E746_S752delinsV" -> -6)."""
    m = re.match(
        r"^[A-Z](?P<a>\d+)(?:_[A-Z](?P<b>\d+))?delins(?P<ins>[A-Z*]+)$",
        protein_change.removeprefix("p."),
    )
    if not m:
        return None
    deleted = int(m.group("b") or m.group("a")) - int(m.group("a")) + 1
    return len(m.group("ins")) - deleted


def effective_kinds(shape: VariantShape, protein_change: str | None) -> set[str]:
    """The change kinds a query counts as: an in-frame deletion-insertion is a deletion when
    it removes residues and an insertion when it adds them; a duplication is also an
    insertion (it adds residues)."""
    kind = shape.kind
    if kind == "delins":
        bal = _delins_balance(protein_change or "")
        if bal is not None and bal < 0:
            return {"delins", "deletion"}
        if bal is not None and bal > 0:
            return {"delins", "insertion"}
    if kind == "duplication":
        return {"duplication", "insertion"}
    return {kind}


def covers(scope: Scope, protein_change: str | None, exon: int | None) -> bool:
    """Whether a query variant (its protein change, and the exon of its first residue) falls
    under a scope (the gene is checked by the caller)."""
    protein_change = normalise_protein_change(protein_change)
    shape = variant_shape(protein_change)
    if not shape.protein_altering:
        return False
    if not effective_kinds(shape, protein_change) & scope.kinds:
        return False
    if scope.level == "codon":
        return scope.residue == (shape.ref, shape.pos)
    if scope.level == "exon":
        first, last = scope.exons or (0, -1)
        return exon is not None and first <= exon <= last
    return True


def best(levels: Iterable[CivicLevel]) -> CivicLevel:
    return min(levels, key=LEVELS.index)
