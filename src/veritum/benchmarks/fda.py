"""Independent FDA label matcher for the benchmark references (own rules).

Reads the raw openFDA label records (`sources.read_labels`) and decides, sentence by sentence,
whether a label's Indications and Usage (or Limitations of Use) covers a variant. It shares no
code with the system's parser (`tools/fda_parse.py`), so the reference can disagree with the
system: that disagreement is what the scorer measures. Rules:

- one label per drug: the NDA/BLA label with the newest effective date (generic copies dropped;
  since v4 a drug is its active drugs, so a salt form or a hyaluronidase co-formulation is the
  same drug, as in the tool's label index);
- a sentence counts for a gene when it names the gene or an alias (`fda_aliases` in
  configs/benchmark.yaml);
- `exact`: the protein change is written in the sentence (V600E, G12C, L858R);
- `codon`: the residue without an amino acid (V600, G12) and not followed by a letter or digit;
- `exon`: "exon N" with deletion / insertion / mutation, and the variant is an in-frame deletion /
  insertion / protein-altering change in exon N (exon from the MAF's Exon_Number);
- `wild_type`: the gene (or alias) is required to be wild-type: direction `not_indicated`;
- `gene`: the gene with mutated / mutation / mutant / positive / deleterious / alteration, when the
  sentence names no other specific change for the gene and the mention is not about a fusion,
  rearrangement, amplification or expression; any protein-altering variant matches.

A match in Limitations of Use (the section, or a sentence starting "Limitations of Use") is
`not_indicated`; in Indications and Usage it is `sensitivity` (except `wild_type`). Noncoding and
splice-only variants get gene-level and wild-type matches only if they change the protein (they
do not), so they get none.

Sentence scope (`assess_sentence`, fixed 2026-11-22 after a hand check of the evaluation set):

- no information: a sentence saying there are no or insufficient data, or that safety and
  efficacy are not established, gives no match;
- prior therapy: a conditional clause about earlier treatment ("previously treated with ... and,
  if RAS wild-type, an anti-EGFR therapy") is removed before matching, so a wild-type or mutation
  named there is not a requirement of the drug itself;
- negation ("is not indicated", "is not recommended"): a matched change or gene-level mention is
  `not_indicated`; a clause about unknown status ("when the results of the Ras mutation tests are
  unknown") is removed first; a negated wild-type ("not indicated for wild-type BRAF") gives no
  match, because it says nothing about any one mutation; an exception after "unless" / "except"
  is matched as an ordinary positive clause and wins when it matches;
- absence: "no known EGFR mutations" or "without a PIK3CA mutation" is a wild-type
  requirement; "no sensitizing EGFR mutation" gives no match (whether this variant sensitizes is
  not in the sentence);
- the change must belong to the gene: an exact or codon match needs this gene (or an alias) as
  the nearest gene symbol before the change ("KRAS G12C" is not an NRAS G12C, even after "RAS
  GTPase"); a gene-level match needs the mutation word after the gene, in its own clause (up to
  the nearest comma or semicolon; "BRCA-mutated HER2-negative" is not about HER2); a receptor
  status ("HER2-positive", "HR-positive", "Kit (CD117) positive") is not a mutation.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any

from veritum.benchmarks.sources import Label, config
from veritum.benchmarks.variants import residue
from veritum.tools import drugs

PROTEIN_ALTERING = {
    "Missense_Mutation",
    "Nonsense_Mutation",
    "Frame_Shift_Del",
    "Frame_Shift_Ins",
    "In_Frame_Del",
    "In_Frame_Ins",
    "Nonstop_Mutation",
    "Translation_Start_Site",
}
NOT_MUTATION = re.compile(
    r"fusion|rearrang|amplif|overexpress|expression|translocation|copy number|positive by|"
    r"ihc|immunohistochem",
    re.I,
)
MUTATION_WORD = re.compile(r"mutat|mutant|variant|alteration|deleterious|susceptible", re.I)
NO_INFORMATION = re.compile(
    r"\bno\s+data\b|\binsufficient\s+data\b|\bnot\s+(?:been\s+)?established\b", re.I
)
NEGATION = re.compile(r"\bnot\s+(?:indicated|recommended)\b", re.I)
EXCEPTION = re.compile(r"\b(?:unless|except)\b", re.I)
PRIOR_THERAPY = re.compile(
    r"previously\s+treated|prior\s+(?:treatment|therapy|systemic)|after\s+prior|"
    r"progress(?:ed|ion)\s+(?:on|after|following)|following\s+(?:prior\s+)?treatment",
    re.I,
)
CONDITIONAL = re.compile(r"\bif\s+[^,;]{1,80}?,\s*(?:with\s+)?(?:a|an)\s+[^,;.]{1,80}", re.I)
CLAUSE_SPLIT = re.compile(r"[,;]|\b(?:or|and)\s+when\b|\bfor\s+whom\b|\bwhen\b", re.I)
UNKNOWN = re.compile(r"\bunknown\b", re.I)
LIMITATION = re.compile(r"\blimitations?\s+of\s+use\b", re.I)
ABSENCE = re.compile(
    r"\b(?:no|without)\s+(?:an?\s+)?(known\s+)?(sensitizing\s+)?(?:[a-z][\w-]*\s+){0,4}\(?$",
    re.I,
)
GENE_TOKEN = re.compile(r"(?<![\w-])[A-Z][A-Z0-9]+(?:-[A-Z0-9]+)?(?![\w])")
WILD_TYPE = r"wild[- ]?type"
WT_AFTER = re.compile(rf"^\s*-?\s*{WILD_TYPE}", re.I)
WT_BEFORE = re.compile(
    rf"(?:^|\b(?:with|of|for|in|as|and|or|both|are|is)\s+|[(,:]\s*){WILD_TYPE}\s+"
    r"(?:in\s+(?:both\s+)?)?$",
    re.I,
)
SPECIFIC = re.compile(
    r"\b[ACDEFGHIKLMNPQRSTVWY]\d{1,4}(?:[ACDEFGHIKLMNPQRSTVWY*]|fs|del|ins|dup)?\b"
)
SENTENCE_SPLIT = re.compile(r"(?<=[.;])\s+|\s*[••]\s*|\n+|(?<=\))\s+(?=\d+(?:\.\d+)+\s+[A-Z])")


@dataclass(frozen=True)
class VariantInfo:
    gene: str
    protein_change: str  # short form, e.g. G12D; '' for none
    variant_class: str  # MAF Variant_Classification
    exon: int | None


@dataclass(frozen=True)
class FdaMatch:
    record_id: str  # FDA:<set id>:v<version>
    drug: str
    brand: str
    effective_time: str
    direction: str  # sensitivity / not_indicated
    level: str  # exact / codon / exon / gene / wild_type
    section: str  # indications / limitations
    sentence: str

    def row(self) -> dict[str, Any]:
        return self.__dict__.copy()


def one_label_per_drug(labels: Iterable[Label]) -> list[Label]:
    """Per drug: NDA/BLA labels before others, then the newest effective date, then the smaller
    set ID. v4: the drug is the label's active drugs (`tools.drugs.product_drugs`: salt
    words and excipients such as hyaluronidase dropped), the same identity as the tool's label
    index, so a subcutaneous co-formulation (TECENTRIQ HYBREZA, OPDIVO QVANTIG) or a salt form
    is the same drug as its plain product, not a second label."""
    best: dict[tuple[str, ...], Label] = {}

    def rank(label: Label) -> tuple[int, str]:
        app = label.application.upper()
        return (
            1 if ("NDA" in app.replace("ANDA", "") or "BLA" in app) else 0,
            label.effective_time,
        )

    for label in labels:
        name = label.generic_name or label.brand_name.lower()
        if not name:
            continue
        key = tuple(drugs.product_drugs(name)) or (name,)
        old = best.get(key)
        if (
            old is None
            or rank(label) > rank(old)
            or (rank(label) == rank(old) and label.set_id < old.set_id)
        ):
            best[key] = label
    return sorted(best.values(), key=lambda lab: lab.generic_name)


def gene_names(gene: str, aliases: dict[str, list[str]]) -> list[str]:
    names = {gene} | {alias for alias, genes in aliases.items() if gene in genes}
    return sorted(names, key=len, reverse=True)


def _mentions(sentence: str, names: list[str]) -> list[re.Match[str]]:
    pattern = re.compile(
        r"(?<![\w-])(" + "|".join(re.escape(n) for n in names) + r")(?![\w])", re.I
    )
    return list(pattern.finditer(sentence))


def match_sentence(
    sentence: str, variant: VariantInfo, aliases: dict[str, list[str]]
) -> str | None:
    """The match level of one sentence for a variant, or None."""
    mentions = _mentions(sentence, gene_names(variant.gene, aliases))
    if not mentions:
        return None
    altering = variant.variant_class in PROTEIN_ALTERING
    names = gene_names(variant.gene, aliases)
    pc = variant.protein_change
    if pc and any(
        _attached(sentence, m.start(), names)
        for m in re.finditer(rf"(?<![\w]){re.escape(pc)}(?![\w])", sentence)
    ):
        return "exact"
    res = residue(pc) if pc else None
    if res and any(
        _attached(sentence, m.start(), names)
        for m in re.finditer(rf"(?<![\w]){res[0]}{res[1]}(?![A-Za-z0-9])", sentence)
    ):
        return "codon"
    for m in re.finditer(r"exon\s+(\d+)\s*(\w*)", sentence, re.I):
        exon, word = int(m.group(1)), m.group(2).lower()
        if variant.exon != exon:
            continue
        window = sentence[m.start() : m.end() + 40].lower()
        if "del" in window and variant.variant_class == "In_Frame_Del":
            return "exon"
        if "ins" in window and variant.variant_class == "In_Frame_Ins":
            return "exon"
        if word.startswith("mutat") and altering:
            return "exon"
    if not altering:
        return None
    for m in mentions:
        before, after = _clause_around(sentence, m)
        if WT_AFTER.search(after) or WT_BEFORE.search(before):
            return "wild_type"
    others = [t for t in SPECIFIC.findall(sentence) if not re.fullmatch(r"[A-Z]\d{1,2}", t)]
    if others or re.search(r"exon\s+\d+", sentence, re.I):
        return None  # the sentence names specific changes, none of them this one
    for m in mentions:
        before, after = _clause_around(sentence, m)
        if NOT_MUTATION.search(after[:25]) or NOT_MUTATION.search(before[-15:]):
            continue
        if not MUTATION_WORD.search(after):
            continue  # a mutation word before the gene belongs to something else
        absent = ABSENCE.search(_clause_around(sentence, m, width=70)[0])
        if absent:
            # "no known EGFR mutations": the gene must be wild-type; "no sensitizing EGFR
            # mutation": undecidable for one variant
            return None if absent.group(2) else "wild_type"
        if qualifier_excludes(sentence, variant, mentions):
            return None
        return "gene"
    return None


def qualifier_exclusions() -> dict[str, dict[str, list[str]]]:
    """Qualifier word -> {gene: changes a gene-level mention after it does not cover}
    (`fda_qualifier_exclusions` in configs/benchmark.yaml; v4)."""
    raw = config().get("fda_qualifier_exclusions") or {}
    return {
        str(word).lower(): {str(g): [str(c) for c in cs] for g, cs in genes.items()}
        for word, genes in raw.items()
    }


def qualifier_excludes(
    sentence: str, variant: VariantInfo, mentions: Iterable[re.Match[str]]
) -> bool:
    """True when a qualifier word before a mention of the gene (up to five words between,
    "non-resistant epidermal growth factor receptor (EGFR) mutations") rules this change out;
    a qualifier applies to every gene-level mention of the gene in the sentence."""
    for word, genes in qualifier_exclusions().items():
        if variant.protein_change not in genes.get(variant.gene, []):
            continue
        pattern = re.compile(rf"\b{re.escape(word)}(?:\s+[\w()-]+){{0,5}}\s*\(?\s*$", re.I)
        if any(pattern.search(sentence[max(0, m.start() - 80) : m.start()]) for m in mentions):
            return True
    return False


def _attached(sentence: str, start: int, names: list[str], width: int = 80) -> bool:
    """True when the nearest gene symbol before a protein change is this gene (or an alias):
    "KRAS G12C" is not a G12C of NRAS, even in a sentence that also says "RAS"."""
    window = sentence[max(0, start - width) : start]
    best_end, best_is_gene = -1, False
    for m in _mentions(window, names):
        if m.end() >= best_end:
            best_end, best_is_gene = m.end(), True
    for m in GENE_TOKEN.finditer(window):
        if SPECIFIC.fullmatch(m.group()) or m.end() <= best_end:
            continue
        best_end, best_is_gene = m.end(), False
    return best_is_gene


def _clause_around(sentence: str, m: re.Match[str], width: int = 35) -> tuple[str, str]:
    """Text before and after a gene mention, cut at the nearest comma or semicolon."""
    before = sentence[max(0, m.start() - width) : m.start()]
    after = sentence[m.end() : m.end() + width]
    before = re.split(r"[,;]", before)[-1]
    after = re.split(r"[,;]", after)[0]
    return before, after


def _mask(text: str, spans: Iterable[tuple[int, int]]) -> str:
    out = list(text)
    for start, end in spans:
        out[start:end] = " " * (end - start)
    return "".join(out)


def _without_unknown_clauses(text: str) -> str:
    """Blank the clauses about unknown status ("for whom RAS mutation status is unknown")."""
    bounds = [0, *(m.start() for m in CLAUSE_SPLIT.finditer(text)), len(text)]
    spans = [(a, b) for a, b in zip(bounds, bounds[1:], strict=False) if UNKNOWN.search(text[a:b])]
    return _mask(text, spans)


def assess_sentence(
    sentence: str, variant: VariantInfo, aliases: dict[str, list[str]], section: str
) -> tuple[str, str] | None:
    """(level, direction) of one label sentence for a variant, or None (module rules)."""
    if NO_INFORMATION.search(sentence):
        return None
    text = sentence
    if PRIOR_THERAPY.search(text):
        text = _mask(text, (m.span() for m in CONDITIONAL.finditer(text)))
    limitation = section == "limitations" or bool(LIMITATION.search(text))
    negation = NEGATION.search(text)
    if negation is None:
        level = match_sentence(text, variant, aliases)
        if level is None or (limitation and level == "wild_type"):
            return None  # a wild-type named in a limitation gives no line
        direction = "not_indicated" if limitation or level == "wild_type" else "sensitivity"
        return level, direction
    exception = EXCEPTION.search(text, negation.end())
    if exception is not None:
        level = match_sentence(text[exception.end() :], variant, aliases)
        if level is not None and level != "wild_type":
            return level, "sensitivity"
        text = text[: exception.start()]
    level = match_sentence(_without_unknown_clauses(text), variant, aliases)
    if level is None or level == "wild_type":
        return None
    return level, "not_indicated"


def sentences(text: str) -> list[str]:
    return [s.strip() for s in SENTENCE_SPLIT.split(text) if s and s.strip()]


def match_labels(
    labels: Iterable[Label], variant: VariantInfo, aliases: dict[str, list[str]]
) -> list[FdaMatch]:
    """Every (label, direction) whose text covers the variant; best level per pair kept."""
    order = {"exact": 0, "codon": 1, "exon": 2, "wild_type": 3, "gene": 4}
    found: dict[tuple[str, str], FdaMatch] = {}
    for label in labels:
        for section, text in (
            ("indications", label.indications),
            ("limitations", label.limitations),
        ):
            for sentence in sentences(text):
                found_level = assess_sentence(sentence, variant, aliases, section)
                if found_level is None:
                    continue
                level, direction = found_level
                m = FdaMatch(
                    record_id=f"FDA:{label.set_id}:v{label.version}",
                    drug=label.generic_name,
                    brand=label.brand_name,
                    effective_time=label.effective_time,
                    direction=direction,
                    level=level,
                    section=section,
                    sentence=sentence[:400],
                )
                key = (m.record_id, direction)
                if key not in found or order[level] < order[found[key].level]:
                    found[key] = m
    return sorted(found.values(), key=lambda m: (m.drug, m.direction))
