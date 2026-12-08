"""Deterministic parsing of FDA label indications into biomarker mentions.

No LLM. An indication text is split into sentences; each sentence is searched for gene symbols
(the 640 cancer genes plus label aliases such as HER2 or RAS, configs/fda_labels.yaml) and the
variant pattern next to each one:

- `exact`: protein changes ("BRAF V600E or V600K", "exon 21 (L858R)", "KRAS G12C-mutated");
- `codon`: a residue without a change ("BRAF V600 mutation", "codon 12", "G719X");
- `exon`: an exon class ("exon 19 deletions", "exon 20 insertion mutations", "exon 18 mutation");
- `itd`: an internal tandem duplication ("FLT3-ITD");
- `gene`: a gene-level mutation ("PIK3CA-mutated", "susceptible IDH1 mutation", "BRCAm");
- `wildtype` / `absence`: the indication requires the gene not to be mutated ("RAS wild-type",
  "with no EGFR or ALK genomic tumor aberrations");
- fusions, rearrangements and expression ("ALK-positive", "HER2-overexpressing") are recognized
  so they are not read as mutations, and are not kept (they never match a small variant).

`match_variant` then says whether one variant (gene + protein change, and its exon) is covered
by a mention, at which level, and with which direction.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

MentionKind = Literal["exact", "codon", "exon", "itd", "gene", "wildtype", "absence"]
MatchLevel = Literal["exact", "codon", "exon", "class", "gene"]
LEVEL_ORDER: tuple[MatchLevel, ...] = ("exact", "codon", "exon", "class", "gene")

_ITEM = r"[A-Z]\d{1,4}(?:[A-Z*]|(?![A-Za-z0-9]))"
_SEP = r"\s*(?:,\s*(?:or\s+|and\s+)?|\bor\b|\band\b|/)\s*"
_EXACT_LIST = re.compile(
    rf"^\(?\s*(?P<items>{_ITEM}(?:{_SEP}{_ITEM}|/[A-Z](?![A-Za-z0-9]))*)\s*\)?"
)
_EXON = re.compile(
    r"^exon\s+(?P<n>\d{1,2})\s*(?P<rest>.*)$",
    re.IGNORECASE,
)
_EXON_TYPE = re.compile(
    r"^(?P<t>deletions?|insertions?|insertion\s+mutations?|duplications?|mutations?|"
    r"alterations?|skipping|substitutions?)\b",
    re.IGNORECASE,
)
_CODON_WORD = re.compile(r"^codons?\s+(?P<n>\d{1,4})\b", re.IGNORECASE)
_ITD = re.compile(r"^[\s-]*ITD\b")
_FUSION_OR_EXPRESSION = re.compile(
    r"^[\s-]*(?:gene\s+)?(?:fusions?|fusion-positive|rearrange\w*|translocations?|positive|"
    r"negative|overexpress\w*|express\w*|amplif\w*|low\b|ultralow|ihc|protein|receptor|inhibit\w*|"
    r"antagonist|directed|chromosome)",
    re.IGNORECASE,
)
_SKIP_WORDS = {"or", "and", "with", "who", "that", "in", "for", "as", "the", "of", "to", "is"}
_GENE_MUT = re.compile(
    r"^[\s-]*(?P<words>(?:[a-z][a-z-]*\s+){0,4}?)"
    r"(?P<w>mutated|mutations?|mutation-positive|mutant|genetic\s+alterations?|alterations?|"
    r"genomic\s+tumou?r\s+aberrations?|aberrations?|variants?)\b",
    re.IGNORECASE,
)
_WILDTYPE_AFTER = re.compile(r"^[\s-]*wild[\s-]type\b", re.IGNORECASE)
_WILDTYPE_BEFORE = re.compile(r"wild[\s-]type\s+(?:in\s+both\s+)?\(?\s*$", re.IGNORECASE)
_ABSENCE = re.compile(
    r"\b(?:with\s+no|and\s+no|no\s+known|without)\b(?P<span>[^.;:]*?)(?=[,.;:]|\bwho\b|\bthat\b|"
    r"\bas\s+(?:first|determined|detected)|\band\s+is\b|\bfor\b|$)",
    re.IGNORECASE,
)
_PARENS_ALIAS = re.compile(r"^\s*\(\s*[A-Za-z0-9/-]+\s*\)")
_JOIN_BETWEEN = re.compile(r"^[\s)]*(?:,|\bor\b|\band\b|/)\s*[a-z0-9 ,-]*?\(?\s*$", re.IGNORECASE)
_SENTENCE_SPLIT = re.compile(
    r"(?<=[.;])\s+(?=[A-Z(•*0-9])|\s*•\s*|\s+(?=\d{1,2}\.\d{1,2}\s+[A-Z])|"
    r"\s+(?=\*?Limitations? of Use\b)|"
    r"(?<=\.)\s+(?=(?:in combination with|as monotherapy|as a single agent)\b)"
)
_COMBINATION = re.compile(r"\bin combination with\b", re.IGNORECASE)
_CLAUSE_END = re.compile(
    r"\bwith or without\b|\bfor\b|\bas (?:first|initial|neoadjuvant|adjuvant|a|part)\b|"
    r"\bis indicated\b|\bin (?:adult|patients|women|men|pediatric)\b|\bwho\b|[.;:]",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class ParseConfig:
    genes: frozenset[str]  # HGNC symbols recognized in label text
    aliases: Mapping[str, tuple[str, ...]]  # label alias -> symbols
    skip_phrases: tuple[str, ...] = ()
    not_indicated_phrases: tuple[str, ...] = ("not indicated",)
    # qualifier word before a gene -> {gene: changes the qualified gene-level mention excludes}
    exclusions: Mapping[str, Mapping[str, tuple[str, ...]]] = field(default_factory=dict)

    def token_pattern(self) -> re.Pattern[str]:
        tokens = sorted({*self.genes, *self.aliases}, key=lambda t: (-len(t), t))
        alt = "|".join(re.escape(t) for t in tokens)
        return re.compile(rf"(?<![A-Za-z0-9*-])(?P<tok>{alt})(?![A-Za-z0-9*])")

    def symbols(self, token: str) -> tuple[str, ...]:
        return self.aliases.get(token, (token,))


@dataclass
class Mention:
    gene: str
    kind: MentionKind
    text: str  # the biomarker as written
    changes: list[str] = field(default_factory=list)
    codon: int | None = None
    exon: int | None = None
    exon_type: str | None = None  # deletion, insertion, mutation (exon classes)
    start: int = 0  # offset of the gene in the sentence
    excluded: list[str] = field(default_factory=list)  # changes a qualifier rules out

    def to_dict(self) -> dict[str, Any]:
        return {
            "gene": self.gene,
            "kind": self.kind,
            "text": self.text,
            "changes": list(self.changes),
            "codon": self.codon,
            "exon": self.exon,
            "exon_type": self.exon_type,
            "start": self.start,
            "excluded": list(self.excluded),
        }


@dataclass
class _Raw:
    token: str
    start: int
    end: int
    kind: str | None = None  # a MentionKind, "skip" (fusion/expression) or None
    changes: list[str] = field(default_factory=list)
    codon: int | None = None
    exon: int | None = None
    exon_type: str | None = None
    text_end: int = 0
    extra: list[_Raw] = field(default_factory=list)  # chained qualifiers (exon 19 ... or exon 21)


def split_sentences(text: str) -> list[str]:
    """Indication text -> sentences (also split at bullets and numbered subsections), each with
    whitespace collapsed; empty and duplicate sentences dropped (order kept)."""
    out: list[str] = []
    for part in _SENTENCE_SPLIT.split(text or ""):
        s = " ".join(part.split()).strip(" •")
        if s and s not in out:
            out.append(s)
    return out


def _expand_items(items: str) -> list[str]:
    """ "V600E or V600K" -> [V600E, V600K]; "V600E/K" -> [V600E, V600K]."""
    out: list[str] = []
    for m in re.finditer(rf"{_ITEM}|/[A-Z](?![A-Za-z0-9])", items):
        tok = m.group(0)
        if tok.startswith("/") and out:
            prev = re.match(r"([A-Z]\d+)", out[-1])
            if prev:
                out.append(prev.group(1) + tok[1:])
        elif not tok.startswith("/"):
            out.append(tok)
    return out


def _qualifier(raw: _Raw, rest: str) -> None:
    """Read the variant pattern right after a gene token (fills `raw`)."""
    close = re.match(r"^\s*\)", rest)  # "receptor (EGFR) exon 19 deletions"
    offset = close.end() if close else 0
    alias = _PARENS_ALIAS.match(rest[offset:])
    if alias:  # "HER2 (ERBB2) mutations", "Kit (CD117) positive"
        offset += alias.end()
    body = rest[offset:]
    stripped = body.lstrip(" -")
    lead = len(body) - len(stripped)
    if _WILDTYPE_AFTER.match(body):
        raw.kind, raw.text_end = "wildtype", raw.end + offset + _WILDTYPE_AFTER.match(body).end()  # type: ignore[union-attr]
        return
    if _ITD.match(body):
        raw.kind, raw.text_end = "itd", raw.end + offset + _ITD.match(body).end()  # type: ignore[union-attr]
        return
    pos = offset + lead
    first = _parse_variant_pattern(stripped)
    if first is not None:
        kind, data, used = first
        raw.kind = kind
        raw.changes, raw.codon, raw.exon, raw.exon_type = data
        raw.text_end = raw.end + pos + used
        # chained patterns for the same gene: "exon 19 deletions or exon 21 (L858R) ..."
        tail = stripped[used:]
        while True:
            join = re.match(_SEP, tail)
            if not join:
                break
            nxt = _parse_variant_pattern(tail[join.end() :])
            if nxt is None or nxt[0] == "gene":
                break
            k, d, u = nxt
            extra = _Raw(raw.token, raw.start, raw.end, kind=k)
            extra.changes, extra.codon, extra.exon, extra.exon_type = d
            raw.extra.append(extra)
            consumed = join.end() + u
            raw.text_end += consumed
            tail = tail[consumed:]
        return
    if _FUSION_OR_EXPRESSION.match(body):
        raw.kind = "skip"
        return
    gm = _GENE_MUT.match(body)
    if gm and not (set(gm.group("words").split()) & _SKIP_WORDS):
        raw.kind, raw.text_end = "gene", raw.end + offset + gm.end()


def _parse_variant_pattern(
    text: str,
) -> tuple[str, tuple[list[str], int | None, int | None, str | None], int] | None:
    """exact / codon / exon pattern at the start of `text`: (kind, data, chars used)."""
    ex = _EXON.match(text)
    if ex:
        n = int(ex.group("n"))
        rest = ex.group("rest")
        consumed = len(text) - len(rest)
        lst = _EXACT_LIST.match(rest)
        if lst:
            items = _expand_items(lst.group("items"))
            exact = [i for i in items if not re.fullmatch(r"[A-Z]\d+", i)]
            if exact:
                used = consumed + lst.end()
                tm = _EXON_TYPE.match(rest[lst.end() :].lstrip())
                if tm:
                    used += len(rest[lst.end() :]) - len(rest[lst.end() :].lstrip()) + tm.end()
                return "exact", (exact, None, n, None), used
        tm = _EXON_TYPE.match(rest)
        if tm:
            word = tm.group("t").lower()
            etype = (
                "deletion"
                if word.startswith("deletion")
                else "insertion"
                if word.startswith(("insertion", "duplication"))
                else "skipping"
                if word == "skipping"
                else "mutation"
            )
            return "exon", ([], None, n, etype), consumed + tm.end()
        return None
    cw = _CODON_WORD.match(text)
    if cw:
        return "codon", ([], int(cw.group("n")), None, None), cw.end()
    lst = _EXACT_LIST.match(text)
    if lst:
        items = _expand_items(lst.group("items"))
        exact = [i for i in items if re.fullmatch(r"[A-Z]\d+[A-Z*]", i) and not i.endswith("X")]
        codons = [i for i in items if re.fullmatch(r"[A-Z]\d+X?", i)]
        if exact:
            return "exact", (exact, None, None, None), lst.end()
        if codons:
            num = re.search(r"\d+", codons[0])
            return "codon", ([], int(num.group(0)) if num else None, None, None), lst.end()
    return None


def _absence_spans(sentence: str) -> list[tuple[int, int]]:
    return [(m.start("span"), m.end("span")) for m in _ABSENCE.finditer(sentence)]


def parse_sentence(sentence: str, cfg: ParseConfig) -> tuple[list[Mention], bool]:
    """Biomarker mentions of one sentence, and whether the sentence is a limitation ("not
    indicated"). Skipped sentences (`skip_phrases`) give no mentions."""
    lowered = sentence.lower()
    if any(p in lowered for p in cfg.skip_phrases):
        return [], False
    limitation = any(p in lowered for p in cfg.not_indicated_phrases)
    text = sentence
    if limitation:
        cut = re.search(r"\bunless\b", text, re.IGNORECASE)
        if cut:
            text = text[: cut.start()]
    raws: list[_Raw] = []
    for m in cfg.token_pattern().finditer(text):
        raw = _Raw(m.group("tok"), m.start(), m.end())
        if m.group("tok").endswith("m") and m.group("tok") in cfg.aliases:  # BRCAm, gBRCAm
            raw.kind, raw.text_end = "gene", m.end()
        else:
            _qualifier(raw, text[m.end() :])
        if raw.kind is None and _WILDTYPE_BEFORE.search(text[max(0, m.start() - 30) : m.start()]):
            raw.kind, raw.text_end = "wildtype", m.end()
        raws.append(raw)
    # A gene without its own pattern shares the next gene's ("IDH1 or IDH2 mutation", "ALK or
    # ROS1-positive", "PIK3CA/AKT1/PTEN-alterations") or the previous gene's wild-type
    # requirement ("wild-type in both KRAS and NRAS").
    for i in range(len(raws) - 2, -1, -1):
        a, b = raws[i], raws[i + 1]
        if a.kind is None and b.kind in ("gene", "skip", "wildtype", "itd"):
            if _JOIN_BETWEEN.match(text[a.end : b.start]):
                a.kind, a.text_end = b.kind, b.text_end
    for i in range(1, len(raws)):
        a, b = raws[i - 1], raws[i]
        if b.kind is None and a.kind == "wildtype" and _JOIN_BETWEEN.match(text[a.end : b.start]):
            b.kind, b.text_end = "wildtype", b.end
    spans = _absence_spans(text)
    mentions: list[Mention] = []
    for raw in raws:
        if raw.kind in (None, "skip"):
            continue
        inside = any(s <= raw.start < e for s, e in spans)
        before = text[max(0, raw.start - 60) : raw.start].lower()
        for r in [raw, *raw.extra]:
            kind = r.kind
            if inside and kind in ("gene", "exact", "codon", "exon"):
                kind = "absence"
            start = raw.start - 1 if text[raw.start - 1 : raw.start] == "(" else raw.start
            biomarker = text[start : max(raw.text_end, raw.end)].strip(" ,;")
            for gene in cfg.symbols(raw.token):
                excluded = [
                    c
                    for word, genes in cfg.exclusions.items()
                    if kind == "gene" and word in before
                    for c in genes.get(gene, ())
                ]
                mentions.append(
                    Mention(
                        gene=gene,
                        kind=kind,  # type: ignore[arg-type]
                        text=biomarker,
                        changes=list(r.changes),
                        codon=r.codon,
                        exon=r.exon,
                        exon_type=r.exon_type,
                        start=raw.start,
                        excluded=sorted(set(excluded)),
                    )
                )
    # A gene-level mention of a gene that the same sentence also names with a specific pattern
    # is a heading or summary ("EGFR Mutation-Positive NSCLC ... EGFR exon 19 deletions"): the
    # specific pattern is the indication.
    specific = {m.gene for m in mentions if m.kind in ("exact", "codon", "exon", "itd")}
    mentions = [m for m in mentions if not (m.kind == "gene" and m.gene in specific)]
    # A qualifier applies to every gene-level mention of its gene in the sentence (the heading
    # "EGFR Mutation-Positive" and the body "non-resistant EGFR mutations").
    by_gene: dict[str, set[str]] = {}
    for mention in mentions:
        if mention.kind == "gene":
            by_gene.setdefault(mention.gene, set()).update(mention.excluded)
    for mention in mentions:
        if mention.kind == "gene":
            mention.excluded = sorted(by_gene[mention.gene])
    return _dedupe(mentions), limitation


def _dedupe(mentions: Iterable[Mention]) -> list[Mention]:
    out: list[Mention] = []
    seen: set[tuple[Any, ...]] = set()
    for m in mentions:
        key = (m.gene, m.kind, tuple(m.changes), m.codon, m.exon, m.exon_type)
        if key not in seen:
            seen.add(key)
            out.append(m)
    return out


def regimens(
    sentence: str, product: Sequence[str], vocabulary: Iterable[str], at: int = 0
) -> list[list[str]]:
    """The drug regimens a sentence states for a product, as lists of normalized drug names.

    The "in combination with" clause read is the last one before offset `at` (the biomarker),
    else the first one after it, up to the end of that clause. Partners joined by "or" ("a
    CDK4/6 inhibitor (abemaciclib, palbociclib, or ribociclib)") are alternatives, each its own
    regimen; partners joined by "and" or commas are one regimen. A sentence that also says
    "monotherapy" or "single agent" adds the product alone. No clause: the product alone."""
    alone = [list(product)]
    found = list(_COMBINATION.finditer(sentence))
    if not found:
        return alone
    before = [m for m in found if m.start() <= at]
    chosen = before[-1] if before else found[0]
    clause = sentence[chosen.end() :]
    end = _CLAUSE_END.search(clause)
    if end:
        clause = clause[: end.start()]
    lowered = re.sub(r"(?<=[a-z])-[a-z]{4}\b", "", clause.lower())  # tremelimumab-actl
    hits: list[tuple[int, int, str]] = []
    for name in sorted(set(vocabulary), key=len, reverse=True):
        for m in re.finditer(rf"(?<![a-z0-9-]){re.escape(name)}(?![a-z0-9-])", lowered):
            if not any(s < m.end() and m.start() < e for s, e, _ in hits):
                hits.append((m.start(), m.end(), name))
    hits.sort()
    names = [n for _, _, n in hits if n not in product]
    out: list[list[str]] = []
    if names:
        gaps = [lowered[a[1] : b[0]] for a, b in zip(hits, hits[1:], strict=False)]
        if any(re.search(r"\bor\b", g) for g in gaps):
            out = [[*product, n] for n in dict.fromkeys(names)]
        else:
            out = [[*product, *dict.fromkeys(names)]]
    if not out or re.search(r"monotherapy|single[\s-]agent", sentence, re.IGNORECASE):
        out = [*out, list(product)]
    return out


# --------------------------------------------------------------------------- variants


@dataclass(frozen=True)
class VariantShape:
    """What a protein change looks like: first residue, its position and the change type."""

    ref: str | None
    pos: int | None
    kind: Literal[
        "substitution",
        "nonsense",
        "frameshift",
        "deletion",
        "insertion",
        "delins",
        "duplication",
        "synonymous",
        "other",
    ]

    @property
    def protein_altering(self) -> bool:
        return self.kind not in ("synonymous", "other")


def variant_shape(protein_change: str | None) -> VariantShape:
    """ "V600E" -> (V, 600, substitution); "E746_A750del" -> (E, 746, deletion); "D53Tfs*11" ->
    frameshift; "Q245*" -> nonsense; "V600=" -> synonymous; None -> other."""
    pc = (protein_change or "").strip()
    if pc.startswith("p."):
        pc = pc[2:]
    m = re.match(r"^(?P<ref>[A-Z*])(?P<pos>\d+)", pc)
    if not m:
        return VariantShape(None, None, "other")
    ref, pos, tail = m.group("ref"), int(m.group("pos")), pc[m.end() :]
    kind: Any
    if "fs" in tail:
        kind = "frameshift"
    elif "delins" in tail:
        kind = "delins"
    elif "del" in tail:
        kind = "deletion"
    elif "dup" in tail:
        kind = "duplication"
    elif "ins" in tail:
        kind = "insertion"
    elif tail in ("=", ref):
        kind = "synonymous"
    elif tail == "*" or tail.startswith("*") or tail == "X":
        kind = "nonsense"
    elif re.fullmatch(r"[A-Z]", tail):
        kind = "substitution"
    else:
        kind = "other"
    return VariantShape(ref, pos, kind)


def match_mention(
    mention: Mapping[str, Any], protein_change: str | None, exon: int | None
) -> MatchLevel | None:
    """The level at which a variant (its protein change and exon) is covered by one mention,
    or None. Wild-type and absence mentions cover every protein-altering variant of the gene
    (level `gene`); the caller turns them into `not_indicated`."""
    shape = variant_shape(protein_change)
    if not shape.protein_altering:
        return None
    kind = mention["kind"]
    pc = (protein_change or "").removeprefix("p.")
    if pc in (mention.get("excluded") or []):
        return None
    if kind == "exact":
        return "exact" if pc in mention.get("changes", []) else None
    if kind == "codon":
        ok = shape.kind in ("substitution", "nonsense") and shape.pos == mention.get("codon")
        return "codon" if ok else None
    if kind == "exon":
        if exon is None or exon != mention.get("exon"):
            return None
        etype = mention.get("exon_type")
        if etype == "deletion":
            return "exon" if shape.kind in ("deletion", "delins") else None
        if etype == "insertion":
            return "exon" if shape.kind in ("insertion", "duplication", "delins") else None
        if etype == "mutation":
            return "exon"
        return None  # exon skipping: a splice event, not a protein change
    if kind == "itd":
        return "class" if shape.kind in ("insertion", "duplication") else None
    if kind in ("gene", "wildtype", "absence"):
        return "gene"
    return None


def best_level(levels: Sequence[MatchLevel]) -> MatchLevel:
    return min(levels, key=LEVEL_ORDER.index)
