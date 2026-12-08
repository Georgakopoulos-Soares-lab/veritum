"""Pure text helpers for the literature tools: sentence spans, term matching, quote checks.

No LLM and no fuzzy matching: a passage is a sentence that contains a term (case-insensitive,
on word boundaries); a quote is verified only if its normalized text occurs in the normalized
source text. Normalization: Unicode NFKC, dashes and quotes folded to ASCII, soft hyphens and
zero-width characters removed, words hyphenated across a line break re-joined, whitespace
collapsed, case folded. Nothing else, so a single changed word is never accepted.
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import Literal

from veritum.tools.variants import THREE_TO_ONE, normalise_protein_change

ONE_TO_THREE = {one: three for three, one in THREE_TO_ONE.items()}

_DASHES = dict.fromkeys(map(ord, "‐‑‒–—―−﹘﹣－"), "-")
_QUOTES = {
    **dict.fromkeys(map(ord, "‘’‚‛′"), "'"),
    **dict.fromkeys(map(ord, "“”„‟″"), '"'),
}
_INVISIBLE = dict.fromkeys(map(ord, "­​‌‍⁠﻿"), None)
_LINE_HYPHEN = re.compile(r"(\w)-[ \t]*\n[ \t]*(\w)")
_SPACE = re.compile(r"\s+")


def normalise(text: str) -> str:
    """Text as compared by `verify_citation` (see the module docstring)."""
    text = unicodedata.normalize("NFKC", text)
    text = text.translate(_INVISIBLE).translate(_DASHES).translate(_QUOTES)
    text = _LINE_HYPHEN.sub(r"\1\2", text)
    return _SPACE.sub(" ", text).strip().casefold()


def quote_in(quote: str, text: str) -> bool:
    q = normalise(quote)
    return bool(q) and q in normalise(text)


# --------------------------------------------------------------------------- sentences

# Words after which a full stop does not end a sentence.
_ABBREVIATIONS = {
    "al",
    "e.g",
    "i.e",
    "fig",
    "figs",
    "ref",
    "refs",
    "vs",
    "approx",
    "ca",
    "cf",
    "dr",
    "no",
    "nos",
    "suppl",
    "eq",
    "sp",
    "spp",
    "etc",
    "p",
    "pp",
    "vol",
}
_BOUNDARY = re.compile(r"[.!?](?:[\"')\]]*)\s+(?=[\"'(\[]?[A-Z0-9])|\n\s*\n")


@dataclass(frozen=True)
class Span:
    start: int
    end: int
    text: str


def sentences(text: str) -> list[Span]:
    """Sentence spans of `text` (offsets into `text`, surrounding whitespace excluded)."""
    spans: list[Span] = []
    start = 0
    for m in _BOUNDARY.finditer(text):
        before = text[start : m.start() + 1]
        word = re.search(r"([A-Za-z.]+)\.$", before.rstrip("\"')]"))
        if word and word.group(1).lower().rstrip(".") in _ABBREVIATIONS:
            continue
        if re.search(r"\b[A-Z]\.$", before):  # initials, e.g. "J. Smith"
            continue
        end = m.start() + len(m.group(0).rstrip())
        spans.append(_trim(text, start, end))
        start = m.end()
    if start < len(text):
        spans.append(_trim(text, start, len(text)))
    return [s for s in spans if s.text]


def _trim(text: str, start: int, end: int) -> Span:
    piece = text[start:end]
    lead = len(piece) - len(piece.lstrip())
    trail = len(piece) - len(piece.rstrip())
    s, e = start + lead, end - trail
    return Span(s, e, text[s:e])


# --------------------------------------------------------------------------- terms


TermKind = Literal["exact", "same_position"]
_SUBST = re.compile(r"^([A-Z])(\d+)([A-Z*])$")
_FS = re.compile(r"^([A-Z])(\d+)([A-Z])?fs(?:\*|X)?(\d+|\?)?$")
_INFRAME = re.compile(r"^([A-Z])(\d+)(?:_([A-Z])(\d+))?(delins|del|dup|ins)([A-Z*]*)$")
_CHANGE_LIKE = re.compile(r"^(p\.)?[A-Z][a-z]{0,2}\d+(_[A-Z][a-z]{0,2}\d+)?[A-Za-z*]{1,}\S*$")


def _three(one: str) -> str:
    return "".join("Ter" if a == "*" else ONE_TO_THREE.get(a, a) for a in one)


def _with_p(terms: list[tuple[str, TermKind]]) -> list[tuple[str, TermKind]]:
    out: list[tuple[str, TermKind]] = []
    for term, kind in terms:
        out += [(term, kind), (f"p.{term}", kind)]
    return out


def change_terms(change: str) -> list[tuple[str, TermKind]]:
    """Spellings of a protein change and how they match it: `exact` forms name the full
    change, `same_position` forms are shortened (a frameshift without its new residue or stop
    distance names only its position). One-letter and three-letter codes, with and without
    "p.":

    - substitution V600E: V600E, Val600Glu;
    - stop Q245*: Q245*, Q245X, Gln245Ter, Gln245*;
    - frameshift D53Tfs*11: exact D53Tfs*11, D53TfsX11, Asp53Thrfs*11, Asp53ThrfsTer11; same
      position D53Tfs, D53fs*11, D53fs, Asp53Thrfs, Asp53fs;
    - in-frame deletion, insertion, duplication, deletion-insertion (E746_A750del,
      Glu746_Ala750del; A767_V769insASV, Ala767_Val769insAlaSerVal).

    Anything else is returned as given (exact)."""
    norm = normalise_protein_change(change) or change
    out: list[tuple[str, TermKind]] = []
    m = _SUBST.fullmatch(norm)
    if m and m.group(1) in ONE_TO_THREE:
        ref, pos, alt = m.groups()
        if alt == "*":
            ones = [f"{ref}{pos}*", f"{ref}{pos}X"]
            threes = [f"{_three(ref)}{pos}Ter", f"{_three(ref)}{pos}*"]
            return _with_p([(t, "exact") for t in [*ones, *threes]])
        if alt in ONE_TO_THREE:
            pairs: list[tuple[str, TermKind]] = [
                (f"{ref}{pos}{alt}", "exact"),
                (f"{_three(ref)}{pos}{_three(alt)}", "exact"),
            ]
            return _with_p(pairs)
    m = _FS.fullmatch(norm)
    if m:
        ref, pos, new, stop = m.groups()
        r3, n3 = _three(ref), _three(new or "")
        full = bool(new and stop)
        out = []
        if new and stop:
            out += [(f"{ref}{pos}{new}fs*{stop}", "exact"), (f"{ref}{pos}{new}fsX{stop}", "exact")]
            out += [(f"{r3}{pos}{n3}fs*{stop}", "exact"), (f"{r3}{pos}{n3}fsTer{stop}", "exact")]
        if new:
            kind: TermKind = "same_position" if full else "exact"
            out += [(f"{ref}{pos}{new}fs", kind), (f"{r3}{pos}{n3}fs", kind)]
        if stop:
            kind = "same_position" if new else "exact"
            out += [(f"{ref}{pos}fs*{stop}", kind)]
        kind = "exact" if not (new or stop) else "same_position"
        out += [(f"{ref}{pos}fs", kind), (f"{r3}{pos}fs", kind)]
        return _with_p(out)
    m = _INFRAME.fullmatch(norm)
    if m:
        r1, p1, r2, p2, op, ins = m.groups()
        span1 = f"{r1}{p1}" + (f"_{r2}{p2}" if r2 else "")
        span3 = f"{_three(r1)}{p1}" + (f"_{_three(r2)}{p2}" if r2 else "")
        return _with_p([(f"{span1}{op}{ins}", "exact"), (f"{span3}{op}{_three(ins)}", "exact")])
    return [(change, "exact")]


def protein_aliases(change: str) -> list[str]:
    """Every spelling of a protein change (`change_terms`), e.g. `V600E` -> V600E, p.V600E,
    Val600Glu, p.Val600Glu."""
    return list(dict.fromkeys(t for t, _ in change_terms(change)))


def cdna_forms(cdna: str) -> list[str]:
    """Spellings of a c. change: as given, without the deleted or duplicated bases, and a
    deletion with its length ("c.2239_2247delTTAAGAGAA" -> also c.2239_2247del, c.2239_2247del9;
    "c.1882dupT" -> also c.1882dup; "c.a_bdelXinsY" -> also c.a_bdelinsY)."""
    c = cdna if cdna.startswith("c.") else f"c.{cdna}"
    out = [c]
    m = re.fullmatch(r"(c\.(\d+)(?:_(\d+))?)(del|dup)([ACGT]*)", c)
    if m:
        base, a, b, op, _ = m.groups()
        out.append(f"{base}{op}")
        n = int(b or a) - int(a) + 1
        if op == "del" and n > 1:
            out.append(f"{base}del{n}")
    m = re.fullmatch(r"(c\.\d+_\d+)del[ACGT]+ins([ACGT]+)", c)
    if m:
        out.append(f"{m.group(1)}delins{m.group(2)}")
    return list(dict.fromkeys(out))


def is_change(term: str) -> bool:
    """A term that reads as a protein change (gets the other spellings)."""
    return bool(_CHANGE_LIKE.fullmatch(term)) and (normalise_protein_change(term) or "") != ""


def term_kinds(terms: Iterable[str]) -> dict[str, TermKind]:
    """Every spelling of the terms, with its kind (`exact` wins when a spelling is both): a
    protein change gets `change_terms`, a c. change `cdna_forms` (all exact)."""
    out: dict[str, TermKind] = {}
    for term in terms:
        forms: list[tuple[str, TermKind]] = (
            change_terms(term)
            if is_change(term)
            else [(c, "exact") for c in cdna_forms(term)]
            if term.startswith("c.")
            else [(term, "exact")]
        )
        for t, kind in forms:
            if t and (t not in out or kind == "exact"):
                out[t] = kind
    return out


def expand_terms(terms: Iterable[str]) -> list[str]:
    """Terms plus the other spellings of any protein change among them."""
    return list(term_kinds(terms))


def match_kind(hits: Iterable[str], kinds: dict[str, TermKind]) -> TermKind | None:
    """`exact` when a hit term names the full change, `same_position` when only shortened
    forms hit, None without hits."""
    found = [kinds.get(h, "exact") for h in hits]
    if not found:
        return None
    return "exact" if "exact" in found else "same_position"


_STOP = {"and", "or", "not", "the", "of", "in", "with", "for", "a", "an", "to", "on"}


def query_terms(query: str) -> list[str]:
    """Matchable terms of a search query: quoted phrases and words (field tags, Boolean
    operators and short stop words dropped)."""
    phrases = re.findall(r'"([^"]+)"', query)
    rest = re.sub(r'"[^"]+"', " ", query)
    rest = re.sub(r"\[[^\]]*\]|\b[A-Z_]+:", " ", rest)
    words = [w for w in re.findall(r"[\w.*>+-]+", rest) if len(w) > 1]
    words = [w for w in words if w.lower() not in _STOP and not w.isdigit()]
    return expand_terms([*phrases, *words])


def _pattern(term: str) -> re.Pattern[str]:
    return re.compile(rf"(?<![\w]){re.escape(term)}(?![\w])", re.IGNORECASE)


@dataclass(frozen=True)
class Passage:
    field: str
    start: int
    end: int
    sentence: str
    terms: tuple[str, ...]


def find_passages(fields: Sequence[tuple[str, str]], terms: Sequence[str]) -> list[Passage]:
    """Sentences of the (field, text) pairs that mention any term, in document order."""
    patterns = [(t, _pattern(t)) for t in terms if t.strip()]
    found: list[Passage] = []
    for name, text in fields:
        for span in sentences(text or ""):
            hits = tuple(t for t, p in patterns if p.search(span.text))
            if hits:
                found.append(Passage(name, span.start, span.end, span.text, hits))
    return found


def best_passage(fields: Sequence[tuple[str, str]], terms: Sequence[str]) -> Passage | None:
    """The first sentence mentioning the most distinct terms (None if none matches)."""
    passages = find_passages(fields, terms)
    if not passages:
        return None
    most = max(len(p.terms) for p in passages)
    return next(p for p in passages if len(p.terms) == most)
