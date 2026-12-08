"""Rule checks on summary sentences: code, run before the verifier.

Each check returns `RuleFailure`s with a message the revision round passes back to the
summarizer. A sentence that cites an ID outside its report (or cites nothing) fails fatally: it is
dropped and never sent on. Every other failure goes to the one revision round.

Per sentence (`check_sentence`):
- ids:          every cited ID is a line of this report (fatal);
- form:         one sentence of 1-600 characters;
- numbers:      every number appears in its cited lines at the precision shown (number gate);
- predicted:    all cited lines predicted -> the sentence says "predict...";
- match_level:  all cited lines matched at codon/exon/class/gene level -> the sentence names the
                level or the matched variant ("NRAS Q61", not "NRAS Q61K");
- cancer_type:  all cited lines from another cancer type -> the sentence names it or says "other
                cancer";
- germline:     a sentence citing only germline lines has no oncogenic/driver/somatic wording;
- resistance:   a drug with a same-cancer resistance or not_indicated line is not presented as
                beneficial unless the sentence also cites such a line for it;
- not_covered:  no "benign", "no evidence", "rules out" and the like (a source that had nothing
                to say was not assessed); "benign"/"tolerated"/"neutral" pass only when a cited
                line says so;
- label:        no driver/passenger label (`evidence_rules.banned_labels`).

Per summary (`check_summary`):
- resistance_cited: when same-cancer resistance or not_indicated lines exist, at least one
                    sentence cites one of them;
- conflict_stated:  each conflict of the report is stated by a sentence of kind "conflict" that
                    cites lines from both of its sides.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Literal

from veritum.evidence_rules import banned_labels, sentences
from veritum.schemas.report import EvidenceLine
from veritum.summary.context import (
    ReportContext,
    cancer_type_terms,
    drugs_named,
    line_drugs,
)
from veritum.summary.numbers import untraced_numbers

RULES_VERSION = "s5-rules/1"
Kind = Literal["finding", "conflict", "uncertainty"]
MAX_CHARS = 600


@dataclass
class Draft:
    """A summary sentence before release (the LLM's text and cites, code's ID)."""

    sentence_id: str
    text: str
    cites: list[str]
    kind: Kind

    def __post_init__(self) -> None:
        self.cites = list(dict.fromkeys(str(c).strip() for c in self.cites if str(c).strip()))


@dataclass(frozen=True)
class RuleFailure:
    rule: str
    message: str
    sentence_id: str | None = None  # None: a summary-level failure
    fatal: bool = False


@dataclass
class SentenceCheck:
    sentence_id: str
    failures: list[RuleFailure] = field(default_factory=list)

    @property
    def fatal(self) -> bool:
        return any(f.fatal for f in self.failures)

    @property
    def passed(self) -> bool:
        return not self.failures


# ---------------------------------------------------------------------- patterns

_PREDICT = re.compile(r"\bpredict", re.I)
_LEVEL_WORDS: dict[str, re.Pattern[str]] = {
    "codon": re.compile(r"\b(?:codons?|residues?|positions?|amino[- ]acid \d+)\b", re.I),
    "exon": re.compile(r"\bexons?\b", re.I),
    "class": re.compile(
        r"\b(?:class|classes|mutation types?|types? of (?:mutation|change|alteration|variant)s?|"
        r"any [\w-]+ (?:mutations?|alterations?|variants?))\b",
        re.I,
    ),
    "gene": re.compile(
        r"(?:\bgene[- ]level\b|\bgene-wide\b|\bat the level of the gene\b|"
        r"\bany [\w-]+ (?:mutations?|alterations?)\b|\bwild[- ]type\b|\w-mutant\b|"
        r"\bmutant [\w-]+\b|\balterations?\b)",
        re.I,
    ),
}
_CIVIC_NAME = re.compile(r"^CIViC EID\d+ \(([^;()]+);")
_QUOTED = re.compile(r"'([^']{2,60})'")
_CIVIC_DISEASE = re.compile(r"\bSupports? [^;]*? in ([^;]+);")
_CONDITIONS = re.compile(r"conditions: ([^;]+?);")
_OTHER_CANCER = re.compile(
    r"\b(?:other|another|different|unrelated|non-[\w]+)\s+(?:[\w-]+\s+){0,2}"
    r"(?:cancers?|tumou?rs?|tumou?r types?|cancer types?|diseases?|histolog\w*|indications?|"
    r"settings?|malignanc\w*|types?)\b",
    re.I,
)
_DISEASE_STOP = frozenset(
    "cancer cancers carcinoma carcinomas tumor tumors tumour tumours neoplasm neoplasms malignant "
    "disease diseases cell cells small non solid primary syndrome type adenocarcinoma and the "
    "with more provided other advanced metastatic".split()
)
_ONCOGENIC_WORDS = re.compile(
    r"\b(?:oncogenic\w*|drivers?|activating|gain[- ]of[- ]function|transforming|tumorigenic|"
    r"somatic)\b",
    re.I,
)
_NEGATED_BENEFIT = re.compile(
    r"\b(?:not|no|non|never|lack of|without)[\s-]+(?:\w+\s+){0,2}"
    r"(?:indicated|respon\w*|sensitiv\w*|benefit\w*|effective|eligib\w*)",
    re.I,
)
_BENEFIT = re.compile(
    r"\b(?:sensitiv\w*|respon\w*|benefit\w*|effective|efficacy|eligib\w*|candidates?|"
    r"options?|actionable|indicated|could be treated|may be treated)\b",
    re.I,
)
_NOT_COVERED_BANNED = re.compile(
    r"\bno evidence\b|\bnot (?:pathogenic|oncogenic|damaging|deleterious|harmful)\b|"
    r"\brules? out\b|\bruled out\b|\babsence of (?:evidence|support|pathogenicity)\b|"
    r"\bunlikely to be (?:pathogenic|oncogenic|damaging|deleterious)\b|\bharmless\b",
    re.I,
)
_LINE_GATED = re.compile(r"\b(benign|tolerated|neutral)\b", re.I)


# ---------------------------------------------------------------------- helpers


def _protein_tail(name: str, gene: str | None) -> str:
    name = " ".join(name.split())
    if gene and name.upper().startswith(gene.upper() + " "):
        return name[len(gene) + 1 :]
    return name


def _phrase_pattern(phrase: str) -> re.Pattern[str]:
    """A phrase as a pattern: spaces and hyphens interchangeable; not followed by a letter, digit
    or '*' (so "Q61" does not match inside "Q61K")."""
    parts = [re.escape(p) for p in re.split(r"[\s-]+", phrase.strip()) if p]
    return re.compile(r"(?<![\w*])" + r"[\s-]*".join(parts) + r"(?![A-Za-z0-9*])", re.I)


def matched_names(line: EvidenceLine, gene: str | None) -> list[str]:
    """The variant names a non-exact line was matched under: the CIViC variant name ("NRAS
    Q61" and its tail "Q61") and quoted label phrases of FDA lines ("RAS wild-type")."""
    out: list[str] = []
    m = _CIVIC_NAME.match(line.text)
    if m:
        name = m.group(1).strip()
        out.append(name)
        tail = _protein_tail(name, gene)
        if tail != name:
            out.append(tail)
    if line.source.startswith("FDA"):
        out.extend(q.strip() for q in _QUOTED.findall(line.text) if not q.startswith("Label"))
    return [n for n in out if n]


def disease_words(line: EvidenceLine, own_terms: Sequence[str]) -> set[str]:
    """Disease words of a line: CIViC disease and ClinVar condition words, plus cancer-type terms
    (configs/cancer_type_names.yaml) found in its text, less the tumor's own terms."""
    names: list[str] = []
    names.extend(_CIVIC_DISEASE.findall(line.text))
    for conditions in _CONDITIONS.findall(line.text):
        names.extend(re.split(r",\s*|\s+and\s+", conditions))
    words: set[str] = set()
    for name in names:
        for w in re.findall(r"[A-Za-z][A-Za-z-]+", name):
            lw = w.lower()
            if len(lw) >= 4 and lw not in _DISEASE_STOP:
                words.add(lw)
    text = line.text.lower()
    for terms in cancer_type_terms().values():
        for term in terms:
            if len(term) >= 4 and term.lower() in text:
                words.add(term.lower())
    own = " ".join(own_terms).lower()
    return {w for w in words if w not in own and not any(w in t.lower() for t in own_terms)}


def _names_other_cancer(text: str, own_terms: Sequence[str]) -> bool:
    """The sentence names some cancer type other than the tumor's (a term of
    configs/cancer_type_names.yaml, e.g. "ovarian", "melanoma"); the verifier checks it is the
    right one."""
    low = text.lower()
    own = [t.lower() for t in own_terms]
    for terms in cancer_type_terms().values():
        for term in terms:
            t = term.lower()
            if len(t) >= 4 and t not in own and not any(t in o or o in t for o in own):
                if re.search(rf"\b{re.escape(t)}", low):
                    return True
    return False


# ---------------------------------------------------------------------- checks


def check_sentence(draft: Draft, ctx: ReportContext) -> SentenceCheck:
    """All per-sentence rule checks."""
    sid = draft.sentence_id
    out = SentenceCheck(sid)

    def fail(rule: str, message: str, fatal: bool = False) -> None:
        out.failures.append(RuleFailure(rule, message, sid, fatal))

    if not draft.cites:
        fail("ids", "The sentence cites no line.", fatal=True)
        return out
    unknown = [c for c in draft.cites if c not in ctx.lines]
    if unknown:
        fail("ids", f"Cites IDs that are not lines of this report: {', '.join(unknown)}.", True)
        return out
    text = draft.text.strip()
    lines = [ctx.lines[c] for c in draft.cites]

    if not text or len(text) > MAX_CHARS:
        fail("form", f"A sentence has 1-{MAX_CHARS} characters (this one has {len(text)}).")
    elif len(sentences(text)) > 1:
        fail("form", "Write exactly one sentence per item.")

    untraced = untraced_numbers(text, lines)
    if untraced:
        fail(
            "numbers",
            f"Numbers not in the cited lines at the precision shown: {', '.join(untraced)}.",
        )

    if all(line.section == "predicted" for line in lines) and not _PREDICT.search(text):
        fail("predicted", "All cited lines are predictions: the sentence must say 'predicted'.")

    levels = {line.match_level for line in lines}
    if levels and None not in levels and "exact" not in levels:
        names = [n for line in lines for n in matched_names(line, ctx.query.gene)]
        named = any(_phrase_pattern(n).search(text) for n in names)
        missing = [
            lvl for lvl in sorted(x for x in levels if x) if not _LEVEL_WORDS[lvl].search(text)
        ]
        if missing and not named:
            shown = ", ".join(dict.fromkeys(names)) or "the matched variant"
            fail(
                "match_level",
                f"The cited lines match at {'/'.join(sorted(x for x in levels if x))} level, "
                f"not this exact change: state the evidence at that level (e.g. {shown}), never "
                "as evidence for this exact change.",
            )

    if all(line.cancer_type_match == "other" for line in lines):
        own = cancer_type_terms().get(ctx.query.cancer_type, [])
        words = set().union(*(disease_words(line, own) for line in lines))
        low = text.lower()
        codes = {
            code
            for line in lines
            for code in re.findall(r"\b[A-Z][A-Z0-9]{1,9}\b", line.text)
            if code in cancer_type_terms() and code != ctx.query.cancer_type
        }
        if (
            not _OTHER_CANCER.search(text)
            and not any(re.search(rf"\b{re.escape(w)}", low) for w in words)
            and not any(re.search(rf"\b{c}\b", text) for c in codes)
            and not _names_other_cancer(text, own)
        ):
            fail(
                "cancer_type",
                "All cited lines are about another cancer type: the sentence must name it or say "
                "'in another cancer type'.",
            )

    if all(line.section == "germline" for line in lines):
        hit = _ONCOGENIC_WORDS.search(text)
        if hit:
            fail(
                "germline",
                f"Germline lines are not somatic oncogenicity evidence: remove {hit.group(0)!r}.",
            )

    _check_resistance(draft, ctx, lines, fail)

    banned = _NOT_COVERED_BANNED.search(text)
    if banned:
        fail(
            "not_covered",
            f"{banned.group(0)!r}: a source with nothing to say was not assessed; never write "
            "'benign', 'no evidence' or similar.",
        )
    cited_text = " ".join(line.text for line in lines).lower()
    for m in _LINE_GATED.finditer(text):
        if m.group(1).lower() not in cited_text:
            fail(
                "not_covered",
                f"{m.group(0)!r} is not said by any cited line; 'not covered' or 'not found' is "
                "never 'benign'.",
            )
            break

    labels = banned_labels(text)
    if labels:
        fail("label", f"Driver/passenger label {', '.join(labels)}: never label the variant.")
    return out


def _check_resistance(
    draft: Draft,
    ctx: ReportContext,
    lines: list[EvidenceLine],
    fail: Callable[[str, str], None],
) -> None:
    resist = ctx.resistance_lines()
    if not resist:
        return
    by_drug: dict[str, set[str]] = {}
    for line in resist:
        for drug in line_drugs(line):
            by_drug.setdefault(drug, set()).add(line.line_id)
    benefit: set[str] = set()
    for line in lines:
        if line.direction == "sensitivity":
            benefit |= line_drugs(line)
    text = _NEGATED_BENEFIT.sub(" ", draft.text)
    if _BENEFIT.search(text):
        benefit |= drugs_named(draft.text, ctx.therapy_drugs() | set(by_drug))
    cited = set(draft.cites)
    for drug in sorted(benefit & set(by_drug)):
        if not cited & by_drug[drug]:
            ids = ", ".join(sorted(by_drug[drug]))
            fail(
                "resistance",
                f"{drug} has a same-cancer resistance or not-indicated line ({ids}): a sentence "
                "that suggests benefit from it must also cite that line (kind 'conflict').",
            )


def check_summary(drafts: Sequence[Draft], ctx: ReportContext) -> list[RuleFailure]:
    """Summary-level checks (rule 7 coverage, rule 6 conflicts)."""
    out: list[RuleFailure] = []
    resist = {line.line_id for line in ctx.resistance_lines()}
    cited = {c for d in drafts for c in d.cites}
    if resist and not cited & resist:
        out.append(
            RuleFailure(
                "resistance_cited",
                "The report has same-cancer resistance or not-indicated therapy lines "
                f"({', '.join(sorted(resist))}); the summary must mention at least one of them.",
            )
        )
    for k, conflict in enumerate(ctx.conflicts, start=1):
        ids = set(conflict.line_ids)
        if not any(d.kind == "conflict" and len(set(d.cites) & ids) >= 2 for d in drafts):
            out.append(
                RuleFailure(
                    "conflict_stated",
                    f"Conflict {k} ({conflict.kind}: {', '.join(conflict.line_ids)}) must be "
                    "stated with both sides in a sentence of kind 'conflict' citing both sides.",
                )
            )
    return out
