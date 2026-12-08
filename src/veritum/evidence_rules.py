"""Rule-based evidence helpers from VERITUM's preliminary development.

Two pieces of answer post-processing:

1. Evidence type from tool type: a found call that states a
   variant's effect is known evidence (a Cancer Hotspots hotspot, a ClinVar oncogenic
   classification, a CIViC Oncogenic or Functional item that supports it, or a verified
   literature quote); MaveDB and gene burden are measured; AlphaMissense, AVI and AlphaGenome
   are predicted.
2. Driver/passenger label detection and removal (`banned_labels`, a sentence splitter and
   `remove_banned`).
   Negated statements and IntOGen's gene-level driver status are not flagged.

No LLM; plain functions of the tool log and text.
"""

from __future__ import annotations

import re
from typing import Any, Literal

from veritum.schemas.evidence import ToolCall

CURATED_TOOLS = ("hotspot_lookup", "clinvar_lookup", "civic_lookup")
MEASURED_TOOLS = ("mavedb_lookup", "gene_burden")
PREDICTED_TOOLS = ("alphamissense_score", "avi_score", "alphagenome_score")
SOURCE_NAMES = {
    "hotspot_lookup": "Cancer Hotspots",
    "clinvar_lookup": "ClinVar",
    "civic_lookup": "CIViC",
    "verify_citation": "verified literature",
}

EvidenceType = Literal["known", "measured", "predicted"]


# --------------------------------------------------------------------------- evidence type


def variant_key(inputs: dict[str, Any]) -> tuple[str, int] | None:
    """(chrom, pos) of the variant a call was made for, if its inputs name one."""
    v = inputs.get("variant")
    if isinstance(v, dict) and v.get("chrom") and v.get("pos"):
        return str(v["chrom"]), int(v["pos"])
    return None


def known_evidence(call: ToolCall) -> bool:
    """A found call that states a variant's effect: a hotspot, a ClinVar oncogenic
    classification, a CIViC Oncogenic or Functional item that supports it."""
    out = call.outputs
    if out.get("status") != "found":
        return False
    if call.tool == "hotspot_lookup":
        return True
    if call.tool == "clinvar_lookup":
        for r in out.get("records") or []:
            onc = r.get("oncogenicity") or {}
            if "oncogenic" in str(onc.get("classification", "")).lower():
                return True
        return False
    if call.tool == "civic_lookup":
        return any(
            i.get("evidence_type") in ("Oncogenic", "Functional")
            and i.get("evidence_direction") == "Supports"
            for i in out.get("items") or []
        )
    return False


def verified_quote(call: ToolCall) -> bool:
    """A verify_citation call whose quote was found in the record."""
    return call.tool == "verify_citation" and call.outputs.get("verification") == "verified"


def for_variant(call: ToolCall, inp: dict[str, Any]) -> bool:
    """The call is about this input variant (by position, or gene and protein change for a
    hotspot); a call that names no variant is not ruled out."""
    key = variant_key(call.inputs)
    if key is not None:
        positions = {int(inp["pos"]), int((inp.get("vcf") or {}).get("pos") or inp["pos"])}
        return key[0] == str(inp["chrom"]) and key[1] in positions
    gene, change = call.inputs.get("gene"), call.inputs.get("protein_change")
    if gene and change:
        return (gene, str(change).removeprefix("p.")) == (
            inp.get("gene"),
            str(inp.get("protein_change") or "").removeprefix("p."),
        )
    return True


def evidence_type(call: ToolCall) -> EvidenceType | None:
    """known / measured / predicted from the call's tool type (found calls only), else None.

    Known needs the call to state the variant's effect (`known_evidence`) or a verified quote;
    a curated lookup that is found but states no effect (e.g. a ClinVar VUS) is not known."""
    if known_evidence(call) or verified_quote(call):
        return "known"
    if call.outputs.get("status") != "found":
        return None
    if call.tool in MEASURED_TOOLS:
        return "measured"
    if call.tool in PREDICTED_TOOLS:
        return "predicted"
    return None


# --------------------------------------------------------------------------- banned labels

NEGATION = re.compile(r"\b(?:no|not|never|nor|without)\b[^.;:|]*$", re.I)
BANNED = re.compile(
    r"\bpassengers?\b|\bnon-?drivers?\b(?!\s+genes?)|"
    r"\b(?:likely|putative|probable|possible|candidate|known|a|the)\s+driver\s+"
    r"(?:mutation|variant|alteration|event|SNV|indel)s?\b|"
    r"\bdriver\s+(?:mutation|variant|alteration|event|SNV|indel)s?\b|"
    r"\b(?:is|as|are)\s+(?:a\s+)?(?:likely\s+)?drivers?\b(?!\s+gene)",
    re.I,
)
# Gene-level wording: IntOGen's gene-level driver status may be quoted ("IntOGen lists NUTM1
# as a driver in ovary tumors", "the gene is a driver in BRCA", "detected as a driver in LUAD
# cohorts"). A "<is|as|are> a driver" match is gene-level when its sentence names IntOGen or a
# gene before it with no variant word in between, or when it goes on "in <type> cohorts".
_GENE_SUBJECT = re.compile(
    r"\b(?:IntOGen|genes?)\b(?![^.;\n]*\b(?:variants?|mutations?|"
    r"alterations?|calls?|SNVs?|indels?)\b)[^.;\n]*$",
    re.I,
)
_COHORT_TAIL = re.compile(
    r"^\s+in\s+(?:the\s+)?[\w-]+(?:\s+[\w-]+)?\s+(?:cohorts?|cancer\s+cohorts?)\b", re.I
)
_IS_A_DRIVER = re.compile(r"^(?:is|as|are)\s", re.I)


def gene_level(text: str, match: re.Match[str]) -> bool:
    """True when a banned-label match is IntOGen's gene-level driver status, not a label on a
    variant (see _GENE_SUBJECT)."""
    if not _IS_A_DRIVER.match(match.group(0)):
        return False
    start = max(text.rfind(".", 0, match.start()), text.rfind("\n", 0, match.start())) + 1
    return bool(
        _GENE_SUBJECT.search(text[start : match.start()])
        or _COHORT_TAIL.match(text[match.end() : match.end() + 80])
    )


def banned_labels(text: str) -> list[str]:
    """Driver/passenger labels on variants: negated statements and gene-level IntOGen wording
    are not flagged."""
    return [
        m.group(0)
        for m in BANNED.finditer(text)
        if not NEGATION.search(text[max(0, m.start() - 60) : m.start()]) and not gene_level(text, m)
    ]


# --------------------------------------------------------------------------- sentences

_ONLY_CITES = re.compile(r"^(?:\[?tc-[A-Za-z0-9-]+\]?[\s,;.]*)+$")
_LIST_ITEM = re.compile(r"^(?:[-*]|\d+[.)])\s+")


def _pieces(line: str) -> list[str]:
    """The sentence pieces of one prose line (none for headings and table separator rows)."""
    line = line.strip()
    if not line or line.startswith("#") or set(line) <= set("|-: "):
        return []
    line = _LIST_ITEM.sub("", line)
    return [p.strip() for p in re.split(r"(?<=[.!?])\s+(?=[A-Z*(\[])", line) if p.strip()]


def _add(out: list[str], piece: str) -> bool:
    """Append a piece; a citation-only piece joins the sentence before. True if appended."""
    if _ONLY_CITES.match(piece) and out:
        out[-1] = f"{out[-1]} {piece}"
        return False
    out.append(piece)
    return True


def sentences(prose: str) -> list[str]:
    """Sentences and list items of the prose (headings and table separator rows left out). A
    citation written after the full stop ("... events. [tc-...]") stays with its sentence."""
    out: list[str] = []
    for line in prose.splitlines():
        for piece in _pieces(line):
            _add(out, piece)
    return out


def strip_labelled(text: str) -> tuple[str, list[str]]:
    """Text without its sentences that carry a driver/passenger label; the dropped ones."""
    dropped = [s for s in sentences(text) if banned_labels(s)]
    for s in dropped:
        text = text.replace(s, "")
    text = re.sub(r"\n\s*[-*]\s*\n", "\n", text)
    text = re.sub(r"[ \t]{2,}", " ", text)
    return text.strip(), dropped
