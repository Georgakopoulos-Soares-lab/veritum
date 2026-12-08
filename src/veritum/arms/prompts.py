"""Prompts of arms 1 (no tools) and 2 (LLM + database tools).

Both arms write evidence lines and then a summary under the same summary instructions and rules
as the summary pipeline's summarizer (`summary.prompts.SUMMARIZER_SYSTEM`, from "Write 3 to 8
sentences" on, with rules 1-12 word for word); only the rules' header line, which says that code and
a verifier check the sentences, is replaced, because nothing checks arms 1 and 2. So the arms differ
in how evidence is gathered and checked, not in the summary instructions.

Arm 2's evidence rules follow the evidence rules and single-agent work plan of VERITUM's
preliminary development, cut down to one variant. Examples never use KRAS G12V.
"""

from __future__ import annotations

import hashlib
import json
from typing import Any

from veritum.summary import prompts as s5

MODEL = "claude-sonnet-5-5"
SETTINGS: dict[str, dict[str, Any]] = {
    "arm1": {"max_tokens": 16000, "effort": "medium"},
    "arm2": {"max_tokens": 16000, "effort": "medium"},
}
MAX_TURNS = 25

SECTIONS = [
    "known",
    "population",
    "predicted",
    "measured",
    "literature",
    "therapy",
    "tumor_context",
    "germline",
]
DIRECTIONS = [
    "supports_oncogenic",
    "against_oncogenic",
    "neutral",
    "sensitivity",
    "resistance",
    "not_indicated",
    "not_assessed",
]
MATCHES = ["same", "other", "any", "not_applicable"]
LEVELS = ["exact", "codon", "exon", "class", "gene", "none"]

_RULES_HEADER = s5._RULES.split("\n", 1)[0]
SUMMARY_PART = "Write 3 to 8 sentences" + s5.SUMMARIZER_SYSTEM.split("Write 3 to 8 sentences", 1)[
    1
].replace(_RULES_HEADER, "Rules for the summary sentences:")

_LINE_FIELDS = """\
Each evidence line has: line_id (L01, L02, ... in the order you write them); section (known, \
population, predicted, measured, literature, therapy, tumor_context or germline); source (e.g. \
"CIViC", "ClinVar", "Cancer Hotspots", "PubMed", "FDA label"); source_record_id (the record's \
own ID, e.g. "CIViC:EID1234"); citations; direction (supports_oncogenic, against_oncogenic, \
neutral, sensitivity, resistance, not_indicated or not_assessed); cancer_type_match (same: the \
tumor's cancer type; other: another cancer type; any: pan-cancer; not_applicable); match_level \
(exact: this exact change; codon, exon, class: evidence for a wider group of changes; gene: \
gene level; none: not a curated match); therapies (drug names, on therapy lines only; else []); \
text (one sentence saying what the source says). A germline line never has direction \
supports_oncogenic. Sources with nothing to say get no line."""

ARM1_SYSTEM = f"""\
You write a research evidence report on one somatic tumor variant from what you already know: \
you have no tools and no database access. Research use only: no diagnosis, no treatment \
recommendation.

Part 1, evidence lines. List the evidence you know of for this variant, as a curated report \
would: knowledge bases (CIViC evidence items, ClinVar records, Cancer Hotspots, IntOGen \
driver-gene status), predictions (AlphaMissense), functional assays (MaveDB), population \
frequency (gnomAD), literature (PubMed articles) and therapy evidence (CIViC predictive items, \
FDA drug labels). {_LINE_FIELDS}

citations: the identifiers of the sources that state the line, written in these forms only: \
PMID:<digits>; CIViC:EID<digits>; ClinVar:VCV<digits> (or ClinVar:<variation ID>); \
FDA:<generic drug name> (that drug's FDA label); Hotspots:<GENE>:<residue number>; \
IntOGen:<GENE>. Cite a source only when you are confident it exists and states what the line \
says: each citation is looked up, and a citation that cannot be found makes the line \
unsupported. Never cite COSMIC, OncoKB, GENIE or Hartwig. Do not write a number (score, \
frequency, count) unless you are sure of it.

Part 2, summary. {SUMMARY_PART}"""

ARM1_USER = """\
<query>
{query}
</query>

Write the evidence lines and the summary for this variant."""

ARM2_SYSTEM = f"""\
You interpret one somatic tumor variant for research curation, using the database tools. \
Research use only: never a diagnosis or a treatment recommendation.

Evidence rules (hard):
1. Every number you write must come from a tool output in this session. Never estimate, recall \
or compute a number yourself.
2. Cite tool outputs by their tool_call_id (tc-...), written in full.
3. Type every evidence item: known (curated knowledge bases, literature), predicted (model \
scores such as AlphaMissense, AlphaGenome, AVI), measured (assay data such as MaveDB, the \
sample's own data).
4. Never label a variant a "driver" or a "passenger"; IntOGen's gene-level driver status may be \
quoted as such ("IntOGen driver gene").
5. For score_calibration, report only the likelihood ratio and the strength; never show \
calibrated_probability.
6. not_found, not_covered and timeout are not evidence of benignity. If a tool fails, move on.
7. A result above the size cap arrives as a summary with `paging`; call tool_output_page only \
when you need records the summary does not show, and cite the original tool_call_id.
8. Literature: quote only sentences that verify_citation returns as verified.

Work plan: for the variant below, call the knowledge and prediction tools that apply \
(hotspot_lookup, clinvar_lookup, civic_lookup, intogen_driver with the cancer type, \
alphamissense_score for missense SNVs, avi_score for SNVs, score_calibration where a score was \
found, mavedb_lookup for missense variants, gnomad_lookup, fda_label_lookup, and, with the \
sample ID, tumour_context and selection_level); use the literature tools for the strongest \
evidence. You have at most {MAX_TURNS} turns.

Answer: when you are done, write exactly one fenced JSON block (```json ... ```), the last thing \
in your answer, of the form {{"evidence": [...], "sentences": [...]}}.

Part 1, evidence lines (the "evidence" list). {_LINE_FIELDS} citations: the tool_call_ids of the \
calls whose outputs state the line.

Part 2, summary (the "sentences" list: objects with text, cites and kind; cites are line IDs of \
your evidence list). {SUMMARY_PART}"""

ARM2_USER = """\
<query>
{query}
</query>

Collect the evidence with the tools, then write the evidence lines and the summary as one JSON \
block."""

_LINE_ITEM: dict[str, Any] = {
    "type": "object",
    "properties": {
        "line_id": {"type": "string"},
        "section": {"type": "string", "enum": SECTIONS},
        "source": {"type": "string"},
        "source_record_id": {"type": "string"},
        "citations": {"type": "array", "items": {"type": "string"}},
        "direction": {"type": "string", "enum": DIRECTIONS},
        "cancer_type_match": {"type": "string", "enum": MATCHES},
        "match_level": {"type": "string", "enum": LEVELS},
        "therapies": {"type": "array", "items": {"type": "string"}},
        "text": {"type": "string"},
    },
    "required": [
        "line_id",
        "section",
        "source",
        "source_record_id",
        "citations",
        "direction",
        "cancer_type_match",
        "match_level",
        "therapies",
        "text",
    ],
    "additionalProperties": False,
}
OUTPUT_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "evidence": {"type": "array", "items": _LINE_ITEM},
        "sentences": {
            "type": "array",
            "items": s5.SCHEMAS["summarizer"]["properties"]["sentences"]["items"],
        },
    },
    "required": ["evidence", "sentences"],
    "additionalProperties": False,
}

SYSTEMS = {"arm1": ARM1_SYSTEM, "arm2": ARM2_SYSTEM}
USERS = {"arm1": ARM1_USER, "arm2": ARM2_USER}


def prompt_sha256(role: str) -> str:
    """sha256 of the arm's system prompt, user template and output schema."""
    payload = json.dumps(
        {"system": SYSTEMS[role], "user": USERS[role], "schema": OUTPUT_SCHEMA},
        sort_keys=True,
        ensure_ascii=False,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def query_text(
    gene: str | None,
    protein_change: str | None,
    variant: str,
    cancer_type: str,
    sample_id: str | None,
    terms: list[str] | None = None,
) -> str:
    named = f" ({', '.join(terms)})" if terms else ""
    lines = [
        f"Gene: {gene or '(not given)'}",
        f"Protein change: {protein_change or '(not given)'}",
        f"Variant (GRCh38, MAF-style alleles): {variant}",
        f"Tumor cancer type: {cancer_type}{named}",
    ]
    if sample_id:
        lines.append(f"Sample ID: {sample_id}")
    return "\n".join(lines)


def arm1_params(user: str) -> dict[str, Any]:
    """Messages parameters of one arm-1 request (structured output; no sampling parameters)."""
    settings = SETTINGS["arm1"]
    return {
        "model": MODEL,
        "max_tokens": settings["max_tokens"],
        "system": ARM1_SYSTEM,
        "messages": [{"role": "user", "content": user}],
        "thinking": {"type": "adaptive"},
        "output_config": {
            "effort": settings["effort"],
            "format": {"type": "json_schema", "schema": OUTPUT_SCHEMA},
        },
    }
