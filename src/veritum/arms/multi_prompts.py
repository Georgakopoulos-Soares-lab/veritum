"""Prompts of arm 6 (multi-agent): five specialist agents and one writer.

Adapted from the multi-agent design of VERITUM's preliminary development to arm 2:
- every specialist gets arm 2's evidence rules (`prompts.ARM2_SYSTEM`, rules 1-8, word for word)
  and arm 2's line format (`prompts._LINE_FIELDS`), its own tool subset and its
  own sections, and is told to report every record its tools return, not a selection;
- the writer gets the summary pipeline's summary instructions and rules 1-14 exactly as arms 1 and 2
  have them (`prompts.SUMMARY_PART`: only the rules' header line replaced) and its output schema.

This module never changes `prompts.py`, so the prompt hashes of arms 1 and 2 stay as frozen.
Examples never use KRAS G12V.
"""

from __future__ import annotations

import hashlib
import json
from typing import Any, Literal

from veritum.arms import prompts as P
from veritum.summary import prompts as s5

Role = Literal["knowledge", "literature", "predictions", "therapy", "tumor_context"]
ROLES: tuple[Role, ...] = ("knowledge", "literature", "predictions", "therapy", "tumor_context")
SUFFIX: dict[str, str] = {
    "knowledge": "kn",
    "literature": "li",
    "predictions": "pr",
    "therapy": "th",
    "tumor_context": "tc",
    "writer": "wr",
}
MODEL = P.MODEL  # every agent: Claude Sonnet 5.5
EFFORT = "medium"
MAX_TOKENS = 16000
MAX_TURNS = 25  # per agent
PAGE_TOOL = "tool_output_page"

# Each specialist's tools (same tool server as arm 2), plus tool_output_page.
ROLE_TOOLS: dict[str, tuple[str, ...]] = {
    "knowledge": ("hotspot_lookup", "clinvar_lookup", "civic_lookup", "intogen_driver"),
    "literature": (
        "litvar_lookup",
        "pubmed_search",
        "pubmed_fetch",
        "europepmc_search",
        "europepmc_fulltext",
        "preprint_search",
        "extract_passages",
        "verify_citation",
    ),
    "predictions": (
        "alphamissense_score",
        "avi_score",
        "alphagenome_score",
        "score_calibration",
        "mavedb_lookup",
        "gnomad_lookup",
    ),
    "therapy": ("civic_lookup", "fda_label_lookup"),
    "tumor_context": ("tumour_context", "selection_level"),
}
ROLE_SECTIONS: dict[str, tuple[str, ...]] = {
    "knowledge": ("known", "germline"),
    "literature": ("literature",),
    "predictions": ("predicted", "measured", "population"),
    "therapy": ("therapy",),
    "tumor_context": ("tumor_context",),
}
TITLES = {
    "knowledge": "knowledge-base",
    "literature": "literature",
    "predictions": "predictions-and-measurements",
    "therapy": "therapy",
    "tumor_context": "tumor-context",
}


def tools_of(role: str) -> tuple[str, ...]:
    """A specialist's tools: its tool subset plus tool_output_page."""
    return (*ROLE_TOOLS[role], PAGE_TOOL)


# Arm 2's evidence rules 1-8, word for word.
EVIDENCE_RULES = (
    "Evidence rules (hard):"
    + P.ARM2_SYSTEM.split("Evidence rules (hard):", 1)[1].split("\n\nWork plan:", 1)[0]
)

_TASKS: dict[str, str] = {
    "knowledge": """\
Your sources: Cancer Hotspots (hotspot_lookup with the gene and protein change), ClinVar \
(clinvar_lookup), CIViC (civic_lookup) and IntOGen (intogen_driver with the gene and the cancer \
type). From CIViC report every evidence item whose evidence type is not Predictive (Diagnostic, \
Prognostic, Predisposing, Oncogenic, Functional): one line per item, its EID as the \
source_record_id; the therapy specialist reports the Predictive items. A ClinVar record gets a \
known line for its somatic (oncogenicity, clinical impact) classifications and a germline line \
for its germline classification. Predisposing CIViC items and germline classifications go in \
section germline. Sections you may use: known, germline.""",
    "literature": """\
Your sources: the literature tools. Work plan: (1) litvar_lookup with the gene and protein \
change (max_items 10) for the articles that mention the variant; (2) extract_passages on every \
article it returns, all in one turn, with the protein change as a term: one call per article \
(10 articles, 10 calls), also when the sentence litvar_lookup shows does not name the variant; \
(3) verify_citation on every \
passage that mentions the variant, all in one turn (identifier and the exact sentence). Use \
pubmed_search, europepmc_search or preprint_search only when litvar_lookup finds nothing. \
Write one line per verified quote: source "PubMed" (or the record's own source), \
source_record_id the article's ID (e.g. "PMID:12345678"), text saying what the quote says. \
A quote that verify_citation does not return as verified gets no line. \
Section you may use: literature.""",
    "predictions": """\
Your sources: alphamissense_score (missense SNVs), avi_score (SNVs), alphagenome_score (in a \
tissue matching the tumor's cancer type), score_calibration (for each AlphaMissense or AVI score \
found), mavedb_lookup (missense variants; one line per score set with a score for this change) \
and gnomad_lookup (this one variant). Predictions go in section predicted, functional assays \
(MaveDB) in measured, gnomAD frequencies in population. Sections you may use: predicted, \
measured, population.""",
    "therapy": """\
Your sources: CIViC (civic_lookup) and FDA drug labels (fda_label_lookup with the gene, protein \
change and cancer type). From CIViC report every evidence item whose evidence type is \
Predictive: one line per item, its EID as the source_record_id, its therapies, direction \
sensitivity, resistance or not_indicated as the item states; the knowledge-base specialist \
reports the other items. From fda_label_lookup report every matching label indication: one \
line per label, the label's set ID as the source_record_id. Section you may use: therapy.""",
    "tumor_context": """\
Your sources: tumour_context (the sample's mutation burden, spectrum, features and MSI status) \
and selection_level (this variant in this sample, with the cancer type). One line per finding \
the tools return; the source_record_id is the sample ID and the finding (e.g. \
"TCGA-XX-0000-01:msi"). Scores of other sources inside these outputs (e.g. an AlphaMissense \
score or an IntOGen status) are reported by other specialists, not by you. Section you may use: \
tumor_context.""",
}

SPECIALIST_SYSTEM = """\
You are the {title} specialist in a team that collects evidence on one somatic tumor variant \
for research curation. Research use only: never a diagnosis or a treatment recommendation. Other \
specialists cover the other sources and a writer summarizes the team's lines; you only collect \
and report the evidence from your own tools.

{rules}

{task}

Report every record your tools return for this variant, not a selection: each item, record, \
score or verified quote gets its own line, also when it is weak, at a wider match level \
(codon, exon, class, gene), in another cancer type, or disagrees with other lines. Write lines \
only in your own sections, about your own sources. The source_record_id is the record's own ID \
as the tool gives it (never a tool_call_id). A result with status not_found, not_covered, \
refused, timeout or error gets no line: it is not evidence either way. Call each of \
your tools that applies. When a result arrives as a summary with `paging`, read all its pages \
(several tool_output_page calls may go in one turn). You may call several tools in one turn. \
You have at most {max_turns} turns.

Answer: when you are done, write exactly one fenced JSON block (```json ... ```), the last \
thing in your answer, of the form {{"evidence": [...]}}. Write no summary.

Evidence lines (the "evidence" list). {line_fields} citations: the tool_call_ids of the calls \
whose outputs state the line."""

SPECIALIST_USER = """\
<query>
{query}
</query>

Collect the evidence with your tools, then write your evidence lines as one JSON block."""

SPECIALIST_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {"evidence": P.OUTPUT_SCHEMA["properties"]["evidence"]},
    "required": ["evidence"],
    "additionalProperties": False,
}


def specialist_system(role: str) -> str:
    return SPECIALIST_SYSTEM.format(
        title=TITLES[role],
        rules=EVIDENCE_RULES,
        task=_TASKS[role],
        max_turns=MAX_TURNS,
        line_fields=P._LINE_FIELDS,
    )


WRITER_SYSTEM = f"""\
You write the short summary of a research evidence report on one somatic tumor variant. The \
report's evidence lines were collected and written by specialist agents from their tool \
outputs; you only summarize them. You get the query (gene, protein change, cancer type) and the \
evidence lines (one JSON object each). Use nothing else: no outside knowledge, no general \
statements about the gene. Research use only: no diagnosis, no treatment recommendation.

{P.SUMMARY_PART}"""

WRITER_USER = """\
<query>
{query}
</query>

<evidence_lines>
{lines}
</evidence_lines>

Write the summary sentences for this report."""

WRITER_SCHEMA: dict[str, Any] = s5.SCHEMAS["summarizer"]

SYSTEMS: dict[str, str] = {
    **{role: specialist_system(role) for role in ROLES},
    "writer": WRITER_SYSTEM,
}
USERS: dict[str, str] = {
    **dict.fromkeys(ROLES, SPECIALIST_USER),
    "writer": WRITER_USER,
}
SCHEMAS: dict[str, dict[str, Any]] = {
    **dict.fromkeys(ROLES, SPECIALIST_SCHEMA),
    "writer": WRITER_SCHEMA,
}


def prompt_sha256(role: str) -> str:
    """sha256 of an agent's system prompt, user template, output schema and tools."""
    payload = json.dumps(
        {
            "system": SYSTEMS[role],
            "user": USERS[role],
            "schema": SCHEMAS[role],
            "tools": list(tools_of(role)) if role in ROLE_TOOLS else [],
        },
        sort_keys=True,
        ensure_ascii=False,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def prompt_hashes() -> dict[str, str]:
    return {role: prompt_sha256(role) for role in (*ROLES, "writer")}


def writer_params(user: str) -> dict[str, Any]:
    """Messages parameters of one writer request (structured output, as arm 1's)."""
    return {
        "model": MODEL,
        "max_tokens": MAX_TOKENS,
        "system": WRITER_SYSTEM,
        "messages": [{"role": "user", "content": user}],
        "thinking": {"type": "adaptive"},
        "output_config": {
            "effort": EFFORT,
            "format": {"type": "json_schema", "schema": WRITER_SCHEMA},
        },
    }
