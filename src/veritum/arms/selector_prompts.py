"""Post hoc, exploratory: the selector prompt of arm 9 ("agent selects, code writes").

The system prompt is arm 2's (`arms/prompts.ARM2_SYSTEM`) up to its answer section, word for
word: the same task line, evidence rules and work plan (tools, turn cap). Only the answer section
differs: the agent writes no evidence lines and no summary, it returns the records it judges
relevant, each as (tool_call_id, source, source_record_id) from its own logged tool outputs.
Code then writes the lines (`arms/selector.py`).
"""

from __future__ import annotations

import hashlib
import json
from typing import Any

from veritum.arms import prompts as P

MODEL = P.MODEL
SETTINGS = P.SETTINGS["arm2"]  # same max_tokens and effort as arm 2
MAX_TURNS = P.MAX_TURNS

_ARM2_ANSWER = "\n\nAnswer: when you are done"
assert _ARM2_ANSWER in P.ARM2_SYSTEM
ARM2_PART = P.ARM2_SYSTEM.split(_ARM2_ANSWER, 1)[0]

ARM9_SYSTEM = (
    ARM2_PART
    + """

Answer: you write no evidence lines and no summary. Code writes one evidence line from each \
record you select, reading the record from your logged tool output. When you are done, write \
exactly one fenced JSON block (```json ... ```), the last thing in your answer, of the form \
{"records": [...]}.

Select every record in your tool outputs that bears on this variant, not a short list: the \
variant's own records, records for its codon, exon or mutation class and gene-level records \
where the source reports them so, therapy records (CIViC predictive items, FDA label \
indications), its population frequency, its predictions, the sample's context and literature \
quotes about it. Leave out only records about other variants, or that do not bear on this one.

Do not curate or shorten the list: every CIViC item, ClinVar record, MaveDB score set and FDA \
label indication that the outputs give for this variant (codon-, exon- and class-level matches \
included) is a record to select; the summary step, not you, decides what to say. Do every step \
of the work plan, the literature tools included.

Code writes each line from the record in your logged lookup, so:
- Select from the full output. knowledge_batch shows a compact view of each lookup (the top \
CIViC items, the first ClinVar records): read each lookup's full output with \
tool_output_page(<its tool_call_id>, 1), or call the lookup itself, before you select.
- A prediction line is written from the score call and its score_calibration call: call \
score_calibration for every AlphaMissense and AVI score you select.
- A literature line is written only from a quote that extract_passages found in a document \
listed by litvar_lookup and that verify_citation returned as verified.

Each record is an object {"tool_call_id": ..., "source": ..., "source_record_id": ...}:
- tool_call_id: the id (tc-...) of the logged lookup whose output holds the record, written in \
full. For knowledge_batch and gnomad_lookup, cite each variant's own lookup id that the batch \
returns, not the batch call. For a prediction with a score_calibration call, cite the score \
call (alphamissense_score or avi_score).
- source: the database, e.g. "Cancer Hotspots", "ClinVar", "CIViC", "IntOGen", "AlphaMissense", \
"AVI", "AlphaGenome", "MaveDB", "gnomAD", "FDA label", "tumor context", "selection", "PubMed".
- source_record_id: the record's own ID as the output gives it: CIViC EID<n>; ClinVar the \
variation ID (VCV...); Cancer Hotspots GENE:residue; MaveDB the score set URN; FDA label the \
set_id; AlphaGenome the evidence item's source_record_id; literature the PMID (PMID:<n>) of a \
quote that verify_citation returned as verified (cite that verify_citation call). For a lookup \
with one result (IntOGen, AlphaMissense, AVI, gnomAD, tumour_context, selection_level), the \
gene, the variant or the sample ID."""
)

ARM9_USER = """\
<query>
{query}
</query>

Collect the evidence with the tools, then select the records as one JSON block."""

SELECTION_KEYS = ("tool_call_id", "source", "source_record_id")
SELECTION_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "records": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "tool_call_id": {"type": "string"},
                    "source": {"type": "string"},
                    "source_record_id": {"type": "string"},
                },
                "required": ["tool_call_id", "source", "source_record_id"],
                "additionalProperties": False,
            },
        }
    },
    "required": ["records"],
    "additionalProperties": False,
}


def prompt_sha256() -> str:
    """sha256 of the selector's system prompt, user template and selection schema (frozen before
    the test runs)."""
    payload = json.dumps(
        {"system": ARM9_SYSTEM, "user": ARM9_USER, "schema": SELECTION_SCHEMA},
        sort_keys=True,
        ensure_ascii=False,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()
