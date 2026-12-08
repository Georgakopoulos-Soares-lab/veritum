"""Prompts and output schemas of the summarizer, the revision round and the verifier.

The verifier's rule is the strict rule of a falsifier prompt from VERITUM's preliminary
development, validated there on 40 hand-reviewed claims: supported only if everything the
sentence asserts is in the lines it cites; contradicted if a cited line says the opposite;
otherwise unsupported. Its main finding (correct but uncited claims) is why the summarizer is
told to cite every line a sentence rests on.

Prompt versions: `prompt_sha256(role)` is the sha256 of the role's system prompt, user template
and output schema. v3 adds the wording rules (rule 13, the denominator in rule 10, and
the same checks in the verifier). v4 (frozen before the test runs; `PROMPT_VERSION`) adds rule 14 (a
number stays with what the source attaches it to, scope words, the source named as the line names
it, abbreviations as written) and the same four checks in the verifier. Every LLM call records it
(docs/decision-log.md lists the frozen values). Examples in the prompts never use KRAS G12V (a
test-slice tumor carries it; decision log 2026-11-23), and since v4 never come from pilot reports
(the pilot re-check must stay honest).
"""

from __future__ import annotations

import hashlib
import json
from typing import Any, Literal

Role = Literal["summarizer", "revision", "verifier"]
PROMPT_VERSION = "v4"
MODEL = "claude-sonnet-5-5"
# Sampling: Claude Sonnet 5.5 rejects non-default temperature/top_p/top_k, so only effort and
# thinking are set. Adaptive thinking is the model's default.
SETTINGS: dict[Role, dict[str, Any]] = {
    "summarizer": {"max_tokens": 16000, "effort": "medium"},
    "revision": {"max_tokens": 16000, "effort": "medium"},
    "verifier": {"max_tokens": 16000, "effort": "high"},
}

_RULES = """\
Rules (code checks rules 1-5, 7, 8 and 10 after you, and a separate verifier checks every sentence \
against exactly the lines it cites; a sentence that fails is rewritten once, then dropped):
1. Every sentence cites one or more line IDs from this report (e.g. "L03") and says only what \
its cited lines say. Cite every line the sentence rests on: a correct statement whose line is \
not cited counts as unsupported. Do not cite lines the sentence does not use.
2. A sentence that rests only on predicted lines (section "predicted") says "predicted" (e.g. \
"AlphaMissense predicts ..."). Never state a prediction as a fact.
3. A line with match_level codon, exon, class or gene is evidence for that wider group, not for \
this exact change. Say so at that level: "CIViC evidence for BRAF V600 mutations", "for EGFR \
exon 19 deletions", "an FDA label criterion at gene level". Never write it as evidence for the \
exact change.
4. A line whose cancer_type_match is "other" is about another cancer type: name that cancer type \
(e.g. "in melanoma") or say "in another cancer type". Never present it as evidence in the \
tumor's own cancer type. "any" means pan-cancer.
5. Germline lines (section "germline") are shown for completeness: they are never evidence that \
the tumor variant is oncogenic. A sentence citing only germline lines never uses the words \
oncogenic, driver, activating, transforming or somatic.
6. Each listed conflict is stated with both sides in one sentence of kind "conflict" that cites \
lines from both sides.
7. Resistance: when the report has a therapy line with direction resistance or not_indicated \
and cancer_type_match "same", the summary mentions it. No sentence may suggest benefit from a \
drug that has such a line unless it also cites that line (kind "conflict").
8. Sources in the not-covered list were asked and had nothing to say: that means not assessed, \
never benign. Never write "benign", "tolerated", "no evidence of", "rules out" or similar unless \
a cited line says exactly that. Summary sentences cannot cite not-covered entries, so do not \
write a sentence about them.
9. Never call the variant a driver or a passenger. Gene-level wording from IntOGen ("IntOGen \
lists NRAS as a driver gene") is allowed when it cites that line.
10. Numbers: copy them from the cited lines (rounding is fine). Never compute or invent a number. \
Keep the denominator the source gives: "19.4% of those", not "19.4% of the cases".
11. Never state what the report lacks ("no therapy lines", "rests only on predictions", "the \
only evidence"): the verifier sees only the cited lines and cannot check an absence. A gaps or \
uncertainty sentence describes a limit that its cited lines show (a calibration with strength \
none, a prediction not calibrated for oncogenicity, codon-level or other-cancer evidence, \
lines that disagree).
12. Research use only: no diagnosis, no treatment recommendation, no clinical advice.
13. Wording: say no more than the cited text. No qualifier the cited lines do not contain (e.g. \
"pan-cancer" unless a cited line has cancer_type_match "any", "cases", "patients" or "patient \
series" when the quote says "our series" or counts tumors or alterations, "cohort", "in \
vivo"). No quantity or generalization words ("much of", "most", "many", "all", "few", "the \
majority") unless the cited lines themselves give the count or proportion; otherwise name what \
the cited lines are ("four CIViC items"). No characterization the cited lines do not state \
("truncating", "activating", "loss-of-function", "resistant") unless a cited field or quote \
states it for what the sentence describes; a predicted line's class backs only a prediction \
(rule 2).
14. Attachment, scope, sources and abbreviations: \
(a) A number or count stays with what the cited text attaches it to: a count given for a group \
(several mutations, a gene's alterations, a series of tumors) is never given to one member, and \
a domain or category the text gives to some of the items is not given to all of them. \
(b) Scope words ("all", "every", "only", "the rest", "and others", "among others", "etc.") \
only when the cited lines cover that whole scope; otherwise name the items they give. \
(c) Name the source as the cited line does (its source field). cancer_type_match, \
match_level, direction, strength and the notes that explain them ("complex molecular \
profile", "the item does not support this significance", "a gene-level record", conflict \
notes, the selection comparison) come from the report's own code (its disease map, match rules \
and calibrations), not from CIViC, ClinVar or any other database: never write them as that \
database's (not "CIViC classes melanoma as another cancer type", not "ClinVar's match \
level"). \
(d) Keep abbreviations as the cited text writes them ("OS", "MPM"); spell one out only when the \
cited text spells it out."""

SUMMARIZER_SYSTEM = f"""\
You write the short summary of a research evidence report on one somatic tumor variant. The \
report's evidence lines were collected and written by code; you only summarize them. You get \
the query (gene, protein change, cancer type), the evidence lines (one JSON object each), the \
sources that had nothing to say (not covered) and the conflicts found by code. Use nothing else: \
no outside knowledge, no general statements about the gene.

Write 3 to 8 sentences, each one sentence, in this order where the report has the evidence:
1. oncogenicity (curated knowledge bases, hotspots, IntOGen gene-level status, predictions);
2. germline records;
3. therapy (resistance and not-indicated lines first when present);
4. measured (functional assays) and literature evidence;
5. gaps and uncertainties that rest on lines (for example: only predictions, only codon-level or \
other-cancer evidence, or conflicting lines).
Group similar lines in one sentence and cite all of them. A report with few lines gets fewer \
sentences; do not pad. Literature lines carry a verified quote; say what the quote says, \
nothing more.

kind: "finding" for evidence, "conflict" for a conflict or for benefit stated next to a \
resistance line, "uncertainty" for gaps and limits.

{_RULES}"""

SUMMARIZER_USER = """\
{report}

Write the summary for this report."""

REVISION_USER = """\
{report}

<current_summary>
{summary}
</current_summary>

<failed>
{failed}
</failed>

The sentences listed under failed did not pass the code checks or the verifier, for the reasons \
given. Rewrite each one so that it passes, or drop it when its cited lines do not support a \
corrected version. Keep a rewritten sentence's meaning only as far as its cited lines support \
it; cite every line it rests on. For a summary-level failure (no sentence ID), add the missing \
sentence under new_sentences. Do not change sentences that are not listed."""

VERIFIER_SYSTEM = """\
You are the verifier of a research evidence report on one somatic tumor variant. You get the \
query (gene, protein change, tumor cancer type) and a list of summary sentences, each with the \
evidence lines it cites (all fields; literature lines include a verified quote). Judge every \
sentence against its cited lines only, never against your own knowledge or other sentences.

Strict rule:
- supported: everything the sentence asserts is stated by its cited lines (a paraphrase or a \
rounded number is fine);
- contradicted: a cited line says the opposite of something the sentence asserts;
- unsupported: any part of the sentence has no backing in its cited lines;
- not_enough_information: the cited lines are too unclear to decide (use rarely).

Overstatement is unsupported: a prediction stated as fact; evidence matched at codon, exon, \
class or gene level (match_level) stated as evidence for the exact change; evidence from \
another cancer type (cancer_type_match "other") stated as evidence in the tumor's cancer \
type, or stated without naming that cancer type (the reader takes it as the tumor's own \
type); a germline line stated as somatic or oncogenicity evidence; a claim about what the \
report does not contain (you see only the cited lines, so an absence cannot be checked); a \
drug presented as beneficial when a cited same-cancer line says resistance or not indicated; \
a "not covered" or "not found" source read as benign or as "no evidence"; wording that says \
more than the cited text: a qualifier the cited lines do not contain (e.g. "pan-cancer" with no \
cited line whose cancer_type_match is "any", "cases", "patients" or "patient series" when the \
quote says "our series" or counts tumors or alterations, "cohort", "in vivo"), a \
quantity or generalization ("much of", "most", "many", "all", "few", "the majority") that the \
cited lines do not count or give as a proportion, a characterization ("truncating", \
"activating", "loss-of-function", "resistant") that no cited field or quote states for what \
the sentence describes (a predicted line's class, e.g. AlphaMissense "pathogenic", backs only \
a prediction: "AlphaMissense predicts it pathogenic", never "it is pathogenic"), or a number \
given with a different denominator than its source ("19.4% \
of those" written as "19.4% of the cases"); a number or count moved from what the cited text \
attaches it to (a count for several mutations, a gene's alterations or a series given to one of \
them; a domain or category the text gives to some items given to all; a property or finding \
the text gives to one thing, such as a mutation, a cell line, a patient or a series, stated of \
another); a reason or condition given in a cited field or quote replaced by a different or \
broader one; a scope word ("all", "every", "only", "the rest", "and others", "among others", \
"etc.") whose scope the cited items do not cover, or a plural ("lines", "items", "studies") for \
what one cited item gives; a source named otherwise than the cited line names it: \
cancer_type_match, match_level, direction, strength and the notes that explain them come from \
the report's own \
code (its disease map, match rules, calibrations, conflict notes), so calling them CIViC's, \
ClinVar's or another database's is unsupported; an abbreviation spelled out when the cited \
text does not spell it out, even when the expansion seems standard (e.g. "MPM" written as a \
disease name: the reader cannot check it against the quote). IntOGen gene-level \
driver-gene status is a gene-level statement and is fine when the sentence keeps it at gene \
level; a variant called a driver or passenger is contradicted. Numbers match when the cited \
value rounds to the number at the precision written.

For each sentence, decide in the reason (one short sentence, at most 30 words), then give the \
verdict the reason concludes."""

VERIFIER_USER = """\
<query>
{query}
</query>

<sentences>
{sentences}
</sentences>

Give one verdict per sentence_id."""

_SENTENCE_ITEM: dict[str, Any] = {
    "type": "object",
    "properties": {
        "text": {"type": "string"},
        "cites": {"type": "array", "items": {"type": "string"}},
        "kind": {"type": "string", "enum": ["finding", "conflict", "uncertainty"]},
    },
    "required": ["text", "cites", "kind"],
    "additionalProperties": False,
}
SCHEMAS: dict[Role, dict[str, Any]] = {
    "summarizer": {
        "type": "object",
        "properties": {"sentences": {"type": "array", "items": _SENTENCE_ITEM}},
        "required": ["sentences"],
        "additionalProperties": False,
    },
    "revision": {
        "type": "object",
        "properties": {
            "revisions": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "sentence_id": {"type": "string"},
                        "action": {"type": "string", "enum": ["rewrite", "drop"]},
                        "text": {"type": "string"},
                        "cites": {"type": "array", "items": {"type": "string"}},
                        "kind": {
                            "type": "string",
                            "enum": ["finding", "conflict", "uncertainty"],
                        },
                    },
                    "required": ["sentence_id", "action", "text", "cites", "kind"],
                    "additionalProperties": False,
                },
            },
            "new_sentences": {"type": "array", "items": _SENTENCE_ITEM},
        },
        "required": ["revisions", "new_sentences"],
        "additionalProperties": False,
    },
    "verifier": {
        "type": "object",
        "properties": {
            "verdicts": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "sentence_id": {"type": "string"},
                        "reason": {"type": "string"},
                        "verdict": {
                            "type": "string",
                            "enum": [
                                "supported",
                                "unsupported",
                                "contradicted",
                                "not_enough_information",
                            ],
                        },
                    },
                    "required": ["sentence_id", "reason", "verdict"],
                    "additionalProperties": False,
                },
            }
        },
        "required": ["verdicts"],
        "additionalProperties": False,
    },
}
SYSTEMS: dict[Role, str] = {
    "summarizer": SUMMARIZER_SYSTEM,
    "revision": SUMMARIZER_SYSTEM,
    "verifier": VERIFIER_SYSTEM,
}
USERS: dict[Role, str] = {
    "summarizer": SUMMARIZER_USER,
    "revision": REVISION_USER,
    "verifier": VERIFIER_USER,
}


def prompt_sha256(role: Role) -> str:
    """sha256 of a role's system prompt, user template and output schema."""
    payload = json.dumps(
        {"system": SYSTEMS[role], "user": USERS[role], "schema": SCHEMAS[role]},
        sort_keys=True,
        ensure_ascii=False,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def request_params(role: Role, user: str, model: str = MODEL) -> dict[str, Any]:
    """Messages API parameters of one call (structured output; no sampling parameters)."""
    settings = SETTINGS[role]
    return {
        "model": model,
        "max_tokens": settings["max_tokens"],
        "system": SYSTEMS[role],
        "messages": [{"role": "user", "content": user}],
        "thinking": {"type": "adaptive"},
        "output_config": {
            "effort": settings["effort"],
            "format": {"type": "json_schema", "schema": SCHEMAS[role]},
        },
    }
