"""Post hoc, exploratory: prompts of arm 11, five specialists that select records.

Each specialist's system prompt is arm 6's (`multi_prompts.SYSTEMS[role]`, frozen at
`v1.1-multiagent`) up to its answer section, word for word, followed by arm 9's selector answer
section (`selector_prompts.ARM9_SYSTEM` after arm 2's part, frozen at `v1.2-selector`), adapted
per specialist only as far as its tools require:
- the knowledge_batch bullet becomes a paging bullet (no specialist has knowledge_batch);
- the score_calibration bullet and the score-call citation rule stay for the predictions
  specialist only, the literature bullet for the literature specialist only, and the gnomAD
  batch-citation rule for the predictions specialist only (it alone has gnomad_lookup);
- "Do every step of the work plan, the literature tools included." becomes "Do every step of
  your task." (each specialist has its own task text).
Every replaced span is asserted, so a change to either frozen prompt fails loudly here.
"""

from __future__ import annotations

import hashlib
import json
from typing import Any

from veritum.arms import multi_prompts as MP
from veritum.arms import selector_prompts as SP

ROLES = MP.ROLES
MODEL = MP.MODEL
MAX_TURNS = MP.MAX_TURNS
SELECTION_SCHEMA = SP.SELECTION_SCHEMA

_ANSWER = "\n\nAnswer: when you are done"
ANSWER_9 = SP.ARM9_SYSTEM[len(SP.ARM2_PART) :]
assert SP.ARM9_SYSTEM.startswith(SP.ARM2_PART) and ANSWER_9.startswith("\n\nAnswer:")

_BATCH_BULLET = (
    "- Select from the full output. knowledge_batch shows a compact view of each lookup (the "
    "top CIViC items, the first ClinVar records): read each lookup's full output with "
    "tool_output_page(<its tool_call_id>, 1), or call the lookup itself, before you select.\n"
)
_PAGING_BULLET = (
    "- Select from the full output. A result above the size cap arrives as a summary with "
    "`paging`: read its pages with tool_output_page(<its tool_call_id>, <page>) before you "
    "select.\n"
)
_CAL_BULLET = (
    "- A prediction line is written from the score call and its score_calibration call: call "
    "score_calibration for every AlphaMissense and AVI score you select.\n"
)
_LIT_BULLET = (
    "- A literature line is written only from a quote that extract_passages found in a "
    "document listed by litvar_lookup and that verify_citation returned as verified.\n"
)
_BATCH_CITE = (
    " For knowledge_batch and gnomad_lookup, cite each variant's own lookup id that the batch "
    "returns, not the batch call."
)
_GNOMAD_CITE = " For gnomad_lookup, cite the variant's own lookup id that it returns."
_SCORE_CITE = (
    " For a prediction with a score_calibration call, cite the score call (alphamissense_score "
    "or avi_score)."
)


def answer_section(role: str) -> str:
    """Arm 9's answer section adapted to one specialist's tools."""
    text = ANSWER_9
    for span in (_BATCH_BULLET, _CAL_BULLET, _LIT_BULLET, _BATCH_CITE, _SCORE_CITE):
        assert span in text, span[:40]
    work = "Do every step of the work plan, the literature tools included."
    assert work in text
    text = text.replace(work, "Do every step of your task.")
    text = text.replace(_BATCH_BULLET, _PAGING_BULLET)
    if role != "predictions":
        text = text.replace(_CAL_BULLET, "")
        text = text.replace(_SCORE_CITE, "")
        text = text.replace(_BATCH_CITE, "")
    else:
        text = text.replace(_BATCH_CITE, _GNOMAD_CITE)
    if role != "literature":
        text = text.replace(_LIT_BULLET, "")
    return text


def specialist_system(role: str) -> str:
    frozen = MP.SYSTEMS[role]
    assert _ANSWER in frozen
    return frozen.split(_ANSWER, 1)[0] + answer_section(role)


SPECIALIST_USER = """\
<query>
{query}
</query>

Collect the evidence with your tools, then select the records as one JSON block."""

SYSTEMS: dict[str, str] = {role: specialist_system(role) for role in ROLES}


def prompt_sha256(role: str) -> str:
    """sha256 of a specialist's system prompt, user template, selection schema and tools."""
    payload = json.dumps(
        {
            "system": SYSTEMS[role],
            "user": SPECIALIST_USER,
            "schema": SELECTION_SCHEMA,
            "tools": list(MP.tools_of(role)),
        },
        sort_keys=True,
        ensure_ascii=False,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def prompt_hashes() -> dict[str, str]:
    return {role: prompt_sha256(role) for role in ROLES}


def settings() -> dict[str, Any]:
    return {"model": MODEL, "max_tokens": MP.MAX_TOKENS, "effort": MP.EFFORT}
