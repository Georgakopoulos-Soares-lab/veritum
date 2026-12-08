"""Blind hand-audit page.

The page holds the same entries as the audit sheets (`veritum score audit-sheets`, written by
`veritum.scoring.audit`): it is rebuilt from the saved arm results and judgments with the
recorded seeds, and only the sheet rows are kept. The key rows (arm, run, report name, item,
sentence ID and the judges' verdicts) are dropped before anything is rendered; the build only
compares them with the saved key file to confirm that the entries are the same.

What a page entry shows is exactly what the paper sheet shows: the variant (gene and protein
change), the sentence and its cited lines (line ID, text, quote), or for a literature entry the
variant, PMID, quote and line text. Nothing else from a report is shown (source names, record
IDs and links differ between arms, so they would unblind the arm).

Answers are kept in the browser and saved as `audit_sentences.md` / `audit_literature.md`, the
format of the audit sheets with the "Verdict:" / "Relevant:" line filled in, which
`analysis/audit_helper.py` reads. `filled_sheet` is the reference for the page's JavaScript.
"""

from __future__ import annotations

import csv
import hashlib
import html
import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from veritum.viewer.assets import AUDIT_JS, CSS

SENTENCE_LABELS = ("supported", "unsupported", "contradicted")
LITERATURE_LABELS = ("yes", "no")
SENTENCE_HEADER = (
    "# Audit sheet: summary sentences\n",
    "For each sentence: is everything it says stated by its cited lines?\n",
)
LITERATURE_HEADER = (
    "# Audit sheet: extra literature lines\n",
    "For each line: does the quoted sentence concern this variant?\n",
)
SENTENCE_BLANK = "Verdict: supported / unsupported / contradicted   Note:\n"
LITERATURE_BLANK = "Relevant: yes / no   Note:\n"
# The only fields an entry may carry into the page (blindness; see the module docstring).
SENTENCE_FIELDS = frozenset({"sheet_id", "variant", "sentence", "cited"})
CITED_FIELDS = frozenset({"line_id", "text", "quote"})
LITERATURE_FIELDS = frozenset({"sheet_id", "variant", "pmid", "quote", "text"})


def _only(row: Mapping[str, Any], fields: frozenset[str]) -> dict[str, Any]:
    extra = set(row) - fields
    if extra:
        raise ValueError(f"audit entry carries fields the sheet does not show: {sorted(extra)}")
    return dict(row)


def sentence_entries(rows: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Sheet rows of `scoring.audit.sentence_sheet`, checked to carry only sheet fields."""
    out = []
    for row in rows:
        entry = _only(row, SENTENCE_FIELDS)
        entry["cited"] = [_only(c, CITED_FIELDS) for c in row["cited"]]
        out.append(entry)
    return out


def literature_entries(rows: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Sheet rows of `scoring.audit.literature_sheet`, checked to carry only sheet fields."""
    return [_only(row, LITERATURE_FIELDS) for row in rows]


def _sentence_block(row: Mapping[str, Any]) -> str:
    parts = [f"## {row['sheet_id']} ({row['variant']})\n\n> {row['sentence']}\n"]
    for c in row["cited"]:
        quote = f'\n  - quote: "{c["quote"]}"' if c["quote"] else ""
        parts.append(f"- {c['line_id']}: {c['text']}{quote}")
    return "\n".join(parts) + "\n\n"


def _literature_block(row: Mapping[str, Any]) -> str:
    return (
        f"## {row['sheet_id']} ({row['variant']}, PMID {row['pmid']})\n\n"
        f"> {row['quote']}\n\n{row['text']}\n\n"
    )


def sheet_parts(
    sentences: Sequence[Mapping[str, Any]], literature: Sequence[Mapping[str, Any]]
) -> dict[str, Any]:
    """The two sheets cut into pieces: header, then per entry the text before its answer line
    (`block`), the unanswered line (`blank_tail`) and what follows (`after`)."""
    return {
        "sentences": {
            "filename": "audit_sentences.md",
            "field": "Verdict",
            "labels": list(SENTENCE_LABELS),
            "header": "\n".join(SENTENCE_HEADER) + "\n",
            "footer": "",
            "entries": [
                {
                    "sheet_id": r["sheet_id"],
                    "block": _sentence_block(r),
                    "blank_tail": SENTENCE_BLANK,
                    "after": "\n",
                }
                for r in sentences
            ],  # fmt: skip
        },
        "literature": {
            "filename": "audit_literature.md",
            "field": "Relevant",
            "labels": list(LITERATURE_LABELS),
            "header": "\n".join(LITERATURE_HEADER) + "\n",
            "footer": "",
            "entries": [
                {
                    "sheet_id": r["sheet_id"],
                    "block": _literature_block(r),
                    "blank_tail": LITERATURE_BLANK,
                    "after": "\n",
                }
                for r in literature
            ],  # fmt: skip
        },
    }


def _one_line(text: str) -> str:
    return " ".join(str(text or "").split())


def filled_sheet(part: Mapping[str, Any], answers: Mapping[str, Mapping[str, str]]) -> str:
    """One sheet with the answers filled in (unanswered entries keep the blank line). The page's
    JavaScript (`sheetText` in assets.AUDIT_JS) writes the same text."""
    out = [str(part["header"])]
    for e in part["entries"]:
        a = answers.get(e["sheet_id"]) or {}
        label, note = a.get("label") or "", _one_line(a.get("note") or "")
        out.append(e["block"])
        if label:
            out.append(f"{part['field']}: {label}   Note:" + (f" {note}" if note else "") + "\n")
        else:
            out.append(e["blank_tail"])
        out.append(e["after"])
    out.append(str(part["footer"]))
    return "".join(out)


def key_matches(
    key_rows: Sequence[Mapping[str, Any]], key_file: Path, columns: Sequence[str]
) -> bool:
    """True when the rebuilt key rows equal the saved key file on `columns` (the build checks
    that the page has the same entries as the audit sheets; nothing from the key is rendered)."""
    with key_file.open(encoding="utf-8", newline="") as fh:
        saved = [{c: row.get(c, "") for c in columns} for row in csv.DictReader(fh, delimiter="\t")]
    rebuilt = [{c: str(row.get(c, "")) for c in columns} for row in key_rows]
    return saved == rebuilt


def _e(text: Any) -> str:
    return html.escape(str(text), quote=True)


def _sentence_html(row: Mapping[str, Any]) -> str:
    sid = row["sheet_id"]
    chips = " ".join(
        f'<a class="cite" href="#{_e(sid)}-{_e(c["line_id"])}">{_e(c["line_id"])}</a>'
        for c in row["cited"]
    )
    cited = []
    for c in row["cited"]:
        quote = (
            f'<blockquote>"{_e(c["quote"])}"</blockquote>'
            if c["quote"]
            else '<p class="muted small">No quote on this line.</p>'
        )
        cited.append(
            f'<details class="cited line" id="{_e(sid)}-{_e(c["line_id"])}">'
            f'<summary><span class="lid">{_e(c["line_id"])}</span> {_e(c["text"])}</summary>'
            f"{quote}</details>"
        )
    radios = " ".join(
        f'<label><input type="radio" name="{_e(sid)}" value="{lab}"> {lab}</label>'
        for lab in SENTENCE_LABELS
    )
    return (
        f'<section class="card entry" id="{_e(sid)}" data-id="{_e(sid)}">'
        f'<h3>{_e(sid)} <span class="muted">({_e(row["variant"])})</span></h3>'
        f"<blockquote>{_e(row['sentence'])}</blockquote>"
        f'<p class="small">Cited lines: {chips}</p>{"".join(cited)}'
        f'<div class="choices">Verdict: {radios} <button type="button" class="clear">'
        "Clear</button></div>"
        f'<input type="text" class="note" placeholder="Note (one line)" aria-label="Note">'
        "</section>"
    )


def _literature_html(row: Mapping[str, Any]) -> str:
    sid = row["sheet_id"]
    radios = " ".join(
        f'<label><input type="radio" name="{_e(sid)}" value="{lab}"> {lab}</label>'
        for lab in LITERATURE_LABELS
    )
    return (
        f'<section class="card entry" id="{_e(sid)}" data-id="{_e(sid)}">'
        f'<h3>{_e(sid)} <span class="muted">({_e(row["variant"])}, PMID {_e(row["pmid"])})'
        f"</span></h3><blockquote>{_e(row['quote'])}</blockquote><p>{_e(row['text'])}</p>"
        f'<div class="choices">Relevant: {radios} <button type="button" class="clear">'
        "Clear</button></div>"
        f'<input type="text" class="note" placeholder="Note (one line)" aria-label="Note">'
        "</section>"
    )


def render_audit_page(
    sentences: Sequence[Mapping[str, Any]], literature: Sequence[Mapping[str, Any]]
) -> str:
    """The self-contained audit page. Only sheet fields reach it (checked again here)."""
    s_rows = sentence_entries(sentences)
    l_rows = literature_entries(literature)
    data = sheet_parts(s_rows, l_rows)
    blob = json.dumps(data, sort_keys=True, ensure_ascii=False)
    data["fingerprint"] = hashlib.sha256(blob.encode("utf-8")).hexdigest()[:16]
    # `</` inside a JSON script block would end the block early.
    payload = json.dumps(data, ensure_ascii=False).replace("</", "<\\/")
    sent_html = "".join(_sentence_html(r) for r in s_rows)
    lit_html = "".join(_literature_html(r) for r in l_rows)
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>VERITUM hand audit</title><style>{CSS}</style></head>
<body><main>
<h1>VERITUM hand audit</h1>
<p class="disclaimer">Blind audit page: it shows the variant, each sentence and its cited lines,
as on the audit sheets. It never shows the arm, run, report or any judge's verdict. Keep the
report viewer for the test reports closed while you audit. Research use only.</p>
<p class="small">Sentences: is everything the sentence says stated by its cited lines? Literature
lines: does the quoted sentence concern this variant? Answers stay in this browser until you
save them. Save writes <code>audit_sentences.md</code> and <code>audit_literature.md</code> in the
sheet format the hand-audit helper reads; save them in a folder of their own (not over the
paper sheets) and run
<code>uv run python -m analysis.audit_helper runs/s9-test/audit --sheets &lt;that folder&gt;</code>.
Notes are kept on one line.</p>
<div class="toolbar">
<button type="button" class="primary" id="save-sentences">Save sentence sheet</button>
<button type="button" class="primary" id="save-literature">Save literature sheet</button>
<label class="small">Load saved sheets <input type="file" id="load" accept=".md,text/markdown"
multiple></label>
<button type="button" id="expand">Expand cited lines</button>
<span class="small muted" id="load-status"></span>
</div>
<h2>Summary sentences <span class="small muted" id="progress-sentences"></span></h2>
{sent_html}
<h2>Extra literature lines <span class="small muted" id="progress-literature"></span></h2>
{lit_html}
<footer>VERITUM: research use only; never a diagnosis or a treatment recommendation.</footer>
</main>
<script type="application/json" id="audit-data">{payload}</script>
<script>{AUDIT_JS}</script>
</body></html>
"""
