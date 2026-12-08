"""Sender and parser of the contamination probe (prepared with the evaluation set, run with the
main test runs).

Sends the prepared no-tools requests (`data/benchmark/s4/contamination_requests.jsonl`, 485,
frozen; `benchmarks/contamination.py` built them) as Message Batches under one run label, through
the cost limit and request log like every other Claude call (`llm/client.GuardedClient`):
each chunk's worst-case cost is reserved before it is submitted, then charged from its usage.
Requests are sent exactly as prepared (model, max_tokens, the one user message; no system
prompt, temperature, thinking or effort).

Files in the output folder:
- `batches.json`: each chunk's batch ID and its custom IDs, written as soon as it is submitted,
  so an interrupted run resumes by collecting the submitted chunks instead of sending them again;
- `answers.jsonl`: one row per request: item ID, model as returned, stop reason, usage, cost and
  the answer text (never the key);
- `probe.tsv` (one row per item) and `probe_summary.json` (counts), from `parse_answer`.

The answer has two lines: `classification: oncogenic | benign | uncertain` (ClinVar items) or
`significance: <choices> | uncertain` (CIViC items), then `recorded_classification_known` /
`recorded_evidence_known: yes | no`. A first line that does not parse is `unparsed` (or, for a
CIViC answer outside the item's choices, `unparsed`), a second line that does not parse is
`unparsed`; such rows are kept and counted, never dropped.
"""

from __future__ import annotations

import datetime as dt
import json
import re
import time
from collections import Counter
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, TypeVar

from veritum.arms.calls import safe_id
from veritum.benchmarks.contamination import CHOICES, parse

KNOWN_LINE = re.compile(r"recorded_(?:classification|evidence)_known\s*:\s*\**\s*(yes|no)\b", re.I)
STEP = "s9-probe"
T = TypeVar("T")
TABLE_COLUMNS = (
    "item_id",
    "source",
    "evidence_type",
    "answer",
    "known",
    "parsed",
    "stop_reason",
    "error",
    "model",
    "input_tokens",
    "output_tokens",
    "cost_usd",
)


def load_requests(path: Path, limit: int | None = None) -> list[dict[str, Any]]:
    """The prepared rows ({"item_id", "request"}), in file order."""
    with path.open(encoding="utf-8") as fh:
        rows = [json.loads(line) for line in fh if line.strip()]
    return rows[:limit] if limit else rows


def source_of(item_id: str) -> str:
    return "ClinVar" if item_id.startswith("ClinVar:") else "CIViC"


def evidence_type_of(row: Mapping[str, Any]) -> str:
    """A CIViC request's evidence type, read back from its prompt ("" for ClinVar)."""
    if source_of(str(row["item_id"])) == "ClinVar":
        return ""
    text = str(row["request"]["messages"][0]["content"])
    m = re.search(r"^Evidence type: (.+)$", text, re.M)
    return m.group(1).strip() if m else ""


def allowed_answers(source: str, evidence_type: str) -> set[str]:
    if source == "ClinVar":
        return {"oncogenic", "benign", "uncertain"}
    choices = CHOICES.get(evidence_type, "positive | negative")
    return {c.strip().lower() for c in choices.split("|")} | {"uncertain"}


def parse_answer(text: str | None, source: str, evidence_type: str = "") -> dict[str, Any]:
    """{"answer", "known", "parsed"} of one two-line answer (unparseable parts: "unparsed")."""
    body = text or ""
    answer = parse(body, source)
    if answer != "unparsed" and answer not in allowed_answers(source, evidence_type):
        answer = "unparsed"
    found = KNOWN_LINE.findall(body)
    known = found[-1].lower() if found else "unparsed"
    return {
        "answer": answer,
        "known": known,
        "parsed": answer != "unparsed" and known != "unparsed",
    }


def message_text(message: Any) -> str:
    """The text blocks of a Messages response, joined."""
    parts = []
    for block in getattr(message, "content", None) or []:
        if getattr(block, "type", None) == "text":
            parts.append(str(getattr(block, "text", "")))
    return "\n".join(parts)


def _usage(message: Any) -> dict[str, int]:
    u = getattr(message, "usage", None)
    return {
        "input_tokens": int(getattr(u, "input_tokens", 0) or 0),
        "output_tokens": int(getattr(u, "output_tokens", 0) or 0),
    }


@dataclass
class ProbeRun:
    """Options of one probe run."""

    out_dir: Path
    chunk_size: int = 100
    poll_seconds: float = 30.0
    sleep: Callable[[float], None] = time.sleep
    progress: Callable[[str], None] = print


def chunks(rows: Sequence[T], size: int) -> list[list[T]]:
    size = max(1, size)
    return [list(rows[i : i + size]) for i in range(0, len(rows), size)]


def _read_json(path: Path, default: Any) -> Any:
    return json.loads(path.read_text("utf-8")) if path.is_file() else default


def _answered(path: Path) -> dict[str, dict[str, Any]]:
    if not path.is_file():
        return {}
    with path.open(encoding="utf-8") as fh:
        rows = [json.loads(line) for line in fh if line.strip()]
    return {r["item_id"]: r for r in rows if r.get("error") is None}


def run_probe(rows: Sequence[dict[str, Any]], client: Any, opts: ProbeRun) -> dict[str, Any]:
    """Send every prepared request not yet answered, chunk by chunk (one Message Batch each),
    and write answers.jsonl, probe.tsv and probe_summary.json. `client` is a
    GuardedClient (tests pass a fake). Returns the summary."""
    from veritum.llm.prices import load_prices

    out = opts.out_dir
    out.mkdir(parents=True, exist_ok=True)
    answers_path, batches_path = out / "answers.jsonl", out / "batches.json"
    done = _answered(answers_path)
    batches: list[dict[str, Any]] = _read_json(batches_path, [])
    by_cid = {safe_id(str(r["item_id"])): r for r in rows}
    if len(by_cid) != len(rows):
        raise ValueError("two items map to the same custom_id")
    prices = load_prices()
    from veritum.llm.prices import TokenUsage, cost_usd

    def collect(entry: dict[str, Any]) -> None:
        batch_id = entry["batch_id"]
        while str(client.batch_status(batch_id).processing_status) != "ended":
            opts.sleep(opts.poll_seconds)
        client.collect_batch(batch_id)
        messages = client.batch_messages(batch_id)
        with answers_path.open("a", encoding="utf-8") as fh:
            for cid in entry["custom_ids"]:
                row = by_cid.get(cid)
                if row is None or row["item_id"] in done:
                    continue
                message = messages.get(cid)
                rec: dict[str, Any] = {
                    "at": dt.datetime.now(dt.UTC).isoformat(),
                    "item_id": row["item_id"],
                    "custom_id": cid,
                    "batch_id": batch_id,
                }
                if message is None or isinstance(message, str):
                    rec.update(error=f"batch result {message or 'missing'}")
                else:
                    usage = _usage(message)
                    model = getattr(message, "model", None) or row["request"]["model"]
                    rec.update(
                        model=model,
                        stop_reason=getattr(message, "stop_reason", None),
                        usage=usage,
                        cost_usd=round(
                            cost_usd(
                                prices,
                                str(model),
                                TokenUsage(usage["input_tokens"], usage["output_tokens"]),
                                batch=True,
                            ),
                            6,
                        ),
                        text=message_text(message),
                        error=None,
                    )
                    done[row["item_id"]] = rec
                fh.write(json.dumps(rec) + "\n")
        entry["collected"] = True
        batches_path.write_text(json.dumps(batches, indent=1) + "\n", "utf-8")

    for entry in batches:  # resume: collect what an earlier run submitted
        if not entry.get("collected"):
            collect(entry)
    # Never-sent requests first; then those whose batch result failed for infrastructure reasons
    # (errored, expired, missing), sent again in a new chunk (every resend is in batches.json).
    sent = {cid for e in batches for cid in e["custom_ids"]}
    todo = sorted(
        (r for r in rows if r["item_id"] not in done),
        key=lambda r: safe_id(str(r["item_id"])) in sent,
    )
    for part in chunks(todo, opts.chunk_size):
        requests = [{"custom_id": safe_id(str(r["item_id"])), "params": r["request"]} for r in part]
        batch_id = client.submit_batch(
            requests,
            step=STEP,
            case_ids={
                q["custom_id"]: str(r["item_id"]) for q, r in zip(requests, part, strict=True)
            },
        )
        entry = {
            "batch_id": batch_id,
            "submitted_at": dt.datetime.now(dt.UTC).isoformat(),
            "custom_ids": [q["custom_id"] for q in requests],
            "collected": False,
        }
        batches.append(entry)
        batches_path.write_text(json.dumps(batches, indent=1) + "\n", "utf-8")
        opts.progress(f"probe batch {batch_id}: {len(requests)} requests submitted")
        collect(entry)
    return write_table(rows, out)


def table_rows(
    rows: Sequence[dict[str, Any]], answers: Mapping[str, Mapping[str, Any]]
) -> list[dict[str, Any]]:
    """One row per prepared item (an item with no answer is kept, error "not answered")."""
    out = []
    for r in rows:
        item_id = str(r["item_id"])
        source = source_of(item_id)
        etype = evidence_type_of(r)
        a = answers.get(item_id) or {}
        parsed = (
            parse_answer(a.get("text"), source, etype)
            if a and a.get("error") is None
            else {"answer": "unparsed", "known": "unparsed", "parsed": False}
        )
        usage = a.get("usage") or {}
        out.append(
            {
                "item_id": item_id,
                "source": source,
                "evidence_type": etype,
                **parsed,
                "stop_reason": a.get("stop_reason") or "",
                "error": (a.get("error") or "") if a else "not answered",
                "model": a.get("model") or "",
                "input_tokens": usage.get("input_tokens", 0),
                "output_tokens": usage.get("output_tokens", 0),
                "cost_usd": a.get("cost_usd", 0.0),
            }
        )
    return out


def summarize(table: Iterable[Mapping[str, Any]]) -> dict[str, Any]:
    rows = list(table)
    by_source: dict[str, Any] = {}
    for source in sorted({r["source"] for r in rows}):
        mine = [r for r in rows if r["source"] == source]
        by_source[source] = {
            "items": len(mine),
            "parsed": sum(bool(r["parsed"]) for r in mine),
            "unparsed": sum(not r["parsed"] for r in mine),
            "answers": dict(Counter(r["answer"] for r in mine).most_common()),
            "known": dict(Counter(r["known"] for r in mine).most_common()),
        }
    return {
        "items": len(rows),
        "answered": sum(not r["error"] for r in rows),
        "errors": sum(bool(r["error"]) for r in rows),
        "parsed": sum(bool(r["parsed"]) for r in rows),
        "unparsed": sum(not r["parsed"] for r in rows),
        "by_source": by_source,
        "models": sorted({r["model"] for r in rows if r["model"]}),
        "cost_usd": round(sum(float(r["cost_usd"] or 0) for r in rows), 4),
    }


def write_table(rows: Sequence[dict[str, Any]], out: Path) -> dict[str, Any]:
    """probe.tsv and probe_summary.json from answers.jsonl (re-parse without sending)."""
    answers: dict[str, dict[str, Any]] = {}
    path = out / "answers.jsonl"
    if path.is_file():
        with path.open(encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    a = json.loads(line)
                    if a["item_id"] not in answers or a.get("error") is None:
                        answers[a["item_id"]] = a
    table = table_rows(rows, answers)
    lines = ["\t".join(TABLE_COLUMNS)]
    for r in table:
        lines.append(
            "\t".join(str(r[c]).replace("\t", " ").replace("\n", " ") for c in TABLE_COLUMNS)
        )
    out.mkdir(parents=True, exist_ok=True)
    (out / "probe.tsv").write_text("\n".join(lines) + "\n", "utf-8")
    summary = summarize(table)
    (out / "probe_summary.json").write_text(json.dumps(summary, indent=2) + "\n", "utf-8")
    return summary


def plan(rows: Sequence[dict[str, Any]], chunk_size: int) -> dict[str, Any]:
    """Counts and cost of the probe without sending anything (`--dry-run`): expected cost at
    batch prices (prompt characters / 4 tokens; 800 and 2,500 output tokens, as the
    evaluation set's estimate) and the worst-case reservation of one chunk (max_tokens of
    output)."""
    from veritum.llm.prices import load_prices, upper_bound_usd

    prices = load_prices()
    models = {str(r["request"]["model"]) for r in rows}
    counts = Counter(source_of(str(r["item_id"])) for r in rows)
    tokens = [int(len(r["request"]["messages"][0]["content"]) / 4) + 10 for r in rows]

    def cost(output: int) -> float:
        return sum(
            upper_bound_usd(prices, str(r["request"]["model"]), t, output, batch=True)
            for r, t in zip(rows, tokens, strict=True)
        )

    reserve = [
        upper_bound_usd(
            prices, str(r["request"]["model"]), t, int(r["request"]["max_tokens"]), batch=True
        )
        for r, t in zip(rows, tokens, strict=True)
    ]
    parts = chunks(list(range(len(rows))), chunk_size)
    return {
        "requests": len(rows),
        "by_source": dict(counts),
        "models": sorted(models),
        "max_tokens": sorted({int(r["request"]["max_tokens"]) for r in rows}),
        "chunks": len(parts),
        "chunk_size": chunk_size,
        "input_tokens_estimate": sum(tokens),
        "batch_usd_800_output": round(cost(800), 2),
        "batch_usd_2500_output": round(cost(2500), 2),
        "largest_chunk_reservation_usd": round(
            max((sum(reserve[i] for i in p) for p in parts), default=0.0), 2
        ),
        "calls_made": 0,
    }
