"""Collector-line fidelity (post hoc, added after the main results). Is each arm-4 evidence
line backed by the raw logged output of the tool call it cites?

    PYTHONPATH=. uv run python -m analysis.posthoc_line_fidelity sample   # no model call
    PYTHONPATH=. uv run python -m analysis.posthoc_line_fidelity plan     # projection only
    PYTHONPATH=. uv run python -m analysis.posthoc_line_fidelity judge --judge gemini ...
    PYTHONPATH=. uv run python -m analysis.posthoc_line_fidelity report   # no model call

- Sample: 300 arm-4 lines from test run 1 on the test slice, stratified by section (seed recorded):
  every section gets min(10, its size) lines, the rest are allocated in proportion to section
  size (largest remainder). Lines are drawn without replacement within a section.
- Each line is judged on its own with the frozen judge prompt (judge v2, unchanged): the line is
  the "sentence" (its text, and for a literature line its verified quote), and the one evidence
  item is the raw logged tool call it cites (tool, inputs, outputs), cut at the frozen judge's
  size cap (`resolve.MAX_CHARS`). Lines whose cited call has no logged output (missing call, no
  outputs, or a not-found / not-covered / refused / error status) are listed apart, not judged.
- Report: share supported by section (Wilson 95% intervals) and pooled with section weights,
  under both judges; the number of lines whose output the size cap cut (and whether the line's
  record ID is still inside the kept text); every line not supported, with an excerpt of its
  tool output.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import re
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from veritum.arms.schema import ArmResult, load_results
from veritum.scoring.judge import JudgedSummary, SentenceItem, SummaryItem
from veritum.scoring.resolve import MAX_CHARS, Evidence, _cut
from veritum.scoring.summaries import report_query

SECTIONS = (
    "known",
    "predicted",
    "measured",
    "literature",
    "therapy",
    "tumor_context",
    "germline",
    "population",
)
NO_OUTPUT = frozenset({"not_found", "not_covered", "refused", "error"})
SEED = 20261129
N_LINES = 300
FLOOR = 10
EXCERPT_CHARS = 600


# ---------------------------------------------------------------------- lines and sample


def all_lines(results: Sequence[ArmResult], run: int = 1) -> list[dict[str, Any]]:
    """Every evidence line of arm 4's reports in `run`, with its report and cited call."""
    out = []
    for r in sorted(results, key=lambda x: x.item_id):
        if r.arm != 4 or r.run != run or r.report is None:
            continue
        calls = {str(c.get("id")): c for c in r.report.get("tool_calls") or []}
        for line in r.report.get("lines") or []:
            tid = line.get("tool_call_id")
            out.append(
                {
                    "item_id": r.item_id,
                    "name": r.name,
                    "line": line,
                    "call": calls.get(str(tid)) if tid else None,
                    "report": r.report,
                }
            )
    return out


def allocate(counts: Mapping[str, int], n: int, floor: int = FLOOR) -> dict[str, int]:
    """Lines per section: min(floor, size) each, the rest in proportion to section size by
    largest remainder, never above a section's size."""
    alloc = {s: min(floor, c) for s, c in counts.items()}
    left = n - sum(alloc.values())
    while left > 0:
        room = {s: counts[s] - alloc[s] for s in counts if counts[s] > alloc[s]}
        if not room:
            break
        total = sum(room.values())
        quota = {s: left * room[s] / total for s in room}
        add = {s: min(room[s], math.floor(q)) for s, q in quota.items()}
        given = sum(add.values())
        order = sorted(room, key=lambda s: (-(quota[s] - math.floor(quota[s])), s))
        for s in order:
            if given >= left:
                break
            if add[s] < room[s]:
                add[s] += 1
                given += 1
        for s, k in add.items():
            alloc[s] += k
        left -= given
    return alloc


def sample_lines(
    lines: Sequence[dict[str, Any]], n: int = N_LINES, seed: int = SEED
) -> list[dict[str, Any]]:
    by: dict[str, list[dict[str, Any]]] = {}
    for x in lines:
        by.setdefault(str(x["line"]["section"]), []).append(x)
    alloc = allocate({s: len(v) for s, v in by.items()}, n)
    rng = random.Random(seed)
    out = []
    for s in sorted(by, key=lambda s: SECTIONS.index(s) if s in SECTIONS else len(SECTIONS)):
        out += rng.sample(by[s], alloc[s])
    return out


def key_of(x: Mapping[str, Any]) -> str:
    return f"{x['name']}--{x['line']['line_id']}"


# ---------------------------------------------------------------------- judge items


def line_sentence(line: Mapping[str, Any]) -> str:
    """The line as the judge's sentence: its text, plus a literature line's verified quote."""
    text = str(line.get("text") or "")
    quote = line.get("quote")
    if isinstance(quote, dict) and quote.get("sentence"):
        text += f' Quote ({quote.get("identifier")}): "{quote["sentence"]}"'
    elif isinstance(quote, str) and quote:
        text += f' Quote: "{quote}"'
    return text


def no_output(call: Mapping[str, Any] | None) -> str | None:
    """Why a cited call has no logged output to judge against (None when it has one)."""
    if call is None:
        return "no logged tool call"
    out = call.get("outputs")
    if not out:
        return "no outputs"
    status = out.get("status") if isinstance(out, dict) else None
    if status in NO_OUTPUT:
        return f"status {status}"
    return None


def raw_call(call: Mapping[str, Any]) -> str:
    return json.dumps(
        {
            "tool_call_id": call.get("id"),
            "tool": call.get("tool"),
            "inputs": call.get("inputs"),
            "outputs": call.get("outputs"),
        },
        ensure_ascii=False,
        default=str,
    )


def line_evidence(x: Mapping[str, Any]) -> Evidence:
    call = x["call"]
    ev = Evidence()
    text, cut = _cut(raw_call(call))
    ev.truncated += cut
    ev.items.append({"id": str(call.get("id")), "kind": "tool output", "content": text})
    return ev


def line_items(sample: Sequence[Mapping[str, Any]]) -> tuple[list[SummaryItem], list[dict]]:
    """(one SummaryItem per judgeable line, lines set apart with the reason)."""
    items, apart = [], []
    for x in sample:
        why = no_output(x["call"])
        line = x["line"]
        if why:
            apart.append({"key": key_of(x), "section": line["section"], "why": why})
            continue
        s = SentenceItem(
            sentence_id=str(line["line_id"]),
            text=line_sentence(line),
            cites=[str(line["tool_call_id"])],
            evidence=line_evidence(x),
        )
        items.append(SummaryItem(4, 1, key_of(x), x["item_id"], report_query(x["report"]), [s]))
    return items, apart


# ---------------------------------------------------------------------- report


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (math.nan, math.nan)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


_EXTRA = re.compile(r"(?i)\bENST\d+(?:\.\d+)?|\b[0-9a-f]{12}\b")


def line_tokens(x: Mapping[str, Any]) -> set[str]:
    """Distinctive tokens of a line's text (the team-failure analysis's record IDs and numbers,
    plus transcript IDs
    and 12-character file hashes); the quote is left out."""
    from analysis.posthoc_team_failures import sentence_tokens

    text = str(x["line"].get("text") or "")
    toks = sentence_tokens(text, x["report"].get("query"))
    return toks | {t.lower() for t in _EXTRA.findall(text)}


def missing_tokens(x: Mapping[str, Any]) -> tuple[list[str], list[str]]:
    """(tokens of the line not in its cited call, those of them found in another logged call of
    the same report). A code proxy for 'stated from a call the line does not cite'."""
    from analysis.posthoc_team_failures import _norm

    cited = _norm(raw_call(x["call"]))
    others = _norm(
        " ".join(
            raw_call(c)
            for c in x["report"].get("tool_calls") or []
            if str(c.get("id")) != str(x["call"].get("id"))
        )
    )
    miss = sorted(t for t in line_tokens(x) if t not in cited)
    return miss, [t for t in miss if t in others]


CAUSES = (
    "judge failed",
    "output cut",
    "stated from another call",
    "identifier reformatted",
    "fixed collector wording",
)


def cause(row: Mapping[str, Any], judge: str) -> str | None:
    """Why `judge` did not mark a line supported, by code (first match wins):
    - judge failed: its answer could not be read (`judge_failed`);
    - output cut: the cited output is longer than the judge's size cap;
    - stated from another call: a token of the line is not in the cited call but is in another
      call of the same report, or a literature line says "no LitVar2 entry" (LitVar2's search
      is a separate call; verify_citation only checks the quote);
    - identifier reformatted: every missing token is a ClinVar VCV accession whose VariationID
      is in the cited call;
    - fixed collector wording: the rest (template caveats such as "kept separate from impact").
    None when the judge marked it supported."""
    verdict = row["verdicts"].get(judge)
    if verdict in (None, "supported"):
        return None
    if verdict == "judge_failed":
        return "judge failed"
    if row["cut"]:
        return "output cut"
    if row["in_other_calls"] or "no LitVar2 entry" in str(row["line"]):
        return "stated from another call"
    miss = row["not_in_cited"]
    if miss and all(re.fullmatch(r"vcv0*(\d+)", t) for t in miss):
        return "identifier reformatted"
    return "fixed collector wording"


def cause_rows(rows: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    out = []
    for judge in ("gemini", "opus"):
        n = Counter(cause(r, judge) for r in rows)
        for c in CAUSES:
            by = Counter(str(r["section"]) for r in rows if cause(r, judge) == c)
            out.append({"judge": judge, "cause": c, "lines": n.get(c, 0), "by_section": dict(by)})
    return out


def record_in_kept(line: Mapping[str, Any], call: Mapping[str, Any]) -> bool:
    """Whether the line's record ID (its last part, e.g. '390' of 'EID390') is in the kept text."""
    kept = raw_call(call)[:MAX_CHARS]
    rid = str(line.get("source_record_id") or "")
    probe = re.sub(r"^(EID|PMID:)", "", rid).split(":body:")[0]
    return bool(probe) and probe in kept


def excerpt(line: Mapping[str, Any], call: Mapping[str, Any], n: int = EXCERPT_CHARS) -> str:
    """Up to `n` characters of the raw call around the line's record ID (else its start)."""
    raw = raw_call(call)
    rid = str(line.get("source_record_id") or "")
    probe = re.sub(r"^(EID|PMID:)", "", rid).split(":body:")[0]
    at = raw.find(f'"{probe}"') if probe else -1
    if at < 0 and probe:
        at = raw.find(probe)
    start = max(0, at - n // 3) if at >= 0 else 0
    text = raw[start : start + n]
    return ("..." if start else "") + text + ("..." if start + n < len(raw) else "")


def verdicts_by_key(judged: Sequence[JudgedSummary]) -> dict[tuple[str, str], Any]:
    return {(j.judge, j.name): j.verdicts[0] for j in judged if j.verdicts}


def section_rows(
    sample: Sequence[Mapping[str, Any]],
    judged: Sequence[JudgedSummary],
    population: Mapping[str, int],
    judges: Sequence[str] = ("gemini", "opus"),
) -> list[dict[str, Any]]:
    """Share supported by section and pooled (weighted by section size), per judge; with the
    size-cap-cut lines left out as well."""
    v = verdicts_by_key(judged)
    cut = {key_of(x) for x in sample if x["call"] and len(raw_call(x["call"])) > MAX_CHARS}
    rows = []
    for judge in judges:
        pooled_w = pooled_wx = 0.0
        for sec in [*SECTIONS, "all"]:
            xs = [x for x in sample if sec == "all" or x["line"]["section"] == sec]
            keys = [key_of(x) for x in xs if (judge, key_of(x)) in v]
            if not xs:
                continue
            k = sum(v[(judge, q)].verdict == "supported" for q in keys)
            kept = [q for q in keys if q not in cut]
            kx = sum(v[(judge, q)].verdict == "supported" for q in kept)
            lo, hi = wilson(k, len(keys))
            row = {
                "judge": judge,
                "section": sec,
                "population": population.get(sec, sum(population.values())),
                "judged": len(keys),
                "supported": k,
                "pct": round(100 * k / len(keys), 1) if keys else None,
                "ci95": f"{100 * lo:.1f}-{100 * hi:.1f}" if keys else "",
                "verdicts": dict(Counter(v[(judge, q)].verdict for q in keys)),
                "cut": sum(q in cut for q in keys),
                "pct_without_cut": round(100 * kx / len(kept), 1) if kept else None,
            }
            if sec != "all" and keys:
                w = population.get(sec, 0)
                pooled_w += w
                pooled_wx += w * k / len(keys)
            if sec == "all":
                row["pct_weighted"] = round(100 * pooled_wx / pooled_w, 1) if pooled_w else None
            rows.append(row)
    return rows


def unsupported(
    sample: Sequence[Mapping[str, Any]], judged: Sequence[JudgedSummary]
) -> list[dict[str, Any]]:
    """Every sampled line that a judge did not mark supported, with both verdicts."""
    v = verdicts_by_key(judged)
    judges = sorted({j for j, _ in v})
    out = []
    for x in sample:
        k = key_of(x)
        mine = {j: v[(j, k)] for j in judges if (j, k) in v}
        if not mine or all(m.verdict == "supported" for m in mine.values()):
            continue
        call = x["call"]
        out.append(
            {
                "key": k,
                "section": x["line"]["section"],
                "tool": call.get("tool"),
                "line": line_sentence(x["line"]),
                "verdicts": {j: m.verdict for j, m in mine.items()},
                "reasons": {j: m.reason for j, m in mine.items()},
                "cut": len(raw_call(call)) > MAX_CHARS,
                "record_in_kept": record_in_kept(x["line"], call),
                "excerpt": excerpt(x["line"], call),
                "not_in_cited": missing_tokens(x)[0],
                "in_other_calls": missing_tokens(x)[1],
            }
        )
    return out


def unsupported_md(rows: Sequence[Mapping[str, Any]], title: str, intro: str) -> str:
    parts = [f"# {title}\n\n{intro}\n"]
    for i, r in enumerate(rows, 1):
        verdicts = "; ".join(
            f"{j}: {r['verdicts'][j]}" + (f" ({cause(r, j)})" if cause(r, j) else "")
            for j in sorted(r["verdicts"])
        )
        cut = ""
        if r["cut"]:
            where = "inside" if r["record_in_kept"] else "not in"
            cut = f" (output cut by the size cap; record ID {where} the kept text)"
        tokens = ""
        if r.get("not_in_cited"):
            tokens = (
                f"- Line tokens not in the cited call: {', '.join(r['not_in_cited'])}"
                f" (in another call of the report: {', '.join(r['in_other_calls']) or 'none'})\n"
            )
        reasons = "".join(f"- {j} reason: {r['reasons'][j]}\n" for j in sorted(r["reasons"]))
        parts.append(
            f"\n## {i}. {r['key']} ({r['section']}, {r['tool']})\n\n"
            f"- Verdicts: {verdicts}{cut}\n{reasons}{tokens}"
            f"\n**Line:** {r['line']}\n\n**Tool output excerpt:**\n\n```\n{r['excerpt']}\n```\n"
        )
    return "".join(parts)


# ---------------------------------------------------------------------- driver

# Mean output tokens per judge request in the test runs (run 1, both judges; about 3.8
# sentences each), a conservative estimate for one-sentence requests.
OUT_TOKENS = {"gemini": 1073, "opus": 430}
MODELS = {"gemini": "gemini-4-carbon", "opus": "claude-opus-5-5"}


def load_sample(runs: Path, seed: int) -> tuple[list[dict[str, Any]], dict[str, int]]:
    lines = all_lines(load_results(runs / "s9-test" / "arms"))
    population = dict(Counter(str(x["line"]["section"]) for x in lines))
    return sample_lines(lines, N_LINES, seed), population


def request_cost(user: str, judge: str, out_tokens: int, on: Any) -> float:
    """Expected batch cost of one request with `out_tokens` output tokens (input tokens estimated
    as prompt characters / 4); with `out_tokens` 0, the guard's worst-case reservation."""
    from veritum.llm.prices import upper_bound_usd
    from veritum.scoring.judge import JUDGE_MAX_OUTPUT_TOKENS
    from veritum.scoring.judge_plan import request_tokens
    from veritum.scoring.measures import price_table_for, priced_model, usage_cost

    tokens = request_tokens(user)
    if out_tokens:
        usage = {"input_tokens": tokens, "output_tokens": out_tokens}
        return usage_cost(usage, MODELS[judge], batch=True, on=on)
    table = price_table_for(MODELS[judge], on)
    model = priced_model(table, MODELS[judge])
    return upper_bound_usd(table, model, tokens, JUDGE_MAX_OUTPUT_TOKENS, batch=True)


def plan(items: Sequence[SummaryItem], chunk: Mapping[str, int], on: Any) -> dict[str, Any]:
    out: dict[str, Any] = {"requests": len(items), "priced_on": str(on)}
    users = [it.user() for it in items]
    chars = [len(u) for u in users]
    out["prompt_chars_mean"] = round(sum(chars) / len(chars))
    for judge in ("gemini", "opus"):
        exp = sum(request_cost(u, judge, OUT_TOKENS[judge], on) for u in users)
        worst = [request_cost(u, judge, 0, on) for u in users]
        size = chunk[judge]
        jobs = [worst[i : i + size] for i in range(0, len(worst), size)]
        out[judge] = {
            "expected_usd": round(exp, 2),
            "expected_usd_if_output_x2": round(
                sum(request_cost(u, judge, 2 * OUT_TOKENS[judge], on) for u in users), 2
            ),
            "chunk": size,
            "jobs": len(jobs),
            "largest_job_reservation_usd": round(max(sum(j) for j in jobs), 2),
        }
    return out


def judge_lines(
    items: Sequence[SummaryItem],
    judge: str,
    label: str,
    opts: dict[str, Any],
    *,
    chunk: int,
    path: Path,
    max_usd: float,
    on: Any,
    ledger: Path | None,
) -> int:
    """Judge items in chunks (one batch each), appending to `path`; items already in `path` are
    skipped. Stops before a chunk when the cost under `label` plus the chunk's expected cost would
    pass `max_usd`."""
    from veritum.arms.runner import prefix_cost
    from veritum.scoring.cli import load_judgments, make_judge
    from veritum.scoring.judge import ReuseIndex, judge_summaries

    done = {j.name for j in load_judgments(path)} if path.is_file() else set()
    todo = [it for it in items if it.name not in done]
    index = ReuseIndex()
    measured: list[float] = []
    n = 0
    for i in range(0, len(todo), chunk):
        part = todo[i : i + chunk]
        spent = prefix_cost(label, ledger)
        need = sum(request_cost(it.user(), judge, OUT_TOKENS[judge], on) for it in part)
        if measured:  # after the first chunk: the measured mean cost per line, if higher
            need = max(need, len(part) * sum(measured) / len(measured))
        if spent + need > max_usd:
            print(f"stop: cost ${spent:.2f} under {label}; next chunk about ${need:.2f}")
            return 1
        backend = make_judge(judge, label, opts)
        out = judge_summaries(part, backend, index)
        with path.open("a", encoding="utf-8") as f:
            for j in out:
                f.write(json.dumps(j.to_dict(), default=str) + "\n")
        n += len(out)
        measured += [j.cost_usd for j in out if j.requested and not j.cached]
        print(f"{judge}: {n + len(done)} of {len(items)} judged; ${prefix_cost(label, ledger):.2f}")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    import datetime as dt

    ap = argparse.ArgumentParser(description="Collector-line fidelity (post hoc)")
    ap.add_argument("step", choices=("sample", "plan", "judge", "report"))
    ap.add_argument("--runs", type=Path, default=Path("runs"))
    ap.add_argument("--out", type=Path, default=Path("runs/s13c"))
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--judge", choices=("gemini", "opus"))
    ap.add_argument("--prefix", default="s13c-test-judge")
    ap.add_argument("--batch-api", action="store_true")
    ap.add_argument(
        "--label-max-usd", type=float, help="cost limit per judge label (reserved before sending)"
    )
    ap.add_argument(
        "--max-usd", type=float, help="stop before the cost under the prefix passes this"
    )
    ap.add_argument("--chunk", type=int)
    ap.add_argument("--deadline", help="Gemini batch deadline (ISO; the deadline helper)")
    ap.add_argument("--limit", type=int, help="judge only the first N lines (a dev check)")
    a = ap.parse_args(argv)
    on = dt.datetime.now(dt.UTC).date()
    chunks = {"gemini": 40, "opus": 30}
    if a.chunk and a.judge:
        chunks[a.judge] = a.chunk
    sample, population = load_sample(a.runs, a.seed)
    items, apart = line_items(sample)
    a.out.mkdir(parents=True, exist_ok=True)
    if a.step == "sample":
        info = {
            "seed": a.seed,
            "population": population,
            "allocated": dict(Counter(str(x["line"]["section"]) for x in sample)),
            "judgeable": len(items),
            "apart": apart,
            "cut": sum(len(raw_call(x["call"])) > MAX_CHARS for x in sample if x["call"]),
            "keys": [key_of(x) for x in sample],
        }
        (a.out / "sample.json").write_text(json.dumps(info, indent=1) + "\n", "utf-8")
        print(json.dumps({k: v for k, v in info.items() if k != "keys"}, indent=1))
        return 0
    if a.step == "plan":
        print(json.dumps(plan(items, chunks, on), indent=1))
        return 0
    if a.step == "judge":
        from veritum.scoring.gemini_judge import parse_deadline

        if a.judge is None or a.max_usd is None:
            ap.error("judge needs --judge and --max-usd")
        ledger = None
        if a.judge == "gemini":
            from veritum.llm import gemini as G

            ledger = G.cost_config().resolved_ledger_path()
        opts = {
            "batch": a.batch_api,
            "max_usd": a.label_max_usd,
            "effort": "medium",
            "deadline": parse_deadline(a.deadline) if a.deadline else None,
        }
        sub = items[: a.limit] if a.limit else items
        name = "dev" if a.limit else a.judge
        path = a.out / f"judgments-{name}.jsonl"
        label = f"{a.prefix}-{a.judge}" + ("-dev" if a.limit else "")
        return judge_lines(
            sub,
            a.judge,
            label,
            opts,
            chunk=chunks[a.judge],
            path=path,
            max_usd=a.max_usd,
            on=on,
            ledger=ledger,
        )
    from veritum.scoring.cli import load_judgments

    judged = [
        j
        for name in ("gemini", "opus")
        if (a.out / f"judgments-{name}.jsonl").is_file()
        for j in load_judgments(a.out / f"judgments-{name}.jsonl")
    ]
    rows = section_rows(sample, judged, population)
    bad = unsupported(sample, judged)
    cut = [x for x in sample if x["call"] and len(raw_call(x["call"])) > MAX_CHARS]
    result = {
        "seed": a.seed,
        "population": population,
        "sample": len(sample),
        "judged": len(items),
        "apart": apart,
        "cut": {
            "lines": len(cut),
            "by_section": dict(Counter(str(x["line"]["section"]) for x in cut)),
            "record_in_kept": sum(record_in_kept(x["line"], x["call"]) for x in cut),
        },
        "sections": rows,
        "not_supported": len(bad),
        "causes": cause_rows(bad),
        "not_supported_by_judge": {
            j: sum(r["verdicts"].get(j, "supported") != "supported" for r in bad)
            for j in ("gemini", "opus")
        },
        "agreement": agreement(sample, judged),
        "judge_cost_usd": {
            j: round(sum(x.cost_usd for x in judged if x.judge == j), 4) for j in ("gemini", "opus")
        },
    }
    (a.out / "s13c-results.json").write_text(json.dumps(result, indent=1) + "\n", "utf-8")
    (a.out / "s13c-not-supported.md").write_text(
        unsupported_md(
            bad,
            "Collector-line fidelity: sampled arm-4 lines not marked supported (post hoc)",
            f"Test run 1, test slice; {len(sample)} lines stratified by section (seed {a.seed}). "
            "Each line was judged against the raw logged output of the tool call it cites. "
            f"Excerpts are up to {EXCERPT_CHARS} characters of that call, around the line's "
            "record ID.",
        ),
        "utf-8",
    )
    print(json.dumps({k: v for k, v in result.items() if k != "sections"}, indent=1))
    return 0


def agreement(
    sample: Sequence[Mapping[str, Any]], judged: Sequence[JudgedSummary]
) -> dict[str, int]:
    """Supported / not supported under each judge, for lines both judged."""
    v = verdicts_by_key(judged)
    out: Counter[str] = Counter()
    for x in sample:
        k = key_of(x)
        if ("gemini", k) in v and ("opus", k) in v:
            g = v[("gemini", k)].verdict == "supported"
            o = v[("opus", k)].verdict == "supported"
            out[f"gemini_{'s' if g else 'n'}_opus_{'s' if o else 'n'}"] += 1
    return dict(out)


if __name__ == "__main__":
    raise SystemExit(main())
