"""Audit sheets for the authors' hand checks of the main test runs.

1. **Sentences** (`audit_sentences.md`, key `audit_sentences_key.tsv`): `n` summary sentences
   (100 in the main test runs), random with a recorded seed, stratified by arm (equal shares of arms
   1, 2, 3 and 5) over the run both judges judged (run 1). Eligible: sentences with a verdict from
   each of the two judges (not `judge_failed`, not decided by code). The sheet shows each sentence
   and its cited lines (text and quote) in a shuffled order, never the arm, run or a verdict; the
   key holds those.
2. **Extra literature lines** (`audit_literature.md`, key `audit_literature_key.tsv`): `n`
   literature lines (50 in the main test runs) of the collector's reports (arm 4) whose PMID is not
   among the variant's curated-record PMIDs (the v4 references' literature list: the CIViC items'
   PMIDs, exact and broader), random with a recorded seed, with the quote and PMID.

The seeds and counts go to `audit_seed.json`. Nothing is sent to any model.
"""

from __future__ import annotations

import json
import random
import re
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from veritum.arms.schema import ArmResult
from veritum.scoring.judge import CODE_CHECKER, JUDGE_FAILED, JudgedSummary
from veritum.scoring.references import load_references

PMID = re.compile(r"PMID:(\d+)")


def _quote(line: dict[str, Any]) -> str:
    q = line.get("quote")
    if isinstance(q, dict):
        return str(q.get("sentence") or "")
    return str(q or "")


def _cited_lines(report: dict[str, Any], cites: Sequence[str]) -> list[dict[str, str]]:
    lines = {str(x.get("line_id")): x for x in report.get("lines") or []}
    out = []
    for c in cites:
        line = lines.get(str(c))
        out.append(
            {"line_id": str(c), "text": str((line or {}).get("text") or "(no such line)"),
             "quote": _quote(line or {})}
        )  # fmt: skip
    return out


def sentence_sheet(
    results: Sequence[ArmResult],
    judged: Sequence[JudgedSummary],
    judges: tuple[str, str],
    *,
    n: int = 100,
    arms: Sequence[int] = (1, 2, 3, 5),
    run: int = 1,
    seed: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    """(sheet rows, key rows, counts) of the stratified sentence sample."""
    verdicts: dict[tuple[int, int, str, str], dict[str, str]] = {}
    for j in judged:
        for v in j.verdicts:
            if v.judge == CODE_CHECKER or v.verdict == JUDGE_FAILED or v.judge not in judges:
                continue
            verdicts.setdefault((v.arm, v.run, v.name, v.sentence_id), {})[v.judge] = v.verdict
    by_result = {(r.arm, r.run, r.name): r for r in results if r.report is not None}
    rng = random.Random(seed)
    quota = n // len(arms)
    picked: list[tuple[tuple[int, int, str, str], dict[str, Any]]] = []
    counts: dict[str, Any] = {"seed": seed, "run": run, "quota_per_arm": quota, "eligible": {}}
    for arm in arms:
        pool = []
        for (a, r, name, sid), vs in sorted(verdicts.items()):
            if a != arm or r != run or set(vs) != set(judges) or (a, r, name) not in by_result:
                continue
            report = by_result[(a, r, name)].report or {}
            sentence = next(
                (s for s in report.get("summary") or [] if s.get("sentence_id") == sid), None
            )
            if sentence is not None:
                pool.append(((a, r, name, sid), {"report": report, "sentence": sentence}))
        counts["eligible"][str(arm)] = len(pool)
        picked += rng.sample(pool, min(quota, len(pool)))
    rng.shuffle(picked)
    sheet, key = [], []
    for i, ((arm, r, name, sid), d) in enumerate(picked, 1):
        sheet_id = f"A{i:03d}"
        result = by_result[(arm, r, name)]
        sheet.append(
            {
                "sheet_id": sheet_id,
                "variant": str((d["report"].get("query") or {}).get("gene") or "")
                + " "
                + str((d["report"].get("query") or {}).get("protein_change") or ""),
                "sentence": str(d["sentence"].get("text") or ""),
                "cited": _cited_lines(d["report"], d["sentence"].get("cites") or []),
            }
        )
        key.append(
            {
                "sheet_id": sheet_id,
                "arm": arm,
                "run": r,
                "name": name,
                "item_id": result.item_id,
                "sentence_id": sid,
                **{f"verdict_{j}": verdicts[(arm, r, name, sid)][j] for j in judges},
            }
        )
    counts["picked"] = len(sheet)
    return sheet, key, counts


def literature_sheet(
    results: Sequence[ArmResult], folder: Path, *, n: int = 50, run: int = 1, seed: int
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    """(sheet rows, key rows, counts) of the extra-literature sample (arm 4, `run`)."""
    refs = load_references(folder)
    pool = []
    for r in sorted(results, key=lambda x: x.name):
        if r.arm != 4 or r.run != run or r.report is None:
            continue
        curated = {
            str(x.get("pmid"))
            for x in ((refs.get(r.item_id) or {}).get("literature") or [])
            if x.get("pmid")
        }
        for line in r.report.get("lines") or []:
            if line.get("section") != "literature":
                continue
            m = PMID.search(str(line.get("source_record_id") or ""))
            if m and m.group(1) not in curated:
                pool.append((r, line, m.group(1)))
    rng = random.Random(seed)
    picked = rng.sample(pool, min(n, len(pool)))
    sheet, key = [], []
    for i, (r, line, pmid) in enumerate(picked, 1):
        sheet_id = f"L{i:03d}"
        q = (r.report or {}).get("query") or {}
        sheet.append(
            {
                "sheet_id": sheet_id,
                "variant": f"{q.get('gene') or ''} {q.get('protein_change') or ''}".strip(),
                "pmid": pmid,
                "quote": _quote(line),
                "text": str(line.get("text") or ""),
            }
        )
        key.append(
            {"sheet_id": sheet_id, "run": r.run, "name": r.name, "item_id": r.item_id,
             "line_id": line.get("line_id"), "pmid": pmid}
        )  # fmt: skip
    return sheet, key, {"seed": seed, "run": run, "eligible": len(pool), "picked": len(sheet)}


def _tsv(rows: Sequence[dict[str, Any]]) -> str:
    if not rows:
        return ""
    cols = list(rows[0])
    body = ["\t".join(str(r.get(c, "")).replace("\t", " ") for c in cols) for r in rows]
    return "\n".join(["\t".join(cols), *body]) + "\n"


def write_sheets(
    out: Path,
    sentences: tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]],
    literature: tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]],
) -> dict[str, Any]:
    out.mkdir(parents=True, exist_ok=True)
    s_sheet, s_key, s_counts = sentences
    lines = ["# Audit sheet: summary sentences\n",
             "For each sentence: is everything it says stated by its cited lines?\n"]  # fmt: skip
    for row in s_sheet:
        lines.append(f"## {row['sheet_id']} ({row['variant']})\n\n> {row['sentence']}\n")
        for c in row["cited"]:
            quote = f'\n  - quote: "{c["quote"]}"' if c["quote"] else ""
            lines.append(f"- {c['line_id']}: {c['text']}{quote}")
        lines.append("\nVerdict: supported / unsupported / contradicted   Note:\n")
    (out / "audit_sentences.md").write_text("\n".join(lines) + "\n", "utf-8")
    (out / "audit_sentences_key.tsv").write_text(_tsv(s_key), "utf-8")
    l_sheet, l_key, l_counts = literature
    lines = ["# Audit sheet: extra literature lines\n",
             "For each line: does the quoted sentence concern this variant?\n"]  # fmt: skip
    for row in l_sheet:
        lines.append(
            f"## {row['sheet_id']} ({row['variant']}, PMID {row['pmid']})\n\n"
            f"> {row['quote']}\n\n{row['text']}\n\nRelevant: yes / no   Note:\n"
        )
    (out / "audit_literature.md").write_text("\n".join(lines) + "\n", "utf-8")
    (out / "audit_literature_key.tsv").write_text(_tsv(l_key), "utf-8")
    seeds = {"sentences": s_counts, "literature": l_counts}
    (out / "audit_seed.json").write_text(json.dumps(seeds, indent=2) + "\n", "utf-8")
    return seeds
