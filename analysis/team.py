"""Multi-agent team arm (arm 6; exploratory, added after the main results): diagnostics on dev
runs, and the subset and size-cap rules used on the test slice. No model call: reads saved arm
results only.

    PYTHONPATH=. uv run python -m analysis.team --arms runs/s13-dev/arms --out runs/s13-dev

Writes `<out>/s13-dev.json` and `<out>/s13-dev-tables.md`:
- per agent and stage (arm 6): variants, turns, tool calls, cap hits, tokens, cost;
- cost per variant-run of arms 2 and 6;
- completeness by source (the frozen `completeness_rows`, v4 references) for arms 2, 4 and 6;
- diagnostics for arms 2 and 6: the share of reference records present in the
  arm's own tool outputs vs in its report (by source), literature-tool calls per variant,
  turns per agent;
- unresolved citations: summary sentences with a cited line or tool call that cannot be
  resolved (the scorer's `evidence_for`, no judge).
"""

from __future__ import annotations

import argparse
import json
import re
import statistics
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

from analysis.common import md_table, pct
from veritum.arms.schema import ArmResult, load_results
from veritum.scoring import measures as M
from veritum.scoring import references as REF
from veritum.scoring.records import keys_in_text, line_keys, report_line_keys
from veritum.scoring.resolve import evidence_for

LITERATURE_TOOLS = frozenset(
    {
        "litvar_lookup",
        "pubmed_search",
        "pubmed_fetch",
        "europepmc_search",
        "europepmc_fulltext",
        "preprint_search",
        "extract_passages",
        "verify_citation",
    }
)
Key = tuple[int, int, str, str]  # (arm, run, name, sentence_id)
TOKENS = (
    "input_tokens",
    "output_tokens",
    "cache_write_5m_tokens",
    "cache_write_1h_tokens",
    "cache_read_tokens",
)


def _mean(xs: Sequence[float]) -> float | None:
    return round(statistics.fmean(xs), 2) if xs else None


# ---------------------------------------------------------------------- agents and cost


def agent_rows(results: Sequence[ArmResult]) -> list[dict[str, Any]]:
    """Arm 6, per agent (stage 1 specialists, stage 2 writer): variant-runs, turns, tool
    calls, cap hits, tokens and cost (sums over variant-runs; means per variant-run)."""
    six = [r for r in results if r.arm == 6]
    roles: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in six:
        for role, a in (r.extra.get("agents") or {}).items():
            roles[role].append(a)
    rows = []
    for role, items in roles.items():
        usage = [u for r in six for u in r.usage if u.role == f"arm6-{role}"]
        rows.append(
            {
                "stage": 1,
                "agent": role,
                "variant_runs": len(items),
                "turns_mean": _mean([a["turns"] for a in items]),
                "turns_max": max(a["turns"] for a in items),
                "tool_calls_mean": _mean([a["tool_uses"] for a in items]),
                "cap_hits": sum(bool(a["cap_hit"]) for a in items),
                "errors": sum(a["stop"] != "end_turn" for a in items),
                "lines_mean": _mean([a["lines"] for a in items]),
                **{k: sum(getattr(u, k) for u in usage) for k in TOKENS},
                "cost_usd": round(sum(u.cost_usd for u in usage), 4),
                "cost_per_variant_run": round(sum(u.cost_usd for u in usage) / len(items), 4),
            }
        )
    writer = [u for r in six for u in r.usage if u.role == "arm6-writer"]
    if writer:
        rows.append(
            {
                "stage": 2,
                "agent": "writer",
                "variant_runs": len(writer),
                "turns_mean": 1.0,
                "turns_max": 1,
                "tool_calls_mean": 0.0,
                "cap_hits": 0,
                "errors": sum(
                    1
                    for r in six
                    if (r.extra.get("writer") or {}).get("stop") not in ("end_turn", None)
                ),
                "lines_mean": None,
                **{k: sum(getattr(u, k) for u in writer) for k in TOKENS},
                "cost_usd": round(sum(u.cost_usd for u in writer), 4),
                "cost_per_variant_run": round(sum(u.cost_usd for u in writer) / len(writer), 4),
            }
        )
    return rows


def arm2_turn_rows(results: Sequence[ArmResult]) -> list[dict[str, Any]]:
    """Arm 2 per run: variant-runs, turns and tool calls per variant, turn-cap hits."""
    rows = []
    for run in sorted({r.run for r in results}):
        rs = [r for r in results if r.run == run]
        turns = [int(r.extra.get("turns") or 0) for r in rs]
        rows.append(
            {
                "run": run,
                "variant_runs": len(rs),
                "turns_mean": _mean([float(t) for t in turns]),
                "turns_max": max(turns, default=0),
                "tool_calls_mean": _mean([float(r.extra.get("tool_uses") or 0) for r in rs]),
                "cap_hits": sum(str(r.extra.get("stop", "")).startswith("max_turns") for r in rs),
            }
        )
    return rows


def cost_rows(results: Sequence[ArmResult]) -> list[dict[str, Any]]:
    """Per arm: variant-runs, ok, errors, cost per variant-run (as charged: batch or not)."""
    rows = []
    for arm, rs in sorted(M.by_arm(results).items()):
        cost = sum(u.cost_usd for r in rs for u in r.usage)
        rows.append(
            {
                "arm": arm,
                "variant_runs": len(rs),
                "ok": sum(r.status == "ok" for r in rs),
                "errors": sum(r.status == "error" for r in rs),
                "cost_usd": round(cost, 4),
                "cost_per_variant_run": round(cost / len(rs), 4) if rs else None,
                "batch_share": pct(
                    sum(u.batch for r in rs for u in r.usage), sum(len(r.usage) for r in rs)
                ),
            }
        )
    return rows


# ---------------------------------------------------------------------- diagnostics


def call_keys(call: Mapping[str, Any]) -> set[str]:
    """Record keys in one logged tool call's outputs: each evidence item read as a line (its
    source, record ID and description), plus every record ID written anywhere in the output."""
    outputs = call.get("outputs") or {}
    keys = keys_in_text(json.dumps(outputs, ensure_ascii=False, default=str))
    for item in outputs.get("evidence") or [] if isinstance(outputs, Mapping) else []:
        if isinstance(item, Mapping):
            keys |= line_keys(
                str(item.get("source") or ""),
                str(item.get("source_record_id") or ""),
                text=str(item.get("description") or ""),
            )
    return keys


def tool_output_keys(report: Mapping[str, Any]) -> set[str]:
    out: set[str] = set()
    for call in report.get("tool_calls") or []:
        out |= call_keys(call)
    return out


def presence_rows(
    results: Sequence[ArmResult],
    folder: Path,
    arms: Iterable[int] = (2, 6),
    aliases: Mapping[str, str] | None = None,
) -> list[dict[str, Any]]:
    """Per arm and source: reference records, how many are in the arm's own tool outputs and
    how many in its report (pooled over variant-runs; MaveDB only where its status is known)."""
    refs = REF.load_references(folder)
    cells: dict[tuple[int, str], list[int]] = defaultdict(lambda: [0, 0, 0])
    for r in results:
        if r.arm not in set(arms) or r.report is None or r.item_id not in refs:
            continue
        item = refs[r.item_id]
        in_tools = tool_output_keys(r.report)
        in_report = M.report_record_keys(r.report, aliases)
        for rec in REF.ref_records(item):
            if rec.source == "mavedb" and not REF.mavedb_known(item):
                continue
            for source in (rec.source, "all"):
                cell = cells[(r.arm, source)]
                cell[0] += 1
                cell[1] += rec.key in in_tools
                cell[2] += rec.key in in_report
    return [
        {
            "arm": arm,
            "source": source,
            "records": n,
            "in_tool_outputs": t,
            "in_tool_outputs_pct": pct(t, n),
            "in_report": k,
            "in_report_pct": pct(k, n),
        }
        for (arm, source), (n, t, k) in sorted(cells.items())
    ]


def literature_rows(
    results: Sequence[ArmResult], arms: Iterable[int] = (2, 6)
) -> list[dict[str, Any]]:
    """Per arm: tool calls and literature-tool calls per variant-run, literature lines."""
    rows = []
    for arm, rs in sorted(M.by_arm(results).items()):
        if arm not in set(arms):
            continue
        calls = [c for r in rs for c in (r.report or {}).get("tool_calls") or []]
        lit = [c for c in calls if c.get("tool") in LITERATURE_TOOLS]
        lines = [
            x
            for r in rs
            for x in (r.report or {}).get("lines") or []
            if x.get("section") == "literature"
        ]
        n = len(rs)
        rows.append(
            {
                "arm": arm,
                "variant_runs": n,
                "tool_calls_per_variant": round(len(calls) / n, 2) if n else None,
                "literature_calls_per_variant": round(len(lit) / n, 2) if n else None,
                "variants_with_literature_calls": sum(
                    any(
                        c.get("tool") in LITERATURE_TOOLS
                        for c in (r.report or {}).get("tool_calls") or []
                    )
                    for r in rs
                ),
                "literature_lines_per_variant": round(len(lines) / n, 2) if n else None,
            }
        )
    return rows


def unresolved_rows(
    results: Sequence[ArmResult], arms: Iterable[int] = (2, 6)
) -> list[dict[str, Any]]:
    """Per arm: lines, summary sentences, sentences with an unresolved citation (a cited line
    that is not in the output, a line citing no tool call, a tool call not logged)."""
    rows = []
    for arm, rs in sorted(M.by_arm(results).items()):
        if arm not in set(arms):
            continue
        sentences = unresolved = lines = 0
        for r in rs:
            report = r.report or {}
            lines += len(report.get("lines") or [])
            for s in report.get("summary") or []:
                sentences += 1
                cites = [str(c) for c in s.get("cites") or []]
                ev = evidence_for(arm, report, cites, None)
                unresolved += bool(ev.unresolved) or not cites
        rows.append(
            {
                "arm": arm,
                "variant_runs": len(rs),
                "lines_per_variant": round(lines / len(rs), 2) if rs else None,
                "sentences": sentences,
                "sentences_with_unresolved": unresolved,
                "unresolved_pct": pct(unresolved, sentences),
            }
        )
    return rows


# ---------------------------------------------------------------------- report


def analyse(
    results: Sequence[ArmResult], folder: Path, aliases: Mapping[str, str] | None = None
) -> dict[str, Any]:
    comparable = [r for r in results if r.arm in (2, 4, 6)]
    return {
        "variants": sorted({r.item_id for r in comparable}),
        "agents": agent_rows(comparable),
        "cost": cost_rows(comparable),
        "completeness": [
            row for row in M.completeness_rows(comparable, folder, aliases) if row["level"] == "all"
        ],
        "presence": presence_rows(comparable, folder, aliases=aliases),
        "literature": literature_rows(comparable),
        "unresolved": unresolved_rows(comparable),
    }


def completeness_table(rows: Sequence[Mapping[str, Any]]) -> str:
    """Sources as rows, arms as columns (found / records, recall %)."""
    arms = sorted({int(r["arm"]) for r in rows})
    sources = sorted({str(r["source"]) for r in rows})
    cell = {(r["arm"], r["source"]): r for r in rows}
    out = []
    for s in sources:
        row: dict[str, Any] = {"source": s}
        for a in arms:
            c = cell.get((a, s))
            row[f"arm {a}"] = f"{c['found']}/{c['records']} ({c['recall_pct']})" if c else ""
        out.append(row)
    return md_table(out)


def tables(data: Mapping[str, Any]) -> str:
    parts = [
        "# Multi-agent team: arm 6 on the dev slice",
        "",
        f"Variants: {len(data['variants'])}.",
        "",
        "## Arm 6 per agent and stage",
        "",
        md_table(data["agents"]),
        "## Cost per variant-run",
        "",
        md_table(data["cost"]),
        "## Completeness by source (all levels; found / records, recall %)",
        "",
        completeness_table(data["completeness"]),
        "## Reference records in the arm's own tool outputs vs in its report",
        "",
        md_table(data["presence"]),
        "## Literature-tool calls",
        "",
        md_table(data["literature"]),
        "## Unresolved citations (no judge)",
        "",
        md_table(data["unresolved"]),
    ]
    return "\n".join(parts)


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Arm 6 dev diagnostics (no model call)")
    ap.add_argument("--arms", type=Path, nargs="+", required=True, help="Saved arms folders")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--references", type=Path, default=None, help="Default: the frozen v4")
    ap.add_argument("--name", default="s13-dev")
    a = ap.parse_args(argv)
    from veritum.arms.inputs import benchmark_dir

    folder = a.references or benchmark_dir()
    results = [r for d in a.arms for r in load_results(d)]
    data = analyse(results, folder, M.fda_aliases())
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / f"{a.name}.json").write_text(json.dumps(data, indent=1) + "\n", "utf-8")
    (a.out / f"{a.name}-tables.md").write_text(tables(data) + "\n", "utf-8")
    print(f"wrote {a.out / (a.name + '.json')} and {a.name}-tables.md")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


# ---------------------------------------------------------------------- test-slice rules


def has_code_retrievable(item_refs: Mapping[str, Any]) -> bool:
    """The arm-6 subset rule: at least one code-retrievable reference record (CIViC, ClinVar with
    an expected section, Cancer Hotspots, MaveDB with known status, gnomAD with a record, FDA
    labels) in the frozen v4 references; the same records `completeness_obs` counts."""
    return any(
        rec.source in REF.CODE_RETRIEVABLE
        and (rec.source != "mavedb" or REF.mavedb_known(dict(item_refs)))
        for rec in REF.ref_records(dict(item_refs))
    )


def subset_ids(item_ids: Iterable[str], folder: Path) -> list[str]:
    """Item IDs (sorted) that meet the subset rule."""
    refs = REF.load_references(folder)
    return sorted({i for i in item_ids if i in refs and has_code_retrievable(refs[i])})


def _visible(key: str, shown: str) -> bool:
    """Whether a record key's ID is written in the text the judge was shown."""
    kind, _, rest = key.partition(":")
    text = shown.lower()
    if kind == "hotspot":
        gene, _, residue = rest.partition(":")
        return re.search(rf"{re.escape(gene.lower())}:[a-z*]?{residue}\b", text) is not None
    if kind == "gnomad":
        return "gnomad" in text
    return re.search(rf"(?<![\w-]){re.escape(rest.lower())}(?![\w-])", text) is not None


def cut_record_sentences(results: Sequence[ArmResult], arms: Iterable[int] = (2, 6)) -> set[Key]:
    """(arm, run, name, sentence_id) of summary sentences whose cited record was cut from the
    judge's view by the size cap (pre-specified before the arm-6 test runs): a sentence is
    left out when one of its cited lines has a record key that the full logged output of a tool
    call the line cites contains, while no such key's ID is written in what the judge was shown
    for that line's calls (the capped payload, cut at `resolve.MAX_CHARS`). Lines whose record
    is not in their calls' full outputs are not "cut" (that is a support question)."""
    out: set[Key] = set()
    for r in results:
        if r.arm not in set(arms) or r.report is None:
            continue
        report = r.report
        lines = {str(x["line_id"]): x for x in report.get("lines") or []}
        calls = {str(c.get("id")): c for c in report.get("tool_calls") or []}
        for s in report.get("summary") or []:
            cites = [str(c) for c in s.get("cites") or []]
            ev = evidence_for(r.arm, report, cites, None)
            shown_by_id = {str(i["id"]): str(i["content"]) for i in ev.items}
            for lid in cites:
                line = lines.get(lid)
                if line is None:
                    continue
                ids = [str(c) for c in line.get("citations") or [] if str(c) in calls]
                full: set[str] = set()
                for cid in ids:
                    full |= call_keys(calls[cid])
                keys = report_line_keys(line) & full
                shown = " ".join(shown_by_id.get(cid, "") for cid in ids)
                if keys and not any(_visible(k, shown) for k in keys):
                    out.add((r.arm, r.run, r.name, str(s["sentence_id"])))
                    break
    return out


def secondary_support_rows(
    judgments: Sequence[Mapping[str, Any]], cut: set[Key], arms: Iterable[int] = (2, 6)
) -> list[dict[str, Any]]:
    """Per judge, arm and run (and pooled over runs): citation support with and without the
    cut-record sentences (judge_failed sentences left out, as in the primary measure)."""
    cells: dict[tuple[str, int, int | None], list[int]] = defaultdict(lambda: [0, 0, 0, 0, 0])
    for j in judgments:
        arm = int(j["arm"])
        if arm not in set(arms):
            continue
        for v in j.get("verdicts") or []:
            if v.get("verdict") == "judge_failed":
                continue
            key = (arm, int(j["run"]), str(j["name"]), str(v["sentence_id"]))
            ok = v.get("verdict") == "supported"
            for run in (int(j["run"]), None):
                c = cells[(str(j["judge"]), arm, run)]
                c[0] += 1
                c[1] += ok
                if key in cut:
                    c[4] += 1
                else:
                    c[2] += 1
                    c[3] += ok
    return [
        {
            "judge": judge,
            "arm": arm,
            "run": "all" if run is None else run,
            "sentences": n,
            "supported_pct": pct(k, n),
            "cut_record_sentences": cut_n,
            "sentences_without_cut": n2,
            "supported_pct_without_cut": pct(k2, n2),
        }
        for (judge, arm, run), (n, k, n2, k2, cut_n) in sorted(
            cells.items(), key=lambda x: (x[0][0], x[0][1], -1 if x[0][2] is None else x[0][2])
        )
    ]
