"""Single-agent selector (post hoc, exploratory): dev diagnostics of arm 9 ("agent selects, code
writes") on the dev slice. No model call: reads saved results only.

    PYTHONPATH=. uv run python -m analysis.posthoc_selector --arms runs/s14-dev-t0/arms \
        --base runs/s13-dev-base/arms --out runs/s14/part-a --name s14-dev-t0

`--arms` holds `lines/run1` (the selector and render step), `arm9/run1` and `arm10/run1` (9a);
`--base` holds arms 2 and 4 of the same variants (the multi-agent team's dev run). Writes
`<out>/<name>.json` and `<out>/<name>-tables.md`:
- per variant: turns, tool calls, cap hits, selections, drops, renderer gaps, lines;
- selections dropped by reason, renderer gaps by tool and reason;
- reference records by source: in the agent's tool outputs, selected, in arm 9's lines (and
  arm 4's lines, arm 2's tool outputs and report for comparison);
- all records (any source) in the agent's tool outputs vs selected vs written;
- cost per variant-run (selector, summary pipeline for 9 and 9a) and a batch projection;
- summary-pipeline outcomes for arms 9 and 9a; one example report.
"""

from __future__ import annotations

import argparse
import json
import statistics
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from analysis.common import md_table, pct
from veritum.arms.schema import ArmResult, load_results
from veritum.scoring import measures as M
from veritum.scoring import references as REF
from veritum.scoring.records import keys_in_text, line_keys

ARM9, ARM9A = 9, 10
NAMES = {2: "2", 4: "4", ARM9: "9", ARM9A: "9a"}
SKIP_TOOLS = frozenset({"knowledge_batch", "collector_note"})


def load_lines(folder: Path) -> list[ArmResult]:
    """The saved selector-and-render results (`<arms>/lines/run<k>/*.json`)."""
    return [
        ArmResult.model_validate_json(p.read_text("utf-8"))
        for p in sorted(folder.glob("lines/run*/*.json"))
    ]


def _mean(xs: Sequence[float]) -> float | None:
    return round(statistics.fmean(xs), 2) if xs else None


# ---------------------------------------------------------------------- selector


def selector_rows(lines: Sequence[ArmResult]) -> list[dict[str, Any]]:
    """Per variant-run: turns, tool calls, cap hit, selections, drops, gaps, lines."""
    rows = []
    for r in lines:
        e = r.extra
        rows.append(
            {
                "variant": r.name,
                "status": r.status,
                "turns": e.get("turns"),
                "tool_calls": len((r.report or {}).get("tool_calls") or []),
                "cap_hit": bool(e.get("turns") and e.get("turns") >= e.get("max_turns", 25))
                or e.get("stop") not in (None, "end_turn"),
                "selections": len(e.get("selections") or []),
                "malformed": e.get("malformed_selections", 0),
                "dropped": len(e.get("dropped") or []),
                "gaps": len(e.get("gaps") or []),
                "rendered": len(e.get("rendered") or []),
                "lines": len((r.report or {}).get("lines") or []),
            }
        )
    return rows


def totals(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    n = len(rows)
    out: dict[str, Any] = {"variant_runs": n, "ok": sum(r["status"] == "ok" for r in rows)}
    for k in ("turns", "tool_calls", "selections", "dropped", "gaps", "rendered", "lines"):
        out[f"{k}_mean"] = _mean([float(r[k] or 0) for r in rows])
        out[f"{k}_sum"] = sum(int(r[k] or 0) for r in rows)
    out["turns_max"] = max((int(r["turns"] or 0) for r in rows), default=0)
    out["cap_hits"] = sum(bool(r["cap_hit"]) for r in rows)
    out["malformed_sum"] = sum(int(r["malformed"] or 0) for r in rows)
    return out


def reason_rows(lines: Sequence[ArmResult], key: str) -> list[dict[str, Any]]:
    """Drops (`key` = dropped) or renderer gaps (`gaps`) by tool and reason."""
    c: Counter[tuple[str, str]] = Counter()
    for r in lines:
        for d in r.extra.get(key) or []:
            c[(str(d.get("tool") or d.get("family") or "?"), str(d.get("reason")))] += 1
    return [{"tool": t, "reason": why, "selections": n} for (t, why), n in c.most_common()]


# ---------------------------------------------------------------------- records


def call_keys(call: Mapping[str, Any]) -> set[str]:
    """Record keys in a logged call's outputs (as `analysis.team.call_keys`)."""
    outputs = call.get("outputs") or {}
    keys = keys_in_text(json.dumps(outputs, ensure_ascii=False, default=str))
    for item in outputs.get("evidence") or [] if isinstance(outputs, Mapping) else []:
        if isinstance(item, Mapping):
            keys |= line_keys(
                str(item.get("source") or ""),
                str(item.get("source_record_id") or ""),
                text=str(item.get("description") or ""),
            )
    if call.get("tool") == "gnomad_lookup" and outputs.get("status") == "found":
        keys.add("gnomad:found")
    return keys


def tool_output_keys(report: Mapping[str, Any]) -> set[str]:
    out: set[str] = set()
    for call in report.get("tool_calls") or []:
        if call.get("tool") not in SKIP_TOOLS:
            out |= call_keys(call)
    return out


def selected_keys(result: ArmResult) -> set[str]:
    """Record keys of the agent's selections (a gnomAD selection counts only on a found call)."""
    calls = {c["id"]: c for c in (result.report or {}).get("tool_calls") or []}
    out: set[str] = set()
    for s in result.extra.get("selections") or []:
        keys = line_keys(str(s["source"]), str(s["source_record_id"]))
        if "gnomad:found" in keys:
            call = calls.get(str(s["tool_call_id"])) or {}
            if (call.get("outputs") or {}).get("status") != "found":
                keys.discard("gnomad:found")
        out |= keys
    return out


def record_rows(
    lines: Sequence[ArmResult],
    base: Sequence[ArmResult],
    folder: Path,
    aliases: Mapping[str, str] | None = None,
) -> list[dict[str, Any]]:
    """Per source (and code-retrievable, all): reference records; in arm 9's agent's tool
    outputs, selected by it, in arm 9's lines; in arm 4's lines; in arm 2's tool outputs and
    report (pooled over variant-runs; MaveDB only where its status is known)."""
    refs = REF.load_references(folder)
    by_arm: dict[int, dict[str, ArmResult]] = defaultdict(dict)
    for r in base:
        by_arm[r.arm][r.item_id] = r
    cols = ("records", "9_tools", "9_selected", "9_lines", "4_lines", "2_tools", "2_report")
    cells: dict[str, Counter[str]] = defaultdict(Counter)
    for r in lines:
        if r.report is None or r.item_id not in refs:
            continue
        item = refs[r.item_id]
        have = {
            "9_tools": tool_output_keys(r.report),
            "9_selected": selected_keys(r),
            "9_lines": M.report_record_keys(r.report, aliases),
        }
        a4, a2 = by_arm[4].get(r.item_id), by_arm[2].get(r.item_id)
        have["4_lines"] = M.report_record_keys(a4.report, aliases) if a4 and a4.report else set()
        have["2_tools"] = tool_output_keys(a2.report) if a2 and a2.report else set()
        have["2_report"] = M.report_record_keys(a2.report, aliases) if a2 and a2.report else set()
        for rec in REF.ref_records(item):
            if rec.source == "mavedb" and not REF.mavedb_known(item):
                continue
            groups = [rec.source, "all"]
            if rec.source in REF.CODE_RETRIEVABLE:
                groups.append("code_retrievable")
            for g in groups:
                cells[g]["records"] += 1
                for col, keys in have.items():
                    cells[g][col] += rec.key in keys
    rows = []
    for g in sorted(cells):
        c = cells[g]
        row: dict[str, Any] = {"source": g}
        for col in cols:
            row[col] = c[col]
        for col in cols[1:]:
            row[f"{col}_pct"] = pct(c[col], c["records"])
        rows.append(row)
    return rows


def all_record_rows(lines: Sequence[ArmResult]) -> list[dict[str, Any]]:
    """Any-source records per variant-run: in the agent's tool outputs, selected, in lines."""
    rows = []
    for r in lines:
        report = r.report or {}
        tools = tool_output_keys(report)
        sel = selected_keys(r)
        written = M.report_record_keys(report, None)
        rows.append(
            {
                "variant": r.name,
                "in_tool_outputs": len(tools),
                "selected": len(sel),
                "selected_and_in_outputs": len(sel & tools),
                "in_lines": len(written),
                "outputs_not_selected": len(tools - sel),
            }
        )
    return rows


# ---------------------------------------------------------------------- cost and summary outcomes


def cost_rows(
    lines: Sequence[ArmResult], summaries: Sequence[ArmResult], batch_factor: float = 0.5
) -> list[dict[str, Any]]:
    """Per stage: variant-runs, cost, cost per variant-run, and the projected cost per
    variant-run on the batch API (`batch_factor` of the non-batch rows)."""
    stages: dict[str, list[ArmResult]] = {"selector": list(lines)}
    for r in summaries:
        stages.setdefault(f"summary arm {NAMES.get(r.arm, r.arm)}", []).append(r)
    rows = []
    for stage, rs in stages.items():
        cost = sum(u.cost_usd for r in rs for u in r.usage)
        projected = sum(u.cost_usd * (1 if u.batch else batch_factor) for r in rs for u in r.usage)
        n = len(rs)
        rows.append(
            {
                "stage": stage,
                "variant_runs": n,
                "cost_usd": round(cost, 4),
                "per_variant_run": round(cost / n, 4) if n else None,
                "batch_projection_per_variant_run": round(projected / n, 4) if n else None,
            }
        )
    return rows


def s5_rows(summaries: Sequence[ArmResult]) -> list[dict[str, Any]]:
    rows = []
    for arm, rs in sorted(M.by_arm(summaries).items()):
        actions: Counter[str] = Counter()
        for r in rs:
            actions.update(r.extra.get("actions") or {})
        sentences = [len((r.report or {}).get("summary") or []) for r in rs]
        rows.append(
            {
                "arm": NAMES.get(arm, arm),
                "variant_runs": len(rs),
                "ok": sum(r.status == "ok" for r in rs),
                "sentences": sum(sentences),
                "sentences_per_report": _mean([float(x) for x in sentences]),
                "verifier_flags": sum(int(r.extra.get("verifier_flags") or 0) for r in rs),
                "unresolved": sum(len(r.extra.get("unresolved") or []) for r in rs),
                **{f"action_{k}": v for k, v in sorted(actions.items())},
            }
        )
    return rows


def example_report(result: ArmResult) -> str:
    """One arm-9 report as Markdown: lines, then the summary with its cites."""
    report = result.report or {}
    q = report.get("query") or {}
    out = [
        f"### {q.get('gene')} {q.get('protein_change')} ({report.get('cancer_type')}), "
        f"{result.name}",
        "",
        "| line | section | source | record | direction | match | text |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for x in report.get("lines") or []:
        text = str(x.get("text") or "").replace("|", "/")
        out.append(
            f"| {x['line_id']} | {x['section']} | {x['source']} | {x['source_record_id']} | "
            f"{x['direction']} | {x['cancer_type_match']} | {text} |"
        )
    out += ["", "Summary:", ""]
    for s in report.get("summary") or []:
        out.append(f"- {s['sentence_id']} [{', '.join(s.get('cites') or [])}] {s['text']}")
    return "\n".join(out) + "\n"


# ---------------------------------------------------------------------- report


def analyse(
    lines: Sequence[ArmResult],
    summaries: Sequence[ArmResult],
    base: Sequence[ArmResult],
    folder: Path,
    aliases: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    per_variant = selector_rows(lines)
    comparable = [*[r.model_copy(update={"arm": ARM9}) for r in lines], *base]
    return {
        "variants": sorted({r.item_id for r in lines}),
        "per_variant": per_variant,
        "totals": totals(per_variant),
        "dropped": reason_rows(lines, "dropped"),
        "gaps": reason_rows(lines, "gaps"),
        "records": record_rows(lines, base, folder, aliases),
        "all_records": all_record_rows(lines),
        "completeness": [
            row
            for row in M.completeness_rows(
                [r for r in comparable if r.arm in (2, 4, ARM9)], folder, aliases
            )
            if row["level"] == "all"
        ],
        "cost": cost_rows(lines, summaries),
        "s5": s5_rows(summaries),
        "sections": section_rows(lines, base),
    }


def section_rows(lines: Sequence[ArmResult], base: Sequence[ArmResult]) -> list[dict[str, Any]]:
    """Lines per section: arm 9 vs arm 4 (pooled)."""
    c: dict[str, Counter[str]] = defaultdict(Counter)
    for name, rs in (("9", lines), ("4", [r for r in base if r.arm == 4])):
        for r in rs:
            for x in (r.report or {}).get("lines") or []:
                c[str(x.get("section"))][name] += 1
    return [{"section": s, "arm 9": c[s]["9"], "arm 4": c[s]["4"]} for s in sorted(c)]


def tables(data: Mapping[str, Any], name: str) -> str:
    t = data["totals"]
    parts = [
        f"# Single-agent selector: arm 9 on the dev slice ({name}; post hoc, exploratory)",
        "",
        f"Variants: {len(data['variants'])}. Totals: {json.dumps(t)}",
        "",
        "## Per variant",
        "",
        md_table(data["per_variant"]),
        "## Selections dropped (by tool and reason)",
        "",
        md_table(data["dropped"]),
        "## Renderer gaps (by tool and reason)",
        "",
        md_table(data["gaps"]),
        "## Reference records: in tool outputs vs selected vs in lines",
        "",
        md_table(data["records"]),
        "## Any-source records per variant-run",
        "",
        md_table(data["all_records"]),
        "## Completeness by source (all levels)",
        "",
        md_table(data["completeness"]),
        "## Lines per section (pooled)",
        "",
        md_table(data["sections"]),
        "## Cost",
        "",
        md_table(data["cost"]),
        "## Summary-pipeline outcomes",
        "",
        md_table(data["s5"]),
    ]
    return "\n".join(parts)


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Arm 9 dev diagnostics (post hoc; no model call)")
    ap.add_argument("--arms", type=Path, required=True, help="Arm 9 output folder")
    ap.add_argument("--base", type=Path, required=True, help="Arms 2 and 4, same variants")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--name", default="s14-dev")
    ap.add_argument("--example", default=None, help="Variant name of the example report")
    ap.add_argument("--references", type=Path, default=None, help="Default: the frozen v4")
    a = ap.parse_args(argv)
    from veritum.arms.inputs import benchmark_dir

    folder = a.references or benchmark_dir()
    lines = load_lines(a.arms)
    summaries = [r for r in load_results(a.arms) if r.arm in (ARM9, ARM9A)]
    ids = {r.item_id for r in lines}
    base = [r for r in load_results(a.base) if r.arm in (2, 4) and r.item_id in ids]
    data = analyse(lines, summaries, base, folder, M.fda_aliases())
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / f"{a.name}.json").write_text(json.dumps(data, indent=1) + "\n", "utf-8")
    md = tables(data, a.name)
    nine = {r.name: r for r in summaries if r.arm == ARM9 and r.status == "ok"}
    if nine:
        pick = nine.get(a.example or "") or next(iter(nine.values()))
        md += "\n## Example arm-9 report\n\n" + example_report(pick)
    (a.out / f"{a.name}-tables.md").write_text(md + "\n", "utf-8")
    print(f"wrote {a.out / (a.name + '.json')} and {a.name}-tables.md")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
