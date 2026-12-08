"""Multi-agent selector (post hoc, exploratory): dev diagnostics of arm 11 (five specialists
select, code writes) beside arm 9 (one agent selects; dev run t2) and arm 4, on the same dev
variants. No model call: saved results only.

    PYTHONPATH=. uv run python -m analysis.posthoc_team_selector --arm11 runs/s14b-dev-t0/arms \
        --arm9 runs/s14-dev-t2/arms --base runs/s13-dev-base/arms --out runs/s14b/part-a \
        --name s14b-dev-t0

Uses `analysis.posthoc_selector`'s functions unchanged for each arm (records in tool outputs /
selected / in lines, drops, gaps, lines per section, cost, summary-pipeline outcomes) and adds
per-specialist rows for
arm 11. Writes `<out>/<name>.json` and `<out>/<name>-tables.md`.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from analysis import posthoc_selector
from analysis.common import md_table
from veritum.arms.schema import ArmResult, load_results
from veritum.scoring import measures as M


def agent_rows(lines: Sequence[ArmResult]) -> list[dict[str, Any]]:
    """Arm 11, per specialist: variant-runs, turns, tool calls, cap hits, selections, cost."""
    rows: dict[str, Counter[str]] = defaultdict(Counter)
    for r in lines:
        for role, a in (r.extra.get("agents") or {}).items():
            c = rows[role]
            c["variant_runs"] += 1
            c["turns"] += int(a.get("turns") or 0)
            c["tool_uses"] += int(a.get("tool_uses") or 0)
            c["cap_hits"] += bool(a.get("cap_hit"))
            c["errors"] += a.get("stop") != "end_turn"
            c["selections"] += int(a.get("selections") or 0)
            c["malformed"] += int(a.get("malformed_selections") or 0)
            c["cost_cents"] += round(100 * float(a.get("cost_usd") or 0), 4)
    out = []
    for role, c in rows.items():
        n = c["variant_runs"] or 1
        out.append(
            {
                "agent": role,
                "variant_runs": c["variant_runs"],
                "turns_mean": round(c["turns"] / n, 2),
                "tool_calls_mean": round(c["tool_uses"] / n, 2),
                "cap_hits": c["cap_hits"],
                "errors": c["errors"],
                "selections": c["selections"],
                "malformed": c["malformed"],
                "cost_usd": round(c["cost_cents"] / 100, 4),
            }
        )
    return out


def record_table(
    arms: Mapping[str, Sequence[ArmResult]],
    base: Sequence[ArmResult],
    folder: Path,
    aliases: Mapping[str, str] | None,
) -> list[dict[str, Any]]:
    """Per source: reference records; for each selector arm, in its tool outputs / selected /
    in its lines; arm 4's lines."""
    by: dict[str, dict[str, Any]] = {}
    for label, lines in arms.items():
        for row in posthoc_selector.record_rows(lines, base, folder, aliases):
            cell = by.setdefault(
                row["source"], {"source": row["source"], "records": row["records"]}
            )
            cell[f"{label} tools/sel/lines"] = (
                f"{row['9_tools']}/{row['9_selected']}/{row['9_lines']}"
            )
            cell["arm 4 lines"] = row["4_lines"]
    return [by[k] for k in sorted(by)]


def compare_rows(arms: Mapping[str, Sequence[ArmResult]]) -> list[dict[str, Any]]:
    """Totals per selector arm (posthoc_selector.totals) side by side."""
    out = []
    for label, lines in arms.items():
        t = posthoc_selector.totals(posthoc_selector.selector_rows(lines))
        extra = {
            "duplicates_across_specialists": sum(
                int(r.extra.get("duplicates_across_specialists") or 0) for r in lines
            )
        }
        out.append({"arm": label, **t, **extra})
    return out


def section_table(arms: Mapping[str, Sequence[ArmResult]], arm4: Sequence[ArmResult]) -> Any:
    c: dict[str, Counter[str]] = defaultdict(Counter)
    groups = {**arms, "arm 4": arm4}
    for label, rs in groups.items():
        for r in rs:
            for x in (r.report or {}).get("lines") or []:
                c[str(x.get("section"))][label] += 1
    return [{"section": s, **{k: c[s][k] for k in groups}} for s in sorted(c)]


def analyse(
    arm11: Path, arm9: Path, base_dir: Path, folder: Path, aliases: Mapping[str, str] | None
) -> dict[str, Any]:
    lines11 = posthoc_selector.load_lines(arm11)
    ids = {r.item_id for r in lines11}
    lines9 = [r for r in posthoc_selector.load_lines(arm9) if r.item_id in ids]
    base = [r for r in load_results(base_dir) if r.arm in (2, 4) and r.item_id in ids]
    sums11 = [r for r in load_results(arm11) if r.arm in (11, 12)]
    sums9 = [r for r in load_results(arm9) if r.arm in (9, 10)]
    arms = {"arm 11": lines11, "arm 9": lines9}
    return {
        "variants": len(ids),
        "totals": compare_rows(arms),
        "agents": agent_rows(lines11),
        "records": record_table(arms, base, folder, aliases),
        "sections": section_table(arms, [r for r in base if r.arm == 4]),
        "dropped_11": posthoc_selector.reason_rows(lines11, "dropped"),
        "gaps_11": posthoc_selector.reason_rows(lines11, "gaps"),
        "cost_11": posthoc_selector.cost_rows(lines11, sums11),
        "cost_9": posthoc_selector.cost_rows(lines9, sums9),
        "s5_11": [
            {**row, "arm": {"9": "11", "9a": "11a"}.get(str(row["arm"]), row["arm"])}
            for row in posthoc_selector.s5_rows(
                [r.model_copy(update={"arm": r.arm - 2}) for r in sums11]
            )
        ],
    }


def tables(data: Mapping[str, Any], name: str) -> str:
    parts = [
        f"# Multi-agent selector: arm 11 beside arm 9 (t2) and arm 4, dev ({name}; post hoc)",
        "",
        f"Variants: {data['variants']}.",
        "",
    ]
    for key, title in (
        ("totals", "Selector totals"),
        ("agents", "Arm 11 per specialist"),
        ("records", "Reference records: tool outputs / selected / lines"),
        ("sections", "Lines per section"),
        ("dropped_11", "Arm 11 selections dropped"),
        ("gaps_11", "Arm 11 renderer gaps"),
        ("cost_11", "Arm 11 cost"),
        ("cost_9", "Arm 9 cost (t2)"),
        ("s5_11", "Summary-pipeline outcomes, arms 11 and 11a"),
    ):
        parts += [f"## {title}", "", md_table(data.get(key) or [])]
    return "\n".join(parts)


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Arm 11 dev diagnostics (post hoc; no model call)")
    ap.add_argument("--arm11", type=Path, required=True)
    ap.add_argument("--arm9", type=Path, required=True)
    ap.add_argument("--base", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--name", default="s14b-dev")
    a = ap.parse_args(argv)
    from veritum.arms.inputs import benchmark_dir

    data = analyse(a.arm11, a.arm9, a.base, benchmark_dir(), M.fda_aliases())
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / f"{a.name}.json").write_text(json.dumps(data, indent=1, default=str) + "\n")
    md = tables(data, a.name)
    sums = {r.name: r for r in load_results(a.arm11) if r.arm == 11 and r.status == "ok"}
    if sums:
        pick = sums.get("TCGA_TCGA-CM-5864-01_chr1_114713909_G_T") or next(iter(sums.values()))
        md += "\n## Example arm-11 report\n\n" + posthoc_selector.example_report(pick)
    (a.out / f"{a.name}-tables.md").write_text(md + "\n", "utf-8")
    print(f"wrote {a.out / (a.name + '.json')} and {a.name}-tables.md")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
