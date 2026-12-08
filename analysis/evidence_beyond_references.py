"""Evidence beyond the reference records (manuscript Section 4.9). No model call.

Counts, over the full-workflow reports of run 1 (arm 5; its lines are the collector's, the same
as arm 4's), the evidence lines that the frozen reference records do not hold:

- total lines, and literature lines (verified quotes) and the variants that have any;
- literature lines whose PMID is not among that variant's CIViC reference PMIDs, and the number
  of distinct such PMIDs;
- AlphaGenome, AlphaGenome AVI and MaveDB lines, and same-donor PCAWG RNA-seq measurements;
- the test slice by cohort and cancer type (from the evaluation manifest).

Usage (from the repo root; run outputs from the deposit's runs archive):

    uv run python -m analysis.evidence_beyond_references --runs runs \
        --benchmark data/benchmark/s4 --out runs/evidence-beyond-references
"""

from __future__ import annotations

import argparse
import csv
import json
import re
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

# Line `source` values written by the collector (schemas/evidence.py, collector/templates.py).
SOURCE_GROUPS: dict[str, str] = {
    "alphagenome": "AlphaGenome",
    "avi": "AlphaGenome AVI",
    "mavedb": "MaveDB",
    "rna": "PCAWG RNA-seq",
}
_PMID = re.compile(r"PMID:(\d+)")


def report_lines(report_dir: Path) -> list[tuple[str, list[dict[str, Any]]]]:
    """(item_id, lines) for every finished report JSON in one arm-run folder."""
    out = []
    for path in sorted(report_dir.glob("*.json")):
        d = json.loads(path.read_text("utf-8"))
        report = d.get("report") if isinstance(d, dict) else None
        if d.get("status") != "ok" or not report:
            continue
        out.append((d["item_id"], list(report.get("lines") or [])))
    return out


def civic_pmids(references: Iterable[Mapping[str, Any]]) -> dict[str, set[str]]:
    """item_id -> PMIDs of that variant's CIViC reference records (references.jsonl rows)."""
    out: dict[str, set[str]] = {}
    for row in references:
        civic = (row.get("references") or {}).get("civic") or []
        out[row["item_id"]] = {str(r["pmid"]) for r in civic if r.get("pmid")}
    return out


def line_pmid(line: Mapping[str, Any]) -> str | None:
    """PMID of a literature line (`PMID:<id>:<field>:<offset>` or the quote's identifier)."""
    for text in (line.get("source_record_id"), (line.get("quote") or {}).get("identifier")):
        m = _PMID.search(text or "")
        if m:
            return m.group(1)
    return None


def count(
    reports: Sequence[tuple[str, Sequence[Mapping[str, Any]]]],
    civic: Mapping[str, set[str]],
) -> dict[str, Any]:
    by_source: Counter[str] = Counter()
    by_section: Counter[str] = Counter()
    lit_lines = 0
    lit_variants: set[str] = set()
    beyond_lines = 0
    beyond_pmids: set[str] = set()
    all_pmids: set[str] = set()
    for item_id, lines in reports:
        for ln in lines:
            by_source[str(ln.get("source"))] += 1
            by_section[str(ln.get("section"))] += 1
            if ln.get("section") != "literature":
                continue
            lit_lines += 1
            lit_variants.add(item_id)
            pmid = line_pmid(ln)
            if pmid is None:
                continue
            all_pmids.add(pmid)
            if pmid not in civic.get(item_id, set()):
                beyond_lines += 1
                beyond_pmids.add(pmid)
    return {
        "variants": len(reports),
        "lines": sum(by_source.values()),
        "literature_lines": lit_lines,
        "variants_with_literature": len(lit_variants),
        "literature_pmids": len(all_pmids),
        "literature_lines_pmid_not_in_civic_references": beyond_lines,
        "distinct_pmids_not_in_civic_references": len(beyond_pmids),
        **{f"{k}_lines": by_source.get(v, 0) for k, v in SOURCE_GROUPS.items()},
        "lines_by_section": dict(sorted(by_section.items())),
        "lines_by_source": dict(sorted(by_source.items())),
    }


def slice_summary(manifest: Path, slice_name: str = "test") -> dict[str, Any]:
    """Variants per cohort and number of cancer types in one slice of the evaluation manifest."""
    with manifest.open(newline="", encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f, delimiter="\t") if r.get("slice") == slice_name]
    return {
        "slice": slice_name,
        "variants": len(rows),
        "by_cohort": dict(sorted(Counter(r.get("cohort", "") for r in rows).items())),
        "cancer_types": len({r.get("cancer_type", "") for r in rows}),
    }


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Evidence beyond the reference records (no LLM)")
    ap.add_argument("--runs", type=Path, default=Path("runs"))
    ap.add_argument("--benchmark", type=Path, default=Path("data/benchmark/s4"))
    ap.add_argument("--arm", type=int, default=5)
    ap.add_argument("--run", type=int, default=1)
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args(argv)
    reports = report_lines(a.runs / "s9-test" / "arms" / f"arm{a.arm}" / f"run{a.run}")
    with (a.benchmark / "references.jsonl").open(encoding="utf-8") as f:
        refs = [json.loads(line) for line in f if line.strip()]
    data = {"arm": a.arm, "run": a.run, **count(reports, civic_pmids(refs))}
    manifest = a.benchmark / "manifest.tsv"
    if manifest.exists():
        data["test_slice"] = slice_summary(manifest)
    text = json.dumps(data, indent=1) + "\n"
    if a.out:
        a.out.mkdir(parents=True, exist_ok=True)
        (a.out / "evidence-beyond-references.json").write_text(text, "utf-8")
    print(text, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
