"""`veritum collect`: evidence reports for one variant or a TSV batch (no LLM)."""

from __future__ import annotations

import csv
import datetime as dt
import json
import statistics
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Annotated, Any

import typer

from veritum.collector.collect import Collected, collect, query_of
from veritum.collector.settings import collector
from veritum.tools.variants import VariantQuery

BATCH_COLUMNS = ("chrom", "pos", "ref", "alt", "cancer_type")
OPTIONAL_COLUMNS = ("id", "gene", "protein_change", "sample_id", "as_of", "hgvsc")


def parse_variant(text: str, gene: str | None, protein_change: str | None) -> VariantQuery:
    """`chr12:25245350:C:T` (MAF-style alleles; `-` for an empty allele)."""
    parts = text.split(":")
    if len(parts) != 4:
        raise typer.BadParameter("expected chrom:pos:ref:alt, e.g. chr12:25245350:C:T")
    chrom, pos, ref, alt = parts
    return VariantQuery(
        chrom=chrom, pos=int(pos), ref=ref, alt=alt, gene=gene, protein_change=protein_change
    )


def _date(value: str | None) -> dt.date | None:
    return dt.date.fromisoformat(value) if value else None


def write_report(result: Collected, out: Path) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(result.report.model_dump_json(indent=2) + "\n", encoding="utf-8")


def read_batch(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh, delimiter="\t")
        rows = list(reader)
        header = list(reader.fieldnames or [])
    missing = [c for c in BATCH_COLUMNS if c not in header]
    if missing:
        raise typer.BadParameter(f"{path}: missing columns {missing}")
    return rows


def _row_id(row: dict[str, str], index: int) -> str:
    return (row.get("id") or "").strip() or f"v{index:03d}"


def run_batch(rows: list[dict[str, str]], out_dir: Path, parallel: int) -> list[dict[str, Any]]:
    """Collect every row (up to `parallel` at a time); one report per row in `out_dir`."""

    def one(item: tuple[int, dict[str, str]]) -> dict[str, Any]:
        index, row = item
        rid = _row_id(row, index)
        variant = VariantQuery(
            chrom=row["chrom"],
            pos=int(row["pos"]),
            ref=row["ref"],
            alt=row["alt"],
            gene=row.get("gene") or None,
            protein_change=row.get("protein_change") or None,
        )
        result = collect(
            variant,
            row["cancer_type"],
            row.get("sample_id") or None,
            _date(row.get("as_of")),
            query=query_of(variant, row.get("protein_change") or None),
            hgvsc=row.get("hgvsc") or None,
        )
        write_report(result, out_dir / f"{rid}.json")
        return summary_row(rid, result)

    with ThreadPoolExecutor(max_workers=max(1, parallel)) as pool:
        return list(pool.map(one, enumerate(rows, 1)))


def summary_row(rid: str, result: Collected) -> dict[str, Any]:
    r = result.report
    return {
        "id": rid,
        "report_id": r.report_id,
        "seconds": round(result.seconds, 2),
        "lines": len(r.lines),
        "not_covered": len(r.not_covered),
        "conflicts": len(r.conflicts),
        "uncached": dict(result.uncached),
    }


def collect_command(
    variant: Annotated[
        str | None, typer.Option(help="chrom:pos:ref:alt (GRCh38, MAF-style alleles)")
    ] = None,
    gene: Annotated[str | None, typer.Option(help="HGNC symbol, e.g. KRAS")] = None,
    protein_change: Annotated[str | None, typer.Option(help="e.g. G12D")] = None,
    cancer_type: Annotated[str | None, typer.Option(help="OncoTree code, e.g. COADREAD")] = None,
    sample: Annotated[str | None, typer.Option(help="TCGA sample or PCAWG donor ID")] = None,
    hgvsc: Annotated[str | None, typer.Option(help="MAF HGVSc, e.g. c.157delG")] = None,
    as_of: Annotated[str | None, typer.Option(help="Evaluation mode: YYYY-MM-DD")] = None,
    out: Annotated[Path | None, typer.Option(help="Report JSON (single variant)")] = None,
    batch: Annotated[
        Path | None,
        typer.Option(help=f"TSV with {', '.join(BATCH_COLUMNS)} (+ {', '.join(OPTIONAL_COLUMNS)})"),
    ] = None,
    out_dir: Annotated[Path | None, typer.Option(help="Report folder (batch)")] = None,
    parallel: Annotated[int | None, typer.Option(help="Variants at a time (batch)")] = None,
) -> None:
    """Collect all evidence for a variant (or a TSV batch) into schema v1 reports. No LLM."""
    if batch is not None:
        if out_dir is None:
            raise typer.BadParameter("--batch needs --out-dir")
        limit = parallel or int(collector()["batch"]["max_parallel"])
        rows = run_batch(read_batch(batch), out_dir, limit)
        times = [r["seconds"] for r in rows]
        uncached: Counter[str] = Counter()
        for r in rows:
            uncached.update(r["uncached"])
        summary = {
            "reports": len(rows),
            "median_seconds": statistics.median(times) if times else None,
            "max_seconds": max(times) if times else None,
            "uncached_calls": dict(sorted(uncached.items())),
            "rows": rows,
        }
        (out_dir / "batch_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
        typer.echo(json.dumps({k: v for k, v in summary.items() if k != "rows"}, indent=2))
        return
    if variant is None or cancer_type is None or out is None:
        raise typer.BadParameter("give --variant, --cancer-type and --out (or --batch)")
    query = parse_variant(variant, gene, protein_change)
    result = collect(
        query,
        cancer_type,
        sample,
        _date(as_of),
        query=query_of(query, protein_change),
        hgvsc=hgvsc,
    )
    write_report(result, out)
    typer.echo(json.dumps(summary_row(out.stem, result), indent=2))
