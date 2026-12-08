"""`veritum summarize` and `veritum run`.

    veritum summarize --report in.json --out out.json [--no-verify]
    veritum summarize --batch <folder of reports | TSV with a `report` column> --out-dir DIR
    veritum run --variant chr..:..:..:.. --cancer-type COAD --out out.json   (collect + summarize)
    veritum run --batch variants.tsv --out-dir DIR

Batch modes run the reports in lockstep and, with --batch-api, send each LLM stage as one Message
Batch (50% price; results within hours). Every call is listed in the request log under
--run-label (the run id).
"""

from __future__ import annotations

import csv
import json
from collections import Counter
from pathlib import Path
from typing import Annotated, Any

import typer

from veritum.schemas.report import VariantReport
from veritum.summary.pipeline import ReportState, make_caller, summarize_reports

NoVerify = Annotated[bool, typer.Option("--no-verify", help="Skip the verifier (arm 3).")]
RunLabel = Annotated[str, typer.Option(help="Request-log run id; traces in runs/<run-label>/.")]
NoCache = Annotated[bool, typer.Option("--no-cache", help="Fresh samples (skip the LLM cache).")]
BatchApi = Annotated[bool, typer.Option("--batch-api", help="Message Batches per stage.")]
MaxUsd = Annotated[
    float | None, typer.Option(help="Per-run cost limit in dollars (default: none).")
]


def load_report(path: Path) -> VariantReport:
    return VariantReport.model_validate_json(path.read_text(encoding="utf-8"))


def report_paths(batch: Path) -> list[Path]:
    """Report files of a folder (*.json, batch_summary.json left out) or of a TSV's `report`
    column (paths relative to the TSV)."""
    if batch.is_dir():
        return sorted(p for p in batch.glob("*.json") if p.name != "batch_summary.json")
    with batch.open(encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh, delimiter="\t"))
    if not rows or "report" not in rows[0]:
        raise typer.BadParameter(f"{batch}: a TSV needs a `report` column")
    return [(batch.parent / r["report"]).resolve() for r in rows]


def state_row(state: ReportState, released: VariantReport) -> dict[str, Any]:
    actions = Counter(o.action for o in state.outcomes.values())
    verdicts = Counter(v.verdict for v in released.verdicts)
    return {
        "report_id": released.report_id,
        "sentences": len(released.summary),
        "actions": dict(actions),
        "verdicts": dict(verdicts),
        "cost_usd": round(sum(c.cost_usd for c in state.calls), 6),
        "errors": state.errors,
        "unresolved": state.unresolved,
    }


def _write(report: VariantReport, out: Path) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(report.model_dump_json(indent=2) + "\n", encoding="utf-8")


def _run(
    reports: list[tuple[str, VariantReport]],
    out_paths: list[Path],
    *,
    verify: bool,
    run_label: str,
    cache: bool,
    batch_api: bool,
    max_usd: float | None,
) -> list[dict[str, Any]]:
    caller = make_caller(run_label, cache=cache, batch=batch_api, max_usd=max_usd)
    done = summarize_reports(
        [r for _, r in reports], verify=verify, run_label=run_label, cache=cache, caller=caller
    )
    rows = []
    for (name, _), out, (released, state) in zip(reports, out_paths, done, strict=True):
        _write(released, out)
        rows.append({"name": name, **state_row(state, released)})
    return rows


def summarize_command(
    report: Annotated[Path | None, typer.Option(help="Collected report JSON")] = None,
    out: Annotated[Path | None, typer.Option(help="Released report JSON")] = None,
    batch: Annotated[Path | None, typer.Option(help="Folder of reports or TSV")] = None,
    out_dir: Annotated[Path | None, typer.Option(help="Output folder (batch)")] = None,
    no_verify: NoVerify = False,
    run_label: RunLabel = "s5-dev",
    no_cache: NoCache = False,
    batch_api: BatchApi = False,
    max_usd: MaxUsd = None,
) -> None:
    """Summarize collected reports: summary sentences, rule checks, verifier, one revision."""
    if batch is not None:
        if out_dir is None:
            raise typer.BadParameter("--batch needs --out-dir")
        files = report_paths(batch)
        reports = [(p.stem, load_report(p)) for p in files]
        outs = [out_dir / p.name for p in files]
    else:
        if report is None or out is None:
            raise typer.BadParameter("give --report and --out (or --batch and --out-dir)")
        reports, outs = [(report.stem, load_report(report))], [out]
    rows = _run(
        reports,
        outs,
        verify=not no_verify,
        run_label=run_label,
        cache=not no_cache,
        batch_api=batch_api,
        max_usd=max_usd,
    )
    summary = {"reports": len(rows), "cost_usd": round(sum(r["cost_usd"] for r in rows), 4)}
    if out_dir is not None:
        (out_dir / "summary_rows.json").write_text(json.dumps(rows, indent=2) + "\n")
    typer.echo(json.dumps({**summary, "rows": rows}, indent=2))


def run_command(
    variant: Annotated[str | None, typer.Option(help="chrom:pos:ref:alt (GRCh38)")] = None,
    gene: Annotated[str | None, typer.Option(help="HGNC symbol")] = None,
    protein_change: Annotated[str | None, typer.Option(help="e.g. G12D")] = None,
    cancer_type: Annotated[str | None, typer.Option(help="OncoTree code")] = None,
    sample: Annotated[str | None, typer.Option(help="TCGA sample or PCAWG donor ID")] = None,
    out: Annotated[Path | None, typer.Option(help="Released report JSON")] = None,
    batch: Annotated[Path | None, typer.Option(help="Variant TSV (as for collect)")] = None,
    out_dir: Annotated[Path | None, typer.Option(help="Output folder (batch)")] = None,
    no_verify: NoVerify = False,
    run_label: RunLabel = "s5-dev",
    no_cache: NoCache = False,
    batch_api: BatchApi = False,
    max_usd: MaxUsd = None,
) -> None:
    """Collect + summarize + verify for one variant or a TSV batch."""
    from veritum.collector.cli import parse_variant, read_batch, run_batch
    from veritum.collector.collect import collect, query_of
    from veritum.collector.settings import collector

    if batch is not None:
        if out_dir is None:
            raise typer.BadParameter("--batch needs --out-dir")
        collected = out_dir / "collected"
        run_batch(read_batch(batch), collected, int(collector()["batch"]["max_parallel"]))
        files = report_paths(collected)
        reports = [(p.stem, load_report(p)) for p in files]
        outs = [out_dir / p.name for p in files]
    else:
        if variant is None or cancer_type is None or out is None:
            raise typer.BadParameter("give --variant, --cancer-type and --out (or --batch)")
        query = parse_variant(variant, gene, protein_change)
        result = collect(query, cancer_type, sample, None, query=query_of(query, protein_change))
        reports, outs = [(out.stem, result.report)], [out]
    rows = _run(
        reports,
        outs,
        verify=not no_verify,
        run_label=run_label,
        cache=not no_cache,
        batch_api=batch_api,
        max_usd=max_usd,
    )
    typer.echo(json.dumps(rows, indent=2))


def planted_command(
    run_label: RunLabel = "s5-dev",
    rules_only: Annotated[bool, typer.Option("--rules-only", help="No verifier calls.")] = False,
    build_from: Annotated[
        Path | None, typer.Option(help="Rebuild contexts.json from this report folder first.")
    ] = None,
    out: Annotated[Path | None, typer.Option(help="Results JSON")] = None,
    max_usd: MaxUsd = None,
) -> None:
    """Planted-error test: catch rates of the rule checks and the verifier by error type."""
    from veritum.summary import planted

    items = planted.load_items()
    if build_from is not None:
        contexts_path = planted.PLANTED_DIR / "contexts.json"
        contexts_path.write_text(
            json.dumps(planted.build_contexts(items, build_from), indent=1) + "\n",
            encoding="utf-8",
        )
    caller = None if rules_only else make_caller(run_label, max_usd=max_usd)
    results = planted.evaluate(items, planted.load_contexts(), caller)
    rows = planted.catch_table(results)
    if out is not None:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(
            json.dumps({"rows": rows, "items": [r.__dict__ for r in results]}, indent=2) + "\n",
            encoding="utf-8",
        )
    typer.echo(planted.markdown_table(rows))


def frozen_check_command(
    reports: Annotated[list[Path], typer.Argument(help="Report files or saved arm-4 results")],
    calls: Annotated[
        list[Path] | None, typer.Option(help="Frozen llm_calls.jsonl files to compare keys with")
    ] = None,
) -> None:
    """Regression check for the model switch: with the configured (Claude) model, every pipeline
    request is byte-identical to one the frozen system sent (cache only; no call is sent)."""
    from veritum.summary.frozen_check import frozen_check, load_reports

    files = [p for x in reports for p in (report_paths(x) if x.is_dir() else [x])]
    out = frozen_check(load_reports(files), calls_logs=calls or [])
    typer.echo(json.dumps(out, indent=2))
    if not out["identical"]:
        raise typer.Exit(1)
