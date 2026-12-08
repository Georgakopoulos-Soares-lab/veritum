"""`veritum bench`: the evaluation set (benchmark code only; no LLM, no system code run)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Annotated

import typer

from veritum import paths

bench_app = typer.Typer(
    help="Evaluation set: build, freeze, register local raw files.", no_args_is_help=True
)


@bench_app.command("register-local")
def register_local_command(
    source: Annotated[
        str, typer.Argument(help="Registered source name, e.g. civic, clinvar, horak2022")
    ],
    filenames: Annotated[list[str], typer.Argument(help="Paths under data/raw/<source>/")],
    note: Annotated[str, typer.Option(help="Why the file is registered from disk")] = (
        "registered from disk without a download entry; the URL now serves other data, needs a "
        "browser, or was not re-fetched"
    ),
) -> None:
    """Give raw files already in data/raw a download entry in data/manifest.yaml (no download)."""
    from veritum.benchmarks.register import register_local

    for r in register_local(paths.data_dir(), source, filenames, note):
        typer.echo(
            f"{r.local_path}  {r.bytes:,} bytes  sha256 {r.sha256[:12]}"
            f"  (was copied: {r.was_copied})"
        )


@bench_app.command("build")
def build_command(
    out_dir: Annotated[
        Path | None, typer.Option(help="Output folder (default data/benchmark/s4)")
    ] = None,
    cache_dir: Annotated[
        Path | None, typer.Option(help="HTTP caches to read (default the repo's cache/)")
    ] = None,
) -> None:
    """Build the report set, slices, reference records, time-held-out set, CIViC-Fact pairs and
    the prepared contamination probe from the pinned raw files."""
    from veritum.benchmarks.build import build

    summary = build(paths.data_dir(), lambda m: typer.echo(m, err=True), out_dir, cache_dir)
    typer.echo(json.dumps(summary, indent=2, default=str))


@bench_app.command("archive-v1")
def archive_v1_command() -> None:
    """Copy the v1 freeze and its files, unchanged, into data/benchmark/s4/v1/ (sha256 checked)
    before a v2 rebuild."""
    from veritum.benchmarks.build import archive_v1

    for name in archive_v1(paths.data_dir()):
        typer.echo(f"archived {name}")


@bench_app.command("archive")
def archive_command() -> None:
    """Copy the current freeze (vN) and its files, unchanged, into data/benchmark/s4/vN/
    (sha256 checked) before the rebuild for vN+1."""
    from veritum.benchmarks.build import archive

    for name in archive(paths.data_dir()):
        typer.echo(f"archived {name}")


@bench_app.command("oa-status")
def oa_status_command() -> None:
    """One NCBI PMC ID Converter request for the frozen v3 references' PMIDs with unknown
    open-access status; writes data/benchmark/s4/oa_status_v3.json (outside the freeze)."""
    from veritum.benchmarks.build import OUT
    from veritum.benchmarks.oa_status import build_oa_status

    record = build_oa_status(paths.data_dir() / OUT)
    typer.echo(json.dumps({k: record[k] for k in ("date", "requested", "report_set")}, indent=2))


@bench_app.command("freeze")
def freeze_command(
    reason: Annotated[
        str, typer.Option(help="v2 and later: why vN is superseded (vN must be archived)")
    ] = "",
) -> None:
    """Write data/benchmark/s4/freeze.json (clean tree required): v1 once, or a vN+1 that
    supersedes the archived vN with the same selection."""
    from veritum.benchmarks.build import freeze

    typer.echo(json.dumps(freeze(paths.data_dir(), reason=reason), indent=2))


@bench_app.command("probe")
def probe_command(
    out: Annotated[Path, typer.Option(help="Output folder (answers, probe.tsv, summary)")] = Path(
        "runs/s9-probe"
    ),
    run_label: Annotated[str, typer.Option(help="Request-log run label")] = "s9-probe",
    dry_run: Annotated[
        bool, typer.Option("--dry-run/--run", help="Counts and cost only (no call)")
    ] = True,
    chunk_size: Annotated[int, typer.Option(help="Requests per Message Batch")] = 100,
    limit: Annotated[int | None, typer.Option(help="First N requests only")] = None,
    max_usd: Annotated[float | None, typer.Option(help="Per-run cost limit ($)")] = None,
) -> None:
    """The contamination probe: the 485 prepared no-tools requests as Message Batches,
    answers parsed into probe.tsv (one row per item; unparseable answers kept and counted)."""
    from veritum.arms.calls import guarded_client
    from veritum.arms.inputs import benchmark_dir
    from veritum.benchmarks import probe as P

    rows = P.load_requests(benchmark_dir() / "contamination_requests.jsonl", limit)
    if dry_run:
        typer.echo(json.dumps(P.plan(rows, chunk_size), indent=2))
        return
    client = guarded_client(run_label, max_usd)
    summary = P.run_probe(rows, client, P.ProbeRun(out_dir=out, chunk_size=chunk_size))
    typer.echo(json.dumps(summary, indent=2))


@bench_app.command("probe-parse")
def probe_parse_command(
    out: Annotated[Path, typer.Option(help="Probe output folder")] = Path("runs/s9-probe"),
) -> None:
    """Parse the saved probe answers again into probe.tsv and probe_summary.json (no call)."""
    from veritum.arms.inputs import benchmark_dir
    from veritum.benchmarks import probe as P

    rows = P.load_requests(benchmark_dir() / "contamination_requests.jsonl")
    typer.echo(json.dumps(P.write_table(rows, out), indent=2))
