"""`veritum data fetch|sources`: download registered open data into VERITUM's own data folder.

Files go to `data/raw/<source>/` and `data/manifest.yaml`; every write is inside the write guard.
"""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from typing import Annotated

import typer

from veritum import paths
from veritum.ingest.fetch import fetch_sources, summarise
from veritum.ingest.openfda import ExportMismatchError, check_export
from veritum.ingest.sources import SOURCES, SOURCES_BY_NAME, Source

data_app = typer.Typer(help="Download registered open data (data/raw/).", no_args_is_help=True)


def select_sources(names: list[str], fetch_all: bool, only: list[str]) -> list[Source]:
    """The sources to fetch: named ones or all, narrowed to files whose name contains `only`."""
    if fetch_all == bool(names):
        raise typer.BadParameter("give one or more source names, or --all (not both)")
    unknown = [n for n in names if n not in SOURCES_BY_NAME]
    if unknown:
        raise typer.BadParameter(
            f"unknown source(s) {', '.join(unknown)}; choose from {', '.join(SOURCES_BY_NAME)}"
        )
    chosen = list(SOURCES) if fetch_all else [SOURCES_BY_NAME[n] for n in names]
    if only:
        chosen = [
            replace(s, files=tuple(f for f in s.files if any(o in f.filename for o in only)))
            for s in chosen
        ]
        chosen = [s for s in chosen if s.files]
        if not chosen:
            raise typer.BadParameter("--only matched no files")
    return chosen


@data_app.command("fetch")
def fetch(
    sources: Annotated[list[str] | None, typer.Argument(help="Source names.")] = None,
    fetch_all: Annotated[bool, typer.Option("--all", help="Fetch every source.")] = False,
    only: Annotated[
        list[str] | None, typer.Option(help="Only files whose name contains this text.")
    ] = None,
    data_dir: Annotated[
        Path | None,
        typer.Option(help="Data folder (default: configs/paths.yaml or $VERITUM_DATA_DIR)."),
    ] = None,
) -> None:
    """Download files into data/raw/<source>/ and record them in data/manifest.yaml.

    Re-running resumes partial files and skips files whose checksum matches the manifest.
    """
    chosen = select_sources(sources or [], fetch_all, only or [])
    folder = paths.data_dir() if data_dir is None else data_dir
    try:
        results = fetch_sources(chosen, folder, log=typer.echo)
    except KeyboardInterrupt:
        typer.echo("\nInterrupted. Re-run the same command to resume.", err=True)
        raise typer.Exit(130) from None
    typer.echo(summarise(results))
    if any(r.status == "failed" for r in results):
        raise typer.Exit(1)
    if any(s.name == "openfda" for s in chosen) and not only:
        try:
            typer.echo(check_export(folder))
        except ExportMismatchError as exc:
            typer.echo(f"ERROR: {exc}", err=True)
            raise typer.Exit(1) from None


@data_app.command("sources")
def list_sources() -> None:
    """List the registered sources and their files."""
    for source in SOURCES:
        typer.echo(f"{source.name}  ({source.licence})")
        for remote in source.files:
            typer.echo(f"    {remote.filename}")


@data_app.command("pins")
def pins_command(
    minimal_reads: Annotated[
        Path,
        typer.Option(
            help="Data-folder paths the dev variants read: a trace JSON (scripts/trace_data_reads"
            ".py) or one path per line."
        ),
    ],
    out: Annotated[Path | None, typer.Option(help="Default: configs/data_pins.yaml.")] = None,
    data_dir: Annotated[
        Path | None,
        typer.Option(help="Data folder (default: configs/paths.yaml or $VERITUM_DATA_DIR)."),
    ] = None,
) -> None:
    """Export the pinned data versions (configs/data_pins.yaml) from data/manifest.yaml."""
    import json

    from veritum.ingest.manifest import load_manifest
    from veritum.release.pins import PINS_PATH, export_pins, write_pins

    folder = paths.data_dir() if data_dir is None else data_dir
    text = minimal_reads.read_text(encoding="utf-8")
    try:
        reads = [k.split(" [")[0] for k in json.loads(text)]
    except ValueError:
        reads = [x.strip() for x in text.splitlines() if x.strip()]
    reads = [r for r in reads if r.startswith(("raw/", "processed/"))]
    pins = export_pins(load_manifest(folder / "manifest.yaml"), reads, data_dir=folder)
    target = PINS_PATH if out is None else out
    write_pins(pins, target)
    n_min = sum(p.minimal for p in pins.raw)
    typer.echo(
        f"wrote {target}: {len(pins.raw)} raw files ({n_min} minimal), "
        f"{len(pins.processed)} processed tables"
    )


@data_app.command("mavedb-licenses")
def mavedb_licenses_command(
    out: Annotated[Path | None, typer.Option(help="Default: docs/mavedb-licenses.md.")] = None,
    cache_dir: Annotated[
        Path | None, typer.Option(help="MaveDB response cache (default: cache/mavedb/).")
    ] = None,
) -> None:
    """Record the license of every MaveDB score set read so far (no request is made)."""
    import datetime as dt

    from veritum.release.mavedb_licenses import markdown, score_set_licenses

    folder = paths.CACHE_PATH.parent / "mavedb" if cache_dir is None else cache_dir
    rows = score_set_licenses(folder)
    if not rows:
        raise typer.BadParameter(f"no cached MaveDB gene listings in {folder}")
    target = paths.REPO_ROOT / "docs" / "mavedb-licenses.md" if out is None else out
    target.write_text(markdown(rows, dt.date.today().isoformat()), encoding="utf-8")
    kept = sum(r.depositable for r in rows)
    typer.echo(f"wrote {target}: {len(rows)} score sets, {kept} CC0 or CC BY (depositable)")


@data_app.command("deposit")
def deposit_command(
    out: Annotated[Path | None, typer.Option(help="Default: runs/deposit/.")] = None,
    data_dir: Annotated[
        Path | None,
        typer.Option(help="Data folder (default: configs/paths.yaml or $VERITUM_DATA_DIR)."),
    ] = None,
    cache_dir: Annotated[
        Path | None, typer.Option(help="Cache folder with mavedb/ (default: cache/).")
    ] = None,
    runs_dir: Annotated[
        Path | None, typer.Option(help="Runs folder with the saved reports (default: runs/).")
    ] = None,
    copy: Annotated[
        bool, typer.Option("--copy", help="Copy files instead of hard-linking them.")
    ] = False,
    originals_from: Annotated[
        Path | None,
        typer.Option(
            help="Folder with the AlphaGenome-bearing original examples and fixtures (the "
            "alphagenome_originals/ folder of a staged deposit); left out when not given."
        ),
    ] = None,
) -> None:
    """Stage the deposit's data archive folder (docs/deposit.md) under runs/deposit/. Nothing is
    uploaded."""
    from veritum.ingest.manifest import load_manifest
    from veritum.release import deposit as D

    folder = paths.data_dir() if data_dir is None else data_dir
    cache = paths.CACHE_PATH.parent if cache_dir is None else cache_dir
    runs = paths.REPO_ROOT / "runs" if runs_dir is None else runs_dir
    target = paths.REPO_ROOT / "runs" / "deposit" if out is None else out
    manifest = load_manifest(folder / "manifest.yaml")
    processed, built = D.processed_items(folder, manifest)
    mave, left_out = D.mavedb_items(cache / "mavedb")
    snippets = D.quote_snippets(runs / r for r in D.DEFAULT_REPORTS)
    notice = (paths.REPO_ROOT / "docs" / "ALPHAGENOME_OUTPUT_NOTICE.txt").read_bytes()
    originals = (
        []
        if originals_from is None
        else [
            D.Item(
                f"alphagenome_originals/{name}",
                D.AG_TERMS,
                f"original version of {name} (before AlphaGenome values were replaced)",
                content=(originals_from / name).read_bytes(),
            )
            for name in D.ORIGINALS
        ]
    )
    items = [
        *D.evaluation_items(folder / "benchmark" / "s4"),
        *D.exclusion_items(folder / "benchmark" / "exclusions"),
        *processed,
        *D.raw_items(folder, manifest),
        D.Item(
            "responses/literature_quotes.jsonl",
            "One quoted sentence per literature line, attributed by PMID / PMCID; the text "
            "belongs to each article's authors and publisher",
            "saved VERITUM reports: " + ", ".join(D.DEFAULT_REPORTS),
            content="".join(json.dumps(s) + "\n" for s in snippets).encode("utf-8"),
        ),
        *mave,
        *originals,
        *D.notice_items(paths.REPO_ROOT),
        D.Item(
            "alphagenome_originals/ALPHAGENOME_OUTPUT_NOTICE.txt", "notice",
            "docs/ALPHAGENOME_OUTPUT_NOTICE.txt", content=notice,
        ),
    ]  # fmt: skip
    rows = D.stage(items, target, link=not copy)
    (target / "MANIFEST.tsv").write_text(D.manifest_tsv(rows), encoding="utf-8")
    (target / "FILES.md").write_text(D.files_markdown(rows), encoding="utf-8")
    typer.echo(
        f"staged {len(rows)} files ({sum(r.bytes for r in rows):,} bytes) in {target}; "
        f"{len(snippets)} quoted sentences; {left_out} MaveDB responses of non-CC0/CC BY sets "
        f"left out; {len(built)} processed tables left out (built by setup)"
    )


@data_app.command("setup")
def setup_command(
    minimal: Annotated[
        bool, typer.Option("--minimal", help="Only what the three dev variants read.")
    ] = False,
    with_evaluation: Annotated[
        bool,
        typer.Option("--with-evaluation", help="Also the benchmark-only sources (CIViC-Fact …)."),
    ] = False,
    mirror: Annotated[
        Path | None,
        typer.Option(help="Another data folder to copy pinned raw files from (checked)."),
    ] = None,
    processed_from: Annotated[
        Path | None,
        typer.Option(help="A data folder with the processed tables VERITUM cannot build."),
    ] = None,
    build: Annotated[
        bool, typer.Option(help="Build GENCODE, FASTA, AlphaMissense, ClinVar, FDA tables.")
    ] = True,
    only: Annotated[
        list[str] | None,
        typer.Option(help="Only raw files whose path contains this text (no processed step)."),
    ] = None,
    dry_run: Annotated[bool, typer.Option("--dry-run", help="Plan only.")] = False,
    pins_file: Annotated[
        Path | None, typer.Option("--pins", help="Default: configs/data_pins.yaml.")
    ] = None,
    data_dir: Annotated[
        Path | None,
        typer.Option(help="Data folder (default: configs/paths.yaml or $VERITUM_DATA_DIR)."),
    ] = None,
) -> None:
    """Download the pinned public data, check sha256, build the processed tables.

    Files go to this install's data/ folder and data/manifest.yaml. Sources that need your own
    credentials (AlphaGenome) use ALPHAGENOME_API_KEY from your environment or .env; without it
    their lines are reported as not covered. Keys are never printed or logged.
    """
    from veritum.release.pins import PINS_PATH, load_pins
    from veritum.release.setup import setup_data, summary

    folder = paths.data_dir() if data_dir is None else data_dir
    pins = load_pins(PINS_PATH if pins_file is None else pins_file)
    try:
        report = setup_data(
            pins,
            folder,
            minimal=minimal,
            with_evaluation=with_evaluation,
            mirror=mirror,
            processed_from=processed_from,
            build=build,
            only=only or [],
            dry_run=dry_run,
            log=typer.echo,
        )
    except KeyboardInterrupt:
        typer.echo("\nInterrupted. Re-run the same command to resume.", err=True)
        raise typer.Exit(130) from None
    typer.echo(summary(report))
    if not dry_run and not report.ok:
        raise typer.Exit(1)
