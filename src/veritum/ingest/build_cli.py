"""`veritum data build-cohorts|build-cn|build-t2|build-tcga-msi|gnomad-extract`: build the
processed tables the tools read from the pinned open-tier downloads in data/raw/.

Run them in this order after `veritum data setup` (or `veritum data fetch`):

1. `build-cohorts`: PCAWG and TCGA mutation, donor and sample tables, lifted to GRCh38, and the
   PCAWG protein changes (knowledge/pcawg_protein_changes.parquet).
2. `build-cn`: PCAWG consensus copy-number segments of the open-WGS donors, lifted to GRCh38.
3. `build-t2`: same-donor RNA tables of the PCAWG donors with open WGS and RNA-seq
   (data/processed/t2/).
4. `build-tcga-msi`: per-sample published TCGA MSI calls from the TCGAbiolinks export
   (`Rscript scripts/r/export_tcga_msi.R` first).
5. `gnomad-extract`: gnomAD v4.1 exome allele frequencies for the cancer genes' canonical CDS,
   by HTTP range reads of the public VCFs (about 10.6 GB read for all chromosomes).

No LLM or paid API is called. Every write stays inside the repo folder (write guard).
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Annotated

import pandas as pd
import typer

from veritum import paths
from veritum.ingest.cli import data_app

DataDir = Annotated[
    Path | None,
    typer.Option(help="Data folder (default: configs/paths.yaml or $VERITUM_DATA_DIR)."),
]


def _folder(data_dir: Path | None) -> Path:
    return paths.data_dir() if data_dir is None else data_dir


@data_app.command("build-cohorts")
def build_cohorts(
    data_dir: DataDir = None,
    msk: Annotated[
        bool | None,
        typer.Option(
            "--msk/--no-msk",
            help="Also the MSK-CHORD tables (only for refitting the MSI thresholds). Default: "
            "when data/raw/msk_chord/msk_chord_2024.tar.gz is present.",
        ),
    ] = None,
) -> None:
    """Build the PCAWG and TCGA cohort tables, lift them to GRCh38 and write the PCAWG protein
    changes (needs the AlphaMissense index from `veritum data setup`)."""
    from veritum.ingest.build import RawPaths, build_all
    from veritum.ingest.lift import lift_all
    from veritum.tools import protein
    from veritum.tools.base import ToolContext

    folder = _folder(data_dir)
    raw = RawPaths(folder / "raw")
    try:
        written = build_all(folder / "raw", folder / "processed", log=typer.echo, with_msk=msk)
        lift_all(folder / "processed", raw.ucsc_chain, raw.alphamissense, log=typer.echo)
    except FileNotFoundError as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(1) from exc
    for name, path in written.items():
        typer.echo(f"wrote {path} ({len(pd.read_parquet(path, columns=[]))} rows) [{name}]")
    ctx = ToolContext(data_dir=folder)
    out = ctx.processed("knowledge/pcawg_protein_changes.parquet")
    out.parent.mkdir(parents=True, exist_ok=True)
    changes = protein.pcawg_protein_changes(ctx, out)
    typer.echo(f"wrote {out} ({len(changes)} PCAWG missense SNVs with a protein change)")


@data_app.command("build-cn")
def build_cn(data_dir: DataDir = None) -> None:
    """Lift the PCAWG consensus copy-number segments of the open-WGS donors to GRCh38
    (data/processed/pcawg_cn_segments.parquet and its report)."""
    from veritum.ingest.copynumber import build_segments

    typer.echo(json.dumps(build_segments(_folder(data_dir), log=typer.echo), indent=2))


@data_app.command("build-t2")
def build_t2_command(data_dir: DataDir = None) -> None:
    """Build the same-donor RNA tables (splicing, expression pairs, truncating calls with ASE)
    in data/processed/t2/ for the PCAWG donors with open WGS and RNA-seq. Needs
    `build-cohorts` and `build-cn` first."""
    from veritum.ingest.t2 import build_t2
    from veritum.tools import gencode
    from veritum.tools.base import ToolContext

    folder = _folder(data_dir)
    ctx = ToolContext(data_dir=folder)
    gencode.build_tables(ctx)
    genes = pd.read_parquet(gencode.tables_dir(ctx) / "genes.parquet")
    report = build_t2(folder, gencode.load_annotation(ctx), genes, log=typer.echo)
    typer.echo(json.dumps(report, indent=2, default=int))


@data_app.command("build-tcga-msi")
def build_tcga_msi(data_dir: DataDir = None) -> None:
    """Register the TCGAbiolinks export (scripts/r/export_tcga_msi.R) in data/manifest.yaml and
    build data/processed/tcga_msi.parquet (one row per TCGA sample with a published call).
    Needs `build-cohorts` first (tcga_samples)."""
    from veritum.ingest.tcga_msi import build

    typer.echo(json.dumps(build(_folder(data_dir)), indent=2, default=str))


@data_app.command("gnomad-extract")
def gnomad_extract(
    data_dir: DataDir = None,
    chrom: Annotated[
        list[str] | None, typer.Option(help="Only these chromosomes (default: all).")
    ] = None,
    regions: Annotated[
        Path | None,
        typer.Option(
            help="Folder with the released *.regions.tsv files to reproduce the released "
            "extracts exactly (default: derive the regions from the calibration labels)."
        ),
    ] = None,
    workers: Annotated[int, typer.Option(help="Parallel range requests.")] = 8,
) -> None:
    """Read gnomAD v4.1 exome allele frequencies (AF fields only) for the cancer genes'
    canonical CDS by HTTP range (needs the .tbi files: `veritum data fetch gnomad`); one
    extract per chromosome in data/raw/gnomad/extracts/, recorded in data/manifest.yaml."""
    from veritum.calibration.labels import cancer_gene_segments, settings
    from veritum.ingest import gnomad
    from veritum.tools.base import ToolContext

    folder = _folder(data_dir)
    min_af = float(settings()["labels"]["gnomad_extract_min"])
    by_chrom: dict[str, dict[str, list[tuple[int, int]]]] = {}
    if regions is not None:
        for c in gnomad.CHROMOSOMES:
            path = regions / gnomad.extract_path(folder, c).name.replace(".tsv.gz", ".regions.tsv")
            if path.is_file():
                by_chrom[c] = gnomad.read_regions(path.read_text(encoding="utf-8"))
    else:
        genes, _, segments = cancer_gene_segments(ToolContext(data_dir=folder))
        typer.echo(f"{len(genes)} cancer genes, {len(segments)} CDS segments")
        for g, c, s, e in zip(
            segments["gene"], segments["chrom"], segments["start"], segments["end"], strict=True
        ):
            by_chrom.setdefault(str(c), {}).setdefault(str(g), []).append((int(s), int(e)))
    for c in chrom or list(gnomad.CHROMOSOMES):
        by_gene = by_chrom.get(c)
        if not by_gene:
            continue
        t0 = time.time()
        stats = gnomad.extract_chromosome(folder, c, by_gene, min_af, workers=workers)
        typer.echo(
            f"{c}: {stats.rows_kept} rows kept of {stats.rows_in_regions} in regions; "
            f"{stats.bytes_fetched / 1e6:.1f} MB in {stats.requests} requests, "
            f"{time.time() - t0:.0f} s"
        )


@data_app.command("deposit-runs")
def deposit_runs(
    runs: Annotated[Path, typer.Option(help="The runs folder holding the saved outputs.")],
    out: Annotated[Path, typer.Option(help="Staging folder inside this repo (gitignored).")] = Path(
        "runs/deposit-runs"
    ),
    licenses: Annotated[
        Path, typer.Option(help="MaveDB score-set licenses (which sets may be deposited).")
    ] = Path("docs/mavedb-licenses.md"),
    user_path: Annotated[
        list[str] | None, typer.Option(help="Absolute path prefix to replace with ~ (repeatable).")
    ] = None,
    user_name: Annotated[
        list[str] | None, typer.Option(help="User name to replace (repeatable).")
    ] = None,
) -> None:
    """Stage the deposit's runs archive folder (saved run outputs), scrubbed for release
    (`release/deposit_runs.py`). Writes SCRUB_REPORT.json and copies the README, license and
    AlphaGenome notice from docs/; run `deposit-runs-manifest` after adding FILES.md."""
    from veritum.release.deposit_runs import build

    report = build(
        runs,
        out,
        licenses,
        tuple(user_path or ()),
        tuple(user_name or ()),
        typer.echo,
        repo=paths.REPO_ROOT,
    )
    typer.echo(json.dumps(report, indent=1))
    if report["literature_leaks_found"]:
        raise typer.Exit(1)


@data_app.command("deposit-runs-manifest")
def deposit_runs_manifest(
    out: Annotated[Path, typer.Option(help="The staged deposit folder.")] = Path(
        "runs/deposit-runs"
    ),
    notices: Annotated[
        bool,
        typer.Option(
            help="Copy the current README.md, LICENSES.md and AlphaGenome notice from docs/."
        ),
    ] = True,
) -> None:
    """Write MANIFEST.tsv (path, bytes, sha256 of every file) for a staged runs-archive folder,
    after copying the current README, license and AlphaGenome notice from docs/."""
    from veritum.release.deposit_runs import copy_notices, write_manifest

    if notices:
        copy_notices(out, paths.REPO_ROOT)
    rows = write_manifest(out)
    typer.echo(f"MANIFEST.tsv: {len(rows)} files, {sum(b for _, b, _ in rows):,} bytes")


@data_app.command("leak-check")
def leak_check_command(
    deposit: Annotated[list[Path], typer.Option(help="Staged deposit folder (repeatable).")],
    cache_dir: Annotated[
        Path, typer.Option(help="Cache folder with literature/ and tools.sqlite.")
    ],
    runs: Annotated[
        Path | None,
        typer.Option(
            help="Original runs folder: adds the literature texts and verified quotes "
            "in the saved reports."
        ),
    ] = None,
    out: Annotated[Path, typer.Option(help="Report JSON (inside this repo).")] = Path(
        "runs/leak-check.json"
    ),
    remove: Annotated[
        bool, typer.Option("--remove", help="Replace every hit with a marker, then rescan.")
    ] = False,
    min_words: Annotated[int, typer.Option(help="Search sentences longer than this.")] = 10,
    protect: Annotated[
        list[str] | None,
        typer.Option(
            help="Path part of deposit files never edited (pinned raw files, e.g. raw/civic/); "
            "their hits are listed apart and need a decision (repeatable)."
        ),
    ] = None,
    passages: Annotated[
        Path | None,
        typer.Option(
            help="JSONL of extra cached passages (one JSON string per line), e.g. the tool "
            "cache's abstracts exported from a cache outside this repo (the write guard refuses "
            "to open a database outside the repo)."
        ),
    ] = None,
) -> None:
    """Exhaustive literature leak check (`release/leak_check.py`): every cached abstract and
    full-text sentence longer than MIN_WORDS words, except the verified quote sentences, is
    searched for in every text file of the deposit folders."""
    from veritum.release import deposit_runs as DR
    from veritum.release import leak_check as LC

    texts: list[str] = []
    verified: set[str] = set()
    if runs is not None:
        verified, texts = DR.verified_sentences(DR.included(runs))
    for folder in deposit:  # the deposited verified quotes (data archive)
        quotes = folder / "responses" / "literature_quotes.jsonl"
        if quotes.is_file():
            with quotes.open(encoding="utf-8") as fh:
                verified |= {str(json.loads(x).get("sentence") or "") for x in fh if x.strip()}
    allowed = LC.allowed_quotes([*verified, *LC.ALLOWED_STATEMENTS])
    index = LC.SentenceIndex(min_words=min_words, allowed=allowed)
    for t in texts:
        for p in LC.passages_of(t):
            index.add_text(p)
    for t in LC.http_cache_passages(cache_dir / "literature"):
        index.add_text(t)
    db = cache_dir / "tools.sqlite"
    if passages is not None:
        with passages.open(encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    for p in LC.passages_of(json.loads(line)):
                        index.add_text(p)
    elif db.is_file():
        for t in LC.tool_cache_passages(db):
            index.add_text(t)
    typer.echo(f"{len(index.sentences):,} cached sentences of more than {min_words} words")
    guarded = tuple(protect or ())
    rounds: list[dict[str, object]] = []
    protected: list[dict[str, str]] = []
    while True:
        found = LC.scan(index, deposit)
        protected = [
            {"file": h.file, "sentence": h.sentence}
            for h in found
            if any(g in h.file for g in guarded)
        ]
        hits = [h for h in found if not any(g in h.file for g in guarded)]
        rounds.append(
            {"hits": len(hits), "list": [{"file": h.file, "sentence": h.sentence} for h in hits]}
        )
        typer.echo(f"round {len(rounds)}: {len(hits)} hits ({len(protected)} in protected files)")
        if not hits or not remove or len(rounds) > 3:
            break
        n = LC.remove_hits(index, sorted({Path(h.file) for h in hits}))
        typer.echo(f"  replaced {n} sentences")
    out.parent.mkdir(parents=True, exist_ok=True)
    report = {
        "cached_sentences": len(index.sentences),
        "allowed_quotes": len(index.allowed),
        "rounds": rounds,
        "protected_files": list(guarded),
        "hits_in_protected_files": protected,
    }
    out.write_text(json.dumps(report, indent=1, ensure_ascii=False) + "\n", "utf-8")
    if rounds[-1]["hits"]:
        raise typer.Exit(1)


@data_app.command("deposit-refresh")
def deposit_refresh(
    out: Annotated[Path, typer.Option(help="A staged data-archive folder.")] = Path("runs/deposit"),
    notices: Annotated[
        bool,
        typer.Option(
            help="Copy the current README.md, LICENSES.md and AlphaGenome notice from docs/."
        ),
    ] = True,
) -> None:
    """Recompute MANIFEST.tsv and FILES.md of a staged data-archive folder after in-place edits."""
    from veritum.release.deposit import notice_items, refresh

    rows = refresh(out, notice_items(paths.REPO_ROOT) if notices else ())
    typer.echo(f"MANIFEST.tsv: {len(rows)} files, {sum(r.bytes for r in rows):,} bytes")
