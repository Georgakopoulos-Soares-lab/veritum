"""`veritum avi ...` and `veritum t2 ...` commands."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Annotated

import pandas as pd
import typer

from veritum import paths

avi_app = typer.Typer(help="AlphaGenome Variant Impact (AVI) scores.", no_args_is_help=True)
t2_app = typer.Typer(help="T2 validation tables.", no_args_is_help=True)

DataDir = Annotated[Path, typer.Option(help="Data directory (gitignored).")]
DEFAULT_DATA_DIR = paths.data_dir()  # configs/paths.yaml or $VERITUM_DATA_DIR
COHORT_TABLES = {
    "TCGA": ("tcga_mutations.parquet", "sample_id"),
    "MSK-CHORD": ("msk_chord_mutations.parquet", "Tumor_Sample_Barcode"),
    "PCAWG": ("pcawg_mutations.parquet", "Donor_ID"),
}
LIFTED = ["chrom_38", "start_38", "ref_38", "alt_38"]


def dev_case_calls(data_dir: Path) -> pd.DataFrame:
    """liftover-ok calls of the 50 dev cases (case_id, cohort + lifted variant columns)."""
    import pyarrow.dataset as ds

    dev = pd.read_csv(data_dir / "processed" / "dev_cases.tsv", sep="\t")
    parts = []
    for cohort, sub in dev.groupby("cohort"):
        table, column = COHORT_TABLES[str(cohort)]
        frame = (
            ds.dataset(data_dir / "processed" / table)
            .to_table(
                columns=[column, *LIFTED],
                filter=ds.field(column).isin(list(sub["case_id"]))
                & (ds.field("liftover_status") == "ok"),
            )
            .to_pandas()
            .rename(columns={column: "case_id"})
        )
        frame.insert(1, "cohort", cohort)
        parts.append(frame)
    return pd.concat(parts, ignore_index=True)


def t2_calls(data_dir: Path) -> pd.DataFrame:
    """Calls of the T2 sets (splicing, expression, truncating), with the set name."""
    t2 = data_dir / "processed" / "t2"
    parts = []
    for name in ("splicing", "expression", "truncating"):
        frame = pd.read_parquet(t2 / f"{name}.parquet", columns=["Donor_ID", *LIFTED])
        frame.insert(1, "t2_set", name)
        parts.append(frame)
    return pd.concat(parts, ignore_index=True)


@avi_app.command("inputs")
def inputs(data_dir: DataDir = DEFAULT_DATA_DIR) -> None:
    """Write the AVI batch inputs to data/processed/avi/inputs/: dev_cases, t2_sets and
    t2_burden (every call in the gene burden window of a T2 expression pair)."""
    from veritum.tools import gencode
    from veritum.tools.base import ToolContext
    from veritum.tools.burden import read_pcawg_calls, window_call_table

    ctx = ToolContext(data_dir=data_dir)
    out = data_dir / "processed" / "avi" / "inputs"
    out.mkdir(parents=True, exist_ok=True)
    pairs = pd.read_parquet(data_dir / "processed" / "t2" / "expression_pairs.parquet")
    genes = pd.read_parquet(gencode.tables_dir(ctx) / "genes.parquet")
    calls = read_pcawg_calls(
        ctx.processed("pcawg_mutations.parquet"), sorted(pairs["donor_id"].unique())
    )
    sets = {
        "dev_cases": dev_case_calls(data_dir),
        "t2_sets": t2_calls(data_dir),
        "t2_burden": window_call_table(pairs, genes, calls),
    }
    for name, frame in sets.items():
        frame.to_parquet(out / f"{name}.parquet", index=False)
        unique = frame[LIFTED].drop_duplicates()
        typer.echo(f"{name}: {len(frame)} rows, {len(unique)} unique variants")


@avi_app.command("batch")
def batch(
    input_path: Annotated[Path, typer.Option("--input", help="Parquet with variant columns.")],
    workers: Annotated[int, typer.Option(help="Parallel requests.")] = 10,
    rate: Annotated[float | None, typer.Option(help="Max requests per second.")] = None,
    top_modality: Annotated[
        bool, typer.Option(help="Also request the feature breakdown; store only the top modality.")
    ] = False,
    limit: Annotated[int | None, typer.Option(help="Only the first N unique variants.")] = None,
    data_dir: DataDir = DEFAULT_DATA_DIR,
) -> None:
    """Score every unique variant of a Parquet file with AVI (resumable: cached variants are
    skipped). Writes a summary and a per-variant table to data/processed/avi/."""
    from veritum.tools import avi
    from veritum.tools.base import ToolContext

    ctx = ToolContext(data_dir=data_dir)
    summary = avi.run_batch(
        ctx,
        input_path,
        workers=workers,
        per_second=rate,
        top_modality=top_modality,
        limit=limit,
        log=typer.echo,
    )
    out = data_dir / "processed" / "avi"
    out.mkdir(parents=True, exist_ok=True)
    stem = input_path.stem
    (out / f"{stem}.summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    avi.scores_table(ctx, input_path, top_modality).to_parquet(
        out / f"{stem}.scores.parquet", index=False
    )
    typer.echo(json.dumps(summary, indent=2))


@t2_app.command("burden-table")
def burden_table_cmd(data_dir: DataDir = DEFAULT_DATA_DIR) -> None:
    """Gene burden v1 for every T2 expression pair -> data/processed/t2/burden_table.parquet
    (aggregate score, hits, largest AVI percentile, copy number, expression z, TSG flag)."""
    from veritum.tools.base import ToolContext
    from veritum.tools.burden import burden_table, load_burden_data, table_report

    ctx = ToolContext(data_dir=data_dir)
    t2 = data_dir / "processed" / "t2"
    pairs = pd.read_parquet(t2 / "expression_pairs.parquet")
    data = load_burden_data(ctx, sorted(pairs["donor_id"].unique()))
    table = burden_table(ctx, pairs, data, log=typer.echo)
    table.to_parquet(t2 / "burden_table.parquet", index=False)
    report = table_report(table)
    (t2 / "burden_table_report.json").write_text(json.dumps(report, indent=2) + "\n")
    typer.echo(json.dumps(report, indent=2))
