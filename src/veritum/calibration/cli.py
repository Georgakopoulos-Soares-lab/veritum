"""`veritum calibrate ...`: labels, fit and per-variant checks."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Annotated, Any

import pandas as pd
import typer

from veritum import paths
from veritum.tools.base import ToolContext

calibrate_app = typer.Typer(
    help="Calibration of AlphaMissense and AVI scores.", no_args_is_help=True
)
DataDir = Annotated[Path, typer.Option(help="Data directory.")]
DEFAULT_DATA_DIR = paths.data_dir()  # configs/paths.yaml or $VERITUM_DATA_DIR


def labels_path(ctx: ToolContext) -> Path:
    from veritum.calibration.labels import settings_hash

    return ctx.processed(f"calibration/labels_v0.{settings_hash()}.parquet")


def _ensure_label_index(ctx: ToolContext) -> None:
    """Build the ClinVar index of the label snapshot (ClinVar 20250106) if it is missing."""
    from veritum.calibration.labels import label_snapshots
    from veritum.tools import clinvar

    snap = label_snapshots()["clinvar"]
    if not clinvar.index_path(ctx, snap).is_file():
        typer.echo(f"building the ClinVar {snap.release} index ...")
        clinvar.build_index(ctx, snap)


@calibrate_app.command("labels")
def labels(
    data_dir: DataDir = DEFAULT_DATA_DIR,
    build_missing: Annotated[
        bool, typer.Option(help="Build missing gene tables with the Atlas (AVI) API.")
    ] = True,
    gnomad: Annotated[bool, typer.Option(help="Use the gnomAD extracts as negatives.")] = True,
) -> None:
    """Build the label table (ClinVar 20250106 and CIViC 01-Jan-2025 snapshots, gnomAD
    negatives) with AlphaMissense and AVI scores and the train/test gene split. The AVI gene
    tables come from data/processed/avi/ (data deposit); building missing ones needs your own
    ALPHAGENOME_API_KEY (use --no-build-missing to read only the deposited tables)."""
    from veritum.calibration.labels import (
        build_label_table,
        label_counts,
        settings,
        split_genes,
    )

    ctx = ToolContext(data_dir=data_dir)
    _ensure_label_index(ctx)
    table, summary = build_label_table(
        ctx, build_missing=build_missing, use_gnomad=gnomad, log=typer.echo
    )
    cfg = settings()["split"]
    split = split_genes(table, float(cfg["test_gene_fraction"]), int(cfg["seed"]))
    table["split"] = table["gene"].map(split)
    out = labels_path(ctx)
    out.parent.mkdir(parents=True, exist_ok=True)
    table.to_parquet(out, index=False)
    summary["counts_with_gnomad"] = label_counts(table, True) if summary["gnomad_used"] else None
    summary["counts_without_gnomad"] = label_counts(table, False)
    summary["split"] = {
        role: {
            s: int(
                len(
                    {
                        g
                        for g, r in zip(table["gene"], table["role"], strict=True)
                        if r == role and split[g] == s
                    }
                )
            )
            for s in ("train", "test")
        }
        for role in ("tumour_suppressor", "oncogene", "other")
    }
    summary["test_genes"] = sorted(g for g, s in split.items() if s == "test")
    out.with_suffix(".summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    typer.echo(json.dumps({k: v for k, v in summary.items() if k != "test_genes"}, indent=2))
    typer.echo(f"wrote {out}")


@calibrate_app.command("fit")
def fit(data_dir: DataDir = DEFAULT_DATA_DIR) -> None:
    """Fit isotonic calibrations on training genes; metrics on held-out genes."""
    from veritum.calibration import fit as fitting
    from veritum.calibration.tool import artefact_path

    ctx = ToolContext(data_dir=data_dir)
    table = pd.read_parquet(labels_path(ctx))
    split = dict(zip(table["gene"], table["split"], strict=True))
    result = fitting.run(table, split)
    out = artefact_path(ctx)
    out.write_text(json.dumps(result, indent=1), encoding="utf-8")
    typer.echo(metrics_text(result))
    typer.echo(f"wrote {out}")


def _fmt(v: Any, ci: list[Any] | None = None) -> str:
    if v is None:
        return "–"
    text = f"{v:.3f}"
    if ci and ci[0] is not None:
        text += f" ({ci[0]:.3f}–{ci[1]:.3f})"
    return text


def metrics_text(result: dict[str, Any]) -> str:
    """Markdown table of held-out metrics, with reliability where the positives are."""
    lines = [
        "| Score | Negatives | Subset | n (pos/neg) | Genes | AUROC (95% CI) | AUPRC (95% CI) "
        "| ECE, all bins (95% CI) | ECE, bins with a positive (95% CI) "
        "| Top decile: n (pos), predicted vs observed, O/E (95% CI) |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    subsets = (
        "pooled",
        "tumour_suppressor",
        "oncogene",
        "other",
        "class:missense",
        "class:truncating",
        "class:other",
    )
    for key, m in result["metrics"].items():
        model, neg = key.split("/")
        for subset in subsets:
            if subset not in m:
                continue
            s = m[subset]
            t = s["top_decile"]
            oe = _fmt(t["observed_over_expected"], t["observed_over_expected_ci"])
            top = (
                "–"
                if not t["n"]
                else f"{t['n']} ({t['n_positives']}), {_fmt(t['mean_predicted'])} vs "
                f"{_fmt(t['observed'])}, {oe}"
            )
            label = subset
            lines.append(
                f"| {model} | {neg} | {label} | {s['n']} ({s['n_positives']}/{s['n_negatives']}) "
                f"| {s['n_genes']} | {_fmt(s['auroc'], s['auroc_ci'])} "
                f"| {_fmt(s['auprc'], s['auprc_ci'])} | {_fmt(s['ece'], s['ece_ci'])} "
                f"| {_fmt(s['ece_positive_bins'], s['ece_positive_bins_ci'])} | {top} |"
            )
    return "\n".join(lines)


@calibrate_app.command("genes")
def genes(
    names: Annotated[list[str], typer.Argument(help="Gene symbols, e.g. FAT4 CSMD3.")],
    data_dir: DataDir = DEFAULT_DATA_DIR,
) -> None:
    """Calibrated strength of every dev-case SNV in these genes (the dev-case selection table)."""
    from veritum.calibration.consequence import snv_consequence
    from veritum.calibration.tool import score_calibration
    from veritum.tools import background
    from veritum.tools.variants import VariantQuery

    ctx = ToolContext(data_dir=data_dir)
    dev = pd.read_parquet(ctx.processed("context/dev_selection.parquet"))
    dev = dev[dev["gene"].isin(names) & (dev["kind"] == "SNV")]
    rows = []
    for r in dev.itertuples(index=False):
        chrom, rest = str(r.variant).split(":")
        pos, change = rest.split(" ")
        ref, alt = change.split(">")
        gene = str(r.gene_v46)
        variant = VariantQuery(chrom=chrom, pos=int(pos), ref=ref, alt=alt, gene=gene)
        region = background.coding_region(ctx, gene)
        table = background.gene_table(ctx, region, "coding")
        hit = table[(table["pos"] == int(pos)) & (table["alt"] == alt)]
        am = float(hit["am"].iloc[0]) if len(hit) else float("nan")
        avi = float(hit["avi"].iloc[0]) if len(hit) else float("nan")
        row: dict[str, Any] = {
            "case_id": r.case_id,
            "gene": r.gene,
            "protein_change": r.protein_change,
            "variant": r.variant,
            "consequence": snv_consequence(ctx, gene, int(pos), ref, alt),
            "selection_level": r.level,
            "am": am,
            "avi": avi,
        }
        for model, score in (("alphamissense", am), ("avi", avi)):
            if pd.isna(score):
                row[f"{model}_strength"] = None
                continue
            res = score_calibration(ctx, model, score, gene, variant).outputs  # type: ignore[arg-type]
            row["role"] = res["role"]
            row[f"{model}_stratum"] = res["stratum"]
            row[f"{model}_lr"] = res.get("likelihood_ratio")
            row[f"{model}_lr_lower"] = res.get("likelihood_ratio_lower")
            row[f"{model}_strength"] = res.get("strength") if res["status"] == "found" else None
            row[f"{model}_status"] = res["status"]
        rows.append(row)
    out = pd.DataFrame(rows)
    path = ctx.processed(f"calibration/dev_genes_{'_'.join(names)}.tsv")
    out.to_csv(path, sep="\t", index=False)
    with pd.option_context("display.width", 250, "display.max_columns", 30):
        typer.echo(out.to_string(index=False))
    typer.echo(f"wrote {path}")
