"""`veritum context ...`: tumor context, MSI fit, gene tables, dev-case summary."""

from __future__ import annotations

import json
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Annotated, Any

import pandas as pd
import typer

from veritum import paths
from veritum.tools.base import ToolContext

context_app = typer.Typer(
    help="Tumor context and selection against background.", no_args_is_help=True
)
DataDir = Annotated[Path, typer.Option(help="Data directory.")]
DEFAULT_DATA_DIR = paths.data_dir()  # configs/paths.yaml or $VERITUM_DATA_DIR


@context_app.command("show")
def show(sample_id: str, data_dir: DataDir = DEFAULT_DATA_DIR) -> None:
    """Print a sample's tumor context (without the 96-channel counts)."""
    from veritum.tools.context import tumour_context

    out = dict(tumour_context(ToolContext(data_dir=data_dir), sample_id).outputs)
    out.pop("spectrum", None)
    typer.echo(json.dumps(out, indent=2, default=str))


@context_app.command("fit-msi")
def fit_msi(data_dir: DataDir = DEFAULT_DATA_DIR) -> None:
    """Fit the mutation-based MSI thresholds on MSK-CHORD and validate them on the published
    TCGA calls (samples with PASS MC3 calls); writes data/processed/context/msi_fit.json.
    Copy the thresholds into tools/selection.yaml by hand.

    The shipped thresholds were fitted this way (largest Youden J) before any test-slice run
    and validated on 808 TCGA samples. MSK-CHORD data are not shipped: to refit, download
    msk_chord_2024 from cBioPortal (CC BY-NC-ND 4.0) into
    data/raw/msk_chord/msk_chord_2024.tar.gz and run `veritum data build-cohorts --msk` first."""
    from veritum.tools import msi

    ctx = ToolContext(data_dir=data_dir)
    s = pd.read_parquet(
        ctx.processed("msk_chord_samples.parquet"),
        columns=["sample_id", "gene_panel", "msi_type", "tmb_per_mb"],
    )
    s = s[
        s["msi_type"].isin(["Instable", "Stable"])
        & s["tmb_per_mb"].notna()
        & s["gene_panel"].astype(str).str.startswith("IMPACT")
    ]
    f = msi.feature_table(ctx, "msk_chord", s).merge(s[["sample_id", "msi_type"]], on="sample_id")
    fitted = msi.fit(f, (f["msi_type"] == "Instable").to_numpy())
    t = pd.read_parquet(ctx.processed("tcga_msi.parquet")).merge(
        pd.read_parquet(
            ctx.processed("tcga_samples.parquet"),
            columns=["sample_id", "tmb_per_mb", "mutation_count"],
        ),
        on="sample_id",
    )
    n_published = len(t)
    t = t[t["mutation_count"] > 0]
    ft = msi.feature_table(ctx, "tcga", t[["sample_id", "tmb_per_mb"]]).merge(
        t[["sample_id", "cancer_type", "msi_published"]], on="sample_id"
    )
    validation: dict[str, Any] = {}
    for name, g in [("all", ft), *ft.groupby("cancer_type")]:
        validation[str(name)] = msi.confusion(
            msi.predict(g, fitted["tmb_min"], fitted["hp_fraction_min"]),
            (g["msi_published"] == "MSI-H").to_numpy(),
        )
    report = {
        "msk_chord_fit": fitted,
        "tcga_published_samples": n_published,
        "tcga_without_pass_calls": n_published - len(t),
        "tcga_validation": validation,
    }
    out = ctx.processed("context/msi_fit.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2))
    typer.echo(json.dumps(report, indent=2))


@context_app.command("gene-tables")
def gene_tables(
    genes_file: Path,
    data_dir: DataDir = DEFAULT_DATA_DIR,
    workers: Annotated[int, typer.Option(help="Genes built in parallel.")] = 8,
) -> None:
    """Build the per-gene tables of all possible coding SNVs (AlphaMissense + Atlas AVI) for the
    genes listed one per line in GENES_FILE (cached; existing tables are skipped)."""
    from veritum.tools.background import coding_region, default_atlas, gene_table, table_path

    ctx = ToolContext(data_dir=data_dir)
    names = [g.strip() for g in genes_file.read_text().splitlines() if g.strip()]
    todo = []
    for g in names:
        try:
            region = coding_region(ctx, g)
        except Exception:
            continue
        if not table_path(ctx, region, "coding").is_file():
            todo.append(region)
    typer.echo(f"{len(names)} genes, {len(todo)} to build")
    client = default_atlas()
    start, done, failed = time.monotonic(), 0, []

    def build(region: Any) -> int:
        return len(gene_table(ctx, region, "coding", lambda: client))

    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(build, r): r for r in todo}
        for fut in as_completed(futures):
            done += 1
            try:
                fut.result()
            except Exception as exc:  # recorded and skipped; rerun to retry
                failed.append(f"{futures[fut].gene_name}: {exc}")
            if done % 100 == 0 or done == len(todo):
                typer.echo(
                    f"  {done}/{len(todo)} genes, {time.monotonic() - start:.0f} s, "
                    f"{len(failed)} failed"
                )
    for f in failed[:20]:
        typer.echo(f"  FAILED {f}")


@context_app.command("dev-summary")
def dev_summary(data_dir: DataDir = DEFAULT_DATA_DIR) -> None:
    """Selection levels of every coding call of the hypermutated dev cases: hotspot drivers,
    non-hotspot high-impact hits by level, and model (a) vs (b) disagreements."""
    from veritum.tools.context import sample_calls, territory
    from veritum.tools.selection import selection_level
    from veritum.tools.variants import VariantQuery

    ctx = ToolContext(data_dir=data_dir)
    dev = pd.read_csv(ctx.processed("dev_cases.tsv"), sep="\t")
    exome = territory(ctx, "exome")
    rows = []
    for case in dev[dev["hypermutated"]].itertuples():
        calls = sample_calls(ctx, case.case_id)
        calls = calls[exome.mask(calls) & calls["kind"].isin(["SNV", "INS", "DEL"])]
        for r in calls.itertuples():
            v = VariantQuery(
                chrom=r.chrom,
                pos=int(r.start),
                ref=r.ref,
                alt=r.alt,
                gene=r.gene,
                protein_change=r.protein_change if isinstance(r.protein_change, str) else None,
            )
            try:
                o = selection_level(ctx, case.case_id, v, case.cancer_type).outputs
            except Exception as exc:
                rows.append(
                    {
                        "case_id": case.case_id,
                        "variant": v.label(),
                        "gene": r.gene,
                        "error": str(exc)[:200],
                    }
                )
                continue
            base = {
                "case_id": case.case_id,
                "cohort": case.cohort,
                "cancer_type": case.cancer_type,
                "variant": o["variant"],
                "gene": r.gene,
                "protein_change": v.protein_change,
                "kind": r.kind,
                "status": o["status"],
                "gene_basis": o.get("gene_basis"),
                "reason": o.get("reason"),
            }
            if o["status"] != "found":
                rows.append(base)
                continue
            lv = o["levels_by_model"]
            rows.append(
                {
                    **base,
                    "gene_v46": o["gene_v46"],
                    "level": o["level"],
                    "hotspot": "Cancer Hotspots hotspot" in o["curated"],
                    "curated": ",".join(o["curated"]),
                    "high_impact": bool(o["variant_impact"] and o["variant_impact"]["high"]),
                    "level_a": lv.get("a"),
                    "level_b": lv.get("b"),
                    "model_used": o["model_used"],
                    "expected": o["background_expected"],
                    "p": o["p"],
                }
            )
    table = pd.DataFrame(rows)
    out = ctx.processed("context/dev_selection.parquet")
    table.to_parquet(out, index=False)
    errors = table["error"].notna() if "error" in table else pd.Series(False, index=table.index)
    ok = table[~errors & (table["status"] == "found")]
    not_covered = table[~errors & (table["status"] == "not_covered")]
    hot = ok[ok["hotspot"].astype(bool)]
    nonhot_high = ok[~ok["hotspot"].astype(bool) & ok["high_impact"].astype(bool)]
    strong_nonhot = nonhot_high[nonhot_high["level"] == "strong"]
    both = ok[ok["level_a"].notna() & ok["level_b"].notna()]
    differ = both[both["level_a"] != both["level_b"]]
    pairs = differ.groupby(["level_a", "level_b"]).size().sort_values(ascending=False)
    summary = {
        "calls": len(table),
        "found": len(ok),
        "not_covered": len(not_covered),
        "not_covered_genes": sorted(set(not_covered["gene"])),
        "errors": int(errors.sum()),
        "gene_basis": ok["gene_basis"].value_counts().to_dict(),
        "hotspot_hits": len(hot),
        "hotspot_levels": hot["level"].value_counts().to_dict(),
        "non_hotspot_high_impact_hits": len(nonhot_high),
        "non_hotspot_high_impact_levels": nonhot_high["level"].value_counts().to_dict(),
        "strong_non_hotspot_hits": [
            {
                k: r[k]
                for k in ("gene", "protein_change", "variant", "case_id", "cancer_type", "reason")
            }
            for _, r in strong_nonhot.iterrows()
        ],
        "snvs_with_both_models": len(both),
        "model_a_b_disagree": len(differ),
        "model_a_b_disagree_pairs": {f"a={a} / b={b}": int(n) for (a, b), n in pairs.items()},
        "per_case": ok.groupby("case_id")["level"]
        .value_counts()
        .unstack(fill_value=0)
        .to_dict(orient="index"),
    }
    (ctx.processed("context/dev_selection_summary.json")).write_text(
        json.dumps(summary, indent=2, default=int)
    )
    typer.echo(json.dumps(summary, indent=2, default=int))
