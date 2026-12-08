"""`veritum therapy rules|fda-gold|fda-index`: the therapy section's generated tables."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated

import typer

therapy_app = typer.Typer(help="Therapy evidence: rule table, FDA label index and gold list.",
                          no_args_is_help=True)  # fmt: skip


def _ctx(data_dir: Path | None):  # type: ignore[no-untyped-def]
    from veritum import paths
    from veritum.tools.base import ToolContext

    return ToolContext(
        data_dir=paths.data_dir() if data_dir is None else data_dir, cache_path=None, runs_dir=None
    )


DataDir = Annotated[
    Path | None,
    typer.Option(help="Data folder (default: configs/paths.yaml or $VERITUM_DATA_DIR)."),
]


@therapy_app.command("fda-index")
def fda_index(data_dir: DataDir = None) -> None:
    """Build the FDA label index from the downloaded openFDA export (a derived file)."""
    from veritum.tools import fda_labels

    ctx = _ctx(data_dir)
    path = fda_labels.ensure_index(ctx)
    index = fda_labels.load_index(ctx)
    typer.echo(
        f"{path}: {index['records']:,} records, {index['oncology_candidates']} oncology labels "
        f"naming a gene, {len(index['labels'])} drugs with biomarker sentences"
    )


@therapy_app.command("rules")
def rules(
    data_dir: DataDir = None,
    out: Annotated[Path | None, typer.Option(help="Output (default configs/...).")] = None,
) -> None:
    """Generate configs/resistance_rules.yaml from the pinned CIViC release and FDA labels."""
    from veritum.collector import resistance

    table = resistance.write_rules(_ctx(data_dir), out or resistance.RULES_PATH)
    typer.echo(f"wrote {out or resistance.RULES_PATH}: {table['counts']}")


@therapy_app.command("fda-gold")
def fda_gold(data_dir: DataDir = None) -> None:
    """Evaluate the FDA label gold list (tests/gold/fda_pairs.yaml): recall, false matches."""
    from veritum.tools import fda_gold as gold

    report = gold.evaluate(_ctx(data_dir), gold.load_pairs())
    for r in report["results"]:
        mark = "ok  " if r.ok else "FAIL"
        typer.echo(f"{mark} [{r.expect}] {r.name}")
        for line in r.lines:
            typer.echo(f"       {line}")
    typer.echo(
        f"recall {report['found']}/{report['positives']} = {report['recall']:.2f}; "
        f"false matches {len(report['false_matches'])}/{report['negatives']}"
        + (f": {', '.join(report['false_matches'])}" if report["false_matches"] else "")
    )
