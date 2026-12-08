"""Command-line interface: `veritum schema|serve|collect|summarize|run|data|therapy|bench|
alphagenome|avi|t2|context|calibrate|arms|score|pilot|viewer`."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Annotated

import typer

from veritum.arms.cli import arms_app
from veritum.benchmarks.cli import bench_app
from veritum.calibration.cli import calibrate_app
from veritum.collector.cli import collect_command
from veritum.collector.therapy_cli import therapy_app
from veritum.ingest import build_cli as _build_cli  # noqa: F401 (registers data build-* commands)
from veritum.ingest.cli import data_app
from veritum.paths import REPO_ROOT
from veritum.schemas.report import VariantReport, report_json_schema
from veritum.scoring.cli import pilot_app, score_app
from veritum.summary.cli import (
    frozen_check_command,
    planted_command,
    run_command,
    summarize_command,
)
from veritum.tools.alphagenome_cli import alphagenome_app
from veritum.tools.avi_cli import avi_app, t2_app
from veritum.tools.context_cli import context_app
from veritum.viewer.cli import viewer_app

SCHEMA_PATH = REPO_ROOT / "schemas" / "variant_report.schema.json"

app = typer.Typer(
    help="VERITUM: Verified Evidence Reports for Interpreting TUMor Variants (research use only).",
    no_args_is_help=True,
)
schema_app = typer.Typer(help="Variant report schema.", no_args_is_help=True)
app.add_typer(schema_app, name="schema")
app.add_typer(alphagenome_app, name="alphagenome")
app.add_typer(avi_app, name="avi")
app.add_typer(t2_app, name="t2")
app.add_typer(context_app, name="context")
app.add_typer(calibrate_app, name="calibrate")
app.add_typer(data_app, name="data")
app.add_typer(therapy_app, name="therapy")
app.add_typer(bench_app, name="bench")
app.add_typer(arms_app, name="arms")
app.add_typer(score_app, name="score")
app.add_typer(pilot_app, name="pilot")
app.add_typer(viewer_app, name="viewer")
serve_app = typer.Typer(help="MCP servers (stdio).", no_args_is_help=True)
app.add_typer(serve_app, name="serve")
app.command("collect")(collect_command)
app.command("summarize")(summarize_command)
app.command("run")(run_command)
app.command("planted")(planted_command)
app.command("frozen-check")(frozen_check_command)


@serve_app.command("knowledge")
def serve_knowledge(
    data_dir: Annotated[
        Path | None,
        typer.Option(help="Data directory (default: configs/paths.yaml or $VERITUM_DATA_DIR)."),
    ] = None,
    run_config: Annotated[
        Path | None,
        typer.Option(help="Run config YAML (as_of, task, exclude_tools); logged in runs/."),
    ] = None,
    run_id: Annotated[
        str | None,
        typer.Option(help="Log ToolCalls under <runs-dir>/<run_id>/ (default: a new run id)."),
    ] = None,
    runs_dir: Annotated[Path | None, typer.Option(help="Runs directory (default: runs/).")] = None,
) -> None:
    """Start the knowledge-lookup MCP server on stdio."""
    from veritum import paths
    from veritum.tools.base import ToolContext, new_run_id
    from veritum.tools.runconfig import load_run_config, start_run
    from veritum.tools.server import build_server

    data = paths.data_dir() if data_dir is None else data_dir
    runs = paths.runs_dir() if runs_dir is None else runs_dir
    ctx = (
        ToolContext(data_dir=data, runs_dir=runs, run_id=run_id or new_run_id())
        if run_config is None
        else start_run(load_run_config(run_config), data_dir=data, runs_dir=runs, run_id=run_id)
    )
    build_server(ctx).run("stdio")


def render_schema() -> str:
    """JSON schema of VariantReport, as committed to `schemas/`."""
    return json.dumps(report_json_schema(), indent=2) + "\n"


@schema_app.command("export")
def export_schema(
    out: Annotated[Path, typer.Option(help="Output path.")] = SCHEMA_PATH,
) -> None:
    """Write the VariantReport JSON schema."""
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(render_schema(), encoding="utf-8")
    typer.echo(f"wrote {out}")


@schema_app.command("diff")
def diff_reports(
    frozen: Annotated[Path, typer.Argument(help="Reference report JSON (or saved arm result).")],
    new: Annotated[Path, typer.Argument(help="Report JSON to compare (or saved arm result).")],
) -> None:
    """Compare two reports apart from timestamps (incl. run-date stamps), call IDs and cache
    blocks. Exit 1 when they differ."""
    from veritum.release.compare import report_differences, unwrap

    a = unwrap(json.loads(frozen.read_text(encoding="utf-8")))
    b = unwrap(json.loads(new.read_text(encoding="utf-8")))
    found = report_differences(a, b)
    for path in found:
        typer.echo(f"differs: {path}")
    typer.echo("identical" if not found else f"{len(found)} differences")
    if found:
        raise typer.Exit(1)


@schema_app.command("validate")
def validate_reports(
    reports: Annotated[list[Path], typer.Argument(help="Report JSON files.")],
) -> None:
    """Validate variant report JSON files against schema v1."""
    failed = False
    for path in reports:
        try:
            VariantReport.model_validate_json(path.read_text(encoding="utf-8"))
        except Exception as exc:  # report every file, not just the first failure
            failed = True
            typer.echo(f"FAIL {path}: {exc}", err=True)
        else:
            typer.echo(f"ok   {path}")
    if failed:
        raise typer.Exit(1)
