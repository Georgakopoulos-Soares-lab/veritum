"""`veritum viewer build|audit`: the static report viewer and the blind hand-audit page."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Annotated

import typer

viewer_app = typer.Typer(
    help="Static report viewer and hand-audit page (open from disk).", no_args_is_help=True
)


@viewer_app.command("build")
def build_command(
    inputs: Annotated[
        list[Path], typer.Argument(help="Report JSON files or folders, then the output folder.")
    ],
    title: Annotated[str, typer.Option(help="Index page title.")] = "VERITUM reports",
) -> None:
    """Write a self-contained static site: OUT/index.html and one page per report.

    Usage: veritum viewer build <reports...> <out>. Arm results under runs/.../arms/ (arms 3, 4,
    5) and bare reports (examples/) are read; other JSON files are listed as skipped.
    """
    from veritum.viewer.site import build_site

    if len(inputs) < 2:
        raise typer.BadParameter("give one or more report files or folders, then the output")
    *reports, out = inputs
    missing = [str(p) for p in reports if not p.exists()]
    if missing:
        raise typer.BadParameter(f"not found: {', '.join(missing)}")
    loaded = build_site(reports, out, title=title)
    for path, why in loaded.skipped:
        typer.echo(f"skipped {path}: {why}")
    typer.echo(f"wrote {len(loaded.reports)} report pages and {out / 'index.html'}")
    if not loaded.reports:
        raise typer.Exit(1)


@viewer_app.command("audit")
def audit_command(
    arms_dir: Annotated[Path, typer.Option(help="Folder of saved arm results (test runs).")],
    judgments: Annotated[Path, typer.Option(help="judgments.jsonl with both judges (run 1).")],
    audit_dir: Annotated[
        Path, typer.Option(help="Audit folder: audit_seed.json and the two key files.")
    ],
    out: Annotated[Path, typer.Option(help="Output folder for audit.html.")],
    judges: Annotated[str, typer.Option(help="The two judges, as in the audit sheets")] = (
        "gemini,opus"
    ),
) -> None:
    """Write the blind hand-audit page (OUT/audit.html) with the audit entries.

    The entries are rebuilt with the seeds and counts in audit_seed.json, exactly as `veritum
    score audit-sheets` drew them; the build checks them against the saved key files and stops if
    they differ. The page shows only the sheet fields; nothing from the keys. No model call.
    """
    from veritum.arms.inputs import benchmark_dir
    from veritum.arms.schema import load_results
    from veritum.scoring import audit as A
    from veritum.scoring.cli import load_judgments
    from veritum.viewer.audit import key_matches, render_audit_page

    names = tuple(n.strip() for n in judges.split(",") if n.strip())
    if len(names) != 2:
        raise typer.BadParameter("give two judges")
    seeds = json.loads((audit_dir / "audit_seed.json").read_text("utf-8"))
    s_seed, l_seed = seeds["sentences"], seeds["literature"]
    results = load_results(arms_dir)
    s_sheet, s_key, _ = A.sentence_sheet(
        results,
        load_judgments(judgments),
        (names[0], names[1]),
        n=int(s_seed["quota_per_arm"]) * 4,  # arms 1, 2, 3, 5
        run=int(s_seed["run"]),
        seed=int(s_seed["seed"]),
    )
    l_sheet, l_key, _ = A.literature_sheet(
        results,
        benchmark_dir(),
        n=int(l_seed["picked"]),
        run=int(l_seed["run"]),
        seed=int(l_seed["seed"]),
    )
    same = key_matches(
        s_key, audit_dir / "audit_sentences_key.tsv", ["sheet_id", "name", "sentence_id"]
    ) and key_matches(
        l_key, audit_dir / "audit_literature_key.tsv", ["sheet_id", "name", "line_id", "pmid"]
    )
    del s_key, l_key  # nothing from the keys reaches the page
    if not same:
        typer.echo("the rebuilt entries differ from the saved key files; no page written", err=True)
        raise typer.Exit(1)
    out.mkdir(parents=True, exist_ok=True)
    (out / "audit.html").write_text(render_audit_page(s_sheet, l_sheet), encoding="utf-8")
    typer.echo(
        f"wrote {out / 'audit.html'}: {len(s_sheet)} sentences, {len(l_sheet)} literature "
        "lines (same entries as the audit sheets)"
    )
