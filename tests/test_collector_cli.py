"""`veritum collect`: single variant and TSV batch (tools faked; no data, no network)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from collector_fakes import FakeTools, ctx_for, hotspot_found
from typer.testing import CliRunner

from veritum.cli import app
from veritum.collector import cli as collector_cli
from veritum.collector import collect as collect_module
from veritum.schemas.report import VariantReport


@pytest.fixture
def fake(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> FakeTools:
    tools = FakeTools(monkeypatch)
    tools.answers["hotspot_lookup"] = hotspot_found()
    real = collect_module.collect

    def collect(*args: Any, **kwargs: Any) -> Any:
        return real(*args, ctx=ctx_for(tmp_path), **kwargs)

    monkeypatch.setattr(collector_cli, "collect", collect)
    return tools


def test_single_variant(fake: FakeTools, tmp_path: Path) -> None:
    out = tmp_path / "r.json"
    result = CliRunner().invoke(
        app,
        ["collect", "--variant", "chr12:25245350:C:T", "--gene", "KRAS", "--protein-change",
         "G12D", "--cancer-type", "coadread", "--out", str(out)],
    )  # fmt: skip
    assert result.exit_code == 0, result.output
    report = VariantReport.model_validate_json(out.read_text())
    assert report.cancer_type == "COADREAD" and report.lines[0].source == "Cancer Hotspots v2"
    assert report.query.gene == "KRAS" and report.query.protein_change == "G12D"
    assert json.loads(result.output)["lines"] == len(report.lines)


def test_batch(fake: FakeTools, tmp_path: Path) -> None:
    tsv = tmp_path / "batch.tsv"
    tsv.write_text(
        "id\tchrom\tpos\tref\talt\tgene\tprotein_change\tcancer_type\tsample_id\n"
        "a\tchr12\t25245350\tC\tT\tKRAS\tG12D\tCOADREAD\t\n"
        "\tchr7\t140753336\tA\tT\tBRAF\tV600E\tSKCM\tTCGA-AA-0000-01\n"
    )
    out = tmp_path / "reports"
    result = CliRunner().invoke(
        app, ["collect", "--batch", str(tsv), "--out-dir", str(out), "--parallel", "2"]
    )
    assert result.exit_code == 0, result.output
    assert sorted(p.name for p in out.glob("*.json")) == [
        "a.json",
        "batch_summary.json",
        "v002.json",
    ]
    summary = json.loads((out / "batch_summary.json").read_text())
    assert summary["reports"] == 2 and summary["max_seconds"] >= summary["median_seconds"]
    assert VariantReport.model_validate_json((out / "v002.json").read_text()).sample_id == (
        "TCGA-AA-0000-01"
    )


def test_bad_inputs(fake: FakeTools, tmp_path: Path) -> None:
    runner = CliRunner()
    assert runner.invoke(app, ["collect", "--variant", "chr1:5:A"]).exit_code != 0
    assert runner.invoke(app, ["collect", "--batch", str(tmp_path / "x.tsv")]).exit_code != 0
    bad = tmp_path / "bad.tsv"
    bad.write_text("chrom\tpos\n")
    assert (
        runner.invoke(app, ["collect", "--batch", str(bad), "--out-dir", str(tmp_path)]).exit_code
        != 0
    )
