"""`veritum data fetch|sources` and the openFDA export check."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import typer
from typer.testing import CliRunner

from veritum.cli import app
from veritum.ingest import cli as data_cli
from veritum.ingest import openfda
from veritum.ingest.fetch import FetchResult
from veritum.ingest.sources import (
    OPENFDA_LABEL_DIR,
    OPENFDA_LABEL_EXPORT,
    OPENFDA_LABEL_PARTS,
    SOURCES_BY_NAME,
    DisallowedURLError,
    check_allowed,
)

runner = CliRunner()


def test_select_sources() -> None:
    assert [s.name for s in data_cli.select_sources(["openfda"], False, [])] == ["openfda"]
    only = data_cli.select_sources(["openfda"], False, ["download.json"])
    assert [f.filename for f in only[0].files] == [f"{OPENFDA_LABEL_DIR}/download.json"]
    with pytest.raises(typer.BadParameter):
        data_cli.select_sources([], False, [])
    with pytest.raises(typer.BadParameter):
        data_cli.select_sources(["nope"], False, [])
    with pytest.raises(typer.BadParameter):
        data_cli.select_sources(["openfda"], False, ["zzz"])


def test_openfda_source_registry() -> None:
    files = SOURCES_BY_NAME["openfda"].files
    assert len(files) == OPENFDA_LABEL_PARTS + 1
    for f in files:
        check_allowed(f.url)
    with pytest.raises(DisallowedURLError):
        check_allowed("https://download.open.fda.gov/drug/event/drug-event-0001.json.zip")
    with pytest.raises(DisallowedURLError):
        check_allowed("https://api.fda.gov/drug/label.json?search=x")


def _index(tmp: Path, date: str, parts: int) -> Path:
    path = tmp / "data" / "raw" / "openfda" / OPENFDA_LABEL_DIR / "download.json"
    path.parent.mkdir(parents=True)
    label = {"export_date": date, "total_records": 5, "partitions": [{}] * parts}
    path.write_text(json.dumps({"results": {"drug": {"label": label}}}))
    return tmp / "data"


def test_check_export(tmp_path: Path) -> None:
    data = _index(tmp_path, OPENFDA_LABEL_EXPORT, OPENFDA_LABEL_PARTS)
    summary = openfda.check_export(data)
    assert summary.startswith(f"openFDA drug label export {OPENFDA_LABEL_EXPORT}")


def test_check_export_mismatch(tmp_path: Path) -> None:
    data = _index(tmp_path, "2030-01-01", OPENFDA_LABEL_PARTS)
    with pytest.raises(openfda.ExportMismatchError, match="not the pinned"):
        openfda.check_export(data)
    with pytest.raises(openfda.ExportMismatchError, match="missing"):
        openfda.check_export(tmp_path / "elsewhere")


def test_fetch_command(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    data = _index(tmp_path, OPENFDA_LABEL_EXPORT, OPENFDA_LABEL_PARTS)
    seen: list[str] = []

    def fake_fetch(sources, folder, log):  # type: ignore[no-untyped-def]
        seen.extend(s.name for s in sources)
        return [FetchResult("openfda", "x", "skipped", 1)]

    monkeypatch.setattr(data_cli, "fetch_sources", fake_fetch)
    result = runner.invoke(app, ["data", "fetch", "openfda", "--data-dir", str(data)])
    assert result.exit_code == 0, result.output
    assert seen == ["openfda"] and "export 2026-11-20" in result.output
    listing = runner.invoke(app, ["data", "sources"])
    assert "openfda" in listing.output
