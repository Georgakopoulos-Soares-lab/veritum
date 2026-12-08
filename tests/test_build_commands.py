"""`veritum data build-*` commands and the helpers they added (no real data needed)."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest
from typer.testing import CliRunner

from veritum.cli import app
from veritum.ingest import build as B
from veritum.ingest import gnomad as G
from veritum.ingest import tcga_msi as M

runner = CliRunner()


def test_build_commands_are_registered() -> None:
    out = runner.invoke(app, ["data", "--help"]).output
    for name in ("build-cohorts", "build-cn", "build-t2", "build-tcga-msi", "gnomad-extract"):
        assert name in out


def test_read_regions_inverts_regions_text() -> None:
    by_gene = {"ERG": [(10, 20), (30, 40)], "RUNX1": [(5, 6)]}
    text = G.regions_text(by_gene, "chr21")
    assert G.read_regions(text) == by_gene
    with pytest.raises(ValueError):
        G.read_regions("a\tb\n")


def test_build_all_needs_msk_only_when_asked(tmp_path: Path) -> None:
    raw = tmp_path / "raw"
    with pytest.raises(FileNotFoundError) as exc:
        B.build_all(raw, tmp_path / "out", log=lambda _: None, with_msk=False)
    assert "msk_chord" not in str(exc.value)
    assert "veritum data" in str(exc.value)
    with pytest.raises(FileNotFoundError) as exc:
        B.build_all(raw, tmp_path / "out", log=lambda _: None, with_msk=True)
    assert "msk_chord_2024.tar.gz" in str(exc.value)


def test_tcga_msi_build_calls_prefers_own_table() -> None:
    raw = pd.DataFrame(
        {
            "patient": ["TCGA-AA-0001", "TCGA-AA-0002", "TCGA-AA-0002", "TCGA-AA-0003"],
            "subtype_table": ["COAD", "STAD", "ESCA", "UCEC"],
            "msi_column": ["MSI_status"] * 4,
            "msi_status_raw": ["MSI-H", "MSS", "MSI-H", "unknown"],
        }
    )
    samples = pd.DataFrame(
        {
            "sample_id": ["TCGA-AA-0001-01", "TCGA-AA-0002-01", "TCGA-AA-0003-01"],
            "patient_id": ["TCGA-AA-0001", "TCGA-AA-0002", "TCGA-AA-0003"],
            "cancer_type": ["READ", "STAD", "UCEC"],
        }
    )
    calls = M.build_calls(raw, samples).set_index("sample_id")
    assert list(calls.index) == ["TCGA-AA-0001-01", "TCGA-AA-0002-01"]  # unknown status dropped
    assert calls.loc["TCGA-AA-0001-01", "msi_published"] == "MSI-H"  # READ uses COAD's table
    two = calls.loc["TCGA-AA-0002-01"]
    assert two["subtype_table"] == "STAD" and two["msi_published"] == "MSS"
    assert bool(two["tables_disagree"]) and two["tables"] == "ESCA,STAD"
