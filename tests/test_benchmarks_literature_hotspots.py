"""Benchmark readers: CIViC-Fact document records as a PMC source; hotspot rows merged."""

from __future__ import annotations

import gzip
import json
from pathlib import Path

import pandas as pd
import pytest

from veritum.benchmarks import sources


def test_civicfact_documents_add_pmc_and_license(tmp_path: Path) -> None:
    path = tmp_path / "data.jsonl.gz"
    records = (
        {"document.pmid": "1", "document.pmcid": "PMC5", "document.license": "CC BY"},
        {"document.pmid": "2", "document.pmcid": "", "document.license": ""},
        {"document.pmid": "3", "document.pmcid": "77", "document.license": "none"},
    )
    with gzip.open(path, "wt") as fh:
        for rec in records:
            fh.write(json.dumps(rec) + "\n")
    base = {"9": sources.PubMedInfo(pmcid="PMC9")}
    idx = sources.add_civicfact_documents(base, path)
    assert (idx["1"].pmcid, idx["1"].license) == ("PMC5", "CC BY")
    assert idx["2"].seen and not idx["2"].pmcid
    assert (idx["3"].pmcid, idx["3"].license) == ("PMC77", "")
    assert idx["9"].pmcid == "PMC9" and "1" not in base
    assert sources.add_civicfact_documents(base, tmp_path / "missing.gz")["9"].pmcid == "PMC9"


def test_hotspot_rows_merge_per_residue(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    sheets = {
        "SNV-hotspots": pd.DataFrame(
            {
                "Hugo_Symbol": ["NRAS", "NRAS"],
                "Amino_Acid_Position": ["61", "61"],
                "Variant_Amino_Acid": ["R:204", "K:142"],
            }
        ),
        "INDEL-hotspots": pd.DataFrame(
            {
                "Hugo_Symbol": ["EGFR"],
                "Amino_Acid_Position": ["745-750"],
                "Variant_Amino_Acid": ["E746_A750del:50"],
            }
        ),
    }
    monkeypatch.setattr(
        sources.pd, "read_excel", lambda path, sheet_name, dtype: sheets[sheet_name]
    )
    hotspots = sources.load_hotspots(tmp_path)
    assert [(h.record_id, h.variants) for h in hotspots] == [
        ("hotspots_v2:SNV:NRAS:61", {"R": 204, "K": 142}),
        ("hotspots_v2:INDEL:EGFR:745-750", {"E746_A750del": 50}),
    ]
    indel = sources.hotspot_matches(tmp_path, "EGFR", "E746_A750del", True)
    assert [h.record_id for h in indel] == ["hotspots_v2:INDEL:EGFR:745-750"]
    assert sources.hotspot_matches(tmp_path, "NRAS", "Q61K", False)[0].variants["K"] == 142
    assert sources.hotspot_matches(tmp_path, "NRAS", "Q61K", True) == []
