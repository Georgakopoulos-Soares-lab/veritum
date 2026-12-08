"""MaveDB score-set licenses (docs/mavedb-licenses.md) from cached responses; no network, no
data."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from typer.testing import CliRunner

from veritum.cli import app
from veritum.release import mavedb_licenses as M


def _set(urn: str, short: str, abstract: str = "Abstract text.") -> dict[str, Any]:
    return {
        "urn": urn,
        "title": f"Set {urn[-3:]} | assay",
        "shortDescription": "d",
        "publishedDate": "2024-01-01",
        "targetGenes": [{"name": "TP53", "mappedHgncName": "TP53"}],
        "license": {"shortName": short, "link": f"https://example.org/{short}"},
        "primaryPublicationIdentifiers": [
            {"dbName": "PubMed", "identifier": "123", "title": "t", "abstract": abstract}
        ],
    }


def _cache(tmp_path: Path) -> Path:
    cache = tmp_path / "mavedb"
    cache.mkdir()
    listing = {
        "symbol": "TP53",
        "scoreSets": [
            _set("urn:mavedb:1-a-1", "CC0"),
            _set("urn:mavedb:2-a-1", "CC BY 4.0"),
            _set("urn:mavedb:3-a-1", "CC BY-SA 4.0"),
        ],
        "total": 3,
    }
    records = {
        "a.json": {"url": "https://api.mavedb.org/api/v1/genes/TP53?limit=100&offset=0",
                   "body": json.dumps(listing)},
        "b.json": {"url": "https://api.mavedb.org/api/v1/genes/XYZ?limit=100&offset=0",
                   "body": None},
        "c.json": {"url": "https://api.mavedb.org/api/v1/score-sets/urn%3Amavedb%3A1-a-1/scores",
                   "body": "accession,hgvs_pro,score\n"},
    }  # fmt: skip
    for name, rec in records.items():
        (cache / name).write_text(json.dumps(rec), "utf-8")
    return cache


@pytest.mark.parametrize(
    ("name", "ok"),
    [
        ("CC0", True),
        ("CC BY 4.0", True),
        ("CC BY 3.0", True),
        ("CC BY-SA 4.0", False),
        ("CC BY-NC 4.0", False),
        ("CC BY-NC-SA 4.0", False),
        ("not stated", False),
        (None, False),
    ],
)
def test_is_depositable(name: str | None, ok: bool) -> None:
    assert M.is_depositable(name) is ok


def test_score_set_licenses_and_markdown(tmp_path: Path) -> None:
    rows = M.score_set_licenses(_cache(tmp_path))
    assert [(r.urn, r.license, r.depositable) for r in rows] == [
        ("urn:mavedb:1-a-1", "CC0", True),
        ("urn:mavedb:2-a-1", "CC BY 4.0", True),
        ("urn:mavedb:3-a-1", "CC BY-SA 4.0", False),
    ]
    assert rows[0].publication == "PubMed 123"
    text = M.markdown(rows, "2026-11-29")
    assert "3 sets: CC0 1, CC BY 4.0 1, CC BY-SA 4.0 1" in text
    assert "Set -a1 / assay" not in text and "/ assay" in text  # pipes escaped
    assert text.count("| yes |") == 2 and text.count("| no |") == 1


def test_deposit_body_strips_abstracts_and_reduces_other_licenses(tmp_path: Path) -> None:
    listing = {"scoreSets": [_set("urn:mavedb:1-a-1", "CC0"), _set("u:3", "CC BY-SA 4.0")]}
    out = M.deposit_body(listing)
    assert "abstract" not in json.dumps(out)
    assert out["scoreSets"][0]["shortDescription"] == "d"  # depositable: kept whole
    assert set(out["scoreSets"][1]) == set(M.TOOL_FIELDS)  # others: what the tool reads
    detail = {"urn": "u", "primaryPublicationIdentifiers": [{"identifier": "1", "abstract": "x"}]}
    assert M.deposit_body(detail) == {"urn": "u", "primaryPublicationIdentifiers": [
        {"identifier": "1"}]}  # fmt: skip
    assert listing["scoreSets"][0]["primaryPublicationIdentifiers"][0]["abstract"]  # unchanged


def test_cli_writes_the_license_table(tmp_path: Path) -> None:
    out = tmp_path / "licenses.md"
    args = ["data", "mavedb-licenses", "--cache-dir", str(_cache(tmp_path)), "--out", str(out)]
    result = CliRunner().invoke(app, args)
    assert result.exit_code == 0, result.output
    assert "3 score sets, 2 CC0 or CC BY" in result.output
    assert "urn:mavedb:3-a-1" in out.read_text("utf-8")
    empty = tmp_path / "empty"
    empty.mkdir()
    bad = CliRunner().invoke(app, ["data", "mavedb-licenses", "--cache-dir", str(empty)])
    assert bad.exit_code != 0
