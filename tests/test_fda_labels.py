"""FDA label index and lookup (veritum.tools.fda_labels) on a small synthetic export, plus the
real export when it is present (skipped otherwise)."""

from __future__ import annotations

import dataclasses
import datetime as dt
import json
import zipfile
from pathlib import Path
from typing import Any

import pytest

from veritum.collector import conditions
from veritum.ingest.manifest import (
    Manifest,
    ManifestEntry,
    load_manifest,
    save_manifest,
    sha256_file,
    utc_now,
)
from veritum.tools import fda_labels
from veritum.tools.base import ToolContext

PART = f"{fda_labels.OPENFDA_LABEL_DIR}/drug-label-0001-of-0001.json.zip"
REPO = Path(__file__).parents[1]


def record(set_id: str, generic: str, brand: str, app: str, eff: str, text: str) -> dict[str, Any]:
    return {
        "id": f"id-{set_id}",
        "set_id": set_id,
        "version": "3",
        "effective_time": eff,
        "indications_and_usage": [text],
        "openfda": {
            "generic_name": [generic],
            "brand_name": [brand],
            "application_number": [app],
        },
    }


RECORDS = [
    record(
        "s-vem", "VEMURAFENIB", "ZELBORAF", "NDA202429", "20260828",
        "1 INDICATIONS AND USAGE ZELBORAF is indicated for the treatment of patients with "
        "unresectable or metastatic melanoma with BRAF V600E mutation as detected by an "
        "FDA-approved test. Limitation of Use: ZELBORAF is not indicated for treatment of "
        "patients with wild-type BRAF melanoma.",
    ),
    # a generic copy of the same drug: the NDA label is kept
    record(
        "s-vem-generic", "VEMURAFENIB", "VEMURAFENIB", "ANDA999999", "20261101",
        "Vemurafenib tablets are indicated for the treatment of patients with unresectable or "
        "metastatic melanoma with BRAF V600E mutation.",
    ),
    record(
        "s-pan", "PANITUMUMAB", "Vectibix", "BLA125147", "20260623",
        "Vectibix is indicated for the treatment of adult patients with wild-type RAS (defined "
        "as wild-type in both KRAS and NRAS as determined by an FDA-approved test) metastatic "
        "colorectal cancer (mCRC). KRAS G12C-mutated mCRC Vectibix, in combination with "
        "sotorasib, is indicated for the treatment of adult patients with KRAS G12C-mutated "
        "mCRC.",
    ),
    record(
        "s-mont", "MONTELUKAST SODIUM", "SINGULAIR", "NDA020829", "20250101",
        "SINGULAIR is indicated for the prophylaxis and chronic treatment of asthma.",
    ),
]  # fmt: skip


@pytest.fixture
def ctx(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> ToolContext:
    data = tmp_path / "data"
    raw = data / "raw" / "openfda" / PART
    raw.parent.mkdir(parents=True)
    with zipfile.ZipFile(raw, "w") as zf:
        zf.writestr("part.json", json.dumps({"results": RECORDS}))
    manifest = Manifest()
    manifest.upsert(
        ManifestEntry(
            source="openfda",
            url="https://download.open.fda.gov/drug/label/x.zip",
            local_path=f"data/raw/openfda/{PART}",
            bytes=raw.stat().st_size,
            sha256=sha256_file(raw),
            downloaded_at=utc_now(),
            licence="CC0",
            notes="test",
        )
    )
    save_manifest(manifest, data / "manifest.yaml")
    monkeypatch.setattr(fda_labels, "PARTS", (PART,))
    monkeypatch.setattr(conditions, "cancer_genes", lambda _d: frozenset({"BRAF", "KRAS", "NRAS"}))
    monkeypatch.setattr(fda_labels, "exon_of_codon", lambda _ctx, _g, _c: 2)
    fda_labels._read_index.cache_clear()
    return ToolContext(data_dir=data, cache_path=None, runs_dir=tmp_path / "runs", run_id="t")


def test_index_keeps_one_label_per_drug_and_records_it(ctx: ToolContext) -> None:
    index = fda_labels.load_index(ctx)
    assert index["records"] == 4
    assert [lab["drugs"] for lab in index["labels"]] == [["panitumumab"], ["vemurafenib"]]
    vem = index["labels"][1]
    assert vem["set_id"] == "s-vem" and vem["labels_for_drug"] == 2
    assert vem["other_set_ids"] == ["s-vem-generic"]
    path = fda_labels.index_path(ctx)
    entries = load_manifest(ctx.data_dir / "manifest.yaml").derived
    assert [e.local_path for e in entries] == [f"data/{path.relative_to(ctx.data_dir)}"]
    assert entries[0].tool == fda_labels.INDEX_TOOL


def test_lookup_exact_match(ctx: ToolContext) -> None:
    out = fda_labels.lookup(ctx, "BRAF", "V600E", "SKCM")
    assert out["status"] == "found"
    (m,) = out["matches"]
    assert (m["set_id"], m["version"], m["effective_date"]) == ("s-vem", "3", "2026-08-28")
    assert (m["direction"], m["match_level"], m["cancer_type_match"]) == (
        "sensitivity",
        "exact",
        "same",
    )
    assert m["therapies"] == ["vemurafenib"]
    assert m["biomarker"] == "BRAF V600E"


def test_wild_type_in_a_limitation_says_nothing_against_a_mutation(ctx: ToolContext) -> None:
    out = fda_labels.lookup(ctx, "BRAF", "V600K", "SKCM")
    assert out["status"] == "not_found"


def test_wild_type_requirement_is_not_indicated(ctx: ToolContext) -> None:
    out = fda_labels.lookup(ctx, "KRAS", "G12D", "COAD")
    (m,) = out["matches"]
    assert (m["direction"], m["mention_kind"], m["therapies"]) == (
        "not_indicated",
        "wildtype",
        ["panitumumab"],
    )
    nras = fda_labels.lookup(ctx, "NRAS", "Q61K", "LUAD")["matches"]
    assert [(x["direction"], x["cancer_type_match"]) for x in nras] == [("not_indicated", "other")]


def test_g12c_gets_the_combination_and_the_wild_type_line(ctx: ToolContext) -> None:
    out = fda_labels.lookup(ctx, "KRAS", "G12C", "COADREAD")
    got = sorted((m["direction"], tuple(m["therapies"])) for m in out["matches"])
    assert got == [
        ("not_indicated", ("panitumumab",)),
        ("sensitivity", ("panitumumab + sotorasib",)),
    ]


def test_not_covered_without_a_protein_change(ctx: ToolContext) -> None:
    assert fda_labels.lookup(ctx, "BRAF", None, "SKCM")["status"] == "not_covered"
    assert fda_labels.lookup(ctx, None, "V600E", "SKCM")["status"] == "not_covered"
    assert fda_labels.lookup(ctx, "BRAF", "V600=", "SKCM")["status"] == "not_covered"


def test_tool_call_is_logged_with_release_date_and_cutoff_flag(ctx: ToolContext) -> None:
    res = fda_labels.fda_label_lookup(ctx, "BRAF", "p.V600E", "skcm")
    assert res.call.inputs == {"gene": "BRAF", "protein_change": "V600E", "cancer_type": "SKCM"}
    assert res.call.tool_version.startswith("fda_label_lookup/1+openfda:2026-11-20+sha256:")
    assert res.call.data_release_date == fda_labels.release_date()
    assert res.call.freezable == "model"
    frozen = dataclasses.replace(ctx, as_of=dt.date(2026, 7, 1))
    late = fda_labels.fda_label_lookup(frozen, "BRAF", "V600E", "SKCM")
    assert late.call.released_after_cutoff is True
    assert late.call.as_of == dt.date(2026, 7, 1)
    assert ctx.run_log is not None and ctx.run_log.is_file()


def test_label_name_falls_back_to_brand() -> None:
    rec = {"spl_product_data_elements": ["Tafinlar dabrafenib DABRAFENIB MESYLATE"]}
    assert fda_labels.label_name(rec, {}) == "dabrafenib"
    assert fda_labels.label_name(rec | {"openfda": {"generic_name": ["X"]}}, {}) == "X"
    assert fda_labels.label_name({"spl_product_data_elements": ["Zzz q"]}, {"zzz": "y"}) == "y"
    assert fda_labels.label_name({"spl_product_data_elements": ["Unknown"]}, {}) is None


def _real_ctx(tmp_path: Path) -> ToolContext | None:
    ctx = ToolContext(data_dir=REPO / "data", cache_path=None, runs_dir=tmp_path / "runs")
    try:
        if not fda_labels.index_path(ctx).is_file():
            return None
    except Exception:  # noqa: BLE001 (no openFDA download in this checkout)
        return None
    return ctx


@pytest.mark.parametrize(
    ("gene", "codon", "exon"),
    [("EGFR", 858, 21), ("EGFR", 746, 19), ("EGFR", 790, 20), ("BRAF", 600, 15),
     ("KRAS", 12, 2), ("PDGFRA", 842, 18), ("KIT", 557, 11)],
)  # fmt: skip
def test_exon_of_codon_real(gene: str, codon: int, exon: int, tmp_path: Path) -> None:
    ctx = _real_ctx(tmp_path)
    if ctx is None:
        pytest.skip("openFDA export and GENCODE tables not present")
    assert fda_labels.exon_of_codon(ctx, gene, codon) == exon
