"""Evaluation set v2: Horak et al. 2022 tables, PMC ID Converter answer, v1 archive and the v2
freeze."""

from __future__ import annotations

import datetime as dt
import gzip
import json
from pathlib import Path

import openpyxl
import pytest
import yaml

from veritum.benchmarks import build as build_mod
from veritum.benchmarks import horak, sources
from veritum.ingest.lift import Lifted

# ------------------------------------------------------------------------------------ Horak


def _t3_row(gene: str, c: str, p1: str, chrom: int, p37: int, p38: int, ref: str, alt: str,
            cls: str, pts: str) -> list[object]:  # fmt: skip
    row: list[object] = [None] * 60
    row[0], row[1], row[2], row[3] = gene, c, "p.X", p1
    row[4], row[5] = f"g38.{p38}", f"g37.{p37}"
    row[6], row[7], row[8], row[9], row[10] = f"chr{chrom}", p38, "+", ref, alt
    row[11], row[12], row[13], row[14] = chrom, p37, ref, alt
    row[15], row[16], row[17] = cls, pts, "OS2, OP4"
    row[58] = "https://www.oncokb.org/never-read"
    return row


def _write_tables(raw: Path) -> None:
    raw.mkdir(parents=True)
    wb = openpyxl.Workbook()
    ws = wb.active
    assert ws is not None
    ws.append(["Supplemental table 3: Computational predictions for 70 missense variants"])
    ws.append([])
    ws.append(["Variants selected ..."])
    ws.append(["Gene", "DNA change (c.)", "AA 3", "AA 1"])
    ws.append(_t3_row("FLT3", "NM_004119.3:c.2503G>T", "p.D835Y", 13, 28592642, 28018505, "C",
                      "A", "Oncogenic", "10 points"))  # fmt: skip
    ws.append(_t3_row("BRAF", "NM_004333.6: c.1406G>C", "p.G469A", 7, 140481402, 140781602,
                      "C", "G", "VUS", "2 points"))  # fmt: skip
    ws.append(_t3_row("TP53", "NM_000546.6:c.1G>A", "p.M1I", 17, 100, 200, "C", "T",
                      "Likely Benign", "-1 point"))  # fmt: skip
    wb.save(raw / horak.TABLE3)
    wb1 = openpyxl.Workbook()
    ws1 = wb1.active
    assert ws1 is not None
    ws1.append(["Supplemental table 1: Gene variants used to test Somatic SOP"])
    ws1.append([])
    ws1.append(["Gene", "DNA change", "AA change 3 letter code", "AA change 1 letter code"])
    ws1.append(["FLT3", "NM_004119.3:c.2503G>T", "p.Asp835Tyr", "p.D835Y"])
    ws1.append(["BRAF", "NM_004333.6:c.1406G>C", "p.Gly469Ala", "p.G469A"])
    ws1.append(["BRAF", "NM_004333.6:c.1799T>A", "p.Val600Glu", "p.V600E"])
    wb1.save(raw / horak.TABLE1)


def test_read_tables_keeps_sop_fields_only(tmp_path: Path) -> None:
    raw = tmp_path / "raw" / "horak2022"
    _write_tables(raw)
    t3 = horak.read_table3(raw / horak.TABLE3)
    assert [(v.gene, v.protein_change, v.oncogenicity, v.points) for v in t3] == [
        ("FLT3", "D835Y", "Oncogenic", 10),
        ("BRAF", "G469A", "Uncertain Significance", 2),
        ("TP53", "M1I", "Likely Benign", -1),
    ]
    assert t3[1].hgvs_c == "NM_004333.6:c.1406G>C"  # stray space removed
    assert t3[0].record_id == "Horak2022:ST3:row5"
    assert not any("oncokb" in str(v) for v in t3)
    assert len(horak.read_table1(raw / horak.TABLE1)) == 3


def test_parse_points_and_class() -> None:
    assert horak.parse_points("10 points") == 10
    assert horak.parse_points("-1 point") == -1
    assert horak.parse_points(None) is None
    assert horak.normalize_class("Likely Oncogenic") == "Likely Oncogenic"
    assert horak.normalize_class("VUS") == "Uncertain Significance"
    with pytest.raises(horak.HorakFormatError):
        horak.normalize_class("Driver")


def test_reference_bases_streams_wanted_chromosomes(tmp_path: Path) -> None:
    fa = tmp_path / "g.fa.gz"
    with gzip.open(fa, "wt") as fh:
        fh.write(">chr1 x\nACGT\nacgt\n>chr2\nTTTT\nGGGG\n>chr3\nCCCC\n")
    got = horak.reference_bases(fa, [("chr1", 1), ("chr1", 6), ("chr2", 8), ("chrX", 1)])
    assert got == {("chr1", 1): "A", ("chr1", 6): "C", ("chr2", 8): "G"}


def test_map_variants_statuses(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    raw = tmp_path / "raw" / "horak2022"
    _write_tables(raw)
    variants = horak.read_table3(raw / horak.TABLE3)
    lifts = {
        28592642: Lifted("ok", "chr13", 28018505, 28018505, "+"),
        140481402: Lifted("ok", "chr7", 140781999, 140781999, "+"),  # not the table's position
        100: Lifted("unmapped"),
    }
    monkeypatch.setattr(horak, "open_chain", lambda path: None)
    monkeypatch.setattr(horak, "lift_interval", lambda chain, c, s, e: lifts[s])
    monkeypatch.setattr(horak, "reference_bases", lambda fa, wanted: {("chr13", 28018505): "C"})
    mapped = horak.map_variants(variants, tmp_path / "chain", tmp_path / "fa")
    assert [m.status for m in mapped] == ["ok", "lift_disagrees", "unmapped"]
    row = mapped[0].row()
    assert (row["chrom"], row["start"], row["ref"], row["alt"]) == ("chr13", 28018505, "C", "A")
    assert row["item_id"] == "HORAK:FLT3:D835Y" and row["oncogenicity"] == "Oncogenic"
    assert mapped[1].row()["chrom"] is None  # only `ok` variants get a GRCh38 key
    monkeypatch.setattr(horak, "reference_bases", lambda fa, wanted: {("chr13", 28018505): "G"})
    assert horak.map_variants(variants[:1], tmp_path / "c", tmp_path / "f")[0].status == (
        "ref_mismatch"
    )


def test_build_horak_counts(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    assert horak.build_horak(tmp_path) is None
    _write_tables(tmp_path / "raw" / "horak2022")
    monkeypatch.setattr(
        horak,
        "map_variants",
        lambda vs, c, f: [horak.Mapped(v, "ok" if i < 2 else "unmapped") for i, v in enumerate(vs)],
    )
    got = horak.build_horak(tmp_path)
    assert got is not None
    counts = got["counts"]
    assert counts["table3_variants"] == 3 and counts["mapped_grch38"] == 2
    assert counts["unmapped_grch38"] == ["TP53 M1I (unmapped)"]
    assert counts["table3_not_in_table1"] == ["TP53 NM_000546.6:c.1G>A"]
    assert counts["by_class"]["Uncertain Significance"] == 1


# --------------------------------------------------------------------------- PMC ID Converter


def test_add_idconv(tmp_path: Path) -> None:
    path = tmp_path / "idconv.json"
    path.write_text(
        json.dumps(
            {
                "status": "ok",
                "records": [
                    {"pmid": "1", "pmcid": "PMC11"},
                    {"requested-id": "2", "pmid": "2", "errmsg": "Identifier not found in PMC"},
                    {"requested-id": "3", "status": "error", "errmsg": "invalid article id"},
                ],
            }
        )
    )
    base = {"1": sources.PubMedInfo(), "4": sources.PubMedInfo(pmcid="PMC4")}
    idx = sources.add_idconv(base, path)
    assert idx["1"].pmcid == "PMC11" and idx["1"].seen
    assert idx["2"].seen and not idx["2"].pmcid  # no PMC copy
    assert "3" not in idx  # invalid: still unknown
    assert idx["4"].pmcid == "PMC4" and not base["1"].pmcid
    assert sources.add_idconv(base, tmp_path / "missing.json")["4"].pmcid == "PMC4"


# --------------------------------------------------------------------------- build helpers


def test_write_gzip_lines_is_deterministic(tmp_path: Path) -> None:
    a, b = tmp_path / "a.gz", tmp_path / "b.gz"
    build_mod.write_gzip_lines(a, ["x", "y"])
    build_mod.write_gzip_lines(b, iter(["x", "y"]))
    assert a.read_bytes() == b.read_bytes()
    assert gzip.decompress(a.read_bytes()) == b"x\ny\n"


def test_fda_level_direction() -> None:
    refs = [
        {"therapy": {"fda": [{"level": "gene", "direction": "sensitivity"}]}},
        {"therapy": {"fda": [{"level": "gene", "direction": "sensitivity"}] * 2}},
    ]
    assert build_mod.fda_level_direction(refs) == {"gene/sensitivity": 3}


# ------------------------------------------------------------------------- archive and v2


SUMMARY = {
    "counts_per_stratum_and_slice": {"s": {"test": 1}},
    "report_set": 1,
    "dev_slice": 0,
    "time_held_out": {},
    "civicfact": {"build": "b", "pairs": 1, "verifier_subset": 0},
    "horak": {},
    "sources": {},
    "therapy": {"fda_by_level_and_direction": {"gene/not_indicated": 1}},
    "literature": {"pmids": 1},
}
MANIFEST = "set\tstratum\tslice\titem_id\tref_fda\nreport\ts\ttest\tA\t{n}\n"
REFS_V1 = {"item_id": "A", "references": {"fda": [], "therapy": {"fda": [
    {"level": "gene", "direction": "sensitivity"}]}}}  # fmt: skip


def _frozen_v1(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Path, Path]:
    data = tmp_path / "data"
    out = data / build_mod.OUT
    out.mkdir(parents=True)
    (data / "manifest.yaml").write_text(yaml.safe_dump({"files": []}))
    (out / "summary.json").write_text(json.dumps(SUMMARY))
    (out / "manifest.tsv").write_text(MANIFEST.format(n=1))
    (out / "references.jsonl").write_text(json.dumps(REFS_V1) + "\n")
    monkeypatch.setattr(build_mod, "git_state", lambda: ("v1commit", [], []))
    build_mod.freeze(data, today=dt.date(2026, 11, 22))
    return data, out


def test_build_refuses_a_frozen_set_until_v1_is_archived(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    data, out = _frozen_v1(tmp_path, monkeypatch)
    with pytest.raises(build_mod.FreezeError, match="archive v1"):
        build_mod.check_not_frozen(out)
    names = build_mod.archive_v1(data)
    assert set(names) == {"summary.json", "manifest.tsv", "references.jsonl", "freeze.json"}
    assert (out / "v1" / "freeze.json").read_bytes() == (out / "freeze.json").read_bytes()
    build_mod.check_not_frozen(out)  # v2 rebuild allowed
    with pytest.raises(build_mod.FreezeError, match="exists"):
        build_mod.archive_v1(data)


def test_archive_refuses_changed_files(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    data, out = _frozen_v1(tmp_path, monkeypatch)
    (out / "manifest.tsv").write_text(MANIFEST.format(n=9))
    with pytest.raises(build_mod.FreezeError, match="no longer matches"):
        build_mod.archive_v1(data)


def test_v2_freeze_supersedes_v1(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    data, out = _frozen_v1(tmp_path, monkeypatch)
    v1_sha = build_mod.sha256(out / "freeze.json")
    with pytest.raises(build_mod.FreezeError, match="archive v1"):
        build_mod.freeze(data, reason="fix")
    build_mod.archive_v1(data)
    # the rebuild: reference counts change, the selection does not; a new file appears
    (out / "manifest.tsv").write_text(MANIFEST.format(n=2))
    (out / "horak.jsonl").write_text("{}\n")
    monkeypatch.setattr(build_mod, "git_state", lambda: ("v2commit", [], ["README.md"]))
    record = build_mod.freeze(data, today=dt.date(2026, 11, 23), reason="FDA matcher fix")
    assert record["freeze_version"] == 2 and record["reason"] == "FDA matcher fix"
    assert record["supersedes"]["sha256"] == v1_sha
    assert record["supersedes"]["git_commit"] == "v1commit"
    assert record["changed_from_v1"] == ["horak.jsonl", "manifest.tsv"]
    assert record["unchanged_from_v1"] == ["references.jsonl", "summary.json"]
    assert record["fda_by_level_and_direction_v1"] == {"gene/sensitivity": 1}
    assert record["fda_by_level_and_direction"] == {"gene/not_indicated": 1}
    assert "v1" not in record["files"]
    assert build_mod.sha256(out / "v1" / "freeze.json") == v1_sha  # v1 kept as it is
    with pytest.raises(build_mod.FreezeError, match="already frozen"):
        build_mod.freeze(data)
    with pytest.raises(build_mod.FreezeError, match="archive v2"):
        build_mod.freeze(data, reason="again")  # v3 needs v2 archived first
    with pytest.raises(build_mod.FreezeError, match="frozen"):
        build_mod.check_not_frozen(out)


def test_v2_freeze_refuses_a_changed_selection(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    data, out = _frozen_v1(tmp_path, monkeypatch)
    build_mod.archive_v1(data)
    (out / "manifest.tsv").write_text(MANIFEST.format(n=1).replace("\tA\t", "\tB\t"))
    with pytest.raises(build_mod.FreezeError, match="selection differs"):
        build_mod.freeze(data, reason="fix")


def test_reason_needs_a_v1(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    data = tmp_path / "data"
    (data / build_mod.OUT).mkdir(parents=True)
    monkeypatch.setattr(build_mod, "git_state", lambda: ("c", [], []))
    with pytest.raises(build_mod.FreezeError, match="no v1"):
        build_mod.freeze(data, reason="fix")
