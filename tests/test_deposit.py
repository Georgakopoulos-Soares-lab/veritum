"""The data deposit plan and staging (docs/deposit.md); no data folder needed."""

from __future__ import annotations

import datetime as dt
import hashlib
import json
from pathlib import Path

from veritum.ingest.manifest import CopiedEntry, DerivedEntry, Manifest, ManifestEntry
from veritum.release import deposit as D

NOW = dt.datetime(2026, 11, 29, tzinfo=dt.UTC)


def _file(source: str, local_path: str, url: str = "https://x.org/f") -> ManifestEntry:
    return ManifestEntry(source=source, url=url, local_path=local_path, bytes=1, sha256="a" * 64,
                         downloaded_at=NOW, licence="CC0", notes="")  # fmt: skip


def _copied(local_path: str) -> CopiedEntry:
    return CopiedEntry(local_path=local_path, bytes=1, sha256="b" * 64, copied_from="oe/x",
                       source_modified_at=NOW, copied_at=NOW)  # fmt: skip


def test_processed_license() -> None:
    assert D.processed_license("avi/saturation/G.parquet") == D.AG_TERMS
    assert D.processed_license("calibration/labels.parquet") == D.AG_TERMS
    assert D.processed_license("t2/burden_table.parquet") == D.AG_TERMS
    assert D.processed_license("tcga_mutations.parquet") == D.TCGA
    assert D.processed_license("pcawg_donors.parquet") == D.PCAWG
    assert "GTEx" in D.processed_license("t2/expression_pairs.parquet")


def test_processed_items_leave_out_what_setup_builds(tmp_path: Path) -> None:
    manifest = Manifest(
        files=[],
        copied=[_copied(f"data/processed/{p}") for p in (
            "tcga_mutations.parquet", "gencode/v46/genes.parquet", "reference/hg38.fa",
            "knowledge/alphamissense_hg38.parquet", "knowledge/clinvar_x.parquet",
            "knowledge/pcawg_protein_changes.parquet", "alphagenome/t2_local.parquet",
            "dev_cases.tsv", "context/dev_selection.parquet", "avi/inputs/dev_cases.parquet")]
        + [_copied("data/benchmark/manifest.tsv")],
        derived=[DerivedEntry(local_path="data/processed/avi/saturation/G.parquet", bytes=1,
                              sha256="c" * 64, tool="selection_level", tool_version="v",
                              created_at=NOW),
                 DerivedEntry(local_path="data/processed/openfda/index.json", bytes=1,
                              sha256="c" * 64, tool="fda_label_index", tool_version="v",
                              created_at=NOW)],
    )  # fmt: skip
    items, built = D.processed_items(tmp_path, manifest)
    assert sorted(i.dest for i in items) == [
        "processed/avi/saturation/G.parquet",
        "processed/knowledge/pcawg_protein_changes.parquet",
        "processed/tcga_mutations.parquet",
    ]
    assert len(built) == 5 and all(i.src is not None for i in items)
    avi = next(i for i in items if "avi" in i.dest)
    assert avi.source == "built by VERITUM tool selection_level"


def test_raw_items_only_files_that_cannot_be_downloaded_again(tmp_path: Path) -> None:
    manifest = Manifest(
        files=[
            _file("civic", "data/raw/civic/nightly-2026-11-07/x.tsv"),
            _file("openfda", "data/raw/openfda/drug-label-2026-11-20/l.zip"),
            _file("clinvar", "data/raw/clinvar/clinvar.vcf.gz"),
            _file("clinvar", "data/raw/clinvar/archive/clinvar_20261101.vcf.gz"),
            _file("clinvar", "data/raw/clinvar/archive/clinvar_20250106.vcf.gz"),
            _file("gnomad", "data/raw/gnomad/extracts/chr1.tsv"),
            _file("gnomad", "data/raw/gnomad/coverage.tsv"),
            _file("tcga_msi", "data/raw/tcga_msi/tcga_msi_subtype.tsv", url="r:TCGAbiolinks::x"),
            _file("cancer_hotspots", "data/raw/cancer_hotspots/hotspots_v2.xls"),
            _file("horak2022", "data/raw/horak2022/table1.xlsx", url="manual"),
        ],
        copied=[],
        derived=[],
    )
    dests = [i.dest for i in D.raw_items(tmp_path, manifest)]
    assert dests == [
        "raw/civic/nightly-2026-11-07/x.tsv",
        "raw/clinvar/archive/clinvar_20250106.vcf.gz",
        "raw/clinvar/clinvar.vcf.gz",
        "raw/gnomad/extracts/chr1.tsv",
        "raw/openfda/drug-label-2026-11-20/l.zip",
        "raw/tcga_msi/tcga_msi_subtype.tsv",
    ]  # never Cancer Hotspots (Q7) or Horak


def test_evaluation_items_exclude_horak_and_civicfact(tmp_path: Path) -> None:
    names = {i.dest.removeprefix("evaluation/") for i in D.evaluation_items(tmp_path)}
    assert "freeze.json" in names and "references.jsonl" in names
    assert not names & {"horak.jsonl", "civicfact_pairs.jsonl.gz"}
    assert {"horak.jsonl", "civicfact_pairs.jsonl.gz"} <= set(D.EVALUATION_EXCLUDED)


def test_quote_snippets_from_bare_and_arm_reports(tmp_path: Path) -> None:
    quote = {"identifier": "PMID:1", "field": "abstract", "start": 0, "end": 5,
             "sentence": "A b c.", "verification": "exact"}  # fmt: skip
    line = {"line_id": "L01", "source": "PubMed", "source_record_id": "PMID:1", "quote": quote}
    plain = {"line_id": "L02", "source": "CIViC", "quote": None}
    (tmp_path / "a").mkdir()
    (tmp_path / "a" / "r.json").write_text(json.dumps({"lines": [line, plain]}), "utf-8")
    (tmp_path / "a" / "arm.json").write_text(json.dumps({"report": {"lines": [line]}}), "utf-8")
    (tmp_path / "a" / "bad.json").write_text("{not json", "utf-8")
    (tmp_path / "a" / "list.json").write_text("[1, 2]", "utf-8")
    rows = D.quote_snippets([tmp_path / "a", tmp_path / "missing"])
    assert rows == [{**quote, "source": "PubMed", "source_record_id": "PMID:1"}]


def test_mavedb_items_keep_cc0_and_cc_by_sets_without_abstracts(tmp_path: Path) -> None:
    def s(urn: str, lic: str) -> dict[str, object]:
        pub = {"identifier": "1", "abstract": "secret"}
        return {"urn": urn, "title": "t", "targetGenes": [], "license": {"shortName": lic},
                "primaryPublicationIdentifiers": [pub]}  # fmt: skip

    api = "https://api.mavedb.org/api/v1"
    records = {
        "g.json": (f"{api}/genes/TP53?limit=100&offset=0",
                   json.dumps({"scoreSets": [s("urn:mavedb:1-a-1", "CC0"),
                                             s("urn:mavedb:2-a-1", "CC BY-SA 4.0")]})),
        "s1.json": (f"{api}/score-sets/urn%3Amavedb%3A1-a-1/scores", "accession,score\n"),
        "s2.json": (f"{api}/score-sets/urn%3Amavedb%3A2-a-1/scores", "accession,score\n"),
        "d1.json": (f"{api}/score-sets/urn%3Amavedb%3A1-a-1",
                    json.dumps(s("urn:mavedb:1-a-1", "CC0"))),
        "n.json": (f"{api}/genes/NONE?limit=100&offset=0", None),
    }  # fmt: skip
    for name, (url, body) in records.items():
        (tmp_path / name).write_text(json.dumps({"url": url, "retrieved_at": "t", "body": body}))
    items, left_out = D.mavedb_items(tmp_path)
    assert left_out == 1
    assert sorted(i.dest for i in items) == [
        f"responses/mavedb/{n}" for n in ("d1.json", "g.json", "n.json", "s1.json")
    ]
    blob = b"".join(i.content or b"" for i in items)
    assert b"secret" not in blob and b"accession,score" in blob


def test_stage_links_or_copies_and_checksums(tmp_path: Path) -> None:
    src = tmp_path / "src.bin"
    src.write_bytes(b"data")
    items = [
        D.Item("a/linked.bin", "CC0", "s", src=src),
        D.Item("b/written.txt", "CC0", "s", content=b"text"),
    ]
    out = tmp_path / "deposit"
    rows = D.stage(items, out, link=True)
    assert (out / "a" / "linked.bin").stat().st_ino == src.stat().st_ino
    assert rows[0].sha256 == hashlib.sha256(b"data").hexdigest() and rows[1].bytes == 4
    rows = D.stage(items, out, link=False)  # re-staging replaces the files
    assert (out / "a" / "linked.bin").stat().st_ino != src.stat().st_ino
    text = D.manifest_tsv(rows)
    assert text.splitlines()[0] == "path\tbytes\tsha256\tlicense\tsource"
    assert len(text.splitlines()) == 3


def test_files_markdown_groups_large_folders() -> None:
    rows = [D.Staged(f"processed/avi/f{i}.parquet", 10, "0" * 64, D.AG_TERMS, "oe")
            for i in range(D.GROUP_OVER + 1)]  # fmt: skip
    rows.append(D.Staged("evaluation/freeze.json", 5, "1" * 64, "see source", "VERITUM"))
    text = D.files_markdown(rows)
    assert "| `processed/avi/` | 26 | 260 |" in text
    assert "| `evaluation/freeze.json` | 1 | 5 | `" + "1" * 64 + "` |" in text
    assert text.count("\n") == 4  # header, rule, two rows


def test_exclusion_items_are_the_frozen_inputs(tmp_path: Path) -> None:
    items = D.exclusion_items(tmp_path)
    assert [i.dest for i in items] == [
        "benchmark/exclusions/preliminary_cases.tsv",
        "benchmark/exclusions/excluded_variants.tsv",
        "benchmark/exclusions/excluded_gene_changes.tsv",
    ]
    assert "preliminary" in D.EVALUATION["excluded_patients.tsv"]
    assert "sample IDs" not in D.EVALUATION["excluded_patients.tsv"]


def test_refresh_rechecksums_edited_files(tmp_path: Path) -> None:
    (tmp_path / "a.txt").write_text("one")
    rows = D.stage([D.Item("a.txt", "CC0", "src", content=b"one")], tmp_path / "dep", link=False)
    dep = tmp_path / "dep"
    (dep / "MANIFEST.tsv").write_text(D.manifest_tsv(rows))
    (dep / "a.txt").write_text("changed")
    new = D.refresh(dep)
    assert new[0].sha256 == hashlib.sha256(b"changed").hexdigest() and new[0].license == "CC0"
    assert (dep / "FILES.md").is_file()


def _fake_repo(root: Path) -> Path:
    for src in D.DEPOSIT_NOTICES.values():
        (root / src).parent.mkdir(parents=True, exist_ok=True)
        (root / src).write_text(f"text of {src}")
    return root


def test_notice_items_read_the_record_files_from_docs(tmp_path: Path) -> None:
    items = D.notice_items(_fake_repo(tmp_path))
    assert [i.dest for i in items] == ["README.md", "LICENSES.md", "ALPHAGENOME_OUTPUT_NOTICE.txt"]
    assert items[0].content == b"text of docs/deposit-README.md" and items[0].license == "notice"


def test_refresh_writes_notices_and_adds_new_ones_to_the_manifest(tmp_path: Path) -> None:
    dep = tmp_path / "dep"
    rows = D.stage(
        [
            D.Item("a.txt", "CC0", "src", content=b"one"),
            D.Item("LICENSES.md", "notice", "docs/deposit-licenses.md", content=b"old"),
        ],
        dep,
        link=False,
    )
    (dep / "MANIFEST.tsv").write_text(D.manifest_tsv(rows))
    new = D.refresh(dep, D.notice_items(_fake_repo(tmp_path / "repo")))
    by = {r.dest: r for r in new}
    assert set(by) == {"a.txt", "LICENSES.md", "README.md", "ALPHAGENOME_OUTPUT_NOTICE.txt"}
    assert (dep / "LICENSES.md").read_text() == "text of docs/deposit-licenses.md"
    assert by["README.md"].sha256 == hashlib.sha256(b"text of docs/deposit-README.md").hexdigest()
    assert by["a.txt"].sha256 == hashlib.sha256(b"one").hexdigest()  # data rows unchanged
    assert "README.md" in (dep / "MANIFEST.tsv").read_text()
