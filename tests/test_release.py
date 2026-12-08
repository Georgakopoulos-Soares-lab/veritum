"""Pinned data versions, `veritum data setup` and the report comparison.

Synthetic files and a fake HTTP opener only: nothing is downloaded and no key is read."""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import os
import urllib.error
import urllib.request
from email.message import Message
from pathlib import Path
from typing import Any

import pytest
from typer.testing import CliRunner

from veritum.cli import app
from veritum.ingest.manifest import (
    CopiedEntry,
    DerivedEntry,
    Manifest,
    ManifestEntry,
    load_manifest,
)
from veritum.release import compare, pins, setup
from veritum.release.pins import Pins, ProcessedPin, RawPin

NOW = dt.datetime(2026, 11, 28, tzinfo=dt.UTC)
EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


class FakeResponse:
    def __init__(self, body: bytes) -> None:
        self.status = 200
        self._body, self._pos = body, 0
        self.headers = Message()
        self.headers["Content-Length"] = str(len(body))

    def read(self, amt: int = -1) -> bytes:
        end = len(self._body) if amt < 0 else self._pos + amt
        chunk = self._body[self._pos : end]
        self._pos += len(chunk)
        return chunk

    def close(self) -> None:
        pass


class FakeWeb:
    def __init__(self, files: dict[str, bytes]) -> None:
        self.files = files
        self.urls: list[str] = []

    def __call__(self, request: urllib.request.Request, timeout: float) -> FakeResponse:
        self.urls.append(request.full_url)
        if request.full_url not in self.files:
            raise urllib.error.HTTPError(request.full_url, 404, "not found", Message(), None)
        return FakeResponse(self.files[request.full_url])


def _raw(name: str, body: bytes, **kw: Any) -> RawPin:
    fields: dict[str, Any] = {
        "source": "civic",
        "local_path": f"data/raw/civic/{name}",
        "url": f"https://civicdb.org/downloads/{name}",
        "bytes": len(body),
        "sha256": _sha(body),
        "licence": "CC0",
        "how": "download",
        "role": "evidence",
        "minimal": True,
    }
    return RawPin(**(fields | kw))


def _pins(raw: list[RawPin], processed: list[ProcessedPin] | None = None) -> Pins:
    return Pins(exported_at=dt.date(2026, 11, 28), note="t", raw=raw, processed=processed or [])


def test_raw_how_and_processed_kind() -> None:
    assert pins.raw_how("civic", "https://civicdb.org/x", "data/raw/civic/x") == "download"
    assert pins.raw_how("tcga_msi", "r:TCGAbiolinks::x@2.40.0", "data/raw/tcga_msi/x") == "manual"
    assert pins.raw_how("horak2022", "https://pmc.ncbi.nlm.nih.gov/x", "p") == "manual"
    gnomad = "data/raw/gnomad/extracts/gnomad.exomes.v4.1.af.chr7.tsv.gz"
    assert pins.raw_how("gnomad", "https://storage.googleapis.com/x.bgz", gnomad) == "extract"
    assert pins.processed_kind("data/processed/gencode/v46/cds.parquet")[0] == "tool"
    assert pins.processed_kind("data/processed/avi/saturation/G.parquet")[0] == "keyed"
    assert pins.processed_kind("data/processed/calibration/c.json")[0] == "keyed"
    assert pins.processed_kind("data/processed/tcga_mutations.parquet")[0] == "command"


def test_export_pins(tmp_path: Path) -> None:
    data = tmp_path / "data"
    (data / "processed").mkdir(parents=True)
    (data / "processed" / "tcga_mutations.parquet").write_bytes(b"x")
    os.utime(data / "processed" / "tcga_mutations.parquet", ns=(10**18, 10**18))
    files = [
        ManifestEntry(source=s, url=f"https://civicdb.org/{n}", local_path=f"data/raw/{s}/{n}",
                      bytes=1, sha256="a" * 64, downloaded_at=NOW, licence="CC0", notes="")
        for s, n in [("civic", "c.tsv"), ("civicfact", "d.jsonl.gz"), ("grch38", "hg38.fa.gz")]
    ]  # fmt: skip
    copied = [
        CopiedEntry(local_path=f"data/processed/{p}", bytes=1, sha256="b" * 64,
                    copied_from="other-project/x", source_modified_at=NOW, copied_at=NOW)
        for p in ["tcga_mutations.parquet", *(x.split("/", 1)[1] for x in
                                               setup.MINIMAL_EXTRA_PROCESSED)]
    ]  # fmt: skip
    derived = [
        DerivedEntry(local_path="data/processed/avi/saturation/G.parquet", bytes=2,
                     sha256="c" * 64, tool="selection_level", tool_version="v", created_at=NOW)
    ]  # fmt: skip
    manifest = Manifest(files=files, copied=copied, derived=derived)
    reads = ["raw/civic/c.tsv", "processed/tcga_mutations.parquet",
             "processed/avi/saturation/G.parquet"]  # fmt: skip
    out = pins.export_pins(manifest, reads, data_dir=data, today=dt.date(2026, 11, 28))
    by = {p.local_path: p for p in out.raw}
    assert by["data/raw/civic/c.tsv"].minimal and by["data/raw/civic/c.tsv"].role == "evidence"
    assert by["data/raw/civicfact/d.jsonl.gz"].role == "evaluation"
    assert by["data/raw/grch38/hg38.fa.gz"].minimal  # a raw input of a minimal tool table
    proc = {p.local_path: p for p in out.processed}
    assert proc["data/processed/tcga_mutations.parquet"].mtime_ns == 10**18
    assert proc["data/processed/avi/saturation/G.parquet"].built == "keyed"
    assert "data/processed/t2/splicing.parquet" in proc
    path = tmp_path / "pins.yaml"
    pins.write_pins(out, path)
    assert pins.load_pins(path) == out
    with pytest.raises(ValueError, match="not in the manifest"):
        pins.export_pins(manifest, ["processed/unknown.parquet"])


def test_committed_pins_are_metadata_only() -> None:
    p = pins.load_pins()
    assert len(p.raw) > 100 and p.processed
    assert all(len(r.sha256) == 64 and r.local_path.startswith("data/raw/") for r in p.raw)
    minimal = {r.local_path for r in p.raw if r.minimal}
    assert "data/raw/civic/nightly-2026-11-07/nightly-2026-11-07-VariantSummaries.tsv" in minimal
    assert "data/raw/clinvar/archive/clinvar_20261101.vcf.gz" in minimal
    assert "data/raw/ucsc_chain/hg19ToHg38.over.chain.gz" in minimal  # read in C++, not traced
    assert not any(r.minimal for r in p.raw if r.role == "evaluation")
    assert {q.built for q in p.processed} == {"tool", "keyed", "command"}
    assert pins.PINS_PATH.stat().st_size < 200_000


def test_setup_downloads_checks_and_records(tmp_path: Path) -> None:
    good, changed, mirrored = b"good\n" * 100, b"pinned\n", b"mirror me\n"
    raw = [
        _raw("good.tsv", good),
        _raw("changed.tsv", changed),
        _raw("mirrored.tsv", mirrored, how="extract"),
        _raw("manual.tsv", b"m", how="manual", url="r:pkg::f@1"),
        _raw("elsewhere.tsv", b"e", url="https://example.com/e.tsv"),
        _raw("eval.tsv", b"v", role="evaluation"),
        _raw("big.tsv", b"b", minimal=False),
    ]
    web = FakeWeb({raw[0].url: good, raw[1].url: b"a later release\n"})
    mirror = tmp_path / "mirror"
    (mirror / "raw" / "civic").mkdir(parents=True)
    (mirror / "raw" / "civic" / "mirrored.tsv").write_bytes(mirrored)
    data = tmp_path / "data"
    report = setup.setup_data(_pins(raw), data, minimal=True, mirror=None, build=False,
                              opener=web, log=lambda _: None, sleep=lambda _: None)  # fmt: skip
    status = {s.path: s.status for s in report.raw}
    assert status == {
        "raw/civic/good.tsv": "downloaded",
        "raw/civic/changed.tsv": "mismatch",
        "raw/civic/mirrored.tsv": "missing",
        "raw/civic/manual.tsv": "missing",
        "raw/civic/elsewhere.tsv": "failed",
    }
    assert not report.ok
    assert (data / "raw" / "civic" / "changed.tsv.mismatch").is_file()
    assert not (data / "raw" / "civic" / "changed.tsv").exists()
    assert web.urls == [raw[0].url, raw[1].url]  # never the disallowed host
    manifest = load_manifest(data / "manifest.yaml")
    assert [e.local_path for e in manifest.files] == ["data/raw/civic/good.tsv"]
    assert manifest.files[0].sha256 == _sha(good)
    # Second run: the good file is present; the mirror supplies the extract.
    report = setup.setup_data(_pins(raw[:3]), data, minimal=True, mirror=mirror, build=False,
                              opener=FakeWeb({}), log=lambda _: None)  # fmt: skip
    status = {s.path: s.status for s in report.raw}
    assert status["raw/civic/good.tsv"] == "present"
    assert status["raw/civic/mirrored.tsv"] == "copied"
    assert status["raw/civic/changed.tsv"] == "failed"  # HTTP 404 from the fake web


def test_setup_downloads_cancer_hotspots_from_its_source_never_a_mirror(tmp_path: Path) -> None:
    body = b"hotspots\n"
    pin = _raw(
        "hotspots_v2.xls",
        body,
        source="cancer_hotspots",
        local_path="data/raw/cancer_hotspots/hotspots_v2.xls",
        url="https://www.cancerhotspots.org/files/hotspots_v2.xls",
    )
    mirror = tmp_path / "mirror"
    (mirror / "raw" / "cancer_hotspots").mkdir(parents=True)
    (mirror / "raw" / "cancer_hotspots" / "hotspots_v2.xls").write_bytes(body)
    assert "cancer_hotspots" in setup.SOURCE_ONLY
    plan = setup.get_raw(pin, tmp_path / "d0", mirror=mirror, dry_run=True, opener=FakeWeb({}))
    assert plan.detail.endswith(pin.url)
    web = FakeWeb({pin.url: body})
    step = setup.get_raw(pin, tmp_path / "d1", mirror=mirror, dry_run=False, opener=web)
    assert step.status == "downloaded" and web.urls == [pin.url]
    offline = setup.get_raw(
        pin, tmp_path / "d2", mirror=mirror, dry_run=False, opener=FakeWeb({}), retries=1,
        sleep=lambda _: None,
    )  # fmt: skip
    assert offline.status == "failed"  # not copied from the mirror


def test_setup_dry_run_writes_nothing(tmp_path: Path) -> None:
    raw = [_raw("a.tsv", b"a"), _raw("b.tsv", b"b", minimal=False)]
    data = tmp_path / "data"
    report = setup.setup_data(_pins(raw), data, minimal=False, dry_run=True, build=False,
                              opener=FakeWeb({}), log=lambda _: None)  # fmt: skip
    assert [s.status for s in report.raw] == ["planned", "planned"]
    assert not data.exists()
    only = setup.select_raw(_pins(raw), minimal=False, with_evaluation=False, only=["b.tsv"])
    assert [p.local_path for p in only] == ["data/raw/civic/b.tsv"]


def test_processed_copy_keeps_mtime_and_records(tmp_path: Path) -> None:
    body = b"table"
    origin = tmp_path / "origin"
    (origin / "processed").mkdir(parents=True)
    (origin / "processed" / "tcga_mutations.parquet").write_bytes(body)
    proc = [
        ProcessedPin(local_path="data/processed/tcga_mutations.parquet", bytes=len(body),
                     sha256=_sha(body), built="command", builder="b",
                     mtime_ns=1_700_000_000_123_456_789),
        ProcessedPin(local_path="data/processed/avi/saturation/G.parquet", bytes=1,
                     sha256="0" * 64, built="keyed", builder="k"),
        ProcessedPin(local_path="data/processed/gencode/v/cds.parquet", bytes=1,
                     sha256="0" * 64, built="tool", builder="t"),
    ]  # fmt: skip
    data = tmp_path / "data"
    report = setup.setup_data(_pins([], proc), data, minimal=True, processed_from=origin,
                              build=False, opener=FakeWeb({}), log=lambda _: None)  # fmt: skip
    status = {s.path: (s.status, s.detail) for s in report.processed}
    assert status["processed/tcga_mutations.parquet"][0] == "copied"
    assert status["processed/avi/saturation/G.parquet"][0] == "missing"
    assert "AlphaGenome" in status["processed/avi/saturation/G.parquet"][1]
    assert status["processed/gencode/v/cds.parquet"][0] == "missing"
    target = data / "processed" / "tcga_mutations.parquet"
    assert target.stat().st_mtime_ns == 1_700_000_000_123_456_789
    copied = load_manifest(data / "manifest.yaml").copied
    assert [c.local_path for c in copied] == ["data/processed/tcga_mutations.parquet"]


def test_alphagenome_key_check_never_returns_the_value(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv(setup.KEY_NAME, raising=False)
    env = tmp_path / ".env"
    assert setup.has_alphagenome_key(env) is False
    env.write_text("OTHER=1\nALPHAGENOME_API_KEY=''\n", "utf-8")
    assert setup.has_alphagenome_key(env) is False
    env.write_text("ALPHAGENOME_API_KEY='synthetic-not-a-key'\n", "utf-8")
    assert setup.has_alphagenome_key(env) is True
    monkeypatch.setenv(setup.KEY_NAME, "synthetic")
    assert setup.has_alphagenome_key(tmp_path / "none") is True
    text = setup.summary(setup.SetupReport(alphagenome_key=True))
    assert "synthetic" not in text and "AlphaGenome key: set" in text


def _report() -> dict[str, Any]:
    data: dict[str, Any] = json.loads(sorted(EXAMPLES.glob("example_1_*.json"))[0].read_text())
    return data


def test_report_differences_ignore_run_dates_only() -> None:
    a, b = _report(), _report()
    run_day = a["created_at"][:10]
    b["created_at"] = a["created_at"].replace(run_day, "2030-01-02")
    for call in b["tool_calls"]:
        for k in ("started_at", "finished_at"):
            call[k] = call[k].replace(run_day, "2030-01-02")
    a["lines"][0]["record_date"] = run_day
    b["lines"][0]["record_date"] = "2030-01-02"
    assert compare.report_differences(a, b) == []
    b["lines"][0]["record_date"] = "2029-05-05"  # not a run date of b: a real difference
    assert compare.report_differences(a, b) == [".lines[0].record_date"]
    b = _report()
    b["lines"][1]["text"] = b["lines"][1]["text"] + " (changed)"
    assert compare.report_differences(a, b)
    a, b = _report(), _report()
    a["tool_calls"][0]["outputs"]["tool_call_ids"] = {"x": "tc-run1-aaaaaaaa"}
    b["tool_calls"][0]["outputs"]["tool_call_ids"] = {"x": b["tool_calls"][1]["id"]}
    assert compare.report_differences(a, b) == []  # nested call IDs are run-specific
    wrapped = {"arm": 4, "run": 1, "report": a}
    assert compare.unwrap(wrapped) is a and compare.unwrap(a) is a


def test_schema_diff_cli(tmp_path: Path) -> None:
    a = sorted(EXAMPLES.glob("example_1_*.json"))[0]
    result = CliRunner().invoke(app, ["schema", "diff", str(a), str(a)])
    assert result.exit_code == 0 and "identical" in result.output
    changed = _report()
    changed["lines"][0]["text"] = "changed"
    b = tmp_path / "b.json"
    b.write_text(json.dumps({"arm": 4, "run": 1, "report": changed}), "utf-8")
    result = CliRunner().invoke(app, ["schema", "diff", str(a), str(b)])
    assert result.exit_code == 1 and "differs: .lines[0].text" in result.output


def test_data_setup_cli_dry_run(tmp_path: Path) -> None:
    pins_file = tmp_path / "pins.yaml"
    pins.write_pins(_pins([_raw("a.tsv", b"a")]), pins_file)
    data = tmp_path / "data"
    result = CliRunner().invoke(
        app,
        ["data", "setup", "--minimal", "--dry-run", "--no-build", "--pins", str(pins_file),
         "--data-dir", str(data)],
    )  # fmt: skip
    assert result.exit_code == 0, result.output
    assert "raw/civic/a.tsv: planned" in result.output and "Raw files: 1 planned" in result.output
    assert not data.exists()


def test_setup_downloads_use_certifi() -> None:
    """`data setup` downloads with certifi's bundle (macOS system certificates fail for
    the UCSC host). No network: only the context and the default are checked."""
    import inspect
    import ssl

    import certifi

    ctx = setup.certifi_context()
    assert isinstance(ctx, ssl.SSLContext) and ctx.verify_mode == ssl.CERT_REQUIRED
    assert ctx.get_ca_certs() or certifi.where()
    assert inspect.signature(setup.setup_data).parameters["opener"].default is setup.certifi_opener
