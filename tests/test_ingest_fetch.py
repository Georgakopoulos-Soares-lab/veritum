import hashlib
import urllib.error
import urllib.request
from email.message import Message
from pathlib import Path

import pytest

from veritum.ingest.fetch import FetchResult, fetch_file, fetch_sources, summarise
from veritum.ingest.manifest import Manifest, load_manifest, save_manifest
from veritum.ingest.sources import (
    SOURCES,
    DisallowedURLError,
    RemoteFile,
    Source,
    check_allowed,
)

URL = "https://civicdb.org/downloads/nightly/test.tsv"
BODY = b"synthetic file contents\n" * 1000
SOURCE = Source("civic", "CC0", (RemoteFile(URL, "test.tsv", "synthetic"),))


class FakeResponse:
    def __init__(self, status: int, body: bytes, headers: dict[str, str]) -> None:
        self.status = status
        self._body = body
        self._pos = 0
        self.headers = Message()
        for key, value in headers.items():
            self.headers[key] = value

    def read(self, amt: int = -1) -> bytes:
        end = len(self._body) if amt < 0 else self._pos + amt
        chunk = self._body[self._pos : end]
        self._pos += len(chunk)
        return chunk

    def close(self) -> None:
        pass


class FakeServer:
    """Serves BODY; honours Range unless told not to; can truncate the first N responses."""

    def __init__(
        self,
        body: bytes = BODY,
        honour_range: bool = True,
        truncate_first: int = 0,
        status: int = 200,
    ) -> None:
        self.body = body
        self.honour_range = honour_range
        self.truncate_first = truncate_first
        self.status = status
        self.requests: list[urllib.request.Request] = []

    def __call__(self, request: urllib.request.Request, timeout: float) -> FakeResponse:
        self.requests.append(request)
        if self.status != 200:
            raise urllib.error.HTTPError(request.full_url, self.status, "error", Message(), None)
        range_header = request.get_header("Range")
        total = len(self.body)
        if range_header and self.honour_range:
            start = int(range_header.removeprefix("bytes=").rstrip("-"))
            body = self.body[start:]
            headers = {"Content-Range": f"bytes {start}-{total - 1}/{total}"}
            status = 206
        else:
            body, headers, status = self.body, {"Content-Length": str(total)}, 200
        if self.truncate_first > 0:
            self.truncate_first -= 1
            body = body[: len(body) // 2]
        return FakeResponse(status, body, headers)


def _no_sleep(_: float) -> None:
    pass


def _fetch(data_dir: Path, manifest: Manifest, server: FakeServer, retries: int = 3) -> FetchResult:
    return fetch_file(
        SOURCE, SOURCE.files[0], data_dir, manifest, opener=server, sleep=_no_sleep, retries=retries
    )


def test_fetch_writes_file_and_manifest_entry(tmp_path: Path) -> None:
    data_dir, manifest = tmp_path / "data", Manifest()
    result = _fetch(data_dir, manifest, FakeServer())
    assert result.status == "fetched"
    local = data_dir / "raw" / "civic" / "test.tsv"
    assert local.read_bytes() == BODY
    entry = manifest.get("data/raw/civic/test.tsv")
    assert entry is not None
    assert entry.sha256 == hashlib.sha256(BODY).hexdigest()
    assert entry.bytes == len(BODY)
    assert (entry.source, entry.url, entry.licence, entry.notes) == (
        "civic",
        URL,
        "CC0",
        "synthetic",
    )
    assert entry.downloaded_at.utcoffset() is not None
    assert entry.downloaded_at.utcoffset().total_seconds() == 0  # type: ignore[union-attr]


def test_present_file_with_matching_checksum_is_skipped(tmp_path: Path) -> None:
    data_dir, manifest = tmp_path / "data", Manifest()
    _fetch(data_dir, manifest, FakeServer())
    server = FakeServer()
    assert _fetch(data_dir, manifest, server).status == "skipped"
    assert server.requests == []


def test_checksum_mismatch_triggers_redownload(tmp_path: Path) -> None:
    data_dir, manifest = tmp_path / "data", Manifest()
    _fetch(data_dir, manifest, FakeServer())
    local = data_dir / "raw" / "civic" / "test.tsv"
    local.write_bytes(b"x" * len(BODY))  # same size, wrong content
    server = FakeServer()
    assert _fetch(data_dir, manifest, server).status == "fetched"
    assert len(server.requests) == 1
    assert local.read_bytes() == BODY


def test_partial_download_resumes_with_range(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    part = data_dir / "raw" / "civic" / "test.tsv.part"
    part.parent.mkdir(parents=True)
    part.write_bytes(BODY[:1000])
    server = FakeServer()
    assert _fetch(data_dir, Manifest(), server).status == "fetched"
    assert server.requests[0].get_header("Range") == "bytes=1000-"
    assert (data_dir / "raw" / "civic" / "test.tsv").read_bytes() == BODY
    assert not part.exists()


def test_server_ignoring_range_restarts_from_zero(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    part = data_dir / "raw" / "civic" / "test.tsv.part"
    part.parent.mkdir(parents=True)
    part.write_bytes(b"garbage")
    assert _fetch(data_dir, Manifest(), FakeServer(honour_range=False)).status == "fetched"
    assert (data_dir / "raw" / "civic" / "test.tsv").read_bytes() == BODY


def test_truncated_response_is_retried_and_resumed(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    server = FakeServer(truncate_first=1)
    assert _fetch(data_dir, Manifest(), server).status == "fetched"
    assert len(server.requests) == 2
    assert server.requests[1].get_header("Range") == f"bytes={len(BODY) // 2}-"
    assert (data_dir / "raw" / "civic" / "test.tsv").read_bytes() == BODY


def test_failure_keeps_part_file_and_rerun_completes(tmp_path: Path) -> None:
    data_dir, manifest = tmp_path / "data", Manifest()
    result = _fetch(data_dir, manifest, FakeServer(truncate_first=5), retries=2)
    assert result.status == "failed"
    assert "re-run to resume" in (result.error or "")
    assert (data_dir / "raw" / "civic" / "test.tsv.part").exists()
    assert manifest.files == []
    assert _fetch(data_dir, manifest, FakeServer()).status == "fetched"


def test_http_404_fails_without_retrying(tmp_path: Path) -> None:
    server = FakeServer(status=404)
    result = _fetch(tmp_path / "data", Manifest(), server)
    assert result.status == "failed"
    assert result.error == f"HTTP 404 for {URL}"
    assert len(server.requests) == 1


def test_fetch_sources_saves_manifest_and_summarises(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    logs: list[str] = []
    results = fetch_sources([SOURCE], data_dir, opener=FakeServer(), log=logs.append)
    manifest = load_manifest(data_dir / "manifest.yaml")
    assert [e.local_path for e in manifest.files] == ["data/raw/civic/test.tsv"]
    assert any("fetched" in line for line in logs)
    assert summarise(results).startswith("Summary: 1 fetched, 0 skipped, 0 failed")
    again = fetch_sources([SOURCE], data_dir, opener=FakeServer(), log=logs.append)
    assert summarise(again).startswith("Summary: 0 fetched, 1 skipped, 0 failed")


def test_summarise_lists_failures() -> None:
    results = [
        FetchResult("civic", "data/raw/civic/a", "fetched", 2_000_000),
        FetchResult("civic", "data/raw/civic/b", "failed", 0, "HTTP 500 for x"),
    ]
    text = summarise(results)
    assert "1 fetched, 0 skipped, 1 failed; 2.0 MB" in text
    assert "FAILED data/raw/civic/b: HTTP 500 for x" in text
    assert "Re-run" in text


def test_manifest_round_trip(tmp_path: Path) -> None:
    data_dir, manifest = tmp_path / "data", Manifest()
    _fetch(data_dir, manifest, FakeServer())
    path = data_dir / "manifest.yaml"
    save_manifest(manifest, path)
    assert load_manifest(path) == manifest
    assert load_manifest(tmp_path / "missing.yaml") == Manifest()


@pytest.mark.parametrize(
    "url",
    [
        "https://object.genomeinformatics.org/icgc25k-open/PCAWG/x/sample.bam",
        "https://object.genomeinformatics.org/icgc25k-open/PCAWG/x/reads.fastq.gz",
        "https://object.genomeinformatics.org/icgc25k-open/PCAWG/x/cov.wig",
        "https://object.genomeinformatics.org/icgc25k-controlled/PCAWG/x.maf.gz",
        "https://object.genomeinformatics.org/icgc25k-open/PCAWG/consensus_cnv/x.tcga.public.tar.gz",
        "https://example.org/data.tsv",
        "http://civicdb.org/downloads/nightly/x.tsv",
        "https://api.gdc.cancer.gov/data/protected-file",
        "https://storage.googleapis.com/other-bucket/file.tsv",
        "https://hgdownload.soe.ucsc.edu/goldenPath/hg38/bigZips/hg38.chromFa.tar.gz",
        "https://ftp.ebi.ac.uk/pub/databases/ensembl/some_other_file.gz",
    ],
)
def test_check_allowed_rejects(url: str) -> None:
    with pytest.raises(DisallowedURLError):
        check_allowed(url)


def test_every_registered_url_is_allowed() -> None:
    names = [s.name for s in SOURCES]
    assert names == [
        "pcawg",
        "tcga",
        "msk_chord",
        "civic",
        "clinvar",
        "cancer_hotspots",
        "intogen",
        "alphamissense",
        "ucsc_chain",
        "grch38",
        "gencode",
        "gnomad",
        "openfda",
        "civicfact",
        "horak2022",
        "pmc_idconv",
    ]
    for source in SOURCES:
        for remote in source.files:
            check_allowed(remote.url)
    local = [(s.name, f.filename) for s in SOURCES for f in s.files]
    assert len(local) == len(set(local)), "two files would land on the same path"


def test_hg38_fasta_is_the_only_other_ucsc_file() -> None:
    check_allowed("https://hgdownload.soe.ucsc.edu/goldenPath/hg38/bigZips/hg38.fa.gz")
    check_allowed(
        "https://hgdownload.soe.ucsc.edu/goldenPath/hg19/liftOver/hg19ToHg38.over.chain.gz"
    )
    with pytest.raises(DisallowedURLError):
        check_allowed("https://hgdownload.soe.ucsc.edu/goldenPath/hg38/bigZips/hg38.2bit")
