"""mavedb_lookup against canned API responses (no network)."""

import json
from pathlib import Path
from typing import Any

import pytest

from veritum.tools import mavedb
from veritum.tools.base import ToolContext
from veritum.tools.mavedb import API, MaveDBClient, NotFoundHTTP, hgvs_pro, lookup

GENE_TP53 = {
    "total": 3,
    "scoreSets": [
        {
            "urn": "urn:mavedb:1-a-1",
            "title": "Protein DMS",
            "targetGenes": [{"name": "p53", "mappedHgncName": "TP53"}],
        },
        {
            "urn": "urn:mavedb:2-a-1",
            "title": "SGE",
            "targetGenes": [{"name": "TP53", "mappedHgncName": "TP53"}],
        },
        {
            "urn": "urn:mavedb:3-a-1",
            "title": "Other gene",
            "targetGenes": [{"name": "MDM2", "mappedHgncName": "MDM2"}],
        },
    ],
}
SCORES_1 = (
    "accession,hgvs_nt,hgvs_splice,hgvs_pro,score\n"
    "urn:mavedb:1-a-1#1,NA,NA,p.Arg175His,-2.5\n"
    "urn:mavedb:1-a-1#2,NA,NA,p.Arg175Ter,NA\n"
    "urn:mavedb:1-a-1#3,NA,NA,p.Pro72Arg,0.1\n"
)
SCORES_2 = (
    "accession,hgvs_nt,hgvs_splice,hgvs_pro,score\n"
    "urn:mavedb:2-a-1#1,NM_000546.6:c.524G>A,NA,NA,1.5\n"
)
DETAIL_1 = {
    "urn": "urn:mavedb:1-a-1",
    "title": "Protein DMS",
    "numVariants": 3,
    "publishedDate": "2025-01-01",
    "license": {"shortName": "CC0"},
    "experiment": {
        "keywords": [{"keyword": {"key": "Phenotypic Assay Method", "label": "Reporter"}}]
    },
    "primaryPublicationIdentifiers": [
        {
            "identifier": "123",
            "dbName": "PubMed",
            "title": "A study",
            "doi": "10.1/x",
            "publicationYear": 2025,
            "publicationJournal": "J",
            "url": "http://x",
        }
    ],
    "scoreCalibrations": [
        {
            "title": "Investigator classes",
            "investigatorProvided": True,
            "primary": True,
            "researchUseOnly": False,
            "functionalClassifications": [
                {
                    "label": "Normal",
                    "functionalClassification": "normal",
                    "range": [-1.0, None],
                    "inclusiveLowerBound": True,
                    "inclusiveUpperBound": False,
                },
                {
                    "label": "Abnormal",
                    "functionalClassification": "abnormal",
                    "range": [None, -1.0],
                    "inclusiveLowerBound": False,
                    "inclusiveUpperBound": False,
                    "acmgClassification": {"criterion": "PS3", "evidenceStrength": "STRONG"},
                    "oddspathsRatio": 40.0,
                },
            ],
        }
    ],
}


def routes() -> dict[str, bytes | None]:
    return {
        f"{API}/genes/TP53?limit=100&offset=0": json.dumps(GENE_TP53).encode(),
        f"{API}/score-sets/urn%3Amavedb%3A1-a-1/scores": SCORES_1.encode(),
        f"{API}/score-sets/urn%3Amavedb%3A2-a-1/scores": SCORES_2.encode(),
        f"{API}/score-sets/urn%3Amavedb%3A1-a-1": json.dumps(DETAIL_1).encode(),
        f"{API}/genes/NOPE?limit=100&offset=0": None,
        f"{API}/api/version": b'{"name": "mavedb-api", "version": "test"}',
    }


class FakeHTTP:
    def __init__(self) -> None:
        self.routes = routes()
        self.calls: list[str] = []

    def __call__(self, url: str, timeout: float | None = None) -> bytes:
        self.calls.append(url)
        if url not in self.routes:
            raise AssertionError(f"unexpected URL {url}")
        body = self.routes[url]
        if body is None:
            raise NotFoundHTTP(url)
        return body


@pytest.fixture
def client(tmp_path: Path) -> MaveDBClient:
    return MaveDBClient(tmp_path / "mavedb", fetch=FakeHTTP(), min_interval=0)


@pytest.mark.parametrize(
    ("change", "expected"),
    [
        ("R175H", "p.Arg175His"),
        ("p.Arg175His", "p.Arg175His"),
        ("R175*", "p.Arg175Ter"),
        ("R175=", "p.Arg175="),
        ("K132fs", None),
        ("V600_K601delinsE", None),
        (None, None),
    ],
)
def test_hgvs_pro(change: str | None, expected: str | None) -> None:
    assert hgvs_pro(change) == expected


def test_found_with_calibration_and_publication(client: MaveDBClient) -> None:
    out = lookup(client, "TP53", "R175H")
    assert out["status"] == "found"
    assert out["score_sets_searched"] == ["urn:mavedb:1-a-1"]
    assert out["score_sets_not_searchable"] == ["urn:mavedb:2-a-1"]  # nucleotide HGVS only
    (match,) = out["matches"]
    assert match["accession"] == "urn:mavedb:1-a-1#1" and match["score"] == -2.5
    (cal,) = match["calibrations"]
    assert cal["variant_class"] == "Abnormal"
    assert cal["classes"][1]["acmg_criterion"] == "PS3"
    assert match["publication"]["identifier"] == "123"
    assert match["assay"] == {"Phenotypic Assay Method": "Reporter"}
    (ev,) = out["evidence"]
    assert ev["evidence_type"] == "measured" and ev["source"] == "MaveDB"
    assert ev["source_record_id"] == "urn:mavedb:1-a-1#1" and ev["value"] == -2.5


def test_boundaries_of_ranges(client: MaveDBClient) -> None:
    detail = DETAIL_1
    assert mavedb.calibrations(detail, -1.0)[0]["variant_class"] == "Normal"  # inclusive lower
    assert mavedb.calibrations(detail, -1.0001)[0]["variant_class"] == "Abnormal"
    assert mavedb.calibrations(detail, None)[0]["variant_class"] is None


def test_not_found_and_not_covered(client: MaveDBClient) -> None:
    assert lookup(client, "TP53", "R248W")["status"] == "not_found"
    no_score = lookup(client, "TP53", "R175*")
    assert no_score["status"] == "not_found"
    assert no_score["matched_without_score"] == ["urn:mavedb:1-a-1#2"]
    assert lookup(client, "NOPE", "R1H")["status"] == "not_covered"
    assert lookup(client, "TP53", "K132fs")["status"] == "not_covered"


def test_responses_are_cached_on_disk(tmp_path: Path) -> None:
    fake = FakeHTTP()
    first = MaveDBClient(tmp_path / "mavedb", fetch=fake, min_interval=0)
    lookup(first, "TP53", "R175H")
    lookup(first, "NOPE", "R1H")
    n = len(fake.calls)
    second = MaveDBClient(tmp_path / "mavedb", fetch=FakeHTTP(), min_interval=0)
    second.fetch.routes = {}  # type: ignore[attr-defined]  # any network call would fail
    assert lookup(second, "TP53", "R175H")["status"] == "found"
    assert lookup(second, "NOPE", "R1H")["status"] == "not_covered"  # cached 404
    assert n == len(set(fake.calls))  # each URL fetched once


def test_tool_wrapper_logs_and_caches(tmp_path: Path, monkeypatch: Any) -> None:
    ctx = ToolContext(
        data_dir=tmp_path / "data",
        cache_path=tmp_path / "cache/tools.sqlite",
        runs_dir=tmp_path / "runs",
        run_id="t",
    )
    monkeypatch.setattr(
        mavedb, "client_for", lambda _ctx: MaveDBClient(None, fetch=FakeHTTP(), min_interval=0)
    )
    first = mavedb.mavedb_lookup(ctx, "TP53", "R175H")
    second = mavedb.mavedb_lookup(ctx, "TP53", "R175H")
    assert first.call.tool_version == "mavedb_lookup/2+mavedb-api:2026.3.2"  # the pin
    assert not first.cached and second.cached
    assert first.evidence[0].tool_call_id == first.call.id


def test_http_get_retries_rate_limits(monkeypatch: Any) -> None:
    import io as _io
    import urllib.error

    calls: list[int] = []

    class Response(_io.BytesIO):
        def __enter__(self) -> "Response":
            return self

        def __exit__(self, *exc: object) -> None:
            return None

    def fake_urlopen(request: Any, timeout: float) -> Response:
        calls.append(1)
        if len(calls) < 3:
            raise urllib.error.HTTPError(
                request.full_url,
                429,
                "Too Many Requests",
                {"Retry-After": "3"} if len(calls) == 1 else {},
                None,
            )
        return Response(b"ok")

    sleeps: list[float] = []
    monkeypatch.setattr(mavedb.urllib.request, "urlopen", fake_urlopen)
    assert mavedb.http_get("https://api.mavedb.org/x", sleep=sleeps.append) == b"ok"
    assert sleeps == [3.0, 4.0]  # Retry-After, then 2 * 2**1
    calls.clear()
    with pytest.raises(mavedb.ToolError, match="429"):
        mavedb.http_get("https://api.mavedb.org/x", attempts=2, sleep=sleeps.append)


class Clock:
    """A fake monotonic clock; `advance` per live request simulates a slow API."""

    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now


class SlowHTTP(FakeHTTP):
    """Each request takes `seconds`; MaveDBTimeout when that exceeds the time it is given."""

    def __init__(self, clock: Clock, seconds: float) -> None:
        super().__init__()
        self.clock, self.seconds = clock, seconds
        self.tried: list[str] = []

    def __call__(self, url: str, timeout: float | None = None) -> bytes:
        self.tried.append(url)
        if timeout is not None and self.seconds > timeout:
            self.clock.now += timeout
            raise mavedb.MaveDBTimeout(f"timed out: {url}")
        self.clock.now += self.seconds
        return super().__call__(url, timeout)


def test_lookup_times_out_after_one_retry(tmp_path: Path) -> None:
    clock = Clock()
    slow = SlowHTTP(clock, seconds=31)
    client = MaveDBClient(tmp_path / "mavedb", fetch=slow, min_interval=0, clock=clock)
    out = mavedb.lookup_within(client, "TP53", "R175H")
    assert out["status"] == "timeout" and out["evidence"] == []
    assert out["attempts"] == 2 and out["timeout_s"] == 30
    assert len(slow.tried) == 2 and clock.now == 60  # two attempts of 30 s, then give up
    assert client.deadline is None
    from veritum.tools.base import NEGATIVE_CLAIM_WORDS, check_outputs

    check_outputs(out)  # a valid status that carries no evidence and no negative claim
    assert not any(w in json.dumps(out).lower() for w in NEGATIVE_CLAIM_WORDS)


def test_retry_resumes_with_responses_already_received(tmp_path: Path) -> None:
    """Requests of 8 s each: the first attempt gets 3 responses in 30 s, the retry finishes."""
    clock = Clock()
    slow = SlowHTTP(clock, seconds=8)
    client = MaveDBClient(tmp_path / "mavedb", fetch=slow, min_interval=0, clock=clock)
    out = mavedb.lookup_within(client, "TP53", "R175H")
    assert out["status"] == "found"
    assert len(set(slow.calls)) == len(slow.calls)  # nothing fetched twice


def test_timeout_is_not_cached(tmp_path: Path, monkeypatch: Any) -> None:
    ctx = ToolContext(
        data_dir=tmp_path / "data",
        cache_path=tmp_path / "cache/tools.sqlite",
        runs_dir=tmp_path / "runs",
        run_id="t",
    )
    clock = Clock()
    slow = SlowHTTP(clock, seconds=31)
    slow.routes[f"{API}/api/version"] = b'{"version": "test"}'
    client = MaveDBClient(None, fetch=slow, min_interval=0, clock=clock)
    monkeypatch.setattr(mavedb, "client_for", lambda _ctx: client)
    first = mavedb.mavedb_lookup(ctx, "TP53", "R175H")
    assert first.status == "timeout" and not first.cached
    slow.seconds = 0  # MaveDB answers again: the next call asks it (nothing cached)
    second = mavedb.mavedb_lookup(ctx, "TP53", "R175H")
    assert second.status == "found" and not second.cached
    assert mavedb.mavedb_lookup(ctx, "TP53", "R175H").cached  # successes are cached


def test_http_get_timeouts(monkeypatch: Any) -> None:
    import urllib.error

    def socket_timeout(request: Any, timeout: float) -> Any:
        raise TimeoutError("read timed out")

    monkeypatch.setattr(mavedb.urllib.request, "urlopen", socket_timeout)
    with pytest.raises(mavedb.MaveDBTimeout):
        mavedb.http_get("https://api.mavedb.org/x", timeout=30)

    def connect_timeout(request: Any, timeout: float) -> Any:
        raise urllib.error.URLError(TimeoutError("connect timed out"))

    monkeypatch.setattr(mavedb.urllib.request, "urlopen", connect_timeout)
    with pytest.raises(mavedb.MaveDBTimeout):
        mavedb.http_get("https://api.mavedb.org/x", timeout=30)

    def rate_limited(request: Any, timeout: float) -> Any:
        raise urllib.error.HTTPError(request.full_url, 429, "busy", {"Retry-After": "40"}, None)  # type: ignore[arg-type]

    sleeps: list[float] = []
    monkeypatch.setattr(mavedb.urllib.request, "urlopen", rate_limited)
    with pytest.raises(mavedb.MaveDBTimeout):  # waiting 40 s would pass the 30 s limit
        mavedb.http_get("https://api.mavedb.org/x", sleep=sleeps.append, timeout=30)
    assert sleeps == []


# --------------------------------------------------------------------------- release pin


def test_pinned_release_is_configured() -> None:
    assert mavedb.pinned_release() == "2026.3.2"


class _Counting:
    """A fetch that serves fixed routes and counts version requests."""

    def __init__(self, routes: dict[str, bytes]) -> None:
        self.routes = routes
        self.version_requests = 0

    def __call__(self, url: str, timeout: float = 30) -> bytes:
        if url.endswith("/api/version"):
            self.version_requests += 1
        if url not in self.routes:
            raise mavedb.NotFoundHTTP(url)
        return self.routes[url]


def _pin_ctx(tmp_path: Path) -> ToolContext:
    return ToolContext(
        data_dir=tmp_path / "data",
        cache_path=tmp_path / "cache/tools.sqlite",
        runs_dir=tmp_path / "runs",
        run_id="t",
    )


@pytest.mark.parametrize(("served", "mismatch"), [("2026.3.2", False), ("2026.3.3", True)])
def test_release_pin(tmp_path: Path, monkeypatch: Any, served: str, mismatch: bool) -> None:
    """The tool version carries the pin; a miss records the release actually served (live,
    not from the disk cache) and flags a mismatch; a cache hit makes no version request."""
    fetch = _Counting({f"{API}/api/version": f'{{"version": "{served}"}}'.encode()})
    client = MaveDBClient(None, fetch=fetch, min_interval=0)
    monkeypatch.setattr(mavedb, "client_for", lambda _ctx: client)
    ctx = _pin_ctx(tmp_path)
    first = mavedb.mavedb_lookup(ctx, "TP53", "R175H")
    assert first.call.tool_version == "mavedb_lookup/2+mavedb-api:2026.3.2"
    assert first.outputs["mavedb_release_served"] == served
    assert first.outputs["mavedb_release_pinned"] == "2026.3.2"
    assert first.outputs["mavedb_release_mismatch"] is mismatch
    assert fetch.version_requests == 1
    second = mavedb.mavedb_lookup(ctx, "TP53", "R175H")
    assert second.cached and second.call.tool_version == first.call.tool_version
    assert fetch.version_requests == 1  # no version request on a cache hit


def test_gene_prefixed_hgvs_pro_matches(tmp_path: Path) -> None:
    """Multi-target score sets write hgvs_pro as "GENE:p.X"; the target gene's prefix
    matches, another gene's prefix does not (KRAS G12D and EGFR T790M were missed)."""
    assert mavedb.pro_matches("p.Gly12Asp", "KRAS", "p.Gly12Asp")
    assert mavedb.pro_matches("KRAS:p.Gly12Asp", "KRAS", "p.Gly12Asp")
    assert not mavedb.pro_matches("RAF1:p.Gly12Asp", "KRAS", "p.Gly12Asp")
    assert not mavedb.pro_matches("KRAS:p.Gly12Val", "KRAS", "p.Gly12Asp")
    fake = FakeHTTP()
    fake.routes[f"{API}/score-sets/urn%3Amavedb%3A1-a-1/scores"] = (
        b"accession,hgvs_nt,hgvs_splice,hgvs_pro,score\n"
        b"urn:mavedb:1-a-1#1,NA,NA,TP53:p.Arg175His,-2.5\n"
        b"urn:mavedb:1-a-1#2,NA,NA,MDM2:p.Pro72Arg,0.1\n"
    )
    client = MaveDBClient(tmp_path / "mavedb", fetch=fake, min_interval=0)
    out = lookup(client, "TP53", "R175H")
    assert out["status"] == "found" and out["matches"][0]["score"] == -2.5
    assert lookup(client, "TP53", "P72R")["status"] == "not_found"
