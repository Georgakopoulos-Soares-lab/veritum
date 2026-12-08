"""Literature tools against canned API responses (no network)."""

import asyncio
import datetime as dt
import json
import urllib.parse
from pathlib import Path
from typing import Any

import pytest
from mcp import Client

from veritum.tools.base import ToolContext, ToolRefusedError, check_outputs
from veritum.tools.literature import http, tools
from veritum.tools.literature import records as R
from veritum.tools.literature.dates import DateFilter, period_end, pubmed_date
from veritum.tools.literature.http import LiteratureClient, NotFoundHTTP
from veritum.tools.literature.text import (
    expand_terms,
    find_passages,
    normalise,
    protein_aliases,
    query_terms,
    quote_in,
    sentences,
)
from veritum.tools.server import build_server

D = dt.date.fromisoformat

# --------------------------------------------------------------------------- canned data

ABSTRACT_1 = (
    "BRAF V600E is the most common BRAF mutation in melanoma. "
    "We found that the Val600Glu change activates MEK signalling (Fig. 2). "
    "Other residues were not tested."
)


def article(
    pmid: str,
    title: str,
    abstract: str,
    *,
    epub: tuple[str, str, str] | None = None,
    pub: str = "<Year>2020</Year><Month>Jan</Month>",
    entrez: tuple[str, str, str] = ("2020", "1", "10"),
    types: tuple[str, ...] = ("Journal Article",),
    retraction_in: bool = False,
    pmc: str | None = None,
) -> str:
    edate = (
        ""
        if epub is None
        else f'<ArticleDate DateType="Electronic"><Year>{epub[0]}</Year>'
        f"<Month>{epub[1]}</Month><Day>{epub[2]}</Day></ArticleDate>"
    )
    ptypes = "".join(f"<PublicationType>{t}</PublicationType>" for t in types)
    corr = (
        '<CommentsCorrectionsList><CommentsCorrections RefType="RetractionIn">'
        "<PMID>999</PMID></CommentsCorrections></CommentsCorrectionsList>"
        if retraction_in
        else ""
    )
    pmc_id = f'<ArticleId IdType="pmc">{pmc}</ArticleId>' if pmc else ""
    return (
        f"<PubmedArticle><MedlineCitation><PMID>{pmid}</PMID><Article>"
        f"<Journal><JournalIssue><PubDate>{pub}</PubDate></JournalIssue>"
        "<Title>J Test</Title></Journal>"
        f"<ArticleTitle>{title}</ArticleTitle><Abstract><AbstractText>{abstract}</AbstractText></Abstract>"
        f"<PublicationTypeList>{ptypes}</PublicationTypeList>{edate}</Article>{corr}</MedlineCitation>"
        f'<PubmedData><History><PubMedPubDate PubStatus="entrez"><Year>{entrez[0]}</Year>'
        f"<Month>{entrez[1]}</Month><Day>{entrez[2]}</Day></PubMedPubDate></History>"
        f'<ArticleIdList><ArticleId IdType="pubmed">{pmid}</ArticleId>{pmc_id}</ArticleIdList>'
        "<ReferenceList><Reference><ArticleIdList>"
        '<ArticleId IdType="pmc">PMC0000001</ArticleId></ArticleIdList></Reference></ReferenceList>'
        "</PubmedData></PubmedArticle>"
    )


ARTICLES = {
    "101": article(
        "101", "BRAF V600E in melanoma.", ABSTRACT_1, epub=("2019", "12", "20"), pmc="PMC111"
    ),
    "102": article(
        "102",
        "A later study of BRAF.",
        "BRAF V600E again.",
        pub="<Year>2026</Year><Month>Mar</Month>",
        entrez=("2026", "3", "2"),
        types=("Journal Article", "Review"),
    ),
    "103": article(
        "103",
        "Retracted claims.",
        "BRAF V600E causes everything.",
        types=("Journal Article", "Retracted Publication"),
        retraction_in=True,
    ),
    "104": article(
        "104",
        "Undated.",
        "BRAF V600E here.",
        pub="<MedlineDate>unknown</MedlineDate>",
        entrez=("x", "x", "x"),
    ),
}
SUMMARIES = {
    "101": {"pubdate": "2020 Jan", "epubdate": "2019 Dec 20", "pubtype": ["Journal Article"]},
    "102": {"pubdate": "2026 Mar", "epubdate": "", "pubtype": ["Review"]},
    "103": {"pubdate": "2020 Jan", "epubdate": "", "pubtype": ["Retracted Publication"]},
    "104": {"pubdate": "", "epubdate": "", "pubtype": []},
}

EPMC = {
    "PMC111": {
        "id": "101",
        "source": "MED",
        "pmid": "101",
        "pmcid": "PMC111",
        "title": "BRAF V600E in &lt;i&gt;melanoma&lt;/i&gt;.",
        "abstractText": ABSTRACT_1,
        "firstPublicationDate": "2019-12-20",
        "isOpenAccess": "Y",
        "license": "cc by",
        "pubTypeList": {"pubType": ["Journal Article"]},
    },
    "PMC222": {
        "id": "PMC222",
        "source": "PMC",
        "pmcid": "PMC222",
        "title": "No-derivatives article",
        "firstPublicationDate": "2021-05-01",
        "isOpenAccess": "Y",
        "license": "cc by-nd",
    },
}
FULLTEXT = (
    "<article><front><article-title>BRAF V600E in melanoma.</article-title>"
    "<license><p>CC BY 4.0</p></license></front><body><sec><p>In the body, BRAF V600E "
    "drives proliferation. Nothing else.</p></sec></body></article>"
)
PPR = {
    "id": "PPR1",
    "source": "PPR",
    "doi": "10.64898/2024.01.01.000001",
    "title": "A BRAF V600E preprint",
    "firstPublicationDate": "2024-01-03",
    "bookOrReportDetails": {"publisher": "bioRxiv"},
}
BIORXIV = {
    "collection": [
        {
            "doi": "10.64898/2024.01.01.000001",
            "title": "A BRAF V600E preprint",
            "abstract": "First version: BRAF V600E matters.",
            "date": "2024-01-02",
            "version": "1",
            "license": "cc_by",
            "published": "10.1000/journal.1",
        },
        {
            "doi": "10.64898/2024.01.01.000001",
            "title": "A BRAF V600E preprint, revised",
            "abstract": "Second version: BRAF V600E matters a lot.",
            "date": "2025-06-01",
            "version": "2",
            "license": "cc_by",
            "published": "10.1000/journal.1",
        },
    ]
}


class FakeAPI:
    """Answers the literature services from the canned data; records every request."""

    def __init__(self) -> None:
        self.calls: list[str] = []

    def __call__(self, url: str, body: bytes | None) -> bytes:
        self.calls.append(url)
        parsed = urllib.parse.urlparse(url)
        q = {k: v[0] for k, v in urllib.parse.parse_qs(parsed.query).items()}
        if body:
            q |= {k: v[0] for k, v in urllib.parse.parse_qs(body.decode()).items()}
        path = parsed.path
        if path.endswith("/esearch.fcgi"):
            ids = ["101", "102", "103"] if "BRAF" in q["term"] else []
            return json.dumps({"esearchresult": {"count": str(len(ids)), "idlist": ids}}).encode()
        if path.endswith("/efetch.fcgi"):
            arts = "".join(ARTICLES[p] for p in q["id"].split(",") if p in ARTICLES)
            return f"<PubmedArticleSet>{arts}</PubmedArticleSet>".encode()
        if path.endswith("/esummary.fcgi"):
            ids = [p for p in q["id"].split(",") if p in SUMMARIES]
            result = {"uids": ids, **{p: SUMMARIES[p] for p in ids}}
            return json.dumps({"result": result}).encode()
        if path.endswith("/variant/autocomplete/"):
            if q["query"] == "BRAF V600E":
                return json.dumps(
                    [
                        {
                            "_id": "litvar@rs113488022##",
                            "rsid": "rs113488022",
                            "gene": ["BRAF"],
                            "name": "p.V600E",
                            "hgvs": "p.V600E",
                        }
                    ]
                ).encode()
            return b"[]"
        if "/variant/get/" in path:
            return json.dumps({"pmids": [101, 102, 103, 104]}).encode()
        if path.endswith("/search"):
            query = q["query"]
            if "PMCID:" in query:
                key = query.split("PMCID:")[1].split()[0].strip(")")
                hits = [EPMC[key]] if key in EPMC else []
            elif "SRC:PPR" in query:
                hits = [PPR]
            elif "DOI:" in query:
                hits = [PPR] if PPR["doi"] in query else []
            else:
                hits = [EPMC["PMC111"], EPMC["PMC222"]]
            return json.dumps({"hitCount": len(hits), "resultList": {"result": hits}}).encode()
        if path.endswith("/fullTextXML"):
            if "PMC111" in path:
                return FULLTEXT.encode()
            raise NotFoundHTTP(path)
        if path.startswith("/details/"):
            return json.dumps(BIORXIV).encode()
        raise AssertionError(f"unexpected request {url}")


@pytest.fixture
def api(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> FakeAPI:
    fake = FakeAPI()
    client = LiteratureClient(
        tmp_path / "literature", fetch=fake, intervals=dict.fromkeys(http.SERVICES, 0.0)
    )
    monkeypatch.setattr(tools, "client_for", lambda _ctx: client)
    return fake


def _ctx(tmp_path: Path, as_of: dt.date | None = None) -> ToolContext:
    return ToolContext(
        data_dir=tmp_path / "data",
        cache_path=tmp_path / "cache/tools.sqlite",
        runs_dir=tmp_path / "runs",
        run_id="t",
        as_of=as_of,
    )


# --------------------------------------------------------------------------- text


def test_normalise_and_quote_check() -> None:
    source = "BRAF V600E–mutant tumours re-\nspond to “MEK” inhibition."
    assert normalise(source) == 'braf v600e-mutant tumours respond to "mek" inhibition.'
    assert quote_in('BRAF V600E-mutant tumours respond to "MEK" inhibition.', source)
    assert not quote_in('BRAF V600E-mutant tumours respond to "ERK" inhibition.', source)
    assert not quote_in("", source)


def test_sentences_keep_offsets_and_abbreviations() -> None:
    text = "Smith et al. found it. See Fig. 2 for p. 127 data. J. Doe agreed!  Done"
    spans = sentences(text)
    assert [s.text for s in spans] == [
        "Smith et al. found it.",
        "See Fig. 2 for p. 127 data.",
        "J. Doe agreed!",
        "Done",
    ]
    assert all(text[s.start : s.end] == s.text for s in spans)


def test_terms_and_passages() -> None:
    assert protein_aliases("V600E") == ["V600E", "p.V600E", "Val600Glu", "p.Val600Glu"]
    assert expand_terms(["BRAF", "V600E"])[:2] == ["BRAF", "V600E"]
    assert query_terms('"BRAF V600E" AND melanoma[tiab] NOT TITLE:x') == ["BRAF V600E", "melanoma"]
    found = find_passages([("abstract", ABSTRACT_1)], expand_terms(["V600E"]))
    assert [p.sentence[:20] for p in found] == ["BRAF V600E is the mo", "We found that the Va"]
    assert ABSTRACT_1[found[1].start : found[1].end] == found[1].sentence
    assert "V600E" not in found[1].sentence and "Val600Glu" in found[1].terms


# --------------------------------------------------------------------------- dates


def test_pubmed_dates() -> None:
    assert period_end("2006 Nov") == (D("2006-11-30"), "month")
    assert period_end("2018") == (D("2018-12-31"), "year")
    assert period_end("2018 Winter") == (D("2019-02-28"), "season")
    assert period_end("2017 Dec 15") == (D("2017-12-15"), "day")
    assert period_end("unknown") is None
    assert pubmed_date("2006 Oct 22", "2006 Nov", "2006/10/24 09:00") == (
        D("2006-10-22"),
        "electronic",
    )
    assert pubmed_date(None, "2018", "2018/03/02 06:00") == (D("2018-03-02"), "entrez")
    assert pubmed_date(None, "2018", None) == (D("2018-12-31"), "print (end of year)")
    assert pubmed_date(None, None, None) == (None, None)


def test_date_filter_counts() -> None:
    filt = DateFilter(D("2025-01-01"))
    kept = filt.filter([("a", D("2024-01-01")), ("b", None), ("c", D("2026-01-01"))])
    assert kept == ["a"]
    rec = filt.record()
    assert (
        rec["n_kept"] == 1 and rec["n_excluded_no_date"] == 1 and rec["n_excluded_after_as_of"] == 1
    )
    assert rec["record_dates"] == {"a": "2024-01-01"} and rec["excluded_no_date"] == ["b"]
    assert DateFilter(None).record() == {} and DateFilter(None).keep("x", None)


# --------------------------------------------------------------------------- records


def test_parse_pubmed_xml() -> None:
    recs = {
        r.pmid: r
        for r in R.parse_pubmed_xml(
            f"<PubmedArticleSet>{''.join(ARTICLES.values())}</PubmedArticleSet>".encode()
        )
    }
    assert recs["101"].date == "2019-12-20" and recs["101"].date_basis == "electronic"
    assert recs["101"].pmcid == "PMC111"  # not the reference list's PMC0000001
    assert recs["102"].flags == ["review"] and recs["102"].date == "2026-03-02"
    assert recs["103"].flags == ["retracted"] and recs["103"].kind == "retracted"
    assert recs["104"].date is None


def test_europepmc_record_and_licences() -> None:
    rec = R.europepmc_record(EPMC["PMC111"])
    assert rec.id == "PMID:101" and rec.title == "BRAF V600E in melanoma."
    assert rec.licence == "cc by" and R.text_mining_allowed(rec.licence)
    assert not R.text_mining_allowed("cc by-nd") and not R.text_mining_allowed(None)


def test_preprint_versions_respect_as_of() -> None:
    versions = BIORXIV["collection"]
    now = R.preprint_record("biorxiv", versions, None)
    assert now.date == "2024-01-02" and now.abstract and now.abstract.startswith("Second")
    assert now.extra["published_link"] == "https://doi.org/10.1000/journal.1"
    frozen = R.preprint_record("biorxiv", versions, D("2025-01-01"))
    assert frozen.abstract and frozen.abstract.startswith("First")
    assert frozen.extra["published_doi"] is None  # its date is unknown here


# --------------------------------------------------------------------------- HTTP client


def test_client_caches_without_the_key(tmp_path: Path) -> None:
    seen: list[str] = []

    def fetch(url: str, body: bytes | None) -> bytes:
        seen.append(url)
        if "missing" in url:
            raise NotFoundHTTP("404")
        return b'{"ok": 1}'

    c = LiteratureClient(
        tmp_path, fetch=fetch, ncbi_api_key="SECRETKEY", intervals=dict.fromkeys(http.SERVICES, 0.0)
    )
    assert c.json("ncbi", "/esearch.fcgi", params={"term": "x"}) == {"ok": 1}
    assert "api_key=SECRETKEY" in seen[0] and "tool=veritum" in seen[0]
    for f in tmp_path.rglob("*.json"):
        assert "SECRETKEY" not in f.read_text()
    c.get("litvar", "/variant/autocomplete/", params={"query": "x"})
    assert "api_key" not in seen[1]  # LitVar2 never gets the key
    with pytest.raises(NotFoundHTTP):
        c.get("biorxiv", "/details/biorxiv/missing")
    fresh = LiteratureClient(tmp_path, fetch=fetch, intervals=dict.fromkeys(http.SERVICES, 0.0))
    assert fresh.json("ncbi", "/esearch.fcgi", params={"term": "x"}) == {"ok": 1}
    with pytest.raises(NotFoundHTTP):
        fresh.get("biorxiv", "/details/biorxiv/missing")
    assert fresh.live_requests == 0  # both answered from disk, 404 included
    assert c.interval("ncbi") == 0.0
    assert LiteratureClient(None).interval("ncbi") == pytest.approx(1 / 3)
    assert LiteratureClient(None, ncbi_api_key="k").interval("ncbi") == 0.1


# --------------------------------------------------------------------------- tools


def test_litvar_lookup(api: FakeAPI, tmp_path: Path) -> None:
    r = tools.litvar_lookup(_ctx(tmp_path), "BRAF", "p.Val600Glu", max_items=2)
    out = r.outputs
    assert out["status"] == "found" and out["n_total"] == 4 and out["n_returned"] == 2
    assert out["litvar_ids"][0]["litvar_id"] == "litvar@rs113488022##"
    assert [i["id"] for i in out["items"]] == ["PMID:104", "PMID:103"]  # newest PMIDs first
    assert set(out["items"][0]) == {
        "id", "date", "type", "quote", "quote_at", "link", "flags", "matched_terms", "term_match"
    }  # fmt: skip
    assert r.call.freezable == "snapshot" and r.call.as_of is None
    assert tools.litvar_lookup(_ctx(tmp_path), "BRAF", None).status == "not_covered"
    assert tools.litvar_lookup(_ctx(tmp_path), "BRAF", "G12D").status == "not_found"


def test_litvar_in_evaluation_mode_filters_by_pubmed_dates(api: FakeAPI, tmp_path: Path) -> None:
    r = tools.litvar_lookup(_ctx(tmp_path, D("2025-01-01")), "BRAF", "V600E")
    tf = r.outputs["time_freeze"]
    assert (tf["n_kept"], tf["n_excluded_after_as_of"], tf["n_excluded_no_date"]) == (2, 1, 1)
    assert tf["excluded_no_date"] == ["PMID:104"]
    assert {i["id"] for i in r.outputs["items"]} == {"PMID:101", "PMID:103"}
    assert tf["record_dates"]["PMID:101"] == "2019-12-20"
    assert r.call.inputs["as_of"] == "2025-01-01" and r.call.released_after_cutoff is False


def test_pubmed_search_compact_and_cached(api: FakeAPI, tmp_path: Path) -> None:
    ctx = _ctx(tmp_path)
    r = tools.pubmed_search(ctx, '"BRAF V600E"', max_items=2)
    out = r.outputs
    assert out["n_total"] == 3 and len(out["items"]) == 2 and len(out["documents"]) == 2
    first = out["items"][0]
    assert first["quote"] == "BRAF V600E in melanoma." and first["quote_at"]["field"] == "title"
    assert r.evidence[0].evidence_type == "known" and r.evidence[0].source == "PubMed"
    assert r.evidence[0].source_record_id == "PMID:101"
    n = len(api.calls)
    again = tools.pubmed_search(ctx, '"BRAF V600E"', max_items=2)
    assert again.cached and len(api.calls) == n
    assert tools.pubmed_search(ctx, "nothing here").status == "not_found"


def test_pubmed_fetch_flags_and_as_of(api: FakeAPI, tmp_path: Path) -> None:
    out = tools.pubmed_fetch(_ctx(tmp_path), ["103", "PMID:102", "999"], terms=["V600E"]).outputs
    types = {i["id"]: i["type"] for i in out["items"]}
    assert types == {"PMID:103": "retracted", "PMID:102": "review"}
    assert out["missing"] == ["999"]
    frozen = tools.pubmed_fetch(_ctx(tmp_path, D("2025-01-01")), ["102"]).outputs
    assert frozen["status"] == "not_found" and frozen["time_freeze"]["n_excluded_after_as_of"] == 1


def test_europepmc_search_and_fulltext_licences(api: FakeAPI, tmp_path: Path) -> None:
    ctx = _ctx(tmp_path)
    out = tools.europepmc_search(ctx, "BRAF").outputs
    allowed = {i["id"]: (i["licence"], i["full_text_allowed"]) for i in out["items"]}
    assert allowed == {"PMID:101": ("cc by", True), "PMC222": ("cc by-nd", False)}
    assert {i["id"]: i["pmcid"] for i in out["items"]} == {"PMID:101": "PMC111", "PMC222": "PMC222"}
    full = tools.europepmc_fulltext(ctx, "PMC111").outputs
    assert full["status"] == "found" and full["licence"] == "cc by"
    assert "drives proliferation" in full["documents"][0]["body"]
    nd = tools.europepmc_fulltext(ctx, "PMC222").outputs
    assert nd["status"] == "not_covered" and nd["licence"] == "cc by-nd" and "documents" not in nd
    assert not any("PMC222/fullTextXML" in c for c in api.calls)  # never fetched
    assert tools.europepmc_fulltext(ctx, "PMC999").status == "not_found"
    frozen = tools.europepmc_fulltext(_ctx(tmp_path, D("2019-01-01")), "PMC111").outputs
    assert frozen["status"] == "not_covered" and "as_of" in frozen["reason"]


def test_preprint_search(api: FakeAPI, tmp_path: Path) -> None:
    out = tools.preprint_search(_ctx(tmp_path), "BRAF V600E").outputs
    item = out["items"][0]
    assert item["id"] == "DOI:10.64898/2024.01.01.000001" and item["date"] == "2024-01-02"
    assert item["type"] == "preprint" and item["version"] == "2"
    assert item["published_link"] == "https://doi.org/10.1000/journal.1"
    frozen = tools.preprint_search(_ctx(tmp_path, D("2025-01-01")), "BRAF V600E").outputs
    assert frozen["items"][0]["version"] == "1" and frozen["items"][0]["published_link"] is None
    assert (
        tools.preprint_search(_ctx(tmp_path, D("2023-01-01")), "BRAF V600E").status == "not_found"
    )


def test_extract_passages_uses_permitted_full_text(api: FakeAPI, tmp_path: Path) -> None:
    r = tools.extract_passages(_ctx(tmp_path), "PMID:101", ["V600E"])
    out = r.outputs
    assert out["full_text_used"] and out["licence"] == "cc by"
    fields = [i["quote_at"]["field"] for i in out["items"]]
    assert fields == ["title", "abstract", "abstract", "body"]
    body = out["documents"][0]["body"]
    at = out["items"][-1]["quote_at"]
    assert body[at["start"] : at["end"]] == out["items"][-1]["quote"]
    assert len(r.evidence) == 4 and r.call.freezable == "snapshot"
    none = tools.extract_passages(_ctx(tmp_path), "PMID:101", ["KRAS"]).outputs
    assert none["status"] == "not_found" and "documents" not in none
    check_outputs(none)
    with pytest.raises(Exception, match="not a PMID"):
        tools.extract_passages(_ctx(tmp_path), "nonsense", ["x"])


def test_verify_citation(api: FakeAPI, tmp_path: Path) -> None:
    ctx = _ctx(tmp_path)
    sentence = "We found that the Val600Glu change activates MEK signalling (Fig. 2)."

    def v(identifier: str, quote: str, c: ToolContext = ctx) -> str:
        return str(tools.verify_citation(c, identifier, quote).outputs["verification"])

    assert v("PMID:101", sentence) == "verified"
    assert v("101", sentence.replace("activates", "inhibits")) == "quote_not_found"
    assert v("PMID:101", "In the body, BRAF V600E drives proliferation.") == "verified"  # full text
    assert v("PMID:103", "BRAF V600E causes everything.") == "retracted"
    assert v("PMID:999", sentence) == "id_not_found"
    assert (
        v("DOI:10.64898/2024.01.01.000001", "Second version: BRAF V600E matters a lot.")
        == "verified"
    )
    frozen = _ctx(tmp_path, D("2019-01-01"))
    assert v("PMID:101", sentence, frozen) == "id_not_found"


def test_run_date_is_enforced(api: FakeAPI, tmp_path: Path) -> None:
    with pytest.raises(ToolRefusedError, match="frozen at"):
        tools.pubmed_search(_ctx(tmp_path, D("2025-01-01")), "BRAF", as_of="2026-01-01")


def test_mcp_server_strips_documents(api: FakeAPI, tmp_path: Path) -> None:
    ctx = _ctx(tmp_path)

    async def call() -> tuple[list[str], Any]:
        async with Client(build_server(ctx)) as client:
            names = [t.name for t in (await client.list_tools()).tools]
            res = await client.call_tool("pubmed_search", {"query": '"BRAF V600E"', "max_items": 1})
            return names, res

    names, res = asyncio.run(call())
    assert set(tools.TOOLS) <= set(names)
    out = res.structured_content["outputs"]
    assert "documents" not in out and len(out["items"]) == 1
