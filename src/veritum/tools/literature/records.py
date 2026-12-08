"""Literature records from PubMed, Europe PMC, bioRxiv/medRxiv and LitVar2 (parsing only).

A `Record` is one article or preprint with its date (and how the date was chosen), type flags
(review, case report, retracted, retraction notice, erratum, expression of concern), license
and text fields. Patterns follow Google DeepMind's science-skills `pubmed_database`,
`literature_search_europepmc` and `literature_search_biorxiv` (read, not vendored).
"""

from __future__ import annotations

import datetime as dt
import html
import json
import re
import xml.etree.ElementTree as ET
from collections.abc import Iterable, Sequence
from dataclasses import asdict, dataclass, field
from typing import Any

from veritum.tools.literature.dates import parse_day, pubmed_date
from veritum.tools.literature.http import LiteratureClient, NotFoundHTTP

PUBMED = "PubMed"
EUROPEPMC = "Europe PMC"
PREPRINT_SERVERS = {"biorxiv": "bioRxiv", "medrxiv": "medRxiv"}

# Licenses whose full text may be text-mined here (Europe PMC `license` values, lower case).
# CC BY-ND variants are left out (no adaptations); anything else (none, "other") never.
TEXT_MINING_LICENCES = ("cc0", "cc by", "cc by-sa", "cc by-nc", "cc by-nc-sa")

FLAG_TYPES = {
    "review": ("Review", "Systematic Review", "Meta-Analysis", "review-article"),
    "case_report": ("Case Reports", "case-report"),
    "retracted": ("Retracted Publication",),
    "retraction_notice": ("Retraction of Publication", "retraction"),
    "erratum": ("Published Erratum", "correction"),
    "expression_of_concern": ("Expression of Concern",),
}
TYPE_ORDER = (
    "retracted",
    "retraction_notice",
    "erratum",
    "expression_of_concern",
    "review",
    "case_report",
)


def flags_for(pub_types: Iterable[str], retracted: bool = False) -> list[str]:
    types = set(pub_types)
    flags = [f for f, names in FLAG_TYPES.items() if types & set(names)]
    if retracted and "retracted" not in flags:
        flags.insert(0, "retracted")
    return sorted(flags, key=TYPE_ORDER.index)


@dataclass
class Record:
    id: str  # PMID:123 | PMC123 | DOI:10.x/y
    source: str  # PubMed | Europe PMC | bioRxiv | medRxiv
    title: str
    abstract: str | None
    date: str | None  # ISO date used for the time-freeze
    date_basis: str | None
    link: str
    pub_types: list[str] = field(default_factory=list)
    flags: list[str] = field(default_factory=list)
    journal: str | None = None
    pmid: str | None = None
    pmcid: str | None = None
    doi: str | None = None
    licence: str | None = None
    extra: dict[str, Any] = field(default_factory=dict)

    @property
    def day(self) -> dt.date | None:
        return None if self.date is None else dt.date.fromisoformat(self.date)

    @property
    def kind(self) -> str:
        if self.flags:
            return self.flags[0]
        return "preprint" if self.source in PREPRINT_SERVERS.values() else "article"

    def fields(self) -> list[tuple[str, str]]:
        out = [("title", self.title)]
        if self.abstract:
            out.append(("abstract", self.abstract))
        return out

    def to_json(self) -> dict[str, Any]:
        return asdict(self)


# --------------------------------------------------------------------------- PubMed


def _text(elem: ET.Element | None) -> str:
    return "" if elem is None else "".join(elem.itertext()).strip()


def _xml_date(elem: ET.Element | None) -> str | None:
    if elem is None:
        return None
    medline = elem.findtext("MedlineDate")
    if medline:
        return medline
    parts = [elem.findtext(t) or "" for t in ("Year", "Month", "Day")]
    return " ".join(p for p in parts if p) or None


def parse_pubmed_xml(xml: bytes) -> list[Record]:
    """Records from an efetch PubmedArticleSet (title, abstract, dates, types, retraction)."""
    root = ET.fromstring(xml)
    out = []
    for art in root.iter("PubmedArticle"):
        pmid = art.findtext(".//MedlineCitation/PMID") or ""
        article = art.find(".//MedlineCitation/Article")
        if not pmid or article is None:
            continue
        parts = []
        for at in article.findall("./Abstract/AbstractText"):
            label = at.get("Label")
            text = _text(at)
            parts.append(f"{label}: {text}" if label else text)
        electronic = _xml_date(article.find("./ArticleDate[@DateType='Electronic']"))
        printed = _xml_date(article.find("./Journal/JournalIssue/PubDate"))
        entrez = _xml_date(art.find(".//PubmedData/History/PubMedPubDate[@PubStatus='entrez']"))
        day, basis = pubmed_date(electronic, printed, entrez)
        types = [_text(t) for t in article.findall("./PublicationTypeList/PublicationType")]
        retracted = any(c.get("RefType") == "RetractionIn" for c in art.iter("CommentsCorrections"))
        # the article's own IDs only (reference lists carry ArticleIds too)
        ids = {
            a.get("IdType"): (a.text or "")
            for a in art.findall("./PubmedData/ArticleIdList/ArticleId")
        }
        out.append(
            Record(
                id=f"PMID:{pmid}",
                source=PUBMED,
                title=_text(article.find("./ArticleTitle")),
                abstract="\n".join(parts) or None,
                date=None if day is None else day.isoformat(),
                date_basis=basis,
                link=f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/",
                pub_types=types,
                flags=flags_for(types, retracted),
                journal=article.findtext("./Journal/Title"),
                pmid=pmid,
                pmcid=ids.get("pmc") or None,
                doi=ids.get("doi") or None,
                extra={"electronic": electronic, "print": printed, "entrez": entrez},
            )
        )
    return out


def pubmed_dates(summary: dict[str, Any]) -> tuple[dt.date | None, str | None, list[str]]:
    """(date, basis, publication types) of one esummary record."""
    entrez = next(
        (h.get("date") for h in summary.get("history") or [] if h.get("pubstatus") == "entrez"),
        None,
    )
    day, basis = pubmed_date(summary.get("epubdate"), summary.get("pubdate"), entrez)
    return day, basis, list(summary.get("pubtype") or [])


def esearch(
    client: LiteratureClient, query: str, max_results: int, as_of: dt.date | None
) -> tuple[int, list[str]]:
    """(hit count, PMIDs) by PubMed relevance; with `as_of`, publication date (pdat) up to it
    (a superset of our rule's records is then re-checked locally)."""
    params: dict[str, Any] = {
        "db": "pubmed",
        "term": query,
        "retmax": max_results,
        "sort": "relevance",
        "retmode": "json",
    }
    if as_of is not None:
        params |= {
            "datetype": "pdat",
            "mindate": "1800/01/01",
            "maxdate": as_of.strftime("%Y/%m/%d"),
        }
    data = client.json("ncbi", "/esearch.fcgi", params=params)["esearchresult"]
    return int(data.get("count") or 0), [str(p) for p in data.get("idlist") or []]


def efetch(client: LiteratureClient, pmids: Sequence[str]) -> dict[str, Record]:
    out: dict[str, Record] = {}
    for i in range(0, len(pmids), 200):
        batch = list(pmids[i : i + 200])
        xml = client.get(
            "ncbi",
            "/efetch.fcgi",
            post={"db": "pubmed", "id": ",".join(batch), "rettype": "abstract", "retmode": "xml"},
        )
        for rec in parse_pubmed_xml(xml):
            out[rec.pmid or ""] = rec
    return out


def esummary(client: LiteratureClient, pmids: Sequence[str]) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for i in range(0, len(pmids), 500):
        batch = list(pmids[i : i + 500])
        data = client.json(
            "ncbi",
            "/esummary.fcgi",
            post={"db": "pubmed", "id": ",".join(batch), "retmode": "json"},
        )
        result = data.get("result") or {}
        for uid in result.get("uids") or []:
            if "error" not in result[uid]:
                out[str(uid)] = result[uid]
    return out


# --------------------------------------------------------------------------- Europe PMC


def strip_markup(text: str | None) -> str:
    """Europe PMC titles/abstracts carry (sometimes escaped) inline HTML: unescape, drop tags."""
    plain = re.sub(r"<[^>]+>", "", html.unescape(text or ""))
    return re.sub(r"[ \t]+", " ", plain).strip()


def europepmc_record(r: dict[str, Any]) -> Record:
    src, rid = r.get("source"), str(r.get("id"))
    pmid, pmcid, doi = r.get("pmid"), r.get("pmcid"), r.get("doi")
    if src == "MED" and pmid:
        rec_id = f"PMID:{pmid}"
    elif pmcid:
        rec_id = pmcid
    elif doi:
        rec_id = f"DOI:{doi}"
    else:
        rec_id = f"{src}:{rid}"
    types = list((r.get("pubTypeList") or {}).get("pubType") or [])
    day = parse_day(r.get("firstPublicationDate"))
    publisher = (r.get("bookOrReportDetails") or {}).get("publisher")
    return Record(
        id=rec_id,
        source=EUROPEPMC,
        title=strip_markup(r.get("title")),
        abstract=strip_markup(r.get("abstractText")) or None,
        date=None if day is None else day.isoformat(),
        date_basis="first_publication" if day else None,
        link=f"https://europepmc.org/article/{src}/{rid}",
        pub_types=types,
        flags=flags_for(types),
        journal=(r.get("journalInfo") or {}).get("journal", {}).get("title") or publisher,
        pmid=pmid,
        pmcid=pmcid,
        doi=doi,
        licence=(r.get("license") or None),
        extra={
            "europepmc_source": src,
            "europepmc_id": rid,
            "is_open_access": r.get("isOpenAccess") == "Y",
            "in_epmc": r.get("inEPMC") == "Y",
            "publisher": publisher,
        },
    )


def europepmc_query(query: str, as_of: dt.date | None) -> str:
    if as_of is None:
        return query
    return f"({query}) AND FIRST_PDATE:[1800-01-01 TO {as_of.isoformat()}]"


def europepmc_search_raw(
    client: LiteratureClient, query: str, page_size: int
) -> tuple[int, list[dict[str, Any]]]:
    data = client.json(
        "europepmc",
        "/search",
        params={"query": query, "format": "json", "resultType": "core", "pageSize": page_size},
    )
    return int(data.get("hitCount") or 0), list((data.get("resultList") or {}).get("result") or [])


def text_mining_allowed(licence: str | None) -> bool:
    return (licence or "").strip().lower() in TEXT_MINING_LICENCES


def jats_sections(xml: bytes) -> dict[str, str]:
    """Title, abstract and body text of a JATS article (paragraphs separated by blank lines)."""
    root = ET.fromstring(xml)
    title = next((_text(t) for t in root.iter("article-title")), "")
    abstract = "\n\n".join(_text(a) for a in root.iter("abstract") if _text(a))
    body_parts: list[str] = []
    for body in root.iter("body"):
        body_parts += [_text(p) for p in body.iter("p") if _text(p)]
        break
    licence = next((_text(lic) for lic in root.iter("license")), "")
    return {
        "title": title,
        "abstract": abstract,
        "body": "\n\n".join(body_parts),
        "licence_text": licence,
    }


# --------------------------------------------------------------------------- bioRxiv / medRxiv


def preprint_versions(client: LiteratureClient, server: str, doi: str) -> list[dict[str, Any]]:
    try:
        data = client.json("biorxiv", f"/details/{server}/{doi}")
    except NotFoundHTTP:
        return []
    versions = [v for v in data.get("collection") or [] if v.get("doi") == doi]
    return sorted(versions, key=lambda v: int(v.get("version") or 0))


def preprint_record(server: str, versions: list[dict[str, Any]], as_of: dt.date | None) -> Record:
    """Posting date = version 1; text from the latest version posted on or before `as_of`
    (the latest overall outside evaluation mode). The later published version's DOI is given
    outside evaluation mode only (its date is unknown here)."""
    first = versions[0]
    usable = [
        v for v in versions if as_of is None or (parse_day(v.get("date")) or dt.date.max) <= as_of
    ]
    chosen = usable[-1] if usable else first
    posted = parse_day(first.get("date"))
    published = chosen.get("published") if as_of is None else None
    doi = str(first["doi"])
    return Record(
        id=f"DOI:{doi}",
        source=PREPRINT_SERVERS[server],
        title=chosen.get("title") or "",
        abstract=chosen.get("abstract") or None,
        date=None if posted is None else posted.isoformat(),
        date_basis="posted (version 1)" if posted else None,
        link=f"https://doi.org/{doi}",
        pub_types=["Preprint"],
        flags=[],
        journal=PREPRINT_SERVERS[server],
        doi=doi,
        licence=chosen.get("license"),
        extra={
            "version": chosen.get("version"),
            "version_date": chosen.get("date"),
            "n_versions": len(versions),
            "published_doi": None if published in (None, "NA") else published,
            "published_link": None if published in (None, "NA") else f"https://doi.org/{published}",
        },
    )


# --------------------------------------------------------------------------- LitVar2


def litvar_candidates(client: LiteratureClient, gene: str, change: str) -> list[dict[str, Any]]:
    """LitVar2 variant concepts whose gene and HGVS protein name match exactly."""
    hits = client.json("litvar", "/variant/autocomplete/", params={"query": f"{gene} {change}"})
    want = {f"p.{change}", change}
    return [
        h
        for h in hits or []
        if gene in (h.get("gene") or []) and (h.get("hgvs") in want or h.get("name") in want)
    ]


RESIDUE = re.compile(r"^(?:p\.)?([A-Z])(\d+)")


def residue(change: str | None) -> tuple[str, int] | None:
    """(reference amino acid, position) of a protein change: `G12V` / `p.G12D` -> ('G', 12)."""
    m = RESIDUE.match(change or "")
    return (m.group(1), int(m.group(2))) if m else None


def litvar_residue_candidates(
    client: LiteratureClient, gene: str, change: str
) -> list[dict[str, Any]]:
    """LitVar2 concepts of the same gene at the same residue as `change`.

    LitVar2 merges all alleles at one multi-allelic rsID into one concept named after the most
    common change (KRAS G12V's only concept is rs121913529, named p.G12D), so a change without
    an exact concept is looked for among the concepts at its residue; their PMIDs must then be
    filtered to those that mention the exact change (`tools.litvar`)."""
    want = residue(change)
    if want is None:
        return []
    hits = client.json("litvar", "/variant/autocomplete/", params={"query": f"{gene} {change}"})
    return [
        h
        for h in hits or []
        if gene in (h.get("gene") or [])
        and want in {residue(h.get("hgvs")), residue(h.get("name"))}
    ]


def litvar_pmids(client: LiteratureClient, litvar_id: str) -> list[str]:
    path = "/variant/get/" + litvar_id.replace("@", "%40").replace("#", "%23") + "/publications"
    try:
        body = client.get("litvar", path)
    except NotFoundHTTP:
        return []
    return [str(p) for p in json.loads(body).get("pmids") or []]
