"""MaveDB score-set licenses.

Every MaveDB score set carries its own license. VERITUM records the license of each score set it
has read, shows every set with attribution (license and the set's primary publication), and
deposits only CC0 and CC BY sets (`DEPOSITABLE`).

The record is built from the MaveDB responses VERITUM already has (`cache/mavedb/`, one JSON
file per URL with the response body): the gene listings (`/api/v1/genes/{symbol}`) give each
published score set's URN, title, license and primary publication. No request is made.
`veritum data mavedb-licenses` writes the table (docs/mavedb-licenses.md).

`deposit_body` makes the copy of a MaveDB response that goes into the data deposit: publication
abstracts are removed (they belong to the articles' publishers or authors), and
in a gene listing a set whose license is not depositable keeps only the fields the MaveDB tool
reads (URN, title, published date, target genes) and its license.
"""

from __future__ import annotations

import json
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

# CC0 and CC BY (any version, no NC / SA / ND terms).
DEPOSITABLE_PREFIXES = ("CC0", "CC BY ")
# Fields of a gene listing's score set that `tools.mavedb` reads (gene_score_sets, sets_as_of).
TOOL_FIELDS = ("urn", "title", "publishedDate", "targetGenes", "license")


@dataclass(frozen=True)
class ScoreSetLicense:
    urn: str
    title: str
    license: str
    license_url: str
    publication: str  # primary publication, "db identifier" (e.g. "PubMed 29785012"), or ""

    @property
    def depositable(self) -> bool:
        return is_depositable(self.license)


def is_depositable(short_name: str | None) -> bool:
    """CC0 or CC BY without NC, SA or ND terms."""
    name = (short_name or "").strip()
    if name == "CC0" or name.startswith("CC0 "):
        return True
    if not name.startswith("CC BY "):
        return False
    terms = name.removeprefix("CC BY ").split()
    return not any(t.startswith(("NC", "SA", "ND", "-")) for t in terms)


def _publication(score_set: dict[str, Any]) -> str:
    pubs = score_set.get("primaryPublicationIdentifiers") or []
    if not pubs:
        return ""
    p = pubs[0]
    return f"{p.get('dbName') or ''} {p.get('identifier') or ''}".strip()


def _gene_listings(cache_dir: Path) -> Iterable[dict[str, Any]]:
    for path in sorted(cache_dir.glob("*.json")):
        record = json.loads(path.read_text(encoding="utf-8"))
        url, body = str(record.get("url", "")), record.get("body")
        if "/api/v1/genes/" in url and body:
            yield json.loads(body)


def score_set_licenses(cache_dir: Path) -> list[ScoreSetLicense]:
    """One row per score set in the cached gene listings, sorted by URN."""
    found: dict[str, ScoreSetLicense] = {}
    for listing in _gene_listings(cache_dir):
        for s in listing.get("scoreSets") or []:
            lic = s.get("license") or {}
            found[str(s["urn"])] = ScoreSetLicense(
                urn=str(s["urn"]),
                title=str(s.get("title") or ""),
                license=str(lic.get("shortName") or "not stated"),
                license_url=str(lic.get("link") or ""),
                publication=_publication(s),
            )
    return [found[k] for k in sorted(found)]


def markdown(rows: list[ScoreSetLicense], generated_on: str) -> str:
    counts: dict[str, int] = {}
    for r in rows:
        counts[r.license] = counts.get(r.license, 0) + 1
    tally = ", ".join(f"{k} {v}" for k, v in sorted(counts.items(), key=lambda kv: -kv[1]))
    out = [
        "# MaveDB score-set licenses",
        "",
        f"Every MaveDB score set VERITUM has read (cached gene listings, `cache/mavedb/`; "
        f"{len(rows)} sets: {tally}). Written by `veritum data mavedb-licenses` on "
        f"{generated_on}. Every set is shown with its "
        "license and primary publication, and only CC0 and CC BY sets go into the data deposit "
        "(docs/deposit.md). Cite a set by its URN and its publication.",
        "",
        "| Score set | Title | License | Primary publication | In the deposit |",
        "| --- | --- | --- | --- | --- |",
    ]
    for r in rows:
        title = r.title.replace("|", "/")
        lic = f"[{r.license}]({r.license_url})" if r.license_url else r.license
        out.append(
            f"| [{r.urn}](https://www.mavedb.org/score-sets/{r.urn}) | {title} | {lic} | "
            f"{r.publication or 'none listed'} | {'yes' if r.depositable else 'no'} |"
        )
    return "\n".join(out) + "\n"


def without_abstracts(value: Any) -> Any:
    """`value` with every "abstract" key removed, at any depth (MaveDB embeds the abstracts of
    the publications it lists; the MaveDB tool never reads them)."""
    if isinstance(value, dict):
        return {k: without_abstracts(v) for k, v in value.items() if k != "abstract"}
    if isinstance(value, list):
        return [without_abstracts(v) for v in value]
    return value


def deposit_body(response: dict[str, Any]) -> dict[str, Any]:
    """A MaveDB JSON response as deposited: no publication abstracts; in a gene listing, the
    sets that may not be deposited are reduced to the fields the tool reads."""
    out: dict[str, Any] = without_abstracts(response)
    if "scoreSets" in out:
        out["scoreSets"] = [
            s
            if is_depositable((s.get("license") or {}).get("shortName"))
            else {k: s[k] for k in TOOL_FIELDS if k in s}
            for s in out["scoreSets"] or []
        ]
    return out
