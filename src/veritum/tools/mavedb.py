"""MaveDB score sets (public API, api.mavedb.org). Evidence type: measured.

`mavedb_lookup(gene, protein_change)` lists the gene's published score sets
(`GET /api/v1/genes/{symbol}`), reads each set's scores (`GET /score-sets/{urn}/scores`, CSV)
and matches the variant on `hgvs_pro` (three-letter HGVS, e.g. p.Arg175His; bare or with the target
gene as prefix, "KRAS:p.Gly12Asp", since code version 2). For each match it
returns the score, the set's calibrations (`scoreCalibrations`: functional classes with score
ranges, ACMG strength, OddsPath) and which class the score falls in, the assay keywords and
the primary publication. Sets that score only nucleotide HGVS (`hgvs_pro` empty, e.g.
saturation genome editing) cannot be matched by protein change and are listed as not
searchable.

Statuses: found = a score for this protein change; not_found = the gene has searchable score
sets but none scores it; not_covered = the gene has no score set, none is searchable by
protein change, or the change is not a single-residue substitution / nonsense / synonymous.

Time-freeze (evaluation mode, `as_of` set): only score sets whose MaveDB `publishedDate` is on
or before `as_of` are searched; the date used per set is recorded (`score_set_dates`), and sets
without a date are excluded and listed (`score_sets_excluded_no_date`). MaveDB serves current
scores only, so a set revised after publication is served in its current version.

Every HTTP response is cached on disk (`cache/mavedb/`, keyed by URL) and reused; delete the
directory to refresh. Nothing is bulk-downloaded.

Release pin (decided 2026-11-22): the MaveDB release is set in `snapshots.yaml`
(`mavedb.pinned_release`, 2026.3.2) and is part of the tool version, so a call makes no version
request before the cache lookup. A cache miss asks the live API which release it serves
(`/api/version`, not from the disk cache), records it as `mavedb_release_served` and sets
`mavedb_release_mismatch` when it differs from the pin.

Timeout: one call gets CALL_TIMEOUT_S (30 s) for its live requests, then one retry
with a fresh 30 s (responses already received are reused, so the retry resumes); after that it
returns status `timeout`, which carries no evidence, is never cached and is not "no data".
"""

from __future__ import annotations

import datetime as dt
import hashlib
import io
import json
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass, field
from importlib.resources import files
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

from veritum.tools.base import (
    ToolContext,
    ToolError,
    ToolResult,
    call_as_of,
    evidence_draft,
    run_tool,
)
from veritum.tools.timefreeze import as_date
from veritum.tools.variants import THREE_TO_ONE, normalise_protein_change

TOOL = "mavedb_lookup"
CODE_VERSION = "2"  # 2: hgvs_pro written with the target gene as prefix matches
API = "https://api.mavedb.org/api/v1"
ONE_TO_THREE = {one: three for three, one in THREE_TO_ONE.items()}
SUBSTITUTION = re.compile(r"^([A-Z*])(\d+)([A-Z*=])$")
PAGE = 100


class NotFoundHTTP(ToolError):
    pass


class MaveDBTimeout(ToolError):
    """MaveDB did not answer within the call's time limit."""


Fetch = Callable[..., bytes]  # fetch(url, timeout=seconds) -> body; NotFoundHTTP on 404
CALL_TIMEOUT_S = 30.0
CALL_ATTEMPTS = 2


RETRY_STATUS = (429, 500, 502, 503, 504)


def retry_delay(attempt: int, retry_after: str | None, cap: float = 60.0) -> float:
    """Seconds to wait before retry `attempt` (0-based): the server's Retry-After if it gives
    a number of seconds, else 2, 4, 8, ... capped at `cap`."""
    if retry_after is not None and retry_after.strip().isdigit():
        return min(float(retry_after), cap)
    return min(2.0 * float(1 << attempt), cap)


def _is_timeout(exc: BaseException) -> bool:
    if isinstance(exc, TimeoutError):
        return True
    return isinstance(exc, urllib.error.URLError) and isinstance(exc.reason, TimeoutError)


def http_get(
    url: str,
    attempts: int = 6,
    sleep: Callable[[float], None] = time.sleep,
    timeout: float = CALL_TIMEOUT_S,
    clock: Callable[[], float] = time.monotonic,
) -> bytes:
    """GET with retries on rate limiting (429) and server errors; 404 -> NotFoundHTTP.
    `timeout` bounds the whole request, retries and waits included (-> MaveDBTimeout)."""
    request = urllib.request.Request(url, headers={"User-Agent": "veritum (research)"})
    end = clock() + timeout
    for attempt in range(attempts):
        remaining = end - clock()
        if remaining <= 0:
            raise MaveDBTimeout(f"MaveDB request timed out for {url}")
        try:
            with urllib.request.urlopen(request, timeout=remaining) as response:
                body: bytes = response.read()
                return body
        except urllib.error.HTTPError as exc:
            if exc.code == 404:
                raise NotFoundHTTP(f"404 for {url}") from exc
            if exc.code not in RETRY_STATUS or attempt == attempts - 1:
                raise ToolError(f"MaveDB request failed ({exc.code}) for {url}") from exc
            wait = retry_delay(attempt, exc.headers.get("Retry-After") if exc.headers else None)
            if clock() + wait >= end:
                raise MaveDBTimeout(f"MaveDB request timed out for {url}") from exc
            sleep(wait)
        except (TimeoutError, urllib.error.URLError) as exc:
            if _is_timeout(exc):
                raise MaveDBTimeout(f"MaveDB request timed out for {url}") from exc
            raise
    raise ToolError(f"MaveDB request failed for {url}")  # pragma: no cover


@dataclass
class MaveDBClient:
    """GET with an on-disk response cache (`cache_dir`; None = memory only) and a minimum
    interval between live requests. 404s are cached too. With `deadline` set (a `clock` time),
    live requests get only the time left and raise MaveDBTimeout once it is spent."""

    cache_dir: Path | None
    fetch: Fetch = http_get
    min_interval: float = 0.5
    clock: Callable[[], float] = time.monotonic
    deadline: float | None = None
    _memory: dict[str, bytes | None] = field(default_factory=dict)
    _last: float = 0.0

    def remaining(self) -> float:
        return CALL_TIMEOUT_S if self.deadline is None else self.deadline - self.clock()

    def _path(self, url: str) -> Path | None:
        if self.cache_dir is None:
            return None
        return self.cache_dir / f"{hashlib.sha256(url.encode()).hexdigest()}.json"

    def get(self, path: str, **params: Any) -> bytes:
        url = f"{API}{path}" + (f"?{urllib.parse.urlencode(params)}" if params else "")
        if url not in self._memory:
            self._memory[url] = self._cached_or_fetch(url)
        body = self._memory[url]
        if body is None:
            raise NotFoundHTTP(f"404 for {url}")
        return body

    def _cached_or_fetch(self, url: str) -> bytes | None:
        cached = self._path(url)
        if cached is not None and cached.is_file():
            record = json.loads(cached.read_text(encoding="utf-8"))
            body = record["body"]
            return None if body is None else str(body).encode("utf-8")
        wait = self._last + self.min_interval - time.monotonic()
        if wait > 0:
            time.sleep(wait)
        self._last = time.monotonic()
        remaining = self.remaining()
        if remaining <= 0:
            raise MaveDBTimeout(f"MaveDB call ran out of time before {url}")
        try:
            body_bytes: bytes | None = self.fetch(url, timeout=remaining)
        except NotFoundHTTP:
            body_bytes = None
        if cached is not None:
            cached.parent.mkdir(parents=True, exist_ok=True)
            record = {
                "url": url,
                "retrieved_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "body": None if body_bytes is None else body_bytes.decode("utf-8"),
            }
            cached.write_text(json.dumps(record), encoding="utf-8")
        return body_bytes

    def json(self, path: str, **params: Any) -> Any:
        return json.loads(self.get(path, **params))


_CLIENTS: dict[Path | None, MaveDBClient] = {}


def client_for(ctx: ToolContext) -> MaveDBClient:
    directory = None if ctx.cache_path is None else ctx.cache_path.parent / "mavedb"
    if directory not in _CLIENTS:
        _CLIENTS[directory] = MaveDBClient(directory)
    return _CLIENTS[directory]


def hgvs_pro(protein_change: str | None) -> str | None:
    """`R175H` / `p.Arg175His` -> `p.Arg175His`; `R175*` -> `p.Arg175Ter`; `R175=` ->
    `p.Arg175=`. Other changes (indels, frameshifts) -> None."""
    norm = normalise_protein_change(protein_change)
    match = SUBSTITUTION.match(norm or "")
    if match is None:
        return None
    ref, pos, alt = match.groups()
    if ref not in ONE_TO_THREE or (alt != "=" and alt not in ONE_TO_THREE):
        return None
    alt3 = "=" if alt == "=" else ONE_TO_THREE[alt]
    return f"p.{ONE_TO_THREE[ref]}{pos}{alt3}"


def pro_matches(value: str, gene: str, query: str) -> bool:
    """A score table's `hgvs_pro` names the query: bare ("p.Gly12Asp") or with the target gene
    as prefix ("KRAS:p.Gly12Asp", as multi-target score sets write it). Another prefix
    names another target and does not match."""
    prefix, sep, change = value.strip().rpartition(":")
    return change == query and (not sep or prefix == gene)


def gene_score_sets(client: MaveDBClient, gene: str) -> list[dict[str, Any]]:
    """Published score sets whose target is this HGNC gene."""
    sets: list[dict[str, Any]] = []
    offset = 0
    while True:
        try:
            page = client.json(f"/genes/{urllib.parse.quote(gene)}", limit=PAGE, offset=offset)
        except NotFoundHTTP:
            return []
        sets.extend(page.get("scoreSets") or [])
        offset += PAGE
        if offset >= int(page.get("total") or 0):
            break
    keep = [
        s
        for s in sets
        if any(gene in (t.get("mappedHgncName"), t.get("name")) for t in s.get("targetGenes") or [])
    ]
    return sorted(keep, key=lambda s: str(s["urn"]))


def scores(client: MaveDBClient, urn: str) -> pd.DataFrame:
    body = client.get(f"/score-sets/{urllib.parse.quote(urn, safe='')}/scores")
    return pd.read_csv(io.BytesIO(body), dtype=str, keep_default_na=False)


def _number(text: Any) -> float | None:
    try:
        value = float(text)
    except (TypeError, ValueError):
        return None
    return None if value != value else value  # NaN


def _in_range(score: float, cls: dict[str, Any]) -> bool:
    bounds = cls.get("range")
    if not bounds:
        return False
    lo, hi = bounds[0], bounds[1]
    if lo is not None and (score < lo or (score == lo and not cls.get("inclusiveLowerBound"))):
        return False
    return not (
        hi is not None and (score > hi or (score == hi and not cls.get("inclusiveUpperBound")))
    )


def calibrations(detail: dict[str, Any], score: float | None) -> list[dict[str, Any]]:
    """The set's calibrations, each with the functional class this score falls in."""
    out = []
    for cal in detail.get("scoreCalibrations") or []:
        classes = []
        for cls in cal.get("functionalClassifications") or []:
            acmg = cls.get("acmgClassification") or {}
            classes.append(
                {
                    "label": cls.get("label"),
                    "functional_classification": cls.get("functionalClassification"),
                    "range": cls.get("range"),
                    "inclusive_lower": cls.get("inclusiveLowerBound"),
                    "inclusive_upper": cls.get("inclusiveUpperBound"),
                    "acmg_criterion": acmg.get("criterion"),
                    "acmg_strength": acmg.get("evidenceStrength"),
                    "oddspaths_ratio": cls.get("oddspathsRatio"),
                }
            )
        hit = next(
            (
                c
                for c, raw in zip(classes, cal.get("functionalClassifications") or [], strict=True)
                if score is not None and _in_range(score, raw)
            ),
            None,
        )
        out.append(
            {
                "title": cal.get("title"),
                "investigator_provided": cal.get("investigatorProvided"),
                "primary": cal.get("primary"),
                "research_use_only": cal.get("researchUseOnly"),
                "baseline_score": cal.get("baselineScore"),
                "classes": classes,
                "variant_class": None if hit is None else hit["label"],
                "variant_functional_classification": (
                    None if hit is None else hit["functional_classification"]
                ),
            }
        )
    return out


def _publication(detail: dict[str, Any]) -> dict[str, Any] | None:
    pubs = detail.get("primaryPublicationIdentifiers") or []
    if not pubs:
        return None
    p = pubs[0]
    return {
        "identifier": p.get("identifier"),
        "db": p.get("dbName"),
        "title": p.get("title"),
        "doi": p.get("doi"),
        "year": p.get("publicationYear"),
        "journal": p.get("publicationJournal"),
        "url": p.get("url"),
    }


def _assay(detail: dict[str, Any]) -> dict[str, str]:
    experiment = detail.get("experiment") or {}
    found: dict[str, str] = {}
    for item in experiment.get("keywords") or []:
        keyword = item.get("keyword") or {}
        if keyword.get("key") and keyword.get("label"):
            found[str(keyword["key"])] = str(keyword["label"])
    return found


def sets_as_of(
    sets: list[dict[str, Any]], as_of: dt.date
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Score sets published on or before `as_of`, and the record of what was kept or dropped:
    the publication date used per kept set, sets without a date, sets published later."""
    kept, dates, no_date, later = [], {}, [], []
    for s in sets:
        urn = str(s["urn"])
        published = s.get("publishedDate")
        if not published:
            no_date.append(urn)
            continue
        day = as_date(str(published)[:10])
        if day > as_of:
            later.append(urn)
            continue
        dates[urn] = day.isoformat()
        kept.append(s)
    record = {
        "as_of": as_of.isoformat(),
        "score_set_dates": dates,
        "score_sets_excluded_no_date": no_date,
        "score_sets_after_as_of": later,
    }
    return kept, record


def lookup(
    client: MaveDBClient, gene: str, protein_change: str | None, as_of: dt.date | None = None
) -> dict[str, Any]:
    """Outputs for one gene + protein change (the computation behind `mavedb_lookup`); with
    `as_of`, only score sets published on or before it."""
    query = hgvs_pro(protein_change)
    base: dict[str, Any] = {"gene": gene, "protein_change": protein_change, "hgvs_pro": query}
    if query is None:
        return {
            **base,
            "status": "not_covered",
            "reason": "only single-residue substitutions, nonsense and synonymous changes are "
            "matched against MaveDB hgvs_pro",
            "evidence": [],
        }
    sets = gene_score_sets(client, gene)
    freeze: dict[str, Any] = {}
    if as_of is not None:
        sets, freeze = sets_as_of(sets, as_of)
        base = {**base, "time_freeze": freeze}
    if not sets:
        when = "" if as_of is None else f" on or before {as_of.isoformat()}"
        return {
            **base,
            "status": "not_covered",
            "reason": f"MaveDB has no published score set for this gene{when}",
            "evidence": [],
        }
    searched, not_searchable, matches = [], [], []
    for s in sets:
        urn = str(s["urn"])
        table = scores(client, urn)
        pro = table["hgvs_pro"] if "hgvs_pro" in table.columns else pd.Series(dtype=str)
        if pro.isin(["", "NA"]).all():
            not_searchable.append(urn)
            continue
        searched.append(urn)
        rows = table[pro.map(lambda v: pro_matches(str(v), gene, query))]
        if rows.empty:
            continue
        detail = client.json(f"/score-sets/{urllib.parse.quote(urn, safe='')}")
        for r in rows.itertuples():
            score = _number(getattr(r, "score", None))
            matches.append(
                {
                    "urn": urn,
                    "title": detail.get("title") or s.get("title"),
                    "accession": str(r.accession),
                    "hgvs_pro": query,
                    "hgvs_nt": None if r.hgvs_nt in ("", "NA") else str(r.hgvs_nt),
                    "score": score,
                    "num_variants": detail.get("numVariants"),
                    "published_date": detail.get("publishedDate"),
                    "assay": _assay(detail),
                    "calibrations": calibrations(detail, score),
                    "publication": _publication(detail),
                    "license": (detail.get("license") or {}).get("shortName"),
                }
            )
    scored = [m for m in matches if m["score"] is not None]
    common = {
        "score_sets_searched": searched,
        "score_sets_not_searchable": not_searchable,
    }
    if not searched:
        return {
            **base,
            **common,
            "status": "not_covered",
            "reason": "the gene's score sets give nucleotide HGVS only; they cannot be matched "
            "by protein change",
            "evidence": [],
        }
    if not scored:
        return {
            **base,
            **common,
            "status": "not_found",
            "reason": "no searchable score set has a score for this protein change",
            "matched_without_score": [m["accession"] for m in matches],
            "evidence": [],
        }
    return {
        **base,
        **common,
        "status": "found",
        "matches": scored,
        "matched_without_score": [m["accession"] for m in matches if m["score"] is None],
        "evidence": [_evidence(m, gene) for m in scored],
    }


def _evidence(match: dict[str, Any], gene: str) -> dict[str, Any]:
    classes = [
        f"{c['title']}: {c['variant_class']}"
        + (" (research use only)" if c["research_use_only"] else "")
        for c in match["calibrations"]
        if c["variant_class"]
    ]
    pub = match["publication"]
    cite = f"; {pub['db']} {pub['identifier']}" if pub else ""
    return evidence_draft(
        "MaveDB",
        match["accession"],
        "measured",
        f"MaveDB {match['urn']} ({match['title']}): {gene} {match['hgvs_pro']} score "
        f"{match['score']:.4g}" + (f"; {'; '.join(classes)}" if classes else "") + cite,
        value=match["score"],
        unit=f"score in MaveDB score set {match['urn']}",
    )


def pinned_release() -> str:
    """The MaveDB release pinned in snapshots.yaml (`mavedb.pinned_release`)."""
    text = (files("veritum.tools") / "snapshots.yaml").read_text(encoding="utf-8")
    release = (yaml.safe_load(text).get("mavedb") or {}).get("pinned_release")
    if not release:
        raise ToolError("snapshots.yaml has no mavedb.pinned_release")
    return str(release)


def live_release(client: MaveDBClient) -> str:
    """The release the live API serves now (`/api/version`, bypassing the disk cache)."""
    try:
        body = client.fetch(f"{API}/api/version", timeout=CALL_TIMEOUT_S)
        return str(json.loads(body).get("version", "unknown"))
    except (ToolError, NotFoundHTTP, MaveDBTimeout, ValueError, OSError):
        return "unknown"


def with_release(outputs: dict[str, Any], served: str, pinned: str) -> dict[str, Any]:
    """Record the served release on a freshly computed result; flag a mismatch with the pin."""
    outputs["mavedb_release_pinned"] = pinned
    outputs["mavedb_release_served"] = served
    outputs["mavedb_release_mismatch"] = served != pinned
    return outputs


def lookup_within(
    client: MaveDBClient,
    gene: str,
    protein_change: str | None,
    as_of: dt.date | None = None,
    timeout_s: float = CALL_TIMEOUT_S,
    attempts: int = CALL_ATTEMPTS,
) -> dict[str, Any]:
    """`lookup` with `timeout_s` per attempt; status `timeout` after `attempts` attempts.
    Responses received before a timeout stay cached, so a retry resumes where it stopped."""
    for _ in range(attempts):
        client.deadline = client.clock() + timeout_s
        try:
            return lookup(client, gene, protein_change, as_of)
        except MaveDBTimeout:
            continue
        finally:
            client.deadline = None
    return {
        "gene": gene,
        "protein_change": protein_change,
        "hgvs_pro": hgvs_pro(protein_change),
        "status": "timeout",
        "reason": f"MaveDB did not answer within {timeout_s:g} s ({attempts} attempts); the "
        "source was not read, so this says nothing about the variant",
        "timeout_s": timeout_s,
        "attempts": attempts,
        "evidence": [],
    }


def mavedb_lookup(
    ctx: ToolContext,
    gene: str,
    protein_change: str | None,
    as_of: dt.date | str | None = None,
) -> ToolResult:
    """MaveDB scores (measured) for a protein change in a gene; in evaluation mode (or with
    `as_of`) only score sets published on or before that date."""
    when = call_as_of(ctx, as_of)
    client = client_for(ctx)
    pinned = pinned_release()
    version = f"{TOOL}/{CODE_VERSION}+mavedb-api:{pinned}"
    inputs: dict[str, Any] = {"gene": gene, "protein_change": protein_change}
    if when is not None:  # absent otherwise, so earlier cache entries stay valid
        inputs["as_of"] = when.isoformat()
    return run_tool(
        ctx,
        TOOL,
        version,
        inputs,
        lambda: with_release(
            lookup_within(client, gene, protein_change, when), live_release(client), pinned
        ),
        # MaveDB has no snapshots: it serves the current API, filtered to `as_of` when set.
        snapshot_date=when or dt.datetime.now(dt.UTC).date(),
    )
