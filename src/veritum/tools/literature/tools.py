"""Literature tools: LitVar2, PubMed, Europe PMC, bioRxiv/medRxiv, passages and the
citation verifier. All run through `run_tool` (ToolCall log, cache, statuses, time-freeze).

Compact outputs: `items` holds at most `max_items` entries {id, date, type, quote, quote_at,
link, flags}; `quote` is one sentence copied verbatim from the record (the first sentence
mentioning the most query terms, else the title) and `quote_at` its field and character
offsets. Full records (abstracts, permitted full text) are in `documents`: kept in the cache and
the run log, and stripped by the MCP server, so agents get pointers, not whole documents.

Time-freeze (freezable = snapshot): with a run-level or per-call `as_of`, only records dated on
or before it are used (dates per tools/literature/dates.py); `time_freeze` in the outputs gives
the date used per returned record and how many were excluded (no usable date, or later).
Retraction flags use current data: a retraction corrects the record, it is not new knowledge
about the variant.
"""

from __future__ import annotations

import datetime as dt
import re
from collections.abc import Callable, Sequence
from typing import Any

from veritum.tools.base import (
    ToolContext,
    ToolError,
    ToolResult,
    call_as_of,
    evidence_draft,
    run_tool,
)
from veritum.tools.literature import records as R
from veritum.tools.literature.dates import DateFilter
from veritum.tools.literature.http import LiteratureClient, NotFoundHTTP, client_for
from veritum.tools.literature.text import (
    TermKind,
    best_passage,
    cdna_forms,
    change_terms,
    expand_terms,
    find_passages,
    match_kind,
    query_terms,
    quote_in,
    term_kinds,
)
from veritum.tools.variants import VariantQuery, normalise_protein_change

CODE_VERSION = "2"
# litvar_lookup: 3 = merged multi-allelic LitVar2 concepts; 4 = indel and stop spellings,
# cDNA forms of indels, and which term matched each PMID; 5 = a PubMed title/abstract search
# when LitVar2 has no concept at all. extract_passages: 3 = the same spellings, with the kind
# of match per passage. The other literature tools
# keep CODE_VERSION, so their cache entries stay valid.
LITVAR_VERSION = "5"  # 5: PubMed text match when LitVar2 has no concept
PASSAGES_VERSION = "3"
VERSIONS = {"litvar_lookup": LITVAR_VERSION, "extract_passages": PASSAGES_VERSION}
MENTION_SEARCH_MAX = 10000  # PubMed esearch retmax for the exact-change mention filter
FETCH_ROUNDS = 5  # merged concepts: batches of max_items fetched to find mentioning records
DEFAULT_MAX_ITEMS = 10
TOOLS = (
    "litvar_lookup",
    "pubmed_search",
    "pubmed_fetch",
    "europepmc_search",
    "europepmc_fulltext",
    "preprint_search",
    "extract_passages",
    "verify_citation",
)
VERIFICATION = ("verified", "id_not_found", "quote_not_found", "retracted")
PREPRINT_FILTER = 'SRC:PPR AND (PUBLISHER:"bioRxiv" OR PUBLISHER:"medRxiv")'


# --------------------------------------------------------------------------- shared


def _version(tool: str, services: str) -> str:
    code = VERSIONS.get(tool, CODE_VERSION)
    return f"{tool}/{code}+{services}"


def _run(
    ctx: ToolContext,
    tool: str,
    services: str,
    inputs: dict[str, Any],
    as_of: dt.date | None,
    compute: Callable[[], dict[str, Any]],
    sources: Sequence[str] = (),
) -> ToolResult:
    if as_of is not None:  # absent otherwise, so entries made outside evaluation stay valid
        inputs = {**inputs, "as_of": as_of.isoformat()}
    return run_tool(
        ctx,
        tool,
        _version(tool, services),
        inputs,
        compute,
        snapshot_date=as_of or dt.datetime.now(dt.UTC).date(),
        extra_sources=sources,
    )


def compact(rec: R.Record, terms: Sequence[str]) -> tuple[dict[str, Any], bool]:
    """The compact item of a record and whether its quote mentions a term."""
    passage = best_passage(rec.fields(), terms) if terms else None
    if passage is not None:
        quote, at = (
            passage.sentence,
            {"field": passage.field, "start": passage.start, "end": passage.end},
        )
    else:
        quote, at = rec.title, {"field": "title", "start": 0, "end": len(rec.title)}
    item = {
        "id": rec.id,
        "date": rec.date,
        "type": rec.kind,
        "quote": quote,
        "quote_at": at,
        "link": rec.link,
        "flags": rec.flags,
    }
    return item, passage is not None


def _evidence(rec_source: str, item: dict[str, Any]) -> dict[str, Any]:
    at = item["quote_at"]
    return evidence_draft(
        rec_source,
        item["id"],
        "known",
        f'"{item["quote"]}" ({item["id"]}, {at["field"]} {at["start"]}-{at["end"]})',
    )


def listing(
    recs: Sequence[R.Record],
    terms: Sequence[str],
    max_items: int,
    filt: DateFilter,
    base: dict[str, Any],
    none_reason: str,
) -> dict[str, Any]:
    """Outputs for a list of (already date-filtered) records."""
    shown = list(recs)[:max_items]
    items, evidence = [], []
    for rec in shown:
        item, matched = compact(rec, terms)
        items.append(item)
        if matched:
            evidence.append(_evidence(rec.source, item))
    freeze = filt.record([r.id for r in shown])
    if not shown:
        return {
            **base,
            "status": "not_found",
            "reason": none_reason + ("" if filt.as_of is None else f" on or before {filt.as_of}"),
            **({"time_freeze": freeze} if freeze else {}),
            "evidence": [],
        }
    return {
        **base,
        "status": "found",
        "n_returned": len(items),
        "max_items": max_items,
        "items": items,
        "documents": [r.to_json() for r in shown],
        **({"time_freeze": freeze} if freeze else {}),
        "evidence": evidence,
    }


def _keep(recs: Sequence[R.Record], filt: DateFilter) -> list[R.Record]:
    return [r for r in recs if filt.keep(r.id, r.day)]


# --------------------------------------------------------------------------- LitVar2


MERGED_NOTE = (
    "LitVar2 has no concept for this exact change: it merges all alleles at a multi-allelic "
    "rsID into one concept named after the most common change. Concepts of the same gene at the "
    "same residue were used, and only PMIDs whose PubMed title or abstract mention the change "
    "were kept: its full form (one-letter, three-letter or cDNA; `exact`) or a shortened form "
    "naming its position (e.g. D53fs for D53Tfs*11; `same_position`), marked per PMID."
)


def exact_terms(change: str, cdna: str | None) -> list[str]:
    """The full change in its one-letter and three-letter spellings (`change_terms`, kind
    exact, without "p."), plus its cDNA spellings if given (`cdna_forms`)."""
    terms = [t for t, k in change_terms(change) if k == "exact" and not t.startswith("p.")]
    if cdna:
        terms += cdna_forms(cdna)
    return list(dict.fromkeys(terms))


def position_terms(change: str) -> list[str]:
    """Shortened spellings that name only the change's position (D53fs for D53Tfs*11)."""
    return list(
        dict.fromkeys(
            t for t, k in change_terms(change) if k == "same_position" and not t.startswith("p.")
        )
    )


def variant_term_kinds(change: str, cdna: str | None) -> dict[str, TermKind]:
    """Every spelling of the change (and its cDNA) with its kind."""
    kinds = term_kinds([change])
    for c in cdna_forms(cdna) if cdna else []:
        kinds[c] = "exact"
    return kinds


def mentioned_terms(rec: R.Record, terms: Sequence[str]) -> list[str]:
    """The terms the record's title or abstract mentions (whole token, any case)."""
    text = f"{rec.title}\n{rec.abstract or ''}"
    return [t for t in terms if re.search(rf"(?<![\w]){re.escape(t)}(?![\w])", text, re.I)]


def mark_items(
    items: list[dict[str, Any]], recs: Sequence[R.Record], kinds: dict[str, TermKind]
) -> None:
    """Add to each item the spellings its title or abstract mentions (`matched_terms`) and the
    kind of match (`term_match`: exact, same_position, or None when only LitVar2 links it)."""
    by_id = {r.id: r for r in recs}
    for item in items:
        rec = by_id.get(item["id"])
        hits = mentioned_terms(rec, list(kinds)) if rec is not None else []
        item["matched_terms"] = hits
        item["term_match"] = match_kind(hits, kinds)


def mentions(rec: R.Record, terms: Sequence[str]) -> bool:
    """The record's title or abstract mentions one of the terms (whole token, any case)."""
    text = f"{rec.title}\n{rec.abstract or ''}"
    return any(re.search(rf"(?<![\w]){re.escape(t)}(?![\w])", text, re.IGNORECASE) for t in terms)


def _mention_pmids(client: LiteratureClient, terms: Sequence[str]) -> tuple[str, int, set[str]]:
    """PubMed PMIDs whose title/abstract mention a term: (query, hit count, PMIDs)."""
    query = " OR ".join(f'"{t}"[tiab]' for t in terms)
    count, ids = R.esearch(client, query, MENTION_SEARCH_MAX, None)
    return query, count, set(ids)


def litvar(
    client: LiteratureClient,
    gene: str | None,
    change: str | None,
    as_of: dt.date | None,
    max_items: int,
    cdna: str | None = None,
) -> dict[str, Any]:
    norm = normalise_protein_change(change) if change else None
    base: dict[str, Any] = {"gene": gene, "protein_change": norm}
    if not gene or not norm:
        return {
            **base,
            "status": "not_covered",
            "reason": "LitVar2 lookup needs a gene and a protein change",
            "evidence": [],
        }
    concepts = R.litvar_candidates(client, gene, norm)
    merged = not concepts
    if merged:
        concepts = R.litvar_residue_candidates(client, gene, norm)
    if not concepts:
        return pubmed_text_match(client, gene, norm, cdna, as_of, max_items, base)
    pmids: set[str] = set()
    ids = []
    for c in concepts:
        found = R.litvar_pmids(client, str(c["_id"]))
        pmids.update(found)
        ids.append(
            {
                "litvar_id": c["_id"],
                "rsid": c.get("rsid"),
                "name": c.get("name"),
                "n_pmids": len(found),
            }
        )
    terms = [*exact_terms(norm, cdna), *position_terms(norm)] if merged else []
    if merged:
        query, count, mentioning = _mention_pmids(client, terms)
        base["merged_concept"] = {
            "note": MERGED_NOTE,
            "exact_terms": exact_terms(norm, cdna),
            "same_position_terms": position_terms(norm),
            "pubmed_query": query,
            "pubmed_hits": count,
            "pubmed_hits_used": min(count, MENTION_SEARCH_MAX),
            "n_concept_pmids": len(pmids),
        }
        pmids &= mentioning
        base["merged_concept"]["n_mentioning"] = len(pmids)
    filt = DateFilter(as_of)
    ordered = _newest_first(client, pmids, filt)
    if merged:
        # PubMed's index can match more loosely than the exact token; check each record.
        recs: list[R.Record] = []
        dropped = 0
        for k in range(FETCH_ROUNDS):
            batch = ordered[k * max_items : (k + 1) * max_items]
            if not batch or len(recs) >= max_items:
                break
            fetched = R.efetch(client, batch)
            for p in batch:
                if p not in fetched:
                    continue
                if mentions(fetched[p], terms):
                    recs.append(fetched[p])
                else:
                    dropped += 1
        recs = recs[:max_items]
        base["merged_concept"]["dropped_after_text_check"] = dropped
    else:
        fetched = R.efetch(client, ordered[:max_items])
        recs = [fetched[p] for p in ordered[:max_items] if p in fetched]
    base |= {"litvar_ids": ids, "n_total": len(pmids)}
    shown_terms = expand_terms([gene, norm])
    none = (
        "no publication of LitVar2's merged concept mentions the exact change"
        if merged
        else "LitVar2 lists no publication"
    )
    out = listing(recs, shown_terms, max_items, filt, base, none)
    mark_items(out.get("items") or [], recs, variant_term_kinds(norm, cdna))
    return out


def _newest_first(client: LiteratureClient, pmids: set[str], filt: DateFilter) -> list[str]:
    """PMIDs newest first; with as_of, only those dated on or before it (by PubMed dates;
    LitVar2 has no history)."""
    ordered = sorted(pmids, key=int, reverse=True)
    if filt.as_of is None:
        return ordered
    summaries = R.esummary(client, ordered)
    dated = []
    for p in ordered:
        day = R.pubmed_dates(summaries[p])[0] if p in summaries else None
        if filt.keep(f"PMID:{p}", day):
            dated.append((day, p))
    return [p for _, p in sorted(dated, key=lambda x: (x[0], int(x[1])), reverse=True)]


TEXT_MATCH_LABEL = "PubMed text match (no LitVar2 entry)"
TEXT_MATCH_NOTE = (
    "LitVar2 has no concept for this change, exact or at the same residue. PubMed was searched "
    "for titles and abstracts naming the gene and one spelling of the change (exact or same "
    "position); only records whose title or abstract mention both, checked locally, are kept."
)


def gene_mentioned(rec: R.Record, gene: str) -> bool:
    """The gene symbol as a whole token in the title or abstract (case-sensitive, so a symbol
    such as MET or KIT does not match an ordinary word)."""
    text = f"{rec.title}\n{rec.abstract or ''}"
    return re.search(rf"(?<![\w-]){re.escape(gene)}(?![\w])", text) is not None


def text_match_query(gene: str, spellings: Sequence[str]) -> str:
    """("GENE"[tiab]) AND ("s1"[tiab] OR "s2"[tiab] ...)."""
    terms = " OR ".join(f'"{t}"[tiab]' for t in spellings)
    return f'("{gene}"[tiab]) AND ({terms})'


def pubmed_text_match(
    client: LiteratureClient,
    gene: str,
    norm: str,
    cdna: str | None,
    as_of: dt.date | None,
    max_items: int,
    base: dict[str, Any],
) -> dict[str, Any]:
    """Records for a change LitVar2 does not know: a PubMed title/abstract search for the
    gene AND any spelling of the change; each record is checked locally for both, newest first,
    at most `max_items`, with the as_of filter. The query and hit counts go in the outputs."""
    exact, position = exact_terms(norm, cdna), position_terms(norm)
    spellings = [*exact, *position]
    query = text_match_query(gene, spellings)
    count, ids = R.esearch(client, query, MENTION_SEARCH_MAX, None)
    filt = DateFilter(as_of)
    ordered = _newest_first(client, set(ids), filt)
    recs: list[R.Record] = []
    checked = dropped = 0
    for k in range(FETCH_ROUNDS):
        batch = ordered[k * max_items : (k + 1) * max_items]
        if not batch or len(recs) >= max_items:
            break
        fetched = R.efetch(client, batch)
        for p in batch:
            if p not in fetched:
                continue
            checked += 1
            if gene_mentioned(fetched[p], gene) and mentions(fetched[p], spellings):
                recs.append(fetched[p])
            else:
                dropped += 1
    recs = recs[:max_items]
    base = {
        **base,
        "pubmed_text_match": {
            "label": TEXT_MATCH_LABEL,
            "note": TEXT_MATCH_NOTE,
            "exact_terms": exact,
            "same_position_terms": position,
            "pubmed_query": query,
            "pubmed_hits": count,
            "pubmed_hits_used": min(count, MENTION_SEARCH_MAX),
            "n_dated": len(ordered),
            "n_checked": checked,
            "dropped_after_text_check": dropped,
            "n_kept": len(recs),
        },
        "litvar_ids": [],
        "n_total": len(ids),
    }
    none = (
        "LitVar2 has no matching variant, and no PubMed title or abstract names the gene with "
        "a spelling of the change"
    )
    out = listing(recs, expand_terms([gene, norm]), max_items, filt, base, none)
    mark_items(out.get("items") or [], recs, variant_term_kinds(norm, cdna))
    return out


def litvar_lookup(
    ctx: ToolContext,
    gene: str | None = None,
    protein_change: str | None = None,
    variant: VariantQuery | None = None,
    max_items: int = DEFAULT_MAX_ITEMS,
    as_of: dt.date | str | None = None,
    cdna_change: str | None = None,
) -> ToolResult:
    """PMIDs mentioning a variant (LitVar2, by gene + protein change), newest first, with
    LitVar2's variant IDs; at most `max_items` with a quoted sentence each. Without an exact
    LitVar2 concept, the concepts at the same residue are used and their PMIDs filtered to
    those whose title or abstract mention the exact change (`cdna_change`, e.g. c.35G>T, is
    one of the forms looked for when given). Without any LitVar2 concept, PubMed titles and
    abstracts naming the gene and a spelling of the change are used instead
    (`pubmed_text_match` in the outputs)."""
    if variant is not None:
        gene = gene or variant.gene
        protein_change = protein_change or variant.protein_change
    when = call_as_of(ctx, as_of)
    client = client_for(ctx)
    inputs: dict[str, Any] = {
        "gene": gene,
        "protein_change": protein_change,
        "max_items": max_items,
    }
    if cdna_change:  # absent otherwise
        inputs["cdna_change"] = cdna_change
    return _run(
        ctx,
        "litvar_lookup",
        "litvar2+eutils",
        inputs,
        when,
        lambda: litvar(client, gene, protein_change, when, max_items, cdna_change),
    )


# --------------------------------------------------------------------------- PubMed


def pubmed_search(
    ctx: ToolContext,
    query: str,
    as_of: dt.date | str | None = None,
    max_results: int = 20,
    max_items: int = DEFAULT_MAX_ITEMS,
) -> ToolResult:
    """PubMed search (NCBI query syntax), by relevance: up to `max_results` PMIDs fetched,
    `max_items` returned, with title, date, type flags and a quoted sentence."""
    when = call_as_of(ctx, as_of)
    client = client_for(ctx)

    def compute() -> dict[str, Any]:
        count, pmids = R.esearch(client, query, max_results, when)
        fetched = R.efetch(client, pmids)
        filt = DateFilter(when)
        recs = _keep([fetched[p] for p in pmids if p in fetched], filt)
        return listing(
            recs, query_terms(query), max_items, filt, {"n_total": count}, "no PubMed record"
        )

    inputs = {"query": query, "max_results": max_results, "max_items": max_items}
    return _run(ctx, "pubmed_search", "eutils", inputs, when, compute)


def pubmed_fetch(
    ctx: ToolContext,
    pmids: Sequence[str],
    terms: Sequence[str] = (),
    as_of: dt.date | str | None = None,
    max_items: int = DEFAULT_MAX_ITEMS,
) -> ToolResult:
    """PubMed records (title, abstract, journal, date = earliest of electronic/print/entrez,
    publication types with review / case report / retraction / erratum flags)."""
    when = call_as_of(ctx, as_of)
    client = client_for(ctx)
    wanted = [str(p).removeprefix("PMID:").strip() for p in pmids]

    def compute() -> dict[str, Any]:
        fetched = R.efetch(client, wanted)
        filt = DateFilter(when)
        recs = _keep([fetched[p] for p in wanted if p in fetched], filt)
        base = {"missing": [p for p in wanted if p not in fetched]}
        return listing(
            recs, expand_terms(terms), max_items, filt, base, "no PubMed record for these PMIDs"
        )

    inputs = {"pmids": wanted, "terms": list(terms), "max_items": max_items}
    return _run(ctx, "pubmed_fetch", "eutils", inputs, when, compute)


# --------------------------------------------------------------------------- Europe PMC


def europepmc_search(
    ctx: ToolContext,
    query: str,
    as_of: dt.date | str | None = None,
    max_results: int = 20,
    max_items: int = DEFAULT_MAX_ITEMS,
) -> ToolResult:
    """Europe PMC search (its query syntax), by relevance; each record carries its license and
    whether its full text may be text-mined (see `europepmc_fulltext`)."""
    when = call_as_of(ctx, as_of)
    client = client_for(ctx)

    def compute() -> dict[str, Any]:
        count, raw = R.europepmc_search_raw(client, R.europepmc_query(query, when), max_results)
        filt = DateFilter(when)
        recs = _keep([R.europepmc_record(r) for r in raw], filt)
        out = listing(
            recs, query_terms(query), max_items, filt, {"n_total": count}, "no Europe PMC record"
        )
        for item, rec in zip(out.get("items", []), recs, strict=False):
            item["licence"] = rec.licence
            item["pmcid"] = rec.pmcid  # pointer for europepmc_fulltext (documents are not sent)
            item["full_text_allowed"] = bool(rec.pmcid) and R.text_mining_allowed(rec.licence)
        return out

    inputs = {"query": query, "max_results": max_results, "max_items": max_items}
    return _run(ctx, "europepmc_search", "europepmc", inputs, when, compute)


def _europepmc_by(client: LiteratureClient, query: str) -> R.Record | None:
    _, raw = R.europepmc_search_raw(client, query, 1)
    return R.europepmc_record(raw[0]) if raw else None


def fulltext(client: LiteratureClient, pmcid: str, as_of: dt.date | None) -> dict[str, Any]:
    pmcid = pmcid.upper().strip()
    base: dict[str, Any] = {"pmcid": pmcid}
    rec = _europepmc_by(client, f"PMCID:{pmcid}")
    if rec is None:
        return {
            **base,
            "status": "not_found",
            "reason": "Europe PMC has no record for this PMCID",
            "evidence": [],
        }
    filt = DateFilter(as_of)
    if not filt.keep(rec.id, rec.day):
        freeze = filt.record([])
        return {
            **base,
            "status": "not_covered",
            "reason": "not published on or before as_of",
            "time_freeze": freeze,
            "evidence": [],
        }
    base |= {"licence": rec.licence, "record_id": rec.id}
    if not R.text_mining_allowed(rec.licence) or not rec.extra.get("is_open_access"):
        return {
            **base,
            "status": "not_covered",
            "reason": "full text only for open-access articles with a text-mining licence "
            f"({', '.join(R.TEXT_MINING_LICENCES)})",
            "evidence": [],
        }
    try:
        xml = client.get("europepmc", f"/{pmcid}/fullTextXML")
    except NotFoundHTTP:
        return {
            **base,
            "status": "not_covered",
            "reason": "Europe PMC serves no full text for it",
            "evidence": [],
        }
    sections = R.jats_sections(xml)
    if not rec.abstract and sections["abstract"]:
        rec.abstract = sections["abstract"]
    item, _ = compact(rec, [])
    doc = {**rec.to_json(), "body": sections["body"], "licence_text": sections["licence_text"]}
    return {
        **base,
        "status": "found",
        "n_chars_body": len(sections["body"]),
        "items": [item],
        "documents": [doc],
        **({"time_freeze": filt.record([rec.id])} if as_of else {}),
        "evidence": [],
    }


def europepmc_fulltext(
    ctx: ToolContext, pmcid: str, as_of: dt.date | str | None = None
) -> ToolResult:
    """Full text (JATS body) of an open-access article with a text-mining license; any other
    article is not_covered (never another source). The license is recorded."""
    when = call_as_of(ctx, as_of)
    client = client_for(ctx)
    return _run(
        ctx,
        "europepmc_fulltext",
        "europepmc",
        {"pmcid": pmcid},
        when,
        lambda: fulltext(client, pmcid, when),
    )


# --------------------------------------------------------------------------- preprints


def preprints(
    client: LiteratureClient, query: str, as_of: dt.date | None, max_results: int, max_items: int
) -> dict[str, Any]:
    search = R.europepmc_query(f"({query}) AND {PREPRINT_FILTER}", as_of)
    count, raw = R.europepmc_search_raw(client, search, max_results)
    filt = DateFilter(as_of)
    recs: list[R.Record] = []
    missing = []
    for r in raw:
        if len(recs) >= max_items:
            break
        server = str((r.get("bookOrReportDetails") or {}).get("publisher") or "").lower()
        doi = r.get("doi")
        if server not in R.PREPRINT_SERVERS or not doi:
            continue
        versions = R.preprint_versions(client, server, str(doi))
        if not versions:
            missing.append(f"DOI:{doi}")
            continue
        rec = R.preprint_record(server, versions, as_of)
        if filt.keep(rec.id, rec.day):
            recs.append(rec)
    out = listing(
        recs,
        query_terms(query),
        max_items,
        filt,
        {"n_total": count, "not_in_preprint_api": missing},
        "no bioRxiv/medRxiv preprint",
    )
    for item, rec in zip(out.get("items", []), recs, strict=False):
        item["published_link"] = rec.extra.get("published_link")
        item["version"] = rec.extra.get("version")
    return out


def preprint_search(
    ctx: ToolContext,
    query: str,
    as_of: dt.date | str | None = None,
    max_results: int = 20,
    max_items: int = DEFAULT_MAX_ITEMS,
) -> ToolResult:
    """bioRxiv/medRxiv preprints matching a query (found through Europe PMC's preprint index;
    the bioRxiv API has no keyword search), with posting dates from the bioRxiv API and the
    link to a later published version when there is one."""
    when = call_as_of(ctx, as_of)
    client = client_for(ctx)
    inputs = {"query": query, "max_results": max_results, "max_items": max_items}
    return _run(
        ctx,
        "preprint_search",
        "europepmc+biorxiv-api",
        inputs,
        when,
        lambda: preprints(client, query, when, max_results, max_items),
    )


# --------------------------------------------------------------------------- documents


def id_kind(doc_id: str) -> tuple[str, str]:
    """('pmid' | 'pmcid' | 'doi', bare id)."""
    text = doc_id.strip()
    if re.fullmatch(r"(?i)(pmid:\s*)?\d+", text):
        return "pmid", re.sub(r"(?i)pmid:\s*", "", text)
    if re.fullmatch(r"(?i)pmc\d+", text):
        return "pmcid", text.upper()
    doi = re.sub(r"(?i)^(doi:\s*|https?://(dx\.)?doi\.org/)", "", text)
    if doi.startswith("10."):
        return "doi", doi
    raise ToolError(f"not a PMID, PMCID or DOI: {doc_id!r}")


SOURCES_BY_KIND = {
    "pmid": ["pubmed", "europepmc"],
    "pmcid": ["europepmc"],
    "doi": ["europepmc", "biorxiv", "pubmed"],
}


def permitted_body(client: LiteratureClient, pmcid: str | None) -> tuple[str | None, str | None]:
    """(full-text body, license) when the article may be text-mined, else (None, license)."""
    if not pmcid:
        return None, None
    rec = _europepmc_by(client, f"PMCID:{pmcid}")
    if rec is None:
        return None, None
    if not (R.text_mining_allowed(rec.licence) and rec.extra.get("is_open_access")):
        return None, rec.licence
    try:
        return R.jats_sections(client.get("europepmc", f"/{pmcid}/fullTextXML"))[
            "body"
        ], rec.licence
    except NotFoundHTTP:
        return None, rec.licence


def load_document(
    client: LiteratureClient, doc_id: str, as_of: dt.date | None = None
) -> tuple[R.Record | None, str | None, str | None]:
    """(record, permitted full-text body or None, why the record is outside the frozen view or
    None). A frozen-out record's full text is not fetched; a preprint's text is its latest
    version posted on or before `as_of`."""
    kind, bare = id_kind(doc_id)
    rec: R.Record | None
    if kind == "pmid":
        rec = R.efetch(client, [bare]).get(bare)
    elif kind == "pmcid":
        rec = _europepmc_by(client, f"PMCID:{bare}")
    else:
        found = _europepmc_by(client, f'DOI:"{bare}"')
        server = str((found.extra.get("publisher") if found else "") or "").lower()
        if (
            found is not None
            and found.extra.get("europepmc_source") == "PPR"
            and server in R.PREPRINT_SERVERS
        ):
            versions = R.preprint_versions(client, server, bare)
            rec = R.preprint_record(server, versions, as_of) if versions else found
        elif found is not None and found.pmid:
            rec = R.efetch(client, [found.pmid]).get(found.pmid) or found
        else:
            rec = found
            if rec is None:
                for server in R.PREPRINT_SERVERS:
                    versions = R.preprint_versions(client, server, bare)
                    if versions:
                        rec = R.preprint_record(server, versions, as_of)
                        break
    if rec is None:
        return None, None, None
    why = _frozen(rec, as_of)
    if why:
        return rec, None, why
    body, licence = permitted_body(client, rec.pmcid)
    if licence and not rec.licence:
        rec.licence = licence
    return rec, body, None


def _frozen(rec: R.Record, as_of: dt.date | None) -> str | None:
    """Why a record is outside the frozen view (None if usable)."""
    if as_of is None:
        return None
    if rec.day is None:
        return "no usable publication date (excluded in evaluation mode)"
    if rec.day > as_of:
        return f"published after as_of {as_of}"
    return None


def passages(
    client: LiteratureClient,
    doc_id: str,
    terms: Sequence[str],
    as_of: dt.date | None,
    max_items: int,
) -> dict[str, Any]:
    rec, body, why = load_document(client, doc_id, as_of)
    base: dict[str, Any] = {"doc_id": doc_id}
    if rec is None:
        return {
            **base,
            "status": "not_found",
            "reason": "no record for this identifier",
            "evidence": [],
        }
    if why:
        return {**base, "status": "not_covered", "reason": why, "evidence": []}
    fields = rec.fields() + ([("body", body)] if body else [])
    kinds = term_kinds(terms)
    found = find_passages(fields, list(kinds))
    base |= {
        "record_id": rec.id,
        "date": rec.date,
        "date_basis": rec.date_basis,
        "licence": rec.licence,
        "full_text_used": body is not None,
        "n_passages": len(found),
    }
    if not found:
        return {
            **base,
            "status": "not_found",
            "reason": "no sentence mentions these terms",
            "evidence": [],
        }
    items = [
        {
            "id": rec.id,
            "date": rec.date,
            "type": rec.kind,
            "quote": p.sentence,
            "quote_at": {"field": p.field, "start": p.start, "end": p.end},
            "terms": list(p.terms),
            "term_match": match_kind(p.terms, kinds),
            "link": rec.link,
            "flags": rec.flags,
        }
        for p in found[:max_items]
    ]
    doc = {**rec.to_json(), "body": body}
    return {
        **base,
        "status": "found",
        "n_returned": len(items),
        "items": items,
        "documents": [doc],
        "evidence": [_evidence(rec.source, i) for i in items],
    }


def extract_passages(
    ctx: ToolContext,
    doc_id: str,
    terms: Sequence[str],
    as_of: dt.date | str | None = None,
    max_items: int = DEFAULT_MAX_ITEMS,
) -> ToolResult:
    """Sentences of a record (PMID, PMCID or DOI: title, abstract, and permitted full text)
    that mention any term (protein changes also in their other notation), with character
    offsets per field. Pure text matching."""
    when = call_as_of(ctx, as_of)
    client = client_for(ctx)
    kind, _ = id_kind(doc_id)
    inputs = {"doc_id": doc_id, "terms": list(terms), "max_items": max_items}
    return _run(
        ctx,
        "extract_passages",
        "eutils+europepmc+biorxiv-api",
        inputs,
        when,
        lambda: passages(client, doc_id, terms, when, max_items),
        SOURCES_BY_KIND[kind],
    )


def verify(
    client: LiteratureClient, identifier: str, quote: str, as_of: dt.date | None
) -> dict[str, Any]:
    rec, body, why = load_document(client, identifier, as_of)
    if rec is None or why:
        reason = "no record for this identifier" if rec is None else why
        return {
            "identifier": identifier,
            "status": "not_found",
            "verification": "id_not_found",
            "reason": reason,
            "evidence": [],
        }
    fields = rec.fields() + ([("body", body)] if body else [])
    where = next((name for name, text in fields if quote_in(quote, text)), None)
    retracted = "retracted" in rec.flags
    verification = "retracted" if retracted else ("verified" if where else "quote_not_found")
    return {
        "identifier": identifier,
        "status": "found",
        "verification": verification,
        "record_id": rec.id,
        "date": rec.date,
        "quote_found": where is not None,
        "found_in": where,
        "full_text_checked": body is not None,
        "licence": rec.licence,
        "flags": rec.flags,
        "link": rec.link,
        "evidence": [],
    }


def verify_citation(
    ctx: ToolContext, identifier: str, quote: str, as_of: dt.date | str | None = None
) -> ToolResult:
    """Does the record exist, and does the quoted sentence appear in its title, abstract or
    permitted full text (normalized whitespace, Unicode and hyphenation; no paraphrase)?
    verification: verified | id_not_found | quote_not_found | retracted."""
    when = call_as_of(ctx, as_of)
    client = client_for(ctx)
    kind, _ = id_kind(identifier)
    return _run(
        ctx,
        "verify_citation",
        "eutils+europepmc+biorxiv-api",
        {"identifier": identifier, "quote": quote},
        when,
        lambda: verify(client, identifier, quote, when),
        SOURCES_BY_KIND[kind],
    )
