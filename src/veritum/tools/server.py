"""MCP server exposing the knowledge lookups (`veritum serve knowledge`).

A thin wrapper: each MCP tool calls the tested function in veritum.tools and returns its
ToolCall id, version, outputs and EvidenceItems. Input schemas come from the type hints.

The run's ToolContext sets the time-freeze (`as_of`, evaluation mode) and `exclude_tools`:
excluded tools are not registered at all, so the agents never see them.

Literature tools return compact items; their full records (`documents`) stay in the cache and
the run log and are not sent to the agents.

Output cap (`veritum.tools.paging`): a result above the run's
`tool_output_max_tokens` is sent as a compact summary with a page count; `tool_output_page`
returns the further pages from the logged ToolCall.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError as MCPToolError

from veritum.calibration import tool as calibration
from veritum.schemas.evidence import ToolCall
from veritum.tools import (
    alphagenome,
    alphamissense,
    avi,
    background,
    burden,
    civic,
    clinvar,
    context,
    hotspots,
    intogen,
    knowledge_batch,
    literature,
    mavedb,
    population,
    prefilter,
    selection,
)
from veritum.tools.base import ToolContext, ToolError, ToolResult
from veritum.tools.paging import Capped, cap_payload, page_payload, payload_of
from veritum.tools.snapshots import SnapshotError
from veritum.tools.timefreeze import FreezeError
from veritum.tools.variants import VariantQuery

INSTRUCTIONS = (
    "Knowledge lookups for GRCh38 somatic variants. Every result has a status: found, "
    "not_found (the source covers this kind of variant but has no record) or not_covered (the "
    "source cannot say anything). not_found and not_covered are never evidence that a variant "
    "is benign or that a gene is not a driver. A `timeout` status means the source did not answer "
    "in time: it is not evidence of anything. Cite results by tool_call_id. A result above the "
    "size cap comes as a summary with `paging`; read the rest with tool_output_page."
)


def payload(run: Callable[[], ToolResult]) -> dict[str, Any]:
    """Run a tool; our own errors (bad as_of, missing index or data) go back as MCP tool errors.
    Uncapped: `build_server` applies the run's size cap."""
    return payload_of(_call(run))


def _call(run: Callable[[], ToolResult]) -> ToolCall:
    try:
        return run().call
    except (ToolError, SnapshotError, FreezeError) as exc:
        raise MCPToolError(str(exc)) from exc


def logged_call(ctx: ToolContext, tool_call_id: str) -> ToolCall | None:
    """A ToolCall of this run from its log (runs/<run_id>/tool_calls.jsonl), if logged."""
    log = ctx.run_log
    if log is None or not log.is_file() or tool_call_id not in log.read_text(encoding="utf-8"):
        return None
    with log.open(encoding="utf-8") as fh:
        for line in fh:
            if tool_call_id in line:
                call = ToolCall.model_validate_json(line)
                if call.id == tool_call_id:
                    return call
    return None


def build_server(ctx: ToolContext) -> MCPServer:
    server = MCPServer(name="veritum-knowledge", instructions=INSTRUCTIONS)
    capped: dict[str, Capped] = {}  # this session's capped results, by tool_call_id

    def payload(run: Callable[[], ToolResult]) -> dict[str, Any]:
        call = _call(run)
        result = cap_payload(payload_of(call), ctx.output_cap_tokens)
        if result.capped:
            capped[call.id] = result
        return result.sent

    def tool_output_page(tool_call_id: str, page: int) -> dict[str, Any]:
        """Page `page` (1-based) of a logged tool result of this run. A result that was above
        the size cap came as a summary with `paging`: its pages hold the full items in the
        summary's order. A result that fits is returned whole as page 1. Cite the original
        tool_call_id."""
        result = capped.get(tool_call_id)
        if result is None:
            call = logged_call(ctx, tool_call_id)
            if call is None:
                raise MCPToolError(f"no logged tool call {tool_call_id} in this run")
            result = cap_payload(payload_of(call), ctx.output_cap_tokens)
        if not result.pages and page == 1:
            # Sent in full: page 1 of 1 is the whole result (the orchestrator reads the
            # evidence agents' calls of its case this way).
            return {"tool_call_id": tool_call_id, "page": 1, "pages": 1, "payload": result.sent}
        try:
            return page_payload(result, tool_call_id, page)
        except ValueError as exc:
            raise MCPToolError(str(exc)) from exc

    def alphamissense_score(variant: VariantQuery) -> dict[str, Any]:
        """AlphaMissense pathogenicity (predicted) for a GRCh38 missense SNV."""
        return payload(lambda: alphamissense.alphamissense_score(ctx, variant))

    def clinvar_lookup(variant: VariantQuery, as_of: str | None = None) -> dict[str, Any]:
        """ClinVar record for the exact GRCh38 allele, from the latest snapshot on or before
        as_of (YYYY-MM-DD; default: the newest snapshot)."""
        return payload(lambda: clinvar.clinvar_lookup(ctx, variant, as_of))

    def civic_lookup(variant: VariantQuery, as_of: str | None = None) -> dict[str, Any]:
        """CIViC accepted evidence items for the variant (coordinate match, else gene + protein
        change, plus CIViC variants covering it at codon, exon or class level; each item has its
        `match_level`), from the latest release on or before as_of (YYYY-MM-DD)."""
        return payload(lambda: civic.civic_lookup(ctx, variant, as_of))

    def hotspot_lookup(gene: str, protein_change: str | None = None) -> dict[str, Any]:
        """Whether a residue (e.g. V600E) or in-frame indel is a Cancer Hotspots v2 hotspot."""
        return payload(lambda: hotspots.hotspot_lookup(ctx, gene, protein_change))

    def intogen_driver(gene: str, cancer_type: str | None = None) -> dict[str, Any]:
        """IntOGen 2024 driver status and role of a gene; cancer_type may be a TCGA code,
        OncoTree code, PCAWG histology or IntOGen code."""
        return payload(lambda: intogen.intogen_driver(ctx, gene, cancer_type))

    def knowledge_batch_tool(
        variants: list[knowledge_batch.BatchVariant],
        cancer_type: str | None = None,
        sample_id: str | None = None,
        as_of: str | None = None,
    ) -> dict[str, Any]:
        """Hotspot, ClinVar, CIViC and IntOGen (with the cancer type) for up to 50 variants in
        one call, plus selection_level when sample_id is given: per variant (with your id) a
        compact result of each lookup. Each lookup is logged as its own tool call: cite its
        tool_call_id; read its full output with tool_output_page(<that id>, 1)."""
        return payload(
            lambda: knowledge_batch.knowledge_batch(ctx, variants, cancer_type, sample_id, as_of)
        )

    knowledge_batch_tool.__name__ = "knowledge_batch"

    def alphagenome_score(
        variant: VariantQuery,
        tissue: str,
        gene: str | None = None,
        accessibility_tissue: str | None = None,
    ) -> dict[str, Any]:
        """AlphaGenome predictions (API) for a GRCh38 variant in one tissue (UBERON / CL
        term): RNA-seq log fold change per gene, splicing scores, chromatin accessibility."""
        return payload(
            lambda: alphagenome.alphagenome_score(
                ctx, variant, tissue, gene=gene, accessibility_tissue=accessibility_tissue
            )
        )

    def noncoding_shortlist(
        sample_id: str, cancer_type: str, max_variants: int = 50
    ) -> dict[str, Any]:
        """A sample's noncoding calls worth scoring with AlphaGenome (splice region, promoter,
        UTR, near a driver TSS), ranked by cheap annotation only."""
        return payload(
            lambda: prefilter.noncoding_shortlist(ctx, sample_id, cancer_type, max_variants)
        )

    def mavedb_lookup(gene: str, protein_change: str, as_of: str | None = None) -> dict[str, Any]:
        """MaveDB functional-assay scores (measured) for a protein change, with calibrations;
        with as_of (YYYY-MM-DD), only score sets published on or before it."""
        return payload(lambda: mavedb.mavedb_lookup(ctx, gene, protein_change, as_of))

    def avi_score(variant: VariantQuery) -> dict[str, Any]:
        """AlphaGenome Variant Impact score (predicted, AlphaGenome Atlas) for a GRCh38 SNV;
        other variants are not_covered."""
        return payload(lambda: avi.avi_score(ctx, variant))

    def litvar_lookup(
        gene: str, protein_change: str, as_of: str | None = None, max_items: int = 10
    ) -> dict[str, Any]:
        """Publications mentioning a variant (LitVar2), newest first: id, date, type, one
        quoted sentence and link each. Literature evidence is `known`; verify every quote."""
        return payload(
            lambda: literature.litvar_lookup(
                ctx, gene, protein_change, as_of=as_of, max_items=max_items
            )
        )

    def pubmed_search(
        query: str, as_of: str | None = None, max_results: int = 20, max_items: int = 10
    ) -> dict[str, Any]:
        """PubMed search (NCBI syntax), by relevance; reviews, case reports, retractions and
        errata are flagged."""
        return payload(lambda: literature.pubmed_search(ctx, query, as_of, max_results, max_items))

    def pubmed_fetch(
        pmids: list[str], terms: list[str] | None = None, as_of: str | None = None
    ) -> dict[str, Any]:
        """PubMed records for PMIDs: date, type flags, and a quoted sentence mentioning the
        terms (else the title)."""
        return payload(lambda: literature.pubmed_fetch(ctx, pmids, terms or (), as_of))

    def europepmc_search(
        query: str, as_of: str | None = None, max_results: int = 20, max_items: int = 10
    ) -> dict[str, Any]:
        """Europe PMC search (its syntax), with each record's license and whether its full
        text may be text-mined."""
        return payload(
            lambda: literature.europepmc_search(ctx, query, as_of, max_results, max_items)
        )

    def europepmc_fulltext(pmcid: str, as_of: str | None = None) -> dict[str, Any]:
        """Fetch the full text of an open-access article with a text-mining license (else
        not_covered); use extract_passages to read sentences from it."""
        return payload(lambda: literature.europepmc_fulltext(ctx, pmcid, as_of))

    def preprint_search(
        query: str, as_of: str | None = None, max_results: int = 20, max_items: int = 10
    ) -> dict[str, Any]:
        """bioRxiv/medRxiv preprints matching a query, with posting dates and any later
        published version."""
        return payload(
            lambda: literature.preprint_search(ctx, query, as_of, max_results, max_items)
        )

    def extract_passages(
        doc_id: str, terms: list[str], as_of: str | None = None, max_items: int = 10
    ) -> dict[str, Any]:
        """Sentences of a record (PMID, PMCID or DOI) that mention the terms, with offsets."""
        return payload(lambda: literature.extract_passages(ctx, doc_id, terms, as_of, max_items))

    def verify_citation(identifier: str, quote: str, as_of: str | None = None) -> dict[str, Any]:
        """Check that a record exists and contains the quoted sentence verbatim: verified,
        id_not_found, quote_not_found or retracted. Drop any claim that is not verified."""
        return payload(lambda: literature.verify_citation(ctx, identifier, quote, as_of))

    burden_data: list[Any] = []  # loaded on the first gene_burden call

    def gene_burden(sample_id: str, gene: str) -> dict[str, Any]:
        """Cumulative disruption v1 of a gene in a PCAWG donor (AVI percentiles of every call in
        the gene body and TSS +/- 100 kb, plus copy number); other samples are not_covered.
        The aggregate score is not shown in reports until validated."""

        def run() -> ToolResult:
            if not burden_data:
                burden_data.append(burden.load_burden_data(ctx))
            return burden.gene_burden(ctx, sample_id, gene, burden_data[0]).call

        return payload(run)

    def tumour_context(sample_id: str) -> dict[str, Any]:
        """A sample's mutation burden, 96-channel SNV spectrum, named features (C>T at CpG,
        APOBEC, homopolymer indels, POLE) and MSI status with its source."""
        return payload(lambda: context.tumour_context(ctx, sample_id))

    def selection_background(sample_id: str, gene: str, region: str = "coding") -> dict[str, Any]:
        """Expected vs observed high-impact hits in a gene for one sample (context-aware and
        simple models, Poisson p); a background for selection, never a change to impact."""
        return payload(lambda: background.selection_background(ctx, sample_id, gene, region))

    def selection_level(
        sample_id: str, variant: VariantQuery, cancer_type: str | None = None
    ) -> dict[str, Any]:
        """Selection level (strong / moderate / weak / none_beyond_background / insufficient)
        of a variant (with gene and protein change) in a sample, judged against its background."""
        return payload(lambda: selection.selection_level(ctx, sample_id, variant, cancer_type))

    def score_calibration(
        model: calibration.ScoreModel,
        score: float,
        gene: str,
        variant: VariantQuery | None = None,
    ) -> dict[str, Any]:
        """Likelihood ratio and evidence strength (none / supporting / moderate / strong) of an
        AlphaMissense pathogenicity or AVI percentile as somatic oncogenicity evidence,
        calibrated by gene role (AVI also by consequence class: give the variant). Report the
        likelihood ratio and strength only; calibrated_probability holds at the training prior
        and must not be shown as a probability."""
        return payload(lambda: calibration.score_calibration(ctx, model, score, gene, variant))

    def gnomad_lookup(variants: list[knowledge_batch.BatchVariant]) -> dict[str, Any]:
        """gnomAD v4.1 exome allele frequencies (AF, AF_grpmax and its population, FILTER) for
        up to 50 variants (each with your id): per variant its own logged tool call (cite that
        tool_call_id) and status found / not_found (absent or rarer than the extract's floor) /
        not_covered (not an SNV, or outside the cancer-gene coding regions)."""
        try:
            return cap_payload(population.gnomad_batch(ctx, variants), ctx.output_cap_tokens).sent
        except (ValueError, ToolError, SnapshotError, FreezeError) as exc:
            raise MCPToolError(str(exc)) from exc

    for fn in (
        gnomad_lookup,  # always on (tool v1.1; the earlier on/off switch was dropped)
        alphamissense_score,
        clinvar_lookup,
        civic_lookup,
        hotspot_lookup,
        intogen_driver,
        knowledge_batch_tool,
        alphagenome_score,
        noncoding_shortlist,
        mavedb_lookup,
        avi_score,
        litvar_lookup,
        pubmed_search,
        pubmed_fetch,
        europepmc_search,
        europepmc_fulltext,
        preprint_search,
        extract_passages,
        verify_citation,
        tumour_context,
        selection_background,
        selection_level,
        gene_burden,
        score_calibration,
        tool_output_page,
    ):
        if fn.__name__ not in ctx.exclude_tools:
            server.add_tool(fn)
    return server
