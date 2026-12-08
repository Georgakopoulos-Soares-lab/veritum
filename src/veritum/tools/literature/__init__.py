"""Literature tools: LitVar2, PubMed, Europe PMC, bioRxiv/medRxiv, passages and the
citation verifier. See tools/literature/tools.py and docs/data-sources.md."""

from veritum.tools.literature.tools import (
    TOOLS,
    europepmc_fulltext,
    europepmc_search,
    extract_passages,
    litvar_lookup,
    preprint_search,
    pubmed_fetch,
    pubmed_search,
    verify_citation,
)

__all__ = [
    "TOOLS",
    "europepmc_fulltext",
    "europepmc_search",
    "extract_passages",
    "litvar_lookup",
    "preprint_search",
    "pubmed_fetch",
    "pubmed_search",
    "verify_citation",
]
