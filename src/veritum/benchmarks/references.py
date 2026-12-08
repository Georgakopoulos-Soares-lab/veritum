"""Reference records per variant, from the pinned raw files (own code).

For each variant: CIViC evidence items (pinned nightly-2026-11-07, every molecular profile that
contains the variant or, since v3, a CIViC variant written for its residue, exon or
mutation type; each item labeled with its `match_level`, see `civic_levels`), ClinVar records
(pinned 20261101), Cancer Hotspots entries, MaveDB score sets (copied cache, pinned release
2026.3.2), the gnomAD v4.1 extract entry, FDA label matches (independent matcher, openFDA export
2026-11-20) and the PMIDs cited by the CIViC items (with the best level of the items citing
them). Each record carries its source ID and the schema 1.1.0 section where the collector would
put it (`expected_section`; None when the design writes no line for it, e.g. a germline VUS).
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd

from veritum.benchmarks import fda as fda_match
from veritum.benchmarks.civic_levels import best_level
from veritum.benchmarks.sources import (
    ClinVarRecord,
    Label,
    add_civicfact_documents,
    add_idconv,
    clinvar_path,
    config,
    gnomad_lookup,
    hotspot_matches,
    literature_index,
    load_civic,
    mavedb_score_sets,
    read_labels,
    scan_clinvar,
)
from veritum.benchmarks.variants import Key, hgvs_pro_three
from veritum.collector.conditions import cancer_genes, has_cancer_condition, is_plp, split_clndn
from veritum.ingest.sources import IDCONV_FILE

ONCOGENIC = {"oncogenic", "likely oncogenic"}
INFRAME = {"In_Frame_Del", "In_Frame_Ins"}


@dataclass(frozen=True)
class VariantRow:
    """One variant in one tumor (MAF-style GRCh38 alleles; GRCh37 as in the source MAF)."""

    item_id: str
    cohort: str  # TCGA or PCAWG
    sample_id: str
    cancer_type: str  # collector input code
    oncotree: str
    gene: str
    protein_change: str
    variant_class: str
    exon: int | None
    key: Key
    grch37: tuple[str, int, str, str] | None = None
    hgvsc: str = ""

    def fda_variant(self) -> fda_match.VariantInfo:
        return fda_match.VariantInfo(self.gene, self.protein_change, self.variant_class, self.exon)


def civic_section(evidence_type: str, origin: str) -> str:
    if evidence_type == "Predictive":
        return "therapy"
    if evidence_type == "Predisposing" or "germline" in origin.lower():
        return "germline"
    return "known"


def clinvar_terms(value: str) -> set[str]:
    return {
        t.strip().replace("_", " ").lower() for t in value.replace("/", "|").split("|") if t.strip()
    }


def clinvar_entry(rec: ClinVarRecord, genes: frozenset[str]) -> dict[str, Any]:
    """A ClinVar record as reference rows: one per assertion kind (oncogenicity, somatic clinical
    impact, germline classification), with the section the design gives it."""
    rows: list[dict[str, Any]] = []
    if rec.onc:
        rows.append({"assertion": "oncogenicity", "value": rec.onc, "expected_section": "known"})
    if rec.sci:
        rows.append(
            {"assertion": "somatic_clinical_impact", "value": rec.sci, "expected_section": "known"}
        )
    if rec.clnsig:
        counts = (
            rec.gene in genes
            and is_plp(rec.clnsig.replace("_", " "))
            and has_cancer_condition(split_clndn(rec.clndn))
        )
        rows.append(
            {
                "assertion": "germline",
                "value": rec.clnsig,
                "expected_section": "germline" if counts else None,
            }
        )
    return {
        "source_record_id": f"ClinVar:VCV{int(rec.variation_id):09d}"
        if rec.variation_id.isdigit()
        else rec.variation_id,
        "variation_id": rec.variation_id,
        "gene": rec.gene,
        "origin": rec.origin,
        "conditions": rec.clndn,
        "assertions": rows,
    }


@dataclass
class ReferenceBuilder:
    data_dir: Path
    cache_dir: Path
    genes_for_labels: Iterable[str] = ()
    _clinvar: dict[Key, list[ClinVarRecord]] = field(default_factory=dict)
    _labels_by_gene: dict[str, list[Label]] = field(default_factory=dict)

    def __post_init__(self) -> None:
        cfg = config()
        self.cfg = cfg
        self.civic = load_civic(self.data_dir, cfg["snapshots"]["civic_pinned"])
        self.genes = cancer_genes(self.data_dir)
        self.aliases: dict[str, list[str]] = {k.upper(): v for k, v in cfg["fda_aliases"].items()}
        self.literature = add_idconv(
            add_civicfact_documents(
                literature_index(self.cache_dir / "literature"),
                self.data_dir / "raw" / "civicfact" / "civicfact-2026.06.09" / "data.jsonl.gz",
            ),
            self.data_dir / "raw" / "pmc_idconv" / IDCONV_FILE,
        )

    # ------------------------------------------------------------------ bulk loads

    def load_clinvar(self, keys: set[Key]) -> None:
        path = clinvar_path(self.data_dir, self.cfg["snapshots"]["clinvar_pinned"])
        out: dict[Key, list[ClinVarRecord]] = defaultdict(list)
        for rec in scan_clinvar(path, keys):
            out[rec.key].append(rec)
        self._clinvar = dict(out)

    def load_labels(self, genes: Iterable[str]) -> None:
        wanted = set(genes)
        names = wanted | {a for a, gs in self.aliases.items() if wanted & set(gs)}
        label_dir = self.data_dir / "raw" / "openfda" / "drug-label-2026-11-20"
        labels = fda_match.one_label_per_drug(read_labels(label_dir, names))
        by_gene: dict[str, list[Label]] = defaultdict(list)
        for gene in wanted:
            gnames = fda_match.gene_names(gene, self.aliases)
            for label in labels:
                text = f"{label.indications} {label.limitations}".upper()
                if any(n.upper() in text for n in gnames):
                    by_gene[gene].append(label)
        self._labels_by_gene = dict(by_gene)

    # ------------------------------------------------------------------ per source

    def civic_items(self, row: VariantRow) -> pd.DataFrame:
        """Items of the exact variant (used by the selection, unchanged since v1)."""
        ids = self.civic.variant_ids(row.gene, row.protein_change, row.grch37)
        return self.civic.items(ids)

    def civic_leveled(self, row: VariantRow) -> pd.DataFrame:
        """Items of the exact variant and of CIViC variants written for its residue, exon or
        mutation type, each with `match_level` and `matched_variant` (v3 references)."""
        ids = self.civic.variant_ids(row.gene, row.protein_change, row.grch37)
        broader = self.civic.broader_ids(row.gene, row.protein_change, row.variant_class, row.exon)
        return self.civic.leveled_items(ids, broader)

    def clinvar_records(self, row: VariantRow) -> list[ClinVarRecord]:
        return self._clinvar.get(row.key, [])

    def fda(self, row: VariantRow) -> list[fda_match.FdaMatch]:
        labels = self._labels_by_gene.get(row.gene, [])
        return fda_match.match_labels(labels, row.fda_variant(), self.aliases) if labels else []

    # ------------------------------------------------------------------ the record

    def references(self, row: VariantRow) -> dict[str, Any]:
        items = self.civic_leveled(row)
        civic = [
            {
                "source_record_id": f"CIViC:EID{r.evidence_id}",
                "match_level": r.match_level,
                "matched_variant": r.matched_variant,
                "evidence_type": r.evidence_type,
                "direction": r.evidence_direction,
                "significance": r.significance,
                "level": r.evidence_level,
                "disease": r.disease,
                "therapies": r.therapies if isinstance(r.therapies, str) else "",
                "molecular_profile": r.molecular_profile,
                "variant_origin": r.variant_origin,
                "pmid": r.citation_id if r.source_type == "PubMed" else "",
                "expected_section": civic_section(str(r.evidence_type), str(r.variant_origin)),
            }
            for r in items.itertuples(index=False)
        ]
        clinvar = [clinvar_entry(rec, self.genes) for rec in self.clinvar_records(row)]
        hotspots = [
            {
                "source_record_id": h.record_id,
                "listed_change": self._listed(h.variants, row),
                "expected_section": "known",
            }
            for h in hotspot_matches(
                self.data_dir, row.gene, row.protein_change, row.variant_class in INFRAME
            )
        ]
        mave = mavedb_score_sets(
            self.cache_dir / "mavedb", row.gene, hgvs_pro_three(row.protein_change)
        )
        mavedb = {**mave, "expected_section": "measured"}
        g_status, g_fields = gnomad_lookup(self.data_dir, row.key)
        gnomad = {"status": g_status, "fields": g_fields, "expected_section": "population"}
        fda = [{**m.row(), "expected_section": "therapy"} for m in self.fda(row)]
        return {
            "civic": civic,
            "clinvar": clinvar,
            "hotspots": hotspots,
            "mavedb": mavedb,
            "gnomad": gnomad,
            "fda": fda,
            "literature": self.literature_refs(civic),
        }

    @staticmethod
    def _listed(variants: dict[str, int], row: VariantRow) -> bool:
        pc = row.protein_change
        return bool(pc) and (pc[-1:] in variants or pc in variants)

    def literature_refs(self, civic: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """CIViC PMIDs with open-access status from local sources (the literature cache,
        CIViC-Fact's document records and the saved PMC ID Converter answer): `pmc_cc` (a PMC
        copy under a Creative Commons or CC0 license), `pmc` (a PMC copy, license not known to
        be CC: free to read, e.g. an author manuscript), `no_pmc` (record known, no PMC copy) or
        `unknown` (in no source)."""
        out = []
        levels: dict[str, list[str]] = defaultdict(list)
        for c in civic:
            if c["pmid"]:
                levels[c["pmid"]].append(c.get("match_level", "exact"))
        for pmid in sorted(levels, key=int):
            info = self.literature.get(pmid)
            if info is None:
                oa = "unknown"
            elif info.pmcid and info.license:
                oa = "pmc_cc"
            elif info.pmcid:
                oa = "pmc"
            else:
                oa = "no_pmc" if info.seen else "unknown"
            out.append(
                {
                    "pmid": pmid,
                    "match_level": best_level(levels[pmid]),
                    "open_access": oa,
                    "pmcid": info.pmcid if info else "",
                    "pub_date": (info.date or info.year) if info else "",
                }
            )
        return out


def summary_counts(refs: dict[str, Any]) -> dict[str, int]:
    """Reference-record counts of one variant (expected lines only)."""
    clinvar_rows = sum(
        1 for c in refs["clinvar"] for a in c["assertions"] if a["expected_section"] is not None
    )
    return {
        "civic": len(refs["civic"]),
        "clinvar": clinvar_rows,
        "hotspots": len(refs["hotspots"]),
        "mavedb": len(refs["mavedb"].get("sets", [])),
        "gnomad": 1 if refs["gnomad"]["status"] == "found" else 0,
        "fda": len(refs["fda"]),
        "literature_pmids": len(refs["literature"]),
    }


def is_oncogenic_onc(value: str) -> bool:
    return bool(clinvar_terms(value) & ONCOGENIC)
