"""CIViC evidence lookups against a dated release. Evidence type: known.

The exact variant is matched on GRCh38 coordinates first (CIViC coordinates are mostly GRCh37
and are lifted with the UCSC chain, see ingest/lift.py), and, only if no coordinate match
exists, on gene + protein change (CIViC variant name). The match used is reported.

Since version 2, CIViC variants written for a residue, an exon or a mutation type that
covers the query are matched too (`tools.civic_scope`): level `codon` ("BRAF V600"), `exon`
("EGFR Exon 19 Deletion", with the query's exon on the GENCODE canonical transcript) or `class`
("Truncating Mutation"). Gene-wide variants ("Mutation", "Loss", "Wildtype", expression) are
not matched. Evidence comes from every molecular profile that contains a matched variant
(complex profiles are flagged); each item carries its `match_level` (the best level among the
matched variants in its profile) and the CIViC variant it was matched through. Only accepted
evidence items are returned.
"""

from __future__ import annotations

import datetime as dt
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any

import pandas as pd

from veritum.collector.templates import civic_match
from veritum.ingest.lift import lift_interval, open_chain, reverse_complement
from veritum.tools import civic_scope, fda_labels
from veritum.tools.base import ToolContext, ToolResult, call_as_of, evidence_draft, run_tool
from veritum.tools.civic_scope import CivicLevel, Scope
from veritum.tools.fda_parse import variant_shape
from veritum.tools.snapshots import Snapshot, select_snapshot
from veritum.tools.variants import VariantQuery, normalise_protein_change

TOOL = "civic_lookup"
CODE_VERSION = "2"  # codon, exon and class matches, each item with its match_level
SOURCE = "civic"
CHAIN = ("ucsc_chain", "hg19ToHg38.over.chain.gz")
EVIDENCE_FIELDS = {
    "molecular_profile": "molecular_profile",
    "molecular_profile_id": "molecular_profile_id",
    "evidence_level": "evidence_level",
    "evidence_type": "evidence_type",
    "evidence_direction": "evidence_direction",
    "significance": "significance",
    "disease": "disease",
    "therapies": "therapies",
    "therapy_interaction_type": "therapy_interaction_type",
    "citation_id": "citation_id",
    "source_type": "source_type",
    "citation": "citation",
    "evidence_id": "evidence_id",
    "rating": "rating",
    "variant_origin": "variant_origin",
}


@dataclass(frozen=True)
class CivicRelease:
    variants: pd.DataFrame  # one row per variant, with GRCh38 columns
    profiles: dict[str, list[str]]  # variant_id -> molecular profile ids containing it
    profile_sizes: dict[str, int]  # molecular profile id -> number of variants
    evidence: pd.DataFrame  # accepted evidence items
    # gene -> (variant_id, name, scope) of variants written for a residue, exon or type
    scopes: dict[str, list[tuple[str, str, Scope]]] = field(default_factory=dict)


def _blank(value: object) -> str | None:
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return None
    text = str(value).strip()
    return text or None


def lift_civic_variants(variants: pd.DataFrame, chain_path: Path) -> pd.DataFrame:
    """Add chrom_38/start_38/ref_38/alt_38/coord_status (GRCh37 rows lifted; GRCh38 kept)."""
    chain = open_chain(chain_path)
    out: dict[str, list[Any]] = {k: [] for k in ("chrom_38", "start_38", "ref_38", "alt_38")}
    status: list[str] = []
    for row in variants.itertuples(index=False):
        chrom, start, stop = _blank(row.chromosome), _blank(row.start), _blank(row.stop)
        ref = _blank(row.reference_bases) or "-"
        alt = _blank(row.variant_bases) or "-"
        build = _blank(row.reference_build)
        lifted = None
        if chrom is None or start is None or stop is None or (ref == "-" and alt == "-"):
            status.append("no_coordinates")
        elif build == "GRCh38":
            chrom38 = chrom if chrom.startswith("chr") else f"chr{chrom}"
            lifted = (chrom38, int(start), ref, alt)
            status.append("ok")
        else:
            res = lift_interval(chain, chrom, int(start), int(stop))
            status.append(res.status)
            if res.status == "ok" and res.chrom is not None and res.start is not None:
                if res.strand == "-":
                    ref, alt = reverse_complement(ref) or "-", reverse_complement(alt) or "-"
                lifted = (res.chrom, res.start, ref, alt)
        for k, value in zip(out, lifted or (None, None, None, None), strict=True):
            out[k].append(value)
    result = variants.copy()
    for k, values in out.items():
        dtype = "Int64" if k == "start_38" else "str"
        result[k] = pd.Series(values, index=result.index, dtype=dtype)
    result["coord_status"] = status
    return result


@lru_cache(maxsize=8)
def _load(
    variants_path: Path, profiles_path: Path, evidence_path: Path, chain: Path
) -> CivicRelease:
    variants = pd.read_csv(variants_path, sep="\t", dtype=str)
    variants = lift_civic_variants(variants, chain)
    variants["protein_change"] = variants["variant"].map(normalise_protein_change)
    scopes = broader_variants(variants)
    profiles = pd.read_csv(profiles_path, sep="\t", dtype=str)
    by_variant: dict[str, list[str]] = {}
    sizes: dict[str, int] = {}
    for mp_id, ids in zip(profiles["molecular_profile_id"], profiles["variant_ids"], strict=True):
        members = [i.strip() for i in str(ids).split(",") if i.strip() and str(ids) != "nan"]
        sizes[str(mp_id)] = len(members)
        for vid in members:
            by_variant.setdefault(vid, []).append(str(mp_id))
    evidence = pd.read_csv(evidence_path, sep="\t", dtype=str)
    evidence = evidence[evidence["evidence_status"] == "accepted"]
    return CivicRelease(variants, by_variant, sizes, evidence, scopes)


def broader_variants(variants: pd.DataFrame) -> dict[str, list[tuple[str, str, Scope]]]:
    """Gene variants with a codon, exon or class scope, by gene (fusions and factors have
    none)."""
    out: dict[str, list[tuple[str, str, Scope]]] = {}
    for row in variants.itertuples(index=False):
        feature = _blank(getattr(row, "feature_type", "Gene"))
        if feature != "Gene" or _blank(row.gene) is None:
            continue
        scope = civic_scope.scope_of(str(row.variant), _blank(getattr(row, "variant_types", None)))
        if scope is not None:
            out.setdefault(str(row.gene), []).append(
                (str(row.variant_id), " ".join(str(row.variant).split()), scope)
            )
    return out


def load_release(ctx: ToolContext, snap: Snapshot) -> CivicRelease:
    return _load(
        ctx.raw(SOURCE, snap.path("VariantSummaries")),
        ctx.raw(SOURCE, snap.path("MolecularProfileSummaries")),
        ctx.raw(SOURCE, snap.path("ClinicalEvidenceSummaries")),
        ctx.raw(*CHAIN),
    )


def _match_exact(release: CivicRelease, variant: VariantQuery) -> tuple[str | None, pd.DataFrame]:
    v = release.variants
    coord = v[
        (v["chrom_38"] == variant.chrom)
        & (v["start_38"] == variant.pos)
        & (v["ref_38"] == variant.ref)
        & (v["alt_38"] == variant.alt)
    ]
    if len(coord):
        return "coordinates", coord
    if variant.gene and variant.protein_change:
        protein = v[(v["gene"] == variant.gene) & (v["protein_change"] == variant.protein_change)]
        if len(protein):
            return "gene_protein_change", protein
    return None, v.iloc[0:0]


def query_exon(ctx: ToolContext, variant: VariantQuery) -> int | None:
    """Exon (GENCODE canonical transcript) of the query's first changed residue."""
    shape = variant_shape(variant.protein_change)
    if not variant.gene or shape.pos is None or not shape.protein_altering:
        return None
    return fda_labels.exon_of_codon(ctx, variant.gene, shape.pos)


def match_broader(
    release: CivicRelease, variant: VariantQuery, exon: int | None
) -> list[tuple[str, str, CivicLevel]]:
    """(variant_id, name, level) of the gene's CIViC variants whose scope covers the query."""
    if not variant.gene:
        return []
    return [
        (vid, name, scope.level)
        for vid, name, scope in release.scopes.get(variant.gene, [])
        if civic_scope.covers(scope, variant.protein_change, exon)
    ]


def _item(row: dict[str, Any], sizes: dict[str, int]) -> dict[str, Any]:
    item: dict[str, Any] = {k: _blank(row.get(col)) for k, col in EVIDENCE_FIELDS.items()}
    item["therapies"] = [t for t in (item["therapies"] or "").split(",") if t]
    item["rating"] = int(item["rating"]) if item["rating"] else None
    item["complex_profile"] = sizes.get(str(item["molecular_profile_id"]), 1) > 1
    return item


def _describe(item: dict[str, Any]) -> str:
    therapies = f"; therapies: {', '.join(item['therapies'])}" if item["therapies"] else ""
    return (
        f"CIViC EID{item['evidence_id']} ({item['molecular_profile']}; {civic_match(item)}): "
        "level "
        f"{item['evidence_level']} {item['evidence_type']}, {item['evidence_direction']} "
        f"{item['significance']} in {item['disease']}{therapies}"
    )


def lookup(ctx: ToolContext, variant: VariantQuery, snap: Snapshot) -> dict[str, Any]:
    """Outputs for one variant in one release (the computation behind `civic_lookup`)."""
    release = load_release(ctx, snap)
    base: dict[str, Any] = {
        "query": variant.label(),
        "snapshot": {"date": snap.date.isoformat(), "release": snap.release},
    }
    match, matched = _match_exact(release, variant)
    exon = query_exon(ctx, variant) if release.scopes.get(variant.gene or "") else None
    levels: dict[str, tuple[str, CivicLevel]] = {}  # variant_id -> (name, level)
    for row in matched.itertuples(index=False):
        levels[str(row.variant_id)] = (f"{row.gene} {row.variant}", "exact")
    for vid, name, level in match_broader(release, variant, exon):
        levels.setdefault(vid, (f"{variant.gene} {name}", level))
    if not levels:
        return {
            **base,
            "status": "not_found",
            "reason": "no CIViC variant at these coordinates, with this gene and protein change, "
            "or covering it at codon, exon or class level",
            "evidence": [],
        }
    variant_ids = sorted(levels, key=int)
    by_profile: dict[str, list[str]] = {}
    for vid in variant_ids:
        for p in release.profiles.get(vid, []):
            by_profile.setdefault(p, []).append(vid)
    profile_ids = sorted(by_profile, key=int)
    rows = release.evidence[release.evidence["molecular_profile_id"].isin(profile_ids)]
    rows = rows.sort_values("evidence_id", key=lambda s: s.astype(int))
    items = []
    for r in rows.to_dict("records"):
        item = _item(r, release.profile_sizes)
        vids = by_profile[str(item["molecular_profile_id"])]
        via = min(vids, key=lambda i: (civic_scope.LEVELS.index(levels[i][1]), int(i)))
        item["match_level"] = levels[via][1]
        item["matched_variant"] = levels[via][0]
        item["matched_variant_id"] = via
        items.append(item)
    common = {
        **base,
        "match": match or "broader",
        "query_exon": exon,
        "civic_variant_ids": sorted(
            (v for v in variant_ids if levels[v][1] == "exact"), key=int
        ),  # the exact variant, as in version 1
        "matched_variants": [
            {"variant_id": vid, "name": levels[vid][0], "level": levels[vid][1]}
            for vid in variant_ids
        ],
        "molecular_profile_ids": profile_ids,
    }
    if not items:
        return {
            **common,
            "status": "not_found",
            "reason": "CIViC has this variant but no accepted evidence items for it",
            "evidence": [],
        }
    return {
        **common,
        "status": "found",
        "items": items,
        "evidence": [
            evidence_draft(
                "CIViC",
                f"EID{item['evidence_id']}",
                "known",
                _describe(item),
                value=item["evidence_level"],
            )
            for item in items
        ],
    }


def civic_lookup(
    ctx: ToolContext, variant: VariantQuery, as_of: dt.date | str | None = None
) -> ToolResult:
    as_of = call_as_of(ctx, as_of)
    snap = select_snapshot("civic", as_of)
    shas = "+".join(
        ctx.data_version(SOURCE, snap.path(kind))
        for kind in ("VariantSummaries", "MolecularProfileSummaries", "ClinicalEvidenceSummaries")
    )
    version = f"{TOOL}/{CODE_VERSION}+{snap.label}+{shas}"
    inputs = {"variant": variant.model_dump(), "as_of": None if as_of is None else str(as_of)}
    return run_tool(
        ctx, TOOL, version, inputs, lambda: lookup(ctx, variant, snap), snapshot_date=snap.date
    )
