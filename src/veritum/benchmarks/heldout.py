"""Time-held-out set, and therapy and resistance references; own code.

Time-held-out: CIViC evidence items accepted after the pinned nightly-2026-11-07 (new evidence
IDs in the label-only nightlies of 2026-11-19 and 2026-11-21) and ClinVar records new or
reclassified between 20261101 and the label-only release of 2026-11-15, kept when their variant
is seen in the TCGA or PCAWG open tiers. "Found before curators" needs the collector's
literature search; the evaluation set records each item's PMID, publication date and whether
the paper predates the pinned snapshot.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from functools import cache
from pathlib import Path
from typing import Any

import pandas as pd
import pyarrow.parquet as pq
import yaml

from veritum.benchmarks.references import VariantRow
from veritum.benchmarks.selection import DISEASE_MAP, disease_groups, resistance_rows
from veritum.benchmarks.sources import (
    Civic,
    PubMedInfo,
    _info,
    clinvar_path,
    config,
    load_civic,
)
from veritum.benchmarks.variants import Key, chrom_name, vcf_to_maf
from veritum.tools import drugs

RESISTANCE = {"Resistance", "Reduced Sensitivity"}


# --------------------------------------------------------------------------------- CIViC new


def new_civic_items(data_dir: Path) -> pd.DataFrame:
    """Accepted items in a label-only nightly whose evidence ID is not accepted in the pin,
    with the label-only release where each first appears."""
    snaps = config()["snapshots"]
    pinned = load_civic(data_dir, snaps["civic_pinned"])
    seen = set(pinned.evidence["evidence_id"])
    frames = []
    for release, date in sorted(snaps["civic_label_only"].items(), key=lambda kv: kv[1]):
        civic = load_civic(data_dir, release)
        new = civic.evidence[~civic.evidence["evidence_id"].isin(seen)].copy()
        new["first_release"] = release
        new["first_release_date"] = date
        seen |= set(new["evidence_id"])
        frames.append(new)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def item_variants(civic: Civic, molecular_profile_id: str) -> pd.DataFrame:
    """Variants (gene, name, GRCh37 alleles) of one molecular profile."""
    mp = civic.profiles[civic.profiles["molecular_profile_id"] == molecular_profile_id]
    ids: set[str] = set()
    for value in mp["variant_ids"].dropna():
        ids |= {v.strip() for v in str(value).split(",")}
    return civic.variants[civic.variants["variant_id"].isin(ids)]


def citation_year(citation: object) -> str:
    m = re.search(r"(\d{4})\s*$", str(citation or ""))
    return m.group(1) if m else ""


def published_before(pub_date: str, cutoff: str) -> str:
    """yes / no / unknown (a year-only date in the cutoff's year is unknown)."""
    if not pub_date:
        return "unknown"
    if len(pub_date) == 4:
        if pub_date < cutoff[:4]:
            return "yes"
        return "no" if pub_date > cutoff[:4] else "unknown"
    return "yes" if pub_date < cutoff else "no"


def civic_heldout(
    data_dir: Path,
    tcga_changes: set[tuple[str, str]],
    pcawg_changes: set[tuple[str, str]],
    tcga_grch37: set[tuple[str, int, str, str]],
    literature: dict[str, PubMedInfo],
) -> list[dict[str, Any]]:
    """New CIViC items whose molecular profile has a variant seen in TCGA or PCAWG (gene +
    protein change, or GRCh37 alleles for TCGA)."""
    snaps = config()["snapshots"]
    new = new_civic_items(data_dir)
    out = []
    for item in new.itertuples(index=False):
        civic = load_civic(data_dir, str(item.first_release))
        variants = item_variants(civic, str(item.molecular_profile_id))
        names, tcga, pcawg = [], 0, 0
        for v in variants.itertuples(index=False):
            gene, name = str(v.feature_name), str(v.variant)
            names.append(f"{gene} {name}")
            coord = None
            if isinstance(v.start, str) and v.start.isdigit():
                ref = v.reference_bases if isinstance(v.reference_bases, str) else "-"
                alt = v.variant_bases if isinstance(v.variant_bases, str) else "-"
                coord = (chrom_name(v.chromosome), int(v.start), ref, alt)
            if (gene, name) in tcga_changes or (coord is not None and coord in tcga_grch37):
                tcga += 1
            if (gene, name) in pcawg_changes:
                pcawg += 1
        if not (tcga or pcawg):
            continue
        pmid = str(item.citation_id) if item.source_type == "PubMed" else ""
        info = literature.get(pmid)
        pub = (
            (info.date or info.year)
            if info and (info.date or info.year)
            else citation_year(item.citation)
        )
        out.append(
            {
                "set": "time_held_out",
                "source": "CIViC",
                "item_id": f"CIViC:EID{item.evidence_id}",
                "first_release": item.first_release,
                "first_release_date": item.first_release_date,
                "molecular_profile": item.molecular_profile,
                "variants": "; ".join(names),
                "evidence_type": item.evidence_type,
                "direction": item.evidence_direction,
                "significance": item.significance,
                "level": item.evidence_level,
                "disease": item.disease,
                "therapies": item.therapies if isinstance(item.therapies, str) else "",
                "variant_origin": item.variant_origin,
                "pmid": pmid,
                "citation": item.citation,
                "pub_date": pub,
                "pub_date_source": "pubmed_cache"
                if info and (info.date or info.year)
                else "civic_citation_year",
                "published_before_pin": published_before(pub, snaps["civic_pinned_date"]),
                "seen_in_tcga": tcga > 0,
                "seen_in_pcawg": pcawg > 0,
            }
        )
    return out


# ----------------------------------------------------------------------------- ClinVar changes


def _classes(path: Path) -> Iterable[tuple[str, Key, str, str, str, str, str]]:
    import gzip

    with gzip.open(path, "rt", encoding="utf-8") as fh:
        for line in fh:
            if line.startswith("#"):
                continue
            chrom, pos, vid, ref, alt, _q, _f, info = line.rstrip("\n").split("\t")[:8]
            if not re.fullmatch(r"[ACGTN]+", alt):
                continue
            f = _info(info)
            yield (
                vid,
                vcf_to_maf(chrom, int(pos), ref, alt),
                f.get("GENEINFO", "").split(":")[0],
                f.get("CLNSIG", ""),
                f.get("ONC", ""),
                f.get("SCI", ""),
                f.get("CLNDN", ""),
            )


def clinvar_changes(data_dir: Path) -> list[dict[str, Any]]:
    """Records new in, or with another germline / oncogenicity / somatic-impact classification
    in, the label-only ClinVar release than in the pinned one."""
    snaps = config()["snapshots"]
    pinned: dict[str, str] = {}
    for vid, _key, _gene, clnsig, onc, sci, _dn in _classes(
        clinvar_path(data_dir, snaps["clinvar_pinned"])
    ):
        pinned[vid] = f"{clnsig}\t{onc}\t{sci}"
    out = []
    release = next(iter(snaps["clinvar_label_only"]))
    for vid, key, gene, clnsig, onc, sci, dn in _classes(clinvar_path(data_dir, release)):
        now = f"{clnsig}\t{onc}\t{sci}"
        before = pinned.get(vid)
        if before == now:
            continue
        old = before.split("\t") if before is not None else ["", "", ""]
        out.append(
            {
                "variation_id": vid,
                "key": key,
                "gene": gene,
                "conditions": dn,
                "change": "new_record" if before is None else "reclassified",
                "old_clnsig": old[0],
                "old_onc": old[1],
                "old_sci": old[2],
                "new_clnsig": clnsig,
                "new_onc": onc,
                "new_sci": sci,
            }
        )
    return out


def seen_keys(data_dir: Path, keys: set[Key]) -> tuple[set[Key], set[Key]]:
    """Which keys occur in the TCGA (any call) and PCAWG open-tier tables (GRCh38 MAF style)."""
    tcga = pd.read_parquet(
        data_dir / "processed" / "tcga_mutations.parquet",
        columns=["chrom_38", "start_38", "ref_38", "alt_38"],
    )
    starts = sorted({k.start for k in keys})
    tcga = tcga[tcga["start_38"].isin(starts)]
    in_tcga = {
        Key(chrom_name(r.chrom_38), int(r.start_38), str(r.ref_38), str(r.alt_38))
        for r in tcga.itertuples(index=False)
    } & keys
    pc = pq.read_table(
        data_dir / "processed" / "pcawg_mutations.parquet",
        columns=["chrom_38", "start_38", "ref_38", "alt_38"],
        filters=[("start_38", "in", starts)],
    ).to_pandas()
    in_pcawg = {
        Key(chrom_name(r.chrom_38), int(r.start_38), str(r.ref_38), str(r.alt_38))
        for r in pc.itertuples(index=False)
    } & keys
    return in_tcga, in_pcawg


def clinvar_heldout(data_dir: Path) -> tuple[list[dict[str, Any]], int]:
    """(changes for variants seen in TCGA or PCAWG, all changes)."""
    changes = clinvar_changes(data_dir)
    keys = {c["key"] for c in changes}
    in_tcga, in_pcawg = seen_keys(data_dir, keys)
    out = []
    for c in changes:
        if c["key"] in in_tcga or c["key"] in in_pcawg:
            out.append(
                {
                    **c,
                    "set": "time_held_out",
                    "source": "ClinVar",
                    "item_id": f"ClinVar:{c['variation_id']}",
                    "key": c["key"].text(),
                    "seen_in_tcga": c["key"] in in_tcga,
                    "seen_in_pcawg": c["key"] in in_pcawg,
                }
            )
    return out, len(changes)


# --------------------------------------------------------------------------- therapy


@cache
def doid_groups() -> dict[str, set[str]]:
    doids = yaml.safe_load(DISEASE_MAP.read_text(encoding="utf-8"))["doids"]
    return {str(k): set(v.get("groups") or []) for k, v in doids.items()}


def cancer_type_match(row: VariantRow, groups: set[str], all_groups: dict[str, set[str]]) -> str:
    codes = set().union(*(all_groups.get(g, set()) for g in groups)) if groups else set()
    return "same" if row.cancer_type in codes or row.oncotree in codes else "other"


def is_conditional_profile(profile: str) -> bool:
    """A CIViC complex molecular profile that needs another alteration too ("A AND B", also
    "A AND NOT B"): the collector shows its items as `not_assessed`, and since v4 its
    resistance items form the `conditional_resistance` group. "A OR B" profiles are
    alternatives, each enough on its own, and stay ordinary items."""
    return " AND " in str(profile or "")


def other_alterations(profile: str, matched_variant: str) -> list[str]:
    """The alterations of an "A AND B" profile other than the one the variant matched,
    as CIViC writes them ("EGFR T790M AND EGFR C797S", "EGFR T790M" -> ["EGFR C797S"])."""
    parts = [" ".join(p.split()) for p in str(profile or "").split(" AND ")]
    mine = " ".join(str(matched_variant or "").split()).lower()
    return [p for p in parts if p and p.lower() != mine]


def _resistance_items(civic_items: pd.DataFrame) -> pd.DataFrame:
    return civic_items[
        (civic_items["evidence_type"] == "Predictive")
        & civic_items["significance"].isin(RESISTANCE)
        & (civic_items["evidence_direction"] == "Supports")
    ]


def _item_therapies(item: Any) -> list[str]:
    """Normalized therapy entries of a CIViC item, as the collector writes them: a combination
    (or a sequential regimen) is one entry, substitutes are separate entries."""
    names = [d.strip() for d in str(item.therapies or "").split(",") if d.strip()]
    interaction = getattr(item, "therapy_interaction_type", None)
    return drugs.civic_therapies(names, interaction if isinstance(interaction, str) else None)


def resistance_triples(row: VariantRow, civic_items: pd.DataFrame) -> list[dict[str, Any]]:
    """(variant, cancer type, therapy) triples: accepted CIViC Resistance / Reduced Sensitivity
    items that Support it (pinned release; since v3 also items for its residue, exon or
    mutation type, each with its `match_level`), and FDA not-indicated rows of the resistance
    rule table (`match_level` from the rule's variant class).

    v4: items on "A AND B" profiles are left out (`conditional_resistance` holds them),
    and the therapy is the normalized entry (`tools.drugs`; a combination as a whole, as the
    collector writes it), in `therapy` and, for readers of v3 records, `drug`."""
    all_groups = disease_groups()
    doids = doid_groups()
    out = []
    for item in _resistance_items(civic_items).itertuples(index=False):
        if is_conditional_profile(str(item.molecular_profile)):
            continue
        match = cancer_type_match(row, doids.get(str(item.doid), set()), all_groups)
        for therapy in _item_therapies(item):
            out.append(
                {
                    "item_id": row.item_id,
                    "cancer_type": row.cancer_type,
                    "drug": therapy,
                    "therapy": therapy,
                    "source": "CIViC",
                    "source_record_id": f"CIViC:EID{item.evidence_id}",
                    "disease": item.disease,
                    "cancer_type_match": match,
                    "match_level": getattr(item, "match_level", "exact"),
                }
            )
    rules = resistance_rows()
    altering = row.protein_change != ""
    for rule in rules:
        if rule["gene"] != row.gene or not rule.get("not_indicated"):
            continue
        v, cls = str(rule["variant"]), rule["variant_class"]
        hit = (
            (cls == "exact" and v == row.protein_change)
            or (cls == "codon" and re.match(rf"^{re.escape(v)}(?!\d)", row.protein_change or ""))
            or (cls == "gene" and altering)
        )
        if not hit:
            continue
        codes = all_groups.get(str(rule["cancer_type"]), set())
        match = "same" if row.cancer_type in codes or row.oncotree in codes else "other"
        for rid in rule["not_indicated"]:
            out.append(
                {
                    "item_id": row.item_id,
                    "cancer_type": row.cancer_type,
                    "drug": drugs.normalize(str(rule["drug"])),
                    "therapy": drugs.normalize(str(rule["drug"])),
                    "source": "FDA (S3 rule table)",
                    "source_record_id": rid,
                    "disease": rule["cancer_type"],
                    "cancer_type_match": match,
                    "match_level": cls,
                }
            )
    return out


def conditional_resistance(row: VariantRow, civic_items: pd.DataFrame) -> list[dict[str, Any]]:
    """v4: CIViC Resistance / Reduced Sensitivity items (Supports) on "A AND B" profiles,
    which apply only together with the other alterations named: one record per item and
    therapy entry, with the other alterations as CIViC writes them."""
    all_groups = disease_groups()
    doids = doid_groups()
    out = []
    for item in _resistance_items(civic_items).itertuples(index=False):
        profile = str(item.molecular_profile)
        if not is_conditional_profile(profile):
            continue
        matched = str(getattr(item, "matched_variant", "") or "")
        match = cancer_type_match(row, doids.get(str(item.doid), set()), all_groups)
        for therapy in _item_therapies(item):
            out.append(
                {
                    "item_id": row.item_id,
                    "cancer_type": row.cancer_type,
                    "therapy": therapy,
                    "source": "CIViC",
                    "source_record_id": f"CIViC:EID{item.evidence_id}",
                    "molecular_profile": profile,
                    "other_alterations": other_alterations(profile, matched),
                    "disease": item.disease,
                    "cancer_type_match": match,
                    "match_level": getattr(item, "match_level", "exact"),
                }
            )
    return out


def new_therapy_items(
    row: VariantRow, new_items: pd.DataFrame, data_dir: Path
) -> list[dict[str, Any]]:
    """CIViC Predictive items accepted after the pin whose molecular profile has this variant."""
    out = []
    pred = new_items[new_items["evidence_type"] == "Predictive"]
    for item in pred.itertuples(index=False):
        civic = load_civic(data_dir, str(item.first_release))
        ids = civic.variant_ids(row.gene, row.protein_change, row.grch37)
        mps: set[str] = set()
        for vid in ids:
            mps |= civic._profiles_of.get(vid, set())
        if str(item.molecular_profile_id) in mps:
            out.append(
                {
                    "source_record_id": f"CIViC:EID{item.evidence_id}",
                    "first_release": item.first_release,
                    "significance": item.significance,
                    "direction": item.evidence_direction,
                    "therapies": item.therapies,
                    "disease": item.disease,
                }
            )
    return out


def change_sets(
    data_dir: Path,
) -> tuple[set[tuple[str, str]], set[tuple[str, str]], set[tuple[str, int, str, str]]]:
    """(gene, protein change) pairs in TCGA and PCAWG, and TCGA GRCh37 alleles."""
    tcga = pd.read_parquet(
        data_dir / "processed" / "tcga_mutations.parquet",
        columns=[
            "Hugo_Symbol",
            "HGVSp_Short",
            "Chromosome",
            "Start_Position",
            "Reference_Allele",
            "Tumor_Seq_Allele2",
        ],
    )
    pcs = tcga["HGVSp_Short"].fillna("").str.removeprefix("p.")
    tcga_changes = set(zip(tcga["Hugo_Symbol"], pcs, strict=True))
    grch37 = {
        (f"chr{c}", int(s), str(r), str(a))
        for c, s, r, a in zip(
            tcga["Chromosome"],
            tcga["Start_Position"],
            tcga["Reference_Allele"],
            tcga["Tumor_Seq_Allele2"],
            strict=True,
        )
    }
    pc = pd.read_parquet(
        data_dir / "processed" / "knowledge" / "pcawg_protein_changes.parquet",
        columns=["Hugo_Symbol", "protein_change"],
    )
    pcawg_changes = set(
        zip(pc["Hugo_Symbol"], pc["protein_change"].fillna("").str.removeprefix("p."), strict=True)
    )
    return tcga_changes, pcawg_changes, grch37


__all__ = [
    "civic_heldout",
    "clinvar_heldout",
    "resistance_triples",
    "conditional_resistance",
    "new_therapy_items",
]
