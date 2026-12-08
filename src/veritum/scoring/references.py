"""The frozen reference records (v4) and the reporting files the scorer reads.

`data/benchmark/s4/`: references.jsonl (per item: CIViC items by match level, ClinVar records,
Hotspots entries, MaveDB status and score sets, gnomAD status, FDA label matches (v2-fixed
matcher), CIViC PMIDs, therapy and resistance triples), oa_status_v3.json (open-access status of
the PMIDs, outside the freeze), horak.jsonl and heldout.jsonl (correctness sets).
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from functools import cache
from pathlib import Path
from typing import Any

from veritum.scoring.records import reference_key

CODE_RETRIEVABLE = ("civic", "clinvar", "hotspots", "mavedb", "gnomad", "fda")


@dataclass(frozen=True)
class RefRecord:
    """One reference record with its key and the group it is reported in."""

    source: str  # civic | clinvar | hotspots | mavedb | gnomad | fda | literature
    key: str
    level: str = "exact"  # CIViC/literature: exact | codon | exon | class; FDA: its level
    detail: dict[str, Any] = field(default_factory=dict, compare=False, hash=False)

    @property
    def exact(self) -> bool:
        return self.level == "exact"


def _jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


@cache
def load_references(folder: Path) -> dict[str, dict[str, Any]]:
    """item_id -> references (references.jsonl)."""
    return {r["item_id"]: r["references"] for r in _jsonl(folder / "references.jsonl")}


@cache
def oa_status(folder: Path) -> dict[str, str]:
    """PMID -> open-access status (pmc / no_pmc / unknown)."""
    path = folder / "oa_status_v3.json"
    if not path.is_file():
        return {}
    data = json.loads(path.read_text(encoding="utf-8"))
    return {str(k): str(v) for k, v in (data.get("status_by_pmid") or {}).items()}


def ref_records(refs: dict[str, Any]) -> list[RefRecord]:
    """Every scorable reference record of one item."""
    out: list[RefRecord] = []
    for rec in refs.get("civic") or []:
        key = reference_key("civic", rec)
        if key:
            out.append(RefRecord("civic", key, str(rec.get("match_level") or "exact"), rec))
    for rec in refs.get("clinvar") or []:
        key = reference_key("clinvar", rec)
        expected = [a for a in rec.get("assertions") or [] if a.get("expected_section")]
        if key and expected:
            out.append(RefRecord("clinvar", key, "exact", rec))
    for rec in refs.get("hotspots") or []:
        key = reference_key("hotspots", rec)
        if key:
            out.append(RefRecord("hotspots", key, "exact", rec))
    mave = refs.get("mavedb") or {}
    if mave.get("status") == "found":
        for urn in mave.get("sets") or []:
            out.append(RefRecord("mavedb", f"mavedb:{str(urn).replace('urn:mavedb:', '').lower()}"))
    gnomad = refs.get("gnomad") or {}
    if gnomad.get("status") == "found":
        out.append(RefRecord("gnomad", "gnomad:found"))
    for rec in refs.get("fda") or []:
        key = reference_key("fda", rec)
        if key:
            out.append(RefRecord("fda", key, str(rec.get("level") or "gene"), rec))
    for rec in refs.get("literature") or []:
        key = reference_key("literature", rec)
        if key:
            out.append(RefRecord("literature", key, str(rec.get("match_level") or "exact"), rec))
    # one record per key and source (CIViC items sharing an EID cannot happen; FDA rows can)
    seen: set[tuple[str, str]] = set()
    unique = []
    for r in out:
        if (r.source, r.key) not in seen:
            seen.add((r.source, r.key))
            unique.append(r)
    return unique


def mavedb_known(refs: dict[str, Any]) -> bool:
    """MaveDB status known (found or not_found): only these variants count for MaveDB."""
    return str((refs.get("mavedb") or {}).get("status")) in ("found", "not_found")


def resistance_triples(refs: dict[str, Any], same_only: bool = True) -> list[dict[str, Any]]:
    """Single-alteration resistance triples (v4: "A AND B" profiles are in
    `conditional_items`; with v3 references they are left out here by the same rule)."""
    triples = [
        t
        for t in (refs.get("therapy") or {}).get("resistance_triples") or []
        if str(t.get("source_record_id")) not in _conditional_ids(refs)
    ]
    return [t for t in triples if not same_only or t.get("cancer_type_match") == "same"]


def _conditional_ids(refs: dict[str, Any]) -> set[str]:
    """CIViC record IDs on "A AND B" profiles (from the v4 group, or the v3 CIViC items)."""
    out = {str(c.get("source_record_id")) for c in conditional_items(refs, same_only=False)}
    for c in refs.get("civic") or []:
        if " AND " in str(c.get("molecular_profile") or ""):
            out.add(str(c.get("source_record_id")))
    return out


def conditional_items(refs: dict[str, Any], same_only: bool = True) -> list[dict[str, Any]]:
    """v4 `conditional_resistance`: resistance items on "A AND B" profiles, which apply only
    together with the other alterations named."""
    items = list((refs.get("therapy") or {}).get("conditional_resistance") or [])
    return [c for c in items if not same_only or c.get("cancer_type_match") == "same"]


def triple_therapy(triple: dict[str, Any]) -> str:
    """The triple's therapy entry (v4 `therapy`; a v3 record's `drug`)."""
    return str(triple.get("therapy") or triple.get("drug") or "")


def variant_key(chrom: str, pos: int | str, ref: str, alt: str) -> str:
    return f"{chrom}:{pos}:{ref}:{alt}"


@cache
def horak_truth(folder: Path) -> dict[str, dict[str, Any]]:
    """GRCh38 MAF-style key -> Horak row (expert oncogenicity class, points)."""
    path = folder / "horak.jsonl"
    if not path.is_file():
        return {}
    return {
        variant_key(r["chrom"], r["start"], r["ref"], r["alt"]): r
        for r in _jsonl(path)
        if r.get("liftover_status") == "ok"
    }


@cache
def heldout_clinvar(folder: Path) -> dict[str, dict[str, Any]]:
    """MAF-style key -> time-held-out ClinVar record with a new oncogenicity class."""
    path = folder / "heldout.jsonl"
    if not path.is_file():
        return {}
    return {
        str(r["key"]): r
        for r in _jsonl(path)
        if r.get("source") == "ClinVar" and r.get("new_onc") and r.get("key")
    }
