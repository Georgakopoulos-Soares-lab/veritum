"""ClinVar lookups against a dated GRCh38 VCF snapshot. Evidence type: known.

Each snapshot VCF is indexed once (MAF-style alleles, see `vcf_to_maf`). The VCF has no
"last evaluated" date (only the tab-delimited variant_summary file does), so `last_evaluated`
is always null and says why.
"""

from __future__ import annotations

import datetime as dt
import gzip
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pyarrow as pa

from veritum.tools.base import ToolContext, ToolResult, call_as_of, evidence_draft, run_tool
from veritum.tools.index import KEY, build_sorted_index, open_index
from veritum.tools.snapshots import Snapshot, select_snapshot, snapshots
from veritum.tools.variants import CHROM_INDEX, VariantQuery, vcf_to_maf

TOOL = "clinvar_lookup"
CODE_VERSION = "1"
SOURCE = "clinvar"
INFO_FIELDS = (
    "CLNSIG",
    "CLNREVSTAT",
    "CLNDN",
    "ONC",
    "ONCREVSTAT",
    "ONCDN",
    "SCI",
    "SCIREVSTAT",
    "SCIDN",
    "GENEINFO",
    "MC",
    "ORIGIN",
    "CLNVC",
)
# Review status -> gold stars (ClinVar's own scale).
STARS = {
    "practice_guideline": 4,
    "reviewed_by_expert_panel": 3,
    "criteria_provided,_multiple_submitters,_no_conflicts": 2,
    "criteria_provided,_multiple_submitters": 2,
    "criteria_provided,_single_submitter": 1,
    "criteria_provided,_conflicting_classifications": 1,
    "criteria_provided,_conflicting_interpretations": 1,
}
LAST_EVALUATED_NOTE = "not in the ClinVar VCF (only in variant_summary); not loaded"
BATCH = 250_000


def index_path(ctx: ToolContext, snap: Snapshot) -> Path:
    sha = ctx.data_sha(SOURCE, snap.path())[:12]
    return ctx.processed(f"knowledge/clinvar_{snap.release}.{sha}.parquet")


def _ucsc(chrom: str) -> str | None:
    name = "chrM" if chrom in ("MT", "M") else f"chr{chrom}"
    return name if name in CHROM_INDEX else None


def _vcf_tables(path: Path) -> Iterator[pa.Table]:
    columns: dict[str, list[Any]] = {}

    def reset() -> None:
        columns.clear()
        for name in (KEY, "chrom", "pos", "ref", "alt", "vcf_pos", "vcf_ref", "vcf_alt"):
            columns[name] = []
        columns["variation_id"] = []
        for name in INFO_FIELDS:
            columns[name] = []

    reset()
    with gzip.open(path, "rt", encoding="utf-8") as fh:
        for line in fh:
            if line.startswith("#"):
                continue
            chrom_raw, pos_s, vid, ref, alt, _q, _f, info = line.rstrip("\n").split("\t")[:8]
            chrom = _ucsc(chrom_raw)
            if chrom is None or alt in (".", "") or not ref.isalpha() or not alt.isalpha():
                continue
            pos, mref, malt = vcf_to_maf(int(pos_s), ref, alt)
            fields = dict(kv.split("=", 1) for kv in info.split(";") if "=" in kv)
            columns[KEY].append((CHROM_INDEX[chrom] << 32) + pos)
            columns["chrom"].append(chrom)
            columns["pos"].append(pos)
            columns["ref"].append(mref)
            columns["alt"].append(malt)
            columns["vcf_pos"].append(int(pos_s))
            columns["vcf_ref"].append(ref)
            columns["vcf_alt"].append(alt)
            columns["variation_id"].append(vid)
            for name in INFO_FIELDS:
                columns[name].append(fields.get(name))
            if len(columns[KEY]) >= BATCH:
                yield _table(columns)
                reset()
    if columns[KEY]:
        yield _table(columns)


def _table(columns: dict[str, list[Any]]) -> pa.Table:
    types = {KEY: pa.int64(), "pos": pa.int64(), "vcf_pos": pa.int64()}
    return pa.table({k: pa.array(v, types.get(k, pa.string())) for k, v in columns.items()})


def build_index(ctx: ToolContext, snap: Snapshot) -> tuple[Path, int]:
    out = index_path(ctx, snap)
    out.parent.mkdir(parents=True, exist_ok=True)
    return out, build_sorted_index(_vcf_tables(ctx.raw(SOURCE, snap.path())), out)


def build_all_indexes(ctx: ToolContext) -> list[tuple[Path, int]]:
    return [build_index(ctx, snap) for snap in snapshots()["clinvar"]]


def _text(value: str | None) -> str | None:
    return None if value is None else value.replace("_", " ")


def _assertion(
    sig: str | None, revstat: str | None, conditions: str | None
) -> dict[str, Any] | None:
    if sig is None:
        return None
    return {
        "classification": _text(sig),
        "review_status": _text(revstat),
        "stars": STARS.get(revstat or "", 0),
        "conditions": [_text(c) for c in (conditions or "").split("|") if c],
    }


def _record(row: dict[str, Any]) -> dict[str, Any]:
    return {
        "variation_id": row["variation_id"],
        "germline": _assertion(row["CLNSIG"], row["CLNREVSTAT"], row["CLNDN"]),
        "oncogenicity": _assertion(row["ONC"], row["ONCREVSTAT"], row["ONCDN"]),
        "somatic_clinical_impact": _assertion(row["SCI"], row["SCIREVSTAT"], row["SCIDN"]),
        "genes": [g.split(":")[0] for g in (row["GENEINFO"] or "").split("|") if g],
        "molecular_consequences": [m.split("|")[-1] for m in (row["MC"] or "").split(",") if m],
        "variant_type": _text(row["CLNVC"]),
        "vcf": f"{row['chrom']}:{row['vcf_pos']} {row['vcf_ref']}>{row['vcf_alt']}",
        "last_evaluated": None,
        "last_evaluated_note": LAST_EVALUATED_NOTE,
    }


def _describe(rec: dict[str, Any]) -> str:
    parts = []
    for label, key in (
        ("germline", "germline"),
        ("oncogenicity", "oncogenicity"),
        ("somatic clinical impact", "somatic_clinical_impact"),
    ):
        a = rec[key]
        if a is not None:
            parts.append(f"{label}: {a['classification']} ({a['stars']}★, {a['review_status']})")
    return f"ClinVar VariationID {rec['variation_id']}: " + "; ".join(parts)


def lookup(ctx: ToolContext, variant: VariantQuery, snap: Snapshot) -> dict[str, Any]:
    """Outputs for one variant in one snapshot (the computation behind `clinvar_lookup`)."""
    rows = open_index(index_path(ctx, snap)).lookup(variant.key).to_pylist()
    hits = [r for r in rows if r["ref"] == variant.ref and r["alt"] == variant.alt]
    base: dict[str, Any] = {
        "query": variant.label(),
        "snapshot": {"date": snap.date.isoformat(), "release": snap.release},
    }
    if not hits:
        return {
            **base,
            "status": "not_found",
            "reason": "no ClinVar record with this exact allele in the snapshot",
            "evidence": [],
        }
    records = [_record(r) for r in hits]
    return {
        **base,
        "status": "found",
        "records": records,
        "evidence": [
            evidence_draft(
                "ClinVar",
                rec["variation_id"],
                "known",
                _describe(rec) + f" [snapshot {snap.date.isoformat()}]",
                value=(
                    rec["germline"] or rec["oncogenicity"] or rec["somatic_clinical_impact"] or {}
                ).get("classification"),
            )
            for rec in records
        ],
    }


def clinvar_lookup(
    ctx: ToolContext, variant: VariantQuery, as_of: dt.date | str | None = None
) -> ToolResult:
    as_of = call_as_of(ctx, as_of)
    snap = select_snapshot("clinvar", as_of)
    version = f"{TOOL}/{CODE_VERSION}+{snap.label}+{ctx.data_version(SOURCE, snap.path())}"
    inputs = {
        "variant": variant.model_dump(),
        "as_of": None if as_of is None else str(as_of),
    }
    return run_tool(
        ctx, TOOL, version, inputs, lambda: lookup(ctx, variant, snap), snapshot_date=snap.date
    )
