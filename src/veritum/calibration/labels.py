"""Time-frozen labels for calibration v0.

Positives (decision 1): ClinVar ONC Oncogenic / Likely oncogenic and CIViC accepted Oncogenic
evidence that Supports (simple molecular profiles only). Cancer Hotspots is not a label source.
Negatives (decision 2): ClinVar Benign / Likely benign (germline CLNSIG or ONC), and gnomAD v4.1
SNVs with AF_grpmax >= 0.1% (FILTER PASS). All from the 2025-01-06 snapshots.

Scope: SNVs in the Ensembl-canonical CDS of the cancer genes (IntOGen 2024 drivers together with
any gene that has a positive label). Each label is joined to the gene's table of all possible
SNVs (`selection_background` gene tables: AlphaMissense and AVI percentile), so a label whose
reference base does not match GRCh38 is dropped. A variant that is both a positive and a
negative is a conflict and is dropped from that label set.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
from collections.abc import Callable
from functools import cache
from importlib.resources import files
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import yaml

from veritum.calibration.consequence import CLASSES, gene_consequences
from veritum.ingest import gnomad
from veritum.tools import background, civic, clinvar, gencode, intogen
from veritum.tools.background import AtlasRegion
from veritum.tools.base import ToolContext
from veritum.tools.snapshots import Snapshot, select_snapshot

ROLES = ("tumour_suppressor", "oncogene", "other")
KEY_COLUMNS = ["chrom", "pos", "ref", "alt"]
BASES = set("ACGT")


@cache
def settings() -> dict[str, Any]:
    text = (files("veritum.calibration") / "calibration.yaml").read_text(encoding="utf-8")
    data: dict[str, Any] = yaml.safe_load(text)
    return data


def settings_hash() -> str:
    return hashlib.sha256(json.dumps(settings(), sort_keys=True, default=str).encode()).hexdigest()[
        :10
    ]


def label_snapshots() -> dict[str, Snapshot]:
    as_of = settings()["labels"]["as_of"]
    return {"clinvar": select_snapshot("clinvar", as_of), "civic": select_snapshot("civic", as_of)}


def calibration_role(intogen_role: str | None) -> str:
    roles: dict[str, str] = settings()["roles"]
    return roles["not_in_intogen"] if intogen_role is None else roles[intogen_role]


def is_snv(ref: pd.Series, alt: pd.Series) -> pd.Series:
    return ref.isin(BASES) & alt.isin(BASES) & (ref != alt)


# --------------------------------------------------------------------------- sources


def clinvar_labels(path: Path, cfg: dict[str, Any]) -> pd.DataFrame:
    """ClinVar SNVs with a positive (ONC) or negative (CLNSIG or ONC benign) label."""
    cols = ["chrom", "pos", "ref", "alt", "variation_id", "ONC", "CLNSIG"]
    t = pq.read_table(path, columns=cols).to_pandas()
    t = t[is_snv(t["ref"], t["alt"])]
    pos = t["ONC"].isin(cfg["clinvar_positive_onc"])
    neg = t["CLNSIG"].isin(cfg["clinvar_negative"]) | t["ONC"].isin(cfg["clinvar_negative"])
    t = t.assign(pos_clinvar=pos, neg_clinvar=neg)[pos | neg]
    return (
        t.groupby(KEY_COLUMNS, as_index=False)
        .agg(
            pos_clinvar=("pos_clinvar", "any"),
            neg_clinvar=("neg_clinvar", "any"),
            clinvar_id=("variation_id", lambda s: ";".join(sorted(set(map(str, s))))),
        )
        .reset_index(drop=True)
    )


def civic_positives(
    release: civic.CivicRelease, cfg: dict[str, Any]
) -> tuple[pd.DataFrame, dict[str, int]]:
    """CIViC SNVs with accepted Oncogenic evidence that Supports, from simple profiles only."""
    ev = release.evidence
    want = cfg["civic_positive"]
    ev = ev[
        (ev["evidence_type"] == want["evidence_type"])
        & (ev["evidence_direction"] == want["evidence_direction"])
    ]
    members: dict[str, list[str]] = {}
    for vid, profiles in release.profiles.items():
        for mp in profiles:
            members.setdefault(mp, []).append(vid)
    rows = []
    complex_items = 0
    for item in ev.to_dict("records"):
        mp = str(item["molecular_profile_id"])
        if release.profile_sizes.get(mp, 1) != 1:
            complex_items += 1
            continue
        for vid in members.get(mp, []):
            rows.append({"variant_id": vid, "eid": f"EID{item['evidence_id']}"})
    picked = pd.DataFrame(rows, columns=["variant_id", "eid"])
    v = release.variants
    v = v[(v["coord_status"] == "ok")].copy()
    v["variant_id"] = v["variant_id"].astype(str)
    merged = picked.merge(v, on="variant_id", how="left")
    n_items = int(merged["eid"].nunique())
    merged = merged.rename(
        columns={"chrom_38": "chrom", "start_38": "pos", "ref_38": "ref", "alt_38": "alt"}
    )
    snv = merged[
        merged["chrom"].notna() & is_snv(merged["ref"].fillna(""), merged["alt"].fillna(""))
    ]
    out = (
        snv.assign(pos=snv["pos"].astype("int64"))
        .groupby(KEY_COLUMNS, as_index=False)
        .agg(civic_eids=("eid", lambda s: ";".join(sorted(set(s)))))
    )
    out["pos_civic"] = True
    counts = {
        "civic_items": n_items,
        "civic_items_complex_profile": complex_items,
        "civic_snvs": len(out),
    }
    return out, counts


def gnomad_common(data_dir: Path, cfg: dict[str, Any]) -> pd.DataFrame | None:
    """gnomAD SNVs that count as common (None when no extract exists)."""
    paths = [gnomad.extract_path(data_dir, c) for c in gnomad.CHROMOSOMES]
    present = [p for p in paths if p.is_file()]
    if not present:
        return None
    frames = [pd.DataFrame(list(gnomad.read_extract(p))) for p in present]
    t = pd.concat([f for f in frames if not f.empty], ignore_index=True)
    if t.empty:
        return pd.DataFrame(columns=[*KEY_COLUMNS, "gnomad_af_grpmax", "neg_gnomad"])
    field = cfg["gnomad_common_field"]
    t = t[
        (t["filter"] == cfg["gnomad_filter"])
        & (t[field].astype(float) >= float(cfg["gnomad_common_min"]))
        & is_snv(t["ref"], t["alt"])
    ]
    out = t[KEY_COLUMNS].copy()
    out["gnomad_af_grpmax"] = t[field].astype(float).to_numpy()
    out["neg_gnomad"] = True
    return out.drop_duplicates(KEY_COLUMNS).reset_index(drop=True)


# --------------------------------------------------------------------------- genes


def segments_table(cds: pd.DataFrame, genes: set[str] | None = None) -> pd.DataFrame:
    """Merged canonical CDS segments per gene: gene, gene_id, chrom, start, end."""
    rows = cds if genes is None else cds[cds["gene_name"].isin(genes)]
    out = []
    for (gene_id, name, chrom), g in rows.groupby(["gene_id", "gene_name", "chrom"]):
        for s, e in gencode.merge_intervals(g["start"], g["end"]):
            out.append((name, gene_id, chrom, s, e))
    return pd.DataFrame(out, columns=["gene", "gene_id", "chrom", "start", "end"]).sort_values(
        ["chrom", "start"], ignore_index=True
    )


def gene_rank(gene: str, preferred: set[str]) -> int:
    """Which gene wins where canonical CDS overlap: preferred (e.g. IntOGen) genes first,
    then named genes, then genes GENCODE names only by their Ensembl ID (often readthrough or
    novel genes overlapping a known one, e.g. ENSG00000288710 inside KMT2D)."""
    if gene in preferred:
        return 0
    return 2 if gene.startswith("ENSG") else 1


def assign_genes(
    variants: pd.DataFrame,
    segments: pd.DataFrame,
    preferred: set[str] | frozenset[str] = frozenset(),
) -> pd.DataFrame:
    """Add gene / gene_id of the CDS segment containing each variant (rows outside: dropped).
    Where segments of several genes contain a variant, `gene_rank` decides (ties: the gene
    name sorting first)."""
    parts = []
    for chrom, v in variants.groupby("chrom"):
        seg = segments[segments["chrom"] == chrom].sort_values("start", kind="mergesort")
        if seg.empty:
            continue
        starts, ends = seg["start"].to_numpy(), seg["end"].to_numpy()
        names, ids = seg["gene"].to_numpy(), seg["gene_id"].to_numpy()
        reach = np.maximum.accumulate(ends)  # furthest end among segments up to each index
        pos = v["pos"].to_numpy()
        idx = np.searchsorted(starts, pos, side="right") - 1
        safe = np.clip(idx, 0, len(ends) - 1)
        prev = np.where(idx >= 1, reach[np.clip(idx - 1, 0, None)], -1)
        own = (idx >= 0) & (pos <= ends[safe])
        simple = own & (prev < pos)  # only segment idx can contain the variant
        gene = np.asarray(np.where(simple, names[safe], None), dtype=object)
        gid = np.asarray(np.where(simple, ids[safe], None), dtype=object)
        for k in np.nonzero((idx >= 0) & ~simple & ((prev >= pos) | own))[0]:
            j, cands = int(idx[k]), []
            while j >= 0 and reach[j] >= pos[k]:
                if starts[j] <= pos[k] <= ends[j]:
                    cands.append((gene_rank(str(names[j]), set(preferred)), str(names[j]), j))
                j -= 1
            if cands:
                best = min(cands)[2]
                gene[k], gid[k] = names[best], ids[best]
        hit = v.assign(gene=gene, gene_id=gid)
        parts.append(hit[hit["gene"].notna()])
    if not parts:
        return variants.iloc[0:0].assign(gene=pd.Series(dtype=str), gene_id=pd.Series(dtype=str))
    return pd.concat(parts, ignore_index=True)


# --------------------------------------------------------------------------- build

AtlasFactory = Callable[[], AtlasRegion] | None


def curated_labels(ctx: ToolContext) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, int]]:
    """ClinVar labels, CIViC positives and CIViC counts from the label snapshots."""
    cfg = settings()["labels"]
    snaps = label_snapshots()
    cv = clinvar_labels(clinvar.index_path(ctx, snaps["clinvar"]), cfg)
    cv_pos, counts = civic_positives(civic.load_release(ctx, snaps["civic"]), cfg)
    return cv, cv_pos, counts


def cancer_gene_segments(
    ctx: ToolContext, cv: pd.DataFrame | None = None, cv_pos: pd.DataFrame | None = None
) -> tuple[set[str], set[str], pd.DataFrame]:
    """Cancer genes (IntOGen 2024 drivers with a canonical CDS, plus genes with a positive
    label), the positive-label genes, and the cancer genes' merged canonical CDS segments."""
    if cv is None or cv_pos is None:
        cv, cv_pos, _ = curated_labels(ctx)
    cds = gencode.cds_table(ctx)
    positives = pd.concat(
        [cv[cv["pos_clinvar"]][KEY_COLUMNS], cv_pos[KEY_COLUMNS]], ignore_index=True
    ).drop_duplicates()
    roles_raw = intogen.roles_by_gene(ctx)
    positive_genes = set(assign_genes(positives, segments_table(cds), set(roles_raw))["gene"])
    cancer_genes = (set(roles_raw) & set(cds["gene_name"])) | positive_genes
    return cancer_genes, positive_genes, segments_table(cds, cancer_genes)


def gene_scores(
    ctx: ToolContext, gene: str, atlas: AtlasFactory, build_missing: bool
) -> tuple[pd.DataFrame, str]:
    """All possible SNVs of the gene's canonical CDS with `am` and `avi` (the gene
    table of `veritum context gene-tables`). Without a cached table and with build_missing
    False, AVI is left empty."""
    region = background.coding_region(ctx, gene)
    path = background.table_path(ctx, region, "coding")
    if path.is_file():
        return pd.read_parquet(path), "cached"
    if build_missing and atlas is not None:
        return background.gene_table(ctx, region, "coding", atlas), "built"
    return background.build_gene_table(ctx, region, None, use_alphamissense=True), "no_avi"


def build_label_table(
    ctx: ToolContext,
    atlas: AtlasFactory = background.default_atlas,
    build_missing: bool = False,
    use_gnomad: bool = True,
    log: Callable[[str], None] = lambda _: None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """One row per labeled SNV in a cancer gene's canonical CDS, with its scores."""
    cfg = settings()["labels"]
    snaps = label_snapshots()
    cv, cv_pos, civic_counts = curated_labels(ctx)
    cancer_genes, positive_genes, segments = cancer_gene_segments(ctx, cv, cv_pos)
    roles_raw = intogen.roles_by_gene(ctx)
    log(
        f"cancer genes: {len(cancer_genes)} ({len(positive_genes - set(roles_raw))} not in IntOGen)"
    )

    frames = [cv, cv_pos]
    gn = gnomad_common(ctx.data_dir, cfg) if use_gnomad else None
    if gn is not None:
        frames.append(gn)
    merged = frames[0]
    for f in frames[1:]:
        merged = merged.merge(f, on=KEY_COLUMNS, how="outer")
    for col in ("pos_clinvar", "neg_clinvar", "pos_civic", "neg_gnomad"):
        merged[col] = merged[col].fillna(False).astype(bool) if col in merged else False
    for col in ("clinvar_id", "civic_eids"):
        if col not in merged:
            merged[col] = None
    if "gnomad_af_grpmax" not in merged:
        merged["gnomad_af_grpmax"] = np.nan
    labelled = assign_genes(merged, segments, set(roles_raw))
    log(f"labelled SNVs in cancer-gene CDS: {len(labelled)}")

    scored = []
    table_status: dict[str, int] = {}
    for i, (gene, rows) in enumerate(labelled.groupby("gene")):
        table, status = gene_scores(ctx, str(gene), atlas, build_missing)
        table_status[status] = table_status.get(status, 0) + 1
        joined = rows.merge(
            table[["pos", "ref", "alt", "am", "avi"]].rename(columns={"ref": "ref_grch38"}),
            on=["pos", "alt"],
            how="left",
        )
        joined["ref_ok"] = joined["ref_grch38"] == joined["ref"]
        cons = gene_consequences(ctx, str(gene))[["pos", "alt", "consequence", "aa_ref", "aa_alt"]]
        joined = joined.merge(cons, on=["pos", "alt"], how="left")
        scored.append(joined)
        if (i + 1) % 100 == 0:
            log(f"  scored {i + 1} genes")
    table = pd.concat(scored, ignore_index=True)
    n_ref_mismatch = int((~table["ref_ok"]).sum())
    table = table[table["ref_ok"]].drop(columns=["ref_grch38", "ref_ok"])
    table["intogen_role"] = table["gene"].map(roles_raw)
    table["role"] = [
        calibration_role(r if isinstance(r, str) else None) for r in table["intogen_role"]
    ]
    table["consequence"] = table["consequence"].fillna("other")
    am_vs_translation = {
        "am_scored_not_missense": int(
            (table["am"].notna() & (table["consequence"] != "missense")).sum()
        ),
        "missense_without_am": int(
            (table["am"].isna() & (table["consequence"] == "missense")).sum()
        ),
    }
    table = table.sort_values(["chrom", "pos", "alt"], ignore_index=True)
    summary = {
        "settings_hash": settings_hash(),
        "snapshots": {k: s.label for k, s in snaps.items()},
        "gnomad_used": gn is not None,
        "cancer_genes": len(cancer_genes),
        "cancer_genes_not_in_intogen": sorted(positive_genes - set(roles_raw)),
        "gene_tables": table_status,
        "dropped_ref_mismatch": n_ref_mismatch,
        "am_vs_translation": am_vs_translation,
        **civic_counts,
        "built_at": dt.datetime.now(dt.UTC).isoformat(),
    }
    return table, summary


def with_labels(table: pd.DataFrame, use_gnomad: bool) -> tuple[pd.DataFrame, int]:
    """Rows with a `label` (1 positive, 0 negative) for one negative set; conflicts dropped.
    Returns the rows and the number of conflicts."""
    pos = table["pos_clinvar"] | table["pos_civic"]
    neg = table["neg_clinvar"] | (table["neg_gnomad"] if use_gnomad else False)
    conflict = pos & neg
    keep = (pos | neg) & ~conflict
    out = table[keep].copy()
    out["label"] = pos[keep].astype(int).to_numpy()
    return out.reset_index(drop=True), int(conflict.sum())


def label_counts(table: pd.DataFrame, use_gnomad: bool) -> dict[str, Any]:
    """Counts per role: positives (by source), negatives (by source), genes, scored rows."""
    rows, conflicts = with_labels(table, use_gnomad)
    out: dict[str, Any] = {"conflicts_dropped": conflicts, "by_role": {}}
    for role in ROLES:
        r = rows[rows["role"] == role]
        p, n = r[r["label"] == 1], r[r["label"] == 0]
        out["by_role"][role] = {
            "genes": int(r["gene"].nunique()),
            "genes_with_positive": int(p["gene"].nunique()),
            "positives": len(p),
            "positives_clinvar": int(p["pos_clinvar"].sum()),
            "positives_civic": int(p["pos_civic"].sum()),
            "positives_both": int((p["pos_clinvar"] & p["pos_civic"]).sum()),
            "negatives": len(n),
            "negatives_clinvar": int(n["neg_clinvar"].sum()),
            "negatives_gnomad": int(n["neg_gnomad"].sum()) if use_gnomad else 0,
            "negatives_gnomad_only": int((n["neg_gnomad"] & ~n["neg_clinvar"]).sum())
            if use_gnomad
            else 0,
            "positives_with_am": int(p["am"].notna().sum()),
            "negatives_with_am": int(n["am"].notna().sum()),
            "positives_with_avi": int(p["avi"].notna().sum()),
            "negatives_with_avi": int(n["avi"].notna().sum()),
            "by_consequence": {
                cls: {
                    "positives": int((p["consequence"] == cls).sum()),
                    "negatives": int((n["consequence"] == cls).sum()),
                    "train_positives": int(
                        ((p["consequence"] == cls) & (p.get("split") == "train")).sum()
                    )
                    if "split" in p
                    else None,
                    "train_negatives": int(
                        ((n["consequence"] == cls) & (n.get("split") == "train")).sum()
                    )
                    if "split" in n
                    else None,
                }
                for cls in CLASSES
            },
        }
    tot = rows
    out["total"] = {
        "positives": int((tot["label"] == 1).sum()),
        "negatives": int((tot["label"] == 0).sum()),
        "genes": int(tot["gene"].nunique()),
    }
    return out


def split_genes(table: pd.DataFrame, fraction: float, seed: int) -> dict[str, str]:
    """Hold out `fraction` of genes (not variants) per role and per stratum (gene has any
    positive label or not), with a seeded shuffle. Returns gene -> "train" / "test"."""
    rng = np.random.default_rng(seed)
    pos_genes = set(table.loc[table["pos_clinvar"] | table["pos_civic"], "gene"])
    out: dict[str, str] = {}
    for role in ROLES:
        genes = sorted(set(table.loc[table["role"] == role, "gene"]))
        for stratum in (True, False):
            group = [g for g in genes if (g in pos_genes) == stratum]
            order = rng.permutation(len(group))
            n_test = int(round(fraction * len(group)))
            for rank, i in enumerate(order):
                out[group[i]] = "test" if rank < n_test else "train"
    return out
