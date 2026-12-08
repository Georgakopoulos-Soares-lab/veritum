"""T2 test sets (fixed before any agent runs): PCAWG donors with open WGS and RNA.

All sets use calls with liftover_status `ok` in the donors with `has_open_wgs` and `has_rna`
(388 donors). Every row has a `reason`. Written to data/processed/t2/:

- splicing.parquet: every call within 20 bp of a GENCODE v46 basic exon boundary, plus every
  MAF `Splice_Site` call (all of which are also within 20 bp; `in_maf_splice_site` flags them).
- expression_pairs.parquet: expression-outlier gene-donor pairs (|z| >= 3) and the same number
  of matched non-outlier pairs (same donor, |z| < 1, same FPKM-UQ decile, sampled without
  replacement with seed 42; deciles over all gene-donor values of these donors), with the
  gene's consensus copy number in the donor and the number of noncoding calls within 100 kb of
  the gene's TSS. expression.parquet: one row per (pair, noncoding call within 100 kb).
- truncating.parquet: nonsense, frameshift and canonical splice-site calls inside a gene that
  has an ASE result for the donor (ase_fwer5_ratio2; copy-number-corrected `padj_cc`).
- to_score.parquet: the unique variant-tissue pairs of splicing + expression (truncating needs
  no AlphaGenome score); tissue from the donor's histology (tools/tissues.yaml).
"""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.csv as pacsv
import pyarrow.dataset as ds

from veritum.ingest.copynumber import SegmentIndex, load_segments, pairs_copy_number
from veritum.tools import gencode
from veritum.tools.alphagenome import tissue_for_cancer_type
from veritum.tools.prefilter import NONCODING

SEED = 42
SPLICE_WINDOW = 20
TSS_WINDOW = 100_000
OUTLIER_Z, MATCH_Z = 3.0, 1.0
TRUNCATING = ("Nonsense_Mutation", "Frame_Shift_Del", "Frame_Shift_Ins", "Splice_Site")
CALL_COLUMNS = [
    "Donor_ID",
    "Hugo_Symbol",
    "Variant_Classification",
    "Variant_Type",
    "chrom_38",
    "start_38",
    "end_38",
    "ref_38",
    "alt_38",
]
PCAWG = "pcawg/transcriptome"
OUTLIERS = f"{PCAWG}/recurrence_analyses/expr_outlier_gene_centric.tsv.gz"
ASE = f"{PCAWG}/recurrence_analyses/ase_fwer5_ratio2.tsv.gz"
RNA_META = f"{PCAWG}/metadata/rnaseq.extended.metadata.aliquot_id.V4.tsv.gz"
GENE_CN = "pcawg/consensus_cnv/gene_level_calls/all_samples.consensus_CN.by_gene.170214.txt.gz"
Log = Callable[[str], None]


def t2_donors(donors: pd.DataFrame) -> pd.DataFrame:
    keep = donors["has_open_wgs"] & donors["has_rna"]
    return donors.loc[keep, ["icgc_donor_id", "histology", "tumor_wgs_aliquot_id"]].reset_index(
        drop=True
    )


def donor_calls(mutations: Path, donor_ids: list[str]) -> pd.DataFrame:
    table = ds.dataset(mutations).to_table(
        columns=CALL_COLUMNS,
        filter=ds.field("Donor_ID").isin(donor_ids) & (ds.field("liftover_status") == "ok"),
    )
    return table.to_pandas()


def _boundary_distance(calls: pd.DataFrame, annotation: gencode.Annotation) -> np.ndarray:
    dist = np.full(len(calls), np.iinfo(np.int64).max, dtype=np.int64)
    for chrom, idx in calls.groupby("chrom_38", sort=False).indices.items():
        sub = calls.iloc[idx]
        dist[idx] = annotation.boundary_distance(
            str(chrom), sub["start_38"].to_numpy(np.int64), sub["end_38"].to_numpy(np.int64)
        )
    return dist


def splicing_set(calls: pd.DataFrame, annotation: gencode.Annotation) -> pd.DataFrame:
    dist = _boundary_distance(calls, annotation)
    maf_splice = (calls["Variant_Classification"] == "Splice_Site").to_numpy()
    keep = (dist <= SPLICE_WINDOW) | maf_splice
    out = calls[keep].copy()
    out["boundary_distance"] = np.where(dist[keep] > 10**9, -1, dist[keep])
    out["in_maf_splice_site"] = maf_splice[keep]
    out["reason"] = [
        f"{d} bp from a GENCODE v46 exon boundary" + ("; MAF Splice_Site" if m else "")
        if d <= SPLICE_WINDOW
        else "MAF Splice_Site (no GENCODE v46 exon boundary within 20 bp)"
        for d, m in zip(dist[keep], maf_splice[keep], strict=True)
    ]
    return out.reset_index(drop=True)


def read_outliers(path: Path, donor_ids: set[str]) -> pd.DataFrame:
    """Gene-donor rows of the expression-outlier table for these donors."""
    reader = pacsv.open_csv(
        path,
        read_options=pacsv.ReadOptions(block_size=1 << 26),
        parse_options=pacsv.ParseOptions(delimiter="\t"),
        convert_options=pacsv.ConvertOptions(
            include_columns=["ICGC_DONOR_ID", "Ensembl_Gene_ID", "zscore", "fpkm_uq"],
            column_types={"zscore": pa.float64(), "fpkm_uq": pa.float64()},
        ),
    )
    keep = pa.array(sorted(donor_ids))
    parts = []
    for batch in reader:
        mask = pc.is_in(batch.column("ICGC_DONOR_ID"), value_set=keep)
        parts.append(batch.filter(mask))
    table = pa.Table.from_batches(parts)
    df = table.to_pandas()
    df["Ensembl_Gene_ID"] = df["Ensembl_Gene_ID"].str.split(".").str[0]
    return df.rename(columns={"ICGC_DONOR_ID": "donor_id", "Ensembl_Gene_ID": "gene_id"})


def match_pairs(rows: pd.DataFrame, seed: int = SEED) -> pd.DataFrame:
    """Outliers (|z| >= 3) plus as many matched non-outliers (same donor, same FPKM-UQ decile,
    |z| < 1), sampled without replacement. Deciles are over all rows given."""
    rows = rows.dropna(subset=["zscore", "fpkm_uq"]).copy()
    rows["fpkm_decile"] = pd.qcut(rows["fpkm_uq"].rank(method="first"), 10, labels=False)
    outliers = rows[rows["zscore"].abs() >= OUTLIER_Z].copy()
    pool = rows[rows["zscore"].abs() < MATCH_Z]
    rng = np.random.default_rng(seed)
    picked = []
    short = 0
    need = outliers.groupby(["donor_id", "fpkm_decile"]).size()
    groups = pool.groupby(["donor_id", "fpkm_decile"]).indices
    for key, n in need.sort_index().items():
        idx = groups.get(key, np.array([], dtype=np.int64))
        take = min(int(n), len(idx))
        short += int(n) - take
        if take:
            picked.append(pool.iloc[rng.choice(idx, size=take, replace=False)])
    controls = pd.concat(picked) if picked else pool.iloc[:0]
    outliers["pair_type"] = "outlier"
    controls = controls.assign(pair_type="matched_non_outlier")
    pairs = pd.concat([outliers, controls], ignore_index=True)
    pairs.attrs["unmatched_outliers"] = short
    return pairs.sort_values(["donor_id", "pair_type", "gene_id"], kind="mergesort").reset_index(
        drop=True
    )


def gene_copy_number(path: Path, donors: pd.DataFrame, symbols: set[str]) -> pd.DataFrame:
    """Long table donor_id, gene_name, copy_number (consensus gene-level CN, by symbol)."""
    header = pd.read_csv(path, sep="\t", nrows=0).columns
    aliquot_to_donor = dict(
        zip(donors["tumor_wgs_aliquot_id"], donors["icgc_donor_id"], strict=True)
    )
    cols = [c for c in header if c in aliquot_to_donor]
    cn = pd.read_csv(path, sep="\t", usecols=["Gene Symbol", *cols])
    names = cn.pop("Gene Symbol").str.split("|").str[0].rename("gene_name")
    cn = cn.set_index(names)
    cn = cn[cn.index.isin(symbols) & ~cn.index.duplicated()].reset_index()
    long = cn.melt(id_vars=["gene_name"], value_vars=cols, var_name="aliquot", value_name="cn")
    long["donor_id"] = long["aliquot"].map(aliquot_to_donor)
    return long.rename(columns={"cn": "copy_number"})[["donor_id", "gene_name", "copy_number"]]


def copy_number_report(pairs: pd.DataFrame, genes: pd.DataFrame) -> dict[str, Any]:
    """Missing copy number per pair type (all pairs, and pairs whose gene is in v46), the join
    used, and agreement with the gene-level consensus value joined by symbol."""
    in_v46 = pairs["gene_id"].isin(genes["gene_id"])
    out: dict[str, Any] = {"cn_join": pairs["cn_join"].value_counts().to_dict()}
    for pair_type, sub in pairs.groupby("pair_type"):
        v46 = sub[in_v46.loc[sub.index]]
        out[str(pair_type)] = {
            "pairs": len(sub),
            "missing_by_symbol": int(sub["copy_number_by_symbol"].isna().sum()),
            "missing": int(sub["copy_number"].isna().sum()),
            "pairs_gene_in_v46": len(v46),
            "missing_gene_in_v46": int(v46["copy_number"].isna().sum()),
        }
    both = pairs["copy_number"].notna() & pairs["copy_number_by_symbol"].notna()
    out["both_joins"] = int(both.sum())
    out["both_joins_equal"] = int(
        (pairs.loc[both, "copy_number"] == pairs.loc[both, "copy_number_by_symbol"]).sum()
    )
    return out


def calls_near_tss(
    pairs: pd.DataFrame, noncoding: pd.DataFrame, window: int = TSS_WINDOW
) -> pd.DataFrame:
    """One row per (pair, noncoding call of that donor within `window` of the gene TSS)."""
    rows = []
    by_donor = {d: sub for d, sub in noncoding.groupby("Donor_ID", sort=False)}
    for donor, dpairs in pairs.dropna(subset=["tss"]).groupby("donor_id", sort=False):
        calls = by_donor.get(donor)
        if calls is None:
            continue
        for chrom, cpairs in dpairs.groupby("chrom", sort=False):
            c = calls[calls["chrom_38"] == chrom].sort_values("start_38")
            if c.empty:
                continue
            pos = c["start_38"].to_numpy(np.int64)
            tss = cpairs["tss"].to_numpy(np.int64)
            lo = np.searchsorted(pos, tss - window, side="left")
            hi = np.searchsorted(pos, tss + window, side="right")
            for pair_idx, a, b, t in zip(cpairs.index, lo, hi, tss, strict=True):
                if b > a:
                    hit = c.iloc[a:b].copy()
                    hit["pair_index"] = pair_idx
                    hit["tss_distance"] = hit["start_38"].to_numpy(np.int64) - t
                    rows.append(hit)
    if not rows:
        return noncoding.iloc[:0].assign(pair_index=pd.Series(dtype="int64"))
    return pd.concat(rows, ignore_index=True)


def expression_sets(
    outlier_rows: pd.DataFrame,
    genes: pd.DataFrame,
    noncoding: pd.DataFrame,
    copy_number: pd.DataFrame | None,
    segments: SegmentIndex | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    pairs = match_pairs(outlier_rows)
    unmatched = int(pairs.attrs.get("unmatched_outliers", 0))
    ginfo = genes.drop_duplicates("gene_id").set_index("gene_id")
    pairs["gene_name"] = pairs["gene_id"].map(ginfo["gene_name"])
    pairs["chrom"] = pairs["gene_id"].map(ginfo["chrom"])
    pairs["tss"] = pairs["gene_id"].map(ginfo["tss"]).astype("Int64")
    if copy_number is not None:
        by_symbol = copy_number.rename(columns={"copy_number": "copy_number_by_symbol"})
        pairs = pairs.merge(by_symbol, on=["donor_id", "gene_name"], how="left")
    else:
        pairs["copy_number_by_symbol"] = np.nan
    if segments is not None:
        cn = pairs_copy_number(pairs, genes, segments)
        for col in cn.columns:
            pairs[col] = cn[col].to_numpy()
    else:
        pairs["copy_number"] = np.nan
        pairs["cn_join"] = "none"
    pairs["reason"] = [
        f"{'expression outlier' if t == 'outlier' else 'matched non-outlier'} (z = {z:+.2f}, "
        f"FPKM-UQ decile {d})" + ("" if pd.notna(s) else "; gene not in GENCODE v46 (no TSS)")
        for t, z, d, s in zip(
            pairs["pair_type"], pairs["zscore"], pairs["fpkm_decile"], pairs["tss"], strict=True
        )
    ]
    near = calls_near_tss(pairs, noncoding)
    counts = near.groupby("pair_index").size()
    pairs["n_noncoding_calls_100kb"] = pairs.index.map(counts).fillna(0).astype("int64")
    pairs.loc[pairs["tss"].isna(), "n_noncoding_calls_100kb"] = pd.NA
    pairs.attrs["unmatched_outliers"] = unmatched
    cols = ["donor_id", "gene_id", "gene_name", "pair_type", "zscore", "copy_number"]
    near = near.merge(pairs[cols], left_on="pair_index", right_index=True)
    near["reason"] = [
        f"noncoding call {abs(d)} bp {'downstream' if d > 0 else 'upstream'} (genomic) of the "
        f"TSS of {g} ({t.replace('_', ' ')})"
        for d, g, t in zip(near["tss_distance"], near["gene_name"], near["pair_type"], strict=True)
    ]
    return pairs, near.reset_index(drop=True)


def read_ase(path: Path, rna_meta: Path, donor_ids: set[str]) -> pd.DataFrame:
    meta = pd.read_csv(rna_meta, sep="\t", usecols=["aliquot_id", "icgc_donor_id"], dtype=str)
    to_donor = dict(zip(meta["aliquot_id"], meta["icgc_donor_id"], strict=True))
    ase = pd.read_csv(path, sep="\t")
    ase["donor_id"] = ase["rna_seq_aliquot_id"].map(to_donor)
    ase["gene_id"] = ase["geneid"].str.split(".").str[0]
    return ase[ase["donor_id"].isin(donor_ids)].reset_index(drop=True)


def truncating_set(calls: pd.DataFrame, ase: pd.DataFrame, genes: pd.DataFrame) -> pd.DataFrame:
    trunc = calls[calls["Variant_Classification"].isin(TRUNCATING)]
    spans = genes.drop_duplicates("gene_id")[["gene_id", "gene_name", "chrom", "start", "end"]]
    tested = ase.merge(spans, on="gene_id", how="inner")
    merged = trunc.merge(tested, left_on=["Donor_ID", "chrom_38"], right_on=["donor_id", "chrom"])
    inside = (merged["start_38"] >= merged["start"]) & (merged["start_38"] <= merged["end"])
    out = merged[inside].copy()
    keep = [
        *CALL_COLUMNS,
        "gene_id",
        "gene_name",
        "rna_seq_aliquot_id",
        "sites_per_gene",
        "ht1_count",
        "ht2_count",
        "ase_phased",
        "mean_cn_ratio",
        "pval_cc",
        "padj_cc",
    ]
    out = out[keep]
    out["reason"] = [
        f"{c} in {g}, which has an ASE result for this donor (padj_cc = {p:.3g})"
        for c, g, p in zip(
            out["Variant_Classification"], out["gene_name"], out["padj_cc"], strict=True
        )
    ]
    return out.drop_duplicates().reset_index(drop=True)


def to_score(sets: dict[str, pd.DataFrame], histology: dict[str, str]) -> pd.DataFrame:
    """Unique variant-tissue pairs over the given sets (MAF-style GRCh38 alleles)."""
    parts = []
    for name, frame in sets.items():
        part = frame[["Donor_ID", "chrom_38", "start_38", "ref_38", "alt_38"]].copy()
        part["set"] = name
        parts.append(part)
    allv = pd.concat(parts, ignore_index=True)
    allv["histology"] = allv["Donor_ID"].map(histology)
    choice = {h: tissue_for_cancer_type(h) for h in allv["histology"].dropna().unique()}
    allv["tissue"] = allv["histology"].map(lambda h: choice[h].tissue)
    allv["tissue_terms"] = allv["histology"].map(lambda h: ",".join(choice[h].terms))
    allv = allv.rename(
        columns={"chrom_38": "chrom", "start_38": "pos", "ref_38": "ref", "alt_38": "alt"}
    )
    key = ["chrom", "pos", "ref", "alt", "tissue"]
    grouped = allv.dropna(subset=["tissue"]).groupby(key, sort=False)
    out = grouped.agg(
        tissue_terms=("tissue_terms", "first"),
        sets=("set", lambda s: ",".join(sorted(set(s)))),
        histologies=("histology", lambda s: ",".join(sorted(set(s)))),
        n_donors=("Donor_ID", "nunique"),
    ).reset_index()
    out["reason"] = "in T2 set(s) " + out["sets"] + " (" + out["histologies"] + ")"
    out["_c"] = (
        out["chrom"]
        .str.removeprefix("chr")
        .map(lambda c: int(c) if c.isdigit() else {"X": 23, "Y": 24, "M": 25}[c])
    )
    out = out.sort_values(["_c", "pos", "ref", "alt", "tissue"]).drop(columns="_c")
    return out.reset_index(drop=True)


def per_histology(frame: pd.DataFrame, donor_col: str, histology: dict[str, str]) -> pd.Series:
    return frame[donor_col].map(histology).value_counts().sort_index()


def build_t2(
    data_dir: Path, annotation: gencode.Annotation, genes: pd.DataFrame, log: Log = print
) -> dict[str, Any]:
    """Build the four T2 tables and `t2_report.json`; `genes` is the GENCODE genes table."""
    raw, processed = data_dir / "raw", data_dir / "processed"
    out = processed / "t2"
    out.mkdir(parents=True, exist_ok=True)
    donors = t2_donors(pd.read_parquet(processed / "pcawg_donors.parquet"))
    ids = sorted(donors["icgc_donor_id"])
    histology = dict(zip(donors["icgc_donor_id"], donors["histology"], strict=True))
    log(f"{len(ids)} donors with open WGS and RNA")
    calls = donor_calls(processed / "pcawg_mutations.parquet", ids)
    log(f"{len(calls)} calls with liftover_status ok")
    noncoding = calls[calls["Variant_Classification"].isin(NONCODING)].reset_index(drop=True)

    splicing = splicing_set(calls, annotation)
    splicing.to_parquet(out / "splicing.parquet", index=False)
    log(f"splicing: {len(splicing)} calls")

    outlier_rows = read_outliers(raw / OUTLIERS, set(ids))
    log(f"expression table: {len(outlier_rows)} gene-donor rows for these donors")
    cn = gene_copy_number(raw / GENE_CN, donors, set(genes["gene_name"]))
    segments = SegmentIndex(load_segments(data_dir))
    pairs, expression = expression_sets(outlier_rows, genes, noncoding, cn, segments)
    pairs.to_parquet(out / "expression_pairs.parquet", index=False)
    expression.to_parquet(out / "expression.parquet", index=False)
    log(f"expression: {len(pairs)} pairs, {len(expression)} pair-call rows")

    ase = read_ase(raw / ASE, raw / RNA_META, set(ids))
    truncating = truncating_set(calls, ase, genes)
    truncating.to_parquet(out / "truncating.parquet", index=False)
    log(f"truncating: {len(truncating)} calls")

    score = to_score({"splicing": splicing, "expression": expression}, histology)
    score.to_parquet(out / "to_score.parquet", index=False)

    report = {
        "donors": len(ids),
        "donors_per_histology": donors["histology"].value_counts().sort_index().to_dict(),
        "calls_ok": len(calls),
        "noncoding_calls_ok": len(noncoding),
        "splicing": {
            "calls": len(splicing),
            "maf_splice_site_calls": int(splicing["in_maf_splice_site"].sum()),
            "maf_splice_site_beyond_20bp": int(
                (
                    splicing["in_maf_splice_site"]
                    & ~splicing["boundary_distance"].between(0, SPLICE_WINDOW)
                ).sum()
            ),
            "per_histology": per_histology(splicing, "Donor_ID", histology).to_dict(),
        },
        "expression": {
            "outlier_pairs": int((pairs["pair_type"] == "outlier").sum()),
            "matched_pairs": int((pairs["pair_type"] == "matched_non_outlier").sum()),
            "unmatched_outliers": int(pairs.attrs.get("unmatched_outliers", 0)),
            "pairs_without_tss": int(pairs["tss"].isna().sum()),
            "pairs_with_copy_number": int(pairs["copy_number"].notna().sum()),
            "copy_number": copy_number_report(pairs, genes),
            "pairs_with_calls": int((pairs["n_noncoding_calls_100kb"].fillna(0) > 0).sum()),
            "pair_call_rows": len(expression),
            "unique_calls": int(
                expression[["Donor_ID", "chrom_38", "start_38", "ref_38", "alt_38"]]
                .drop_duplicates()
                .shape[0]
            ),
            "pairs_per_histology": per_histology(pairs, "donor_id", histology).to_dict(),
            "rows_per_histology": per_histology(expression, "Donor_ID", histology).to_dict(),
        },
        "truncating": {
            "calls": len(truncating),
            "per_histology": per_histology(truncating, "Donor_ID", histology).to_dict(),
            "by_class": truncating["Variant_Classification"].value_counts().to_dict(),
        },
        "to_score": {
            "variant_tissue_pairs": len(score),
            "unique_variants": int(
                score[["chrom", "pos", "ref", "alt"]].drop_duplicates().shape[0]
            ),
            "per_tissue": score["tissue"].value_counts().to_dict(),
        },
    }
    (out / "t2_report.json").write_text(json.dumps(report, indent=2, default=int) + "\n")
    return report


# --------------------------------------------------------------------------- concordance set

CONCORDANCE_COUNTS = {"splice": 20, "promoter_utr": 20, "distal": 10}
DISTAL_MIN_TSS = 50_000


def nearest_tss_distance(calls: pd.DataFrame, transcripts: pd.DataFrame) -> np.ndarray:
    dist = np.full(len(calls), np.iinfo(np.int64).max, dtype=np.int64)
    for chrom, idx in calls.groupby("chrom_38", sort=False).indices.items():
        tss = np.sort(transcripts.loc[transcripts["chrom"] == chrom, "tss"].to_numpy(np.int64))
        if not len(tss):
            continue
        pos = calls.iloc[idx]["start_38"].to_numpy(np.int64)
        j = np.searchsorted(tss, pos)
        right = np.abs(tss[np.minimum(j, len(tss) - 1)] - pos)
        left = np.abs(pos - tss[np.maximum(j - 1, 0)])
        dist[idx] = np.minimum(left, right)
    return dist


def concordance_variants(
    data_dir: Path, annotation: gencode.Annotation, transcripts: pd.DataFrame, seed: int = SEED
) -> pd.DataFrame:
    """50 fixed variants from the T2 donors' calls: 20 within 20 bp of an exon boundary,
    20 noncoding in a promoter or UTR (not splice), 10 distal noncoding (not splice, promoter
    or UTR, > 50 kb from any basic transcript TSS). Sampled with `seed`; tissue terms from
    the donor's histology."""
    processed = data_dir / "processed"
    donors = t2_donors(pd.read_parquet(processed / "pcawg_donors.parquet"))
    histology = dict(zip(donors["icgc_donor_id"], donors["histology"], strict=True))
    calls = donor_calls(processed / "pcawg_mutations.parquet", sorted(histology))
    calls = calls.drop_duplicates(["chrom_38", "start_38", "ref_38", "alt_38"]).reset_index(
        drop=True
    )
    splice = _boundary_distance(calls, annotation) <= SPLICE_WINDOW
    prom = np.zeros(len(calls), bool)
    utr = np.zeros(len(calls), bool)
    for chrom, idx in calls.groupby("chrom_38", sort=False).indices.items():
        sub = calls.iloc[idx]
        start, end = sub["start_38"].to_numpy(np.int64), sub["end_38"].to_numpy(np.int64)
        prom[idx] = annotation.in_promoter(str(chrom), start, end)
        utr[idx] = annotation.in_utr(str(chrom), start, end)
    noncoding = calls["Variant_Classification"].isin(NONCODING).to_numpy()
    distal = (
        noncoding
        & ~splice
        & ~prom
        & ~utr
        & (nearest_tss_distance(calls, transcripts) > DISTAL_MIN_TSS)
    )
    groups = {
        "splice": splice,
        "promoter_utr": noncoding & ~splice & (prom | utr),
        "distal": distal,
    }
    rng = np.random.default_rng(seed)
    picked = []
    for name, mask in groups.items():
        idx = np.flatnonzero(mask)
        take = rng.choice(idx, size=CONCORDANCE_COUNTS[name], replace=False)
        part = calls.iloc[np.sort(take)].copy()
        part["category"] = name
        picked.append(part)
    out = pd.concat(picked, ignore_index=True)
    out["histology"] = out["Donor_ID"].map(histology)
    out["tissue_terms"] = out["histology"].map(lambda h: ",".join(tissue_for_cancer_type(h).terms))
    out["reason"] = "concordance set: " + out["category"]
    out = out.rename(
        columns={"chrom_38": "chrom", "start_38": "pos", "ref_38": "ref", "alt_38": "alt"}
    )
    return out[
        [
            "chrom",
            "pos",
            "ref",
            "alt",
            "category",
            "histology",
            "tissue_terms",
            "Variant_Classification",
            "reason",
        ]
    ]
