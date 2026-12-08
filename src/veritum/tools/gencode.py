"""GENCODE v46 basic annotation (GRCh38): gene TSSs, exon boundaries, UTRs.

`build_tables` parses the GTF once into Parquet tables under data/processed/gencode/;
`load_annotation` turns them into per-chromosome sorted arrays for fast, vectorized queries:

- exon boundaries: the first and last base of every exon that borders an intron (internal
  boundaries of multi-exon transcripts; a transcript's own start and end are not splice sites);
- promoters: -2 kb to +500 bp of every basic transcript's TSS, strand-aware;
- UTRs: GENCODE `UTR` features (5' and 3' not distinguished by GENCODE);
- gene TSS: the Ensembl canonical transcript's TSS, else the gene's 5' end.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.csv as pacsv

from veritum.tools.base import IndexMissingError, ToolContext
from veritum.tools.variants import CHROM_INDEX

SOURCE, RAW = "gencode", "gencode.v46.basic.annotation.gtf.gz"
RELEASE = "GENCODE v46 basic"
PROMOTER_UPSTREAM, PROMOTER_DOWNSTREAM = 2000, 500
GTF_COLUMNS = ["chrom", "source", "feature", "start", "end", "score", "strand", "frame", "attr"]
TABLES = ("genes", "transcripts", "exons", "utrs")
_ATTRS = ("gene_id", "gene_name", "gene_type", "transcript_id", "transcript_type")


def tables_dir(ctx: ToolContext) -> Path:
    return ctx.processed(f"gencode/v46_basic.{ctx.data_sha(SOURCE, RAW)[:12]}")


def data_version(ctx: ToolContext) -> str:
    return f"gencode-v46-basic+{ctx.data_version(SOURCE, RAW)}"


def _attr(series: pd.Series, name: str) -> pd.Series:
    return series.str.extract(rf'{name} "([^"]*)"', expand=False)


def _skip_header(row: object) -> str:
    return "skip"  # the '##' header lines have one column


def parse_gtf(path: Path) -> dict[str, pd.DataFrame]:
    """GTF -> genes / transcripts / exons / utrs tables (primary chromosomes only)."""
    table = pacsv.read_csv(
        path,
        read_options=pacsv.ReadOptions(column_names=GTF_COLUMNS),
        parse_options=pacsv.ParseOptions(
            delimiter="\t", quote_char=False, invalid_row_handler=_skip_header
        ),
        convert_options=pacsv.ConvertOptions(
            column_types={"start": pa.int64(), "end": pa.int64()},
            include_columns=["chrom", "feature", "start", "end", "strand", "attr"],
        ),
    )
    df = table.to_pandas()
    df = df[~df["chrom"].str.startswith("#") & df["chrom"].isin(CHROM_INDEX)]
    df = df[df["feature"].isin(["gene", "transcript", "exon", "UTR"])].reset_index(drop=True)
    for name in _ATTRS:
        df[name] = _attr(df["attr"], name)
    df["canonical"] = df["attr"].str.contains('tag "Ensembl_canonical"', regex=False)
    df["exon_number"] = pd.to_numeric(_attr(df["attr"], "exon_number"), errors="coerce")
    df = df.drop(columns=["attr"])
    df["gene_id_version"] = df["gene_id"]
    df["gene_id"] = df["gene_id"].str.split(".").str[0]
    out: dict[str, pd.DataFrame] = {}
    gene_cols = ["gene_id", "gene_id_version", "gene_name", "gene_type", "chrom", "start", "end"]
    tx_cols = [*gene_cols[:4], "transcript_id", "transcript_type", "chrom", "start", "end"]
    out["genes"] = df.loc[df["feature"] == "gene", [*gene_cols, "strand"]]
    tx = df.loc[df["feature"] == "transcript", [*tx_cols, "strand", "canonical"]].copy()
    tx["tss"] = np.where(tx["strand"] == "+", tx["start"], tx["end"])
    out["transcripts"] = tx
    ex_cols = ["gene_id", "gene_name", "transcript_id", "chrom", "start", "end", "strand"]
    out["exons"] = df.loc[df["feature"] == "exon", [*ex_cols, "exon_number"]]
    out["utrs"] = df.loc[df["feature"] == "UTR", ex_cols]
    canonical = tx[tx["canonical"]].drop_duplicates("gene_id").set_index("gene_id")["tss"]
    genes = out["genes"].copy()
    fallback = np.where(genes["strand"] == "+", genes["start"], genes["end"])
    genes["tss"] = genes["gene_id"].map(canonical).fillna(pd.Series(fallback, genes.index))
    genes["tss"] = genes["tss"].astype("int64")
    out["genes"] = genes
    return {k: v.reset_index(drop=True) for k, v in out.items()}


def build_tables(ctx: ToolContext, force: bool = False) -> dict[str, int]:
    out = tables_dir(ctx)
    if not force and all((out / f"{name}.parquet").is_file() for name in TABLES):
        return {name: len(pd.read_parquet(out / f"{name}.parquet")) for name in TABLES}
    out.mkdir(parents=True, exist_ok=True)
    tables = parse_gtf(ctx.raw(SOURCE, RAW))
    for name, frame in tables.items():
        frame.to_parquet(out / f"{name}.parquet", index=False)
    return {name: len(frame) for name, frame in tables.items()}


def exon_boundaries(exons: pd.DataFrame) -> pd.DataFrame:
    """Exon bases that border an intron: per transcript, all exon starts but the 5'-most
    genomic one and all exon ends but the 3'-most one. Columns chrom, pos, gene_name."""
    ex = exons.sort_values(["transcript_id", "start"])
    grp = ex.groupby("transcript_id", sort=False)
    first = grp["start"].transform("min") == ex["start"]
    last = grp["end"].transform("max") == ex["end"]
    starts = ex.loc[~first, ["chrom", "start", "gene_name"]].rename(columns={"start": "pos"})
    ends = ex.loc[~last, ["chrom", "end", "gene_name"]].rename(columns={"end": "pos"})
    both = pd.concat([starts, ends], ignore_index=True).drop_duplicates(["chrom", "pos"])
    return both.sort_values(["chrom", "pos"]).reset_index(drop=True)


def promoter_intervals(transcripts: pd.DataFrame) -> pd.DataFrame:
    """-2 kb to +500 bp of each transcript TSS (strand-aware). Columns chrom, start, end, gene."""
    plus = transcripts["strand"] == "+"
    tss = transcripts["tss"]
    start = np.where(plus, tss - PROMOTER_UPSTREAM, tss - PROMOTER_DOWNSTREAM)
    end = np.where(plus, tss + PROMOTER_DOWNSTREAM, tss + PROMOTER_UPSTREAM)
    return pd.DataFrame(
        {
            "chrom": transcripts["chrom"].to_numpy(),
            "start": np.maximum(start, 1),
            "end": end,
            "gene_name": transcripts["gene_name"].to_numpy(),
        }
    )


@dataclass(frozen=True)
class IntervalSet:
    """Intervals on one chromosome, for 'which intervals overlap [s, e]' queries."""

    start: np.ndarray  # sorted
    end: np.ndarray
    max_end: np.ndarray  # running maximum of `end`
    label: np.ndarray

    @classmethod
    def build(cls, start: Iterable[int], end: Iterable[int], label: Iterable[str]) -> IntervalSet:
        s, e = np.asarray(list(start), np.int64), np.asarray(list(end), np.int64)
        lab = np.asarray(list(label), dtype=object)
        order = np.argsort(s, kind="stable")
        s, e, lab = s[order], e[order], lab[order]
        max_end = np.maximum.accumulate(e) if len(e) else e
        return cls(s, e, max_end, lab)

    def overlaps(self, qs: np.ndarray, qe: np.ndarray) -> np.ndarray:
        """Boolean per query: does any interval overlap [qs, qe] (closed)?"""
        if len(self.start) == 0:
            return np.zeros(len(qs), dtype=bool)
        idx = np.searchsorted(self.start, qe, side="right") - 1  # last interval starting <= qe
        ok = idx >= 0
        hit = np.zeros(len(qs), dtype=bool)
        hit[ok] = self.max_end[idx[ok]] >= qs[ok]
        return hit

    def labels(self, qs: int, qe: int) -> list[str]:
        """Labels of all intervals overlapping [qs, qe]."""
        i = int(np.searchsorted(self.start, qe, side="right")) - 1
        found: set[str] = set()
        while i >= 0 and self.max_end[i] >= qs:
            if self.end[i] >= qs:
                found.add(str(self.label[i]))
            i -= 1
        return sorted(found)


@dataclass(frozen=True)
class Annotation:
    release: str
    boundaries: dict[str, np.ndarray]  # sorted positions per chromosome
    boundary_genes: dict[str, np.ndarray]
    promoters: dict[str, IntervalSet]
    utrs: dict[str, IntervalSet]
    genes: pd.DataFrame  # gene_id, gene_name, gene_type, chrom, strand, tss

    def boundary_distance(self, chrom: str, start: np.ndarray, end: np.ndarray) -> np.ndarray:
        """Distance (bp) from [start, end] to the nearest exon boundary base; 0 if it overlaps."""
        b = self.boundaries.get(chrom)
        if b is None or len(b) == 0:
            return np.full(len(start), np.iinfo(np.int64).max, dtype=np.int64)
        i = np.searchsorted(b, start, side="left")  # first boundary >= start
        right = b[np.minimum(i, len(b) - 1)]
        left = b[np.maximum(i - 1, 0)]
        d_right = np.where(right >= start, np.maximum(right - end, 0), np.iinfo(np.int64).max)
        d_left = np.where(left < start, start - left, np.iinfo(np.int64).max)
        return np.minimum(d_right, d_left).astype(np.int64)

    def nearest_boundary_gene(self, chrom: str, start: int, end: int) -> str | None:
        b = self.boundaries.get(chrom)
        if b is None or len(b) == 0:
            return None
        i = int(np.searchsorted(b, start))
        cands = [j for j in (i - 1, i) if 0 <= j < len(b)]
        j = min(
            cands,
            key=lambda k: 0 if start <= b[k] <= end else min(abs(b[k] - start), abs(b[k] - end)),
        )
        return str(self.boundary_genes[chrom][j])

    def in_promoter(self, chrom: str, start: np.ndarray, end: np.ndarray) -> np.ndarray:
        iv = self.promoters.get(chrom)
        return np.zeros(len(start), bool) if iv is None else iv.overlaps(start, end)

    def in_utr(self, chrom: str, start: np.ndarray, end: np.ndarray) -> np.ndarray:
        iv = self.utrs.get(chrom)
        return np.zeros(len(start), bool) if iv is None else iv.overlaps(start, end)


def _interval_sets(frame: pd.DataFrame) -> dict[str, IntervalSet]:
    return {
        str(chrom): IntervalSet.build(sub["start"], sub["end"], sub["gene_name"])
        for chrom, sub in frame.groupby("chrom", sort=False)
    }


@lru_cache(maxsize=2)
def _load(directory: Path) -> Annotation:
    if not (directory / "genes.parquet").is_file():
        raise IndexMissingError(
            f"GENCODE tables not built at {directory}; run `veritum data setup`"
        )
    read = {name: pd.read_parquet(directory / f"{name}.parquet") for name in TABLES}
    bounds = exon_boundaries(read["exons"])
    by_chrom = {str(c): sub for c, sub in bounds.groupby("chrom", sort=False)}
    return Annotation(
        release=RELEASE,
        boundaries={c: sub["pos"].to_numpy(np.int64) for c, sub in by_chrom.items()},
        boundary_genes={c: sub["gene_name"].to_numpy(object) for c, sub in by_chrom.items()},
        promoters=_interval_sets(promoter_intervals(read["transcripts"])),
        utrs=_interval_sets(read["utrs"]),
        genes=read["genes"][["gene_id", "gene_name", "gene_type", "chrom", "strand", "tss"]],
    )


def load_annotation(ctx: ToolContext) -> Annotation:
    return _load(tables_dir(ctx))


# --------------------------------------------------------------------------- coding sequence


def parse_cds(path: Path) -> pd.DataFrame:
    """CDS segments of each protein-coding gene's Ensembl canonical transcript (GTF `CDS`
    features; stop codons are not part of `CDS` in GENCODE)."""
    table = pacsv.read_csv(
        path,
        read_options=pacsv.ReadOptions(column_names=GTF_COLUMNS),
        parse_options=pacsv.ParseOptions(
            delimiter="\t", quote_char=False, invalid_row_handler=_skip_header
        ),
        convert_options=pacsv.ConvertOptions(
            column_types={"start": pa.int64(), "end": pa.int64()},
            include_columns=["chrom", "feature", "start", "end", "strand", "attr"],
        ),
    )
    df = table.to_pandas()
    df = df[(df["feature"] == "CDS") & df["chrom"].isin(CHROM_INDEX)]
    df = df[df["attr"].str.contains('tag "Ensembl_canonical"', regex=False)]
    df = df[df["attr"].str.contains('gene_type "protein_coding"', regex=False)]
    out = pd.DataFrame(
        {
            "gene_id": _attr(df["attr"], "gene_id").str.split(".").str[0],
            "gene_name": _attr(df["attr"], "gene_name"),
            "transcript_id": _attr(df["attr"], "transcript_id"),
            "chrom": df["chrom"],
            "start": df["start"],
            "end": df["end"],
            "strand": df["strand"],
        }
    )
    return out.sort_values(["chrom", "start"]).reset_index(drop=True)


def cds_table(ctx: ToolContext) -> pd.DataFrame:
    """Canonical CDS segments (cached as cds.parquet next to the other GENCODE tables)."""
    path = tables_dir(ctx) / "cds.parquet"
    if not path.is_file():
        path.parent.mkdir(parents=True, exist_ok=True)
        parse_cds(ctx.raw(SOURCE, RAW)).to_parquet(path, index=False)
    return pd.read_parquet(path)


def merge_intervals(starts: Iterable[int], ends: Iterable[int]) -> list[tuple[int, int]]:
    """Union of closed intervals, sorted."""
    pairs = sorted(zip(starts, ends, strict=True))
    out: list[tuple[int, int]] = []
    for s, e in pairs:
        if out and s <= out[-1][1] + 1:
            out[-1] = (out[-1][0], max(out[-1][1], e))
        else:
            out.append((s, e))
    return out
