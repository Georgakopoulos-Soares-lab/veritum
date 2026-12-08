"""PCAWG consensus copy number by coordinates (GRCh38), for T2 and `gene_burden`.

The gene-level consensus file (`all_samples.consensus_CN.by_gene.170214.txt.gz`) names genes by
old symbols and Entrez IDs only, so joining it to GENCODE v46 by symbol loses many genes
(10,249 of 37,598 T2 outlier pairs). Instead:

1. `build_segments` reads the segment-level consensus calls
   (`consensus.20170119.somatic.cna.icgc.public.tar.gz`, GRCh37, one file per tumor aliquot)
   for the open-WGS donors, and lifts each segment to GRCh38 with the UCSC chain: the first
   liftable base from the segment start and the last liftable base from its end (searching
   inwards in `LIFT_STEP` steps). A segment is `ok` when both ends land on the same primary
   chromosome and strand, in order. Otherwise (it spans a rearrangement between the builds) it
   is lifted piecewise: points every `max(PIECE_MIN_STEP, length / PIECE_POINTS)` bp are lifted
   and each run of consecutive points on one chromosome and strand, in order, becomes a piece
   (`ok_piece`). Segments with no liftable point are `unmapped`.
2. `gene_copy_number` gives a gene the total copy number of the lifted segment that covers
   most of its v46 gene body (`cn_join = "segment_overlap"`); `none` when no segment overlaps.
"""

from __future__ import annotations

import io
import json
import tarfile
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from veritum.ingest.lift import PRIMARY_CHROMS, open_chain, ucsc_chrom

SEGMENTS = "pcawg/consensus_cnv/consensus.20170119.somatic.cna.icgc.public.tar.gz"
CHAIN = "ucsc_chain/hg19ToHg38.over.chain.gz"
OUT = "pcawg_cn_segments.parquet"
LIFT_STEP = 1_000
PIECE_MIN_STEP, PIECE_POINTS, PIECE_MAX_JUMP = 1_000, 2_000, 100_000
LIFTED_OK = ("ok", "ok_piece")
CN_JOIN = "segment_overlap"
SEGMENT_COLUMNS = ["chromosome", "start", "end", "total_cn", "major_cn", "minor_cn", "star"]
Log = Callable[[str], None]


def read_segments(tar_path: Path, aliquots: set[str]) -> pd.DataFrame:
    """Segments of the given tumor aliquots (GRCh37, 1-based closed)."""
    frames = []
    with tarfile.open(tar_path, "r:gz") as tar:
        for member in tar:
            if not member.isfile():
                continue
            aliquot = Path(member.name).name.split(".", 1)[0]
            if aliquot not in aliquots:
                continue
            fh = tar.extractfile(member)
            if fh is None:
                continue
            seg = pd.read_csv(io.BytesIO(fh.read()), sep="\t", dtype={"chromosome": str})
            seg = seg.loc[:, [c for c in SEGMENT_COLUMNS if c in seg.columns]]
            seg.insert(0, "aliquot", aliquot)
            frames.append(seg)
    if not frames:
        return pd.DataFrame(columns=["aliquot", *SEGMENT_COLUMNS])
    return pd.concat(frames, ignore_index=True)


def _first_liftable(
    target: Any, start: int, end: int, step: int, forward: bool
) -> tuple[str, int, str] | None:
    """First position from `start` (forward) or `end` (backward) that lifts uniquely."""
    positions = range(start, end + 1, step) if forward else range(end, start - 1, -step)
    for pos in positions:
        hits = target[pos]
        if len(hits) == 1:
            chrom, lifted, strand = hits[0]
            return str(chrom), int(lifted), str(strand)
    return None


def lift_segment(
    chain: Any, chrom: str, start: int, end: int, step: int = LIFT_STEP
) -> dict[str, Any]:
    """Lift one GRCh37 segment; returns status and GRCh38 chrom/start/end (1-based closed)."""
    target = chain[ucsc_chrom(chrom)]
    first = _first_liftable(target, start, end, step, forward=True)
    last = _first_liftable(target, start, end, step, forward=False)
    if first is None or last is None:
        return {"lift_status": "unmapped", "chrom_38": None, "start_38": None, "end_38": None}
    (c1, p1, s1), (c2, p2, s2) = first, last
    if c1 != c2 or s1 != s2 or c1 not in PRIMARY_CHROMS:
        return {"lift_status": "split", "chrom_38": None, "start_38": None, "end_38": None}
    lo, hi = (p1, p2) if s1 == "+" else (p2, p1)
    if hi < lo:
        return {"lift_status": "split", "chrom_38": None, "start_38": None, "end_38": None}
    return {"lift_status": "ok", "chrom_38": c1, "start_38": lo, "end_38": hi}


def lift_pieces(
    chain: Any,
    chrom: str,
    start: int,
    end: int,
    min_step: int = PIECE_MIN_STEP,
    points: int = PIECE_POINTS,
) -> list[tuple[str, int, int]]:
    """Lift a segment piecewise: GRCh38 (chrom, start, end) of each run of sampled points that
    land in order on one primary chromosome and strand."""
    target = chain[ucsc_chrom(chrom)]
    step = max(min_step, (end - start) // points)
    positions = [*range(start, end + 1, step)]
    if positions[-1] != end:
        positions.append(end)
    pieces: list[tuple[str, int, int]] = []
    run: list[tuple[str, int, str]] = []

    def close() -> None:
        if run:
            lifted = [p for _, p, _ in run]
            pieces.append((run[0][0], min(lifted), max(lifted)))
        run.clear()

    for pos in positions:
        hits = target[pos]
        if len(hits) != 1 or hits[0][0] not in PRIMARY_CHROMS:
            close()
            continue
        c, p, strand = str(hits[0][0]), int(hits[0][1]), str(hits[0][2])
        if run:
            pc, pp, ps = run[-1]
            in_order = p > pp if strand == "+" else p < pp
            if (
                c != pc
                or strand != ps
                or not in_order
                or abs(p - pp) > max(10 * step, PIECE_MAX_JUMP)
            ):
                close()
        run.append((c, p, strand))
    close()
    return pieces


def lift_segments(segments: pd.DataFrame, chain: Any, step: int = LIFT_STEP) -> pd.DataFrame:
    """One row per lifted segment or piece; `lift_status` ok / ok_piece / split / unmapped
    (split and unmapped rows have no GRCh38 coordinates)."""
    rows = []
    for row in segments.reset_index(drop=True).itertuples(index=False):
        rec = row._asdict()
        chrom, start, end = str(rec["chromosome"]), int(rec["start"]), int(rec["end"])
        lifted = lift_segment(chain, chrom, start, end, step)
        if lifted["lift_status"] == "ok":
            rows.append({**rec, **lifted})
            continue
        pieces = lift_pieces(chain, chrom, start, end)
        if not pieces:
            rows.append({**rec, **lifted})
            continue
        for c, lo, hi in pieces:
            rows.append(
                {**rec, "lift_status": "ok_piece", "chrom_38": c, "start_38": lo, "end_38": hi}
            )
    out = pd.DataFrame(rows)
    out["start_38"] = out["start_38"].astype("Int64")
    out["end_38"] = out["end_38"].astype("Int64")
    return out


def build_segments(data_dir: Path, log: Log = print) -> dict[str, Any]:
    """Lifted segments of the open-WGS donors -> data/processed/pcawg_cn_segments.parquet."""
    processed = data_dir / "processed"
    donors = pd.read_parquet(processed / "pcawg_donors.parquet")
    donors = donors[donors["has_open_wgs"]]
    aliquot_to_donor = dict(
        zip(donors["tumor_wgs_aliquot_id"], donors["icgc_donor_id"], strict=True)
    )
    segments = read_segments(data_dir / "raw" / SEGMENTS, set(aliquot_to_donor))
    log(f"{len(segments)} segments in {segments['aliquot'].nunique()} aliquots")
    lifted = lift_segments(segments, open_chain(data_dir / "raw" / CHAIN))
    lifted.insert(0, "donor_id", lifted["aliquot"].map(aliquot_to_donor))
    lifted.to_parquet(processed / OUT, index=False)
    pieces = lifted[lifted["lift_status"] == "ok_piece"]
    report = {
        "open_wgs_donors": len(aliquot_to_donor),
        "aliquots_with_segments": int(lifted["aliquot"].nunique()),
        "segments": len(segments),
        "segments_ok": int((lifted["lift_status"] == "ok").sum()),
        "segments_lifted_piecewise": int(
            pieces.drop_duplicates(["aliquot", "chromosome", "start", "end"]).shape[0]
        ),
        "pieces": len(pieces),
        "segments_unmapped": int((lifted["lift_status"] == "unmapped").sum()),
        "segments_split_without_pieces": int((lifted["lift_status"] == "split").sum()),
    }
    (processed / "pcawg_cn_segments_report.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def load_segments(data_dir: Path) -> pd.DataFrame:
    path = data_dir / "processed" / OUT
    if not path.is_file():
        raise FileNotFoundError(f"{path} missing; run `veritum data build-cn`")
    seg = pd.read_parquet(path)
    return seg[seg["lift_status"].isin(LIFTED_OK)].reset_index(drop=True)


class SegmentIndex:
    """Per-donor, per-chromosome sorted lifted segments for overlap queries."""

    def __init__(self, segments: pd.DataFrame) -> None:
        self._by: dict[tuple[str, str], tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
        for (donor, chrom), sub in segments.groupby(["donor_id", "chrom_38"], sort=False):
            sub = sub.sort_values("start_38")
            self._by[(str(donor), str(chrom))] = (
                sub["start_38"].to_numpy(np.int64),
                sub["end_38"].to_numpy(np.int64),
                pd.to_numeric(sub["total_cn"], errors="coerce").to_numpy(float),
            )
        self.donors = {d for d, _ in self._by}

    def gene_copy_number(self, donor: str, chrom: str, start: int, end: int) -> dict[str, Any]:
        """Total CN of the segment covering most of [start, end]; n overlapping segments."""
        empty = {"copy_number": None, "cn_join": "none", "cn_segments": 0, "cn_covered": 0.0}
        arrays = self._by.get((donor, chrom))
        if arrays is None:
            return empty
        starts, ends, cns = arrays
        hit = (starts <= end) & (ends >= start)
        if not hit.any():
            return empty
        overlap = np.minimum(ends[hit], end) - np.maximum(starts[hit], start) + 1
        best = int(np.argmax(overlap))
        cn = cns[hit][best]
        return {
            "copy_number": None if np.isnan(cn) else float(cn),
            "cn_join": CN_JOIN if not np.isnan(cn) else "none",
            "cn_segments": int(hit.sum()),
            "cn_covered": float(min(overlap.sum(), end - start + 1) / (end - start + 1)),
        }


def pairs_copy_number(
    pairs: pd.DataFrame, genes: pd.DataFrame, index: SegmentIndex
) -> pd.DataFrame:
    """copy_number, cn_join, cn_segments, cn_covered for (donor_id, gene_id) rows, by the v46
    gene body (genes: gene_id, chrom, start, end)."""
    body = genes.set_index("gene_id")[["chrom", "start", "end"]]
    rows = []
    for donor, gene_id in zip(pairs["donor_id"], pairs["gene_id"], strict=True):
        if gene_id not in body.index:
            rows.append(
                {"copy_number": None, "cn_join": "none", "cn_segments": 0, "cn_covered": 0.0}
            )
            continue
        chrom, start, end = body.loc[gene_id]
        rows.append(index.gene_copy_number(str(donor), str(chrom), int(start), int(end)))
    out = pd.DataFrame(rows, index=pairs.index)
    out["copy_number"] = pd.to_numeric(out["copy_number"], errors="coerce")
    return out
