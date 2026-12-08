"""Lift GRCh37 mutation calls to GRCh38 with the UCSC chain file (`liftover` library).

Every original column is kept unchanged; the GRCh38 columns and `liftover_status` are appended.
No row is dropped: rows that cannot be lifted keep null GRCh38 fields.

Statuses:
- ok: start and end map uniquely, to one chromosome and strand, with the original span length.
- unmapped: start or end has no target.
- multiple: start or end has more than one target.
- split: start and end map to different chromosomes or strands, or to a different span length.
- non_primary: lifts cleanly, but onto an alt, random or unplaced GRCh38 contig (e.g.
  chr7_KI270803v1_alt), not chr1-22, X, Y or M (coordinates kept, flagged).
- ref_mismatch: lifted missense SNV whose GRCh38 position is in AlphaMissense with a different
  reference allele (coordinates kept, flagged).
"""

from __future__ import annotations

import json
import time
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.csv as pacsv
import pyarrow.parquet as pq
from liftover import ChainFile

BATCH_ROWS = 500_000
STATUSES = ("ok", "unmapped", "split", "multiple", "non_primary", "ref_mismatch")
PRIMARY_CHROMS = frozenset(f"chr{c}" for c in [*map(str, range(1, 23)), "X", "Y", "M"])
LIFT_COLUMNS = (
    "chrom_38",
    "start_38",
    "end_38",
    "ref_38",
    "alt_38",
    "strand_38",
    "liftover_status",
)
_LIFT_DTYPES = {
    "chrom_38": "str",
    "start_38": "Int64",
    "end_38": "Int64",
    "ref_38": "str",
    "alt_38": "str",
    "strand_38": "str",
    "liftover_status": "str",
}
_LIFT_FIELDS = [
    pa.field(name, pa.int64() if dtype == "Int64" else pa.string())
    for name, dtype in _LIFT_DTYPES.items()
]


@dataclass(frozen=True)
class MutationColumns:
    chrom: str
    start: str
    end: str
    ref: str = "Reference_Allele"
    allele1: str = "Tumor_Seq_Allele1"
    allele2: str = "Tumor_Seq_Allele2"
    variant_type: str = "Variant_Type"
    classification: str = "Variant_Classification"


MUTATION_TABLES = {
    "pcawg_mutations": MutationColumns("Chromosome", "Start_position", "End_position"),
    "tcga_mutations": MutationColumns("Chromosome", "Start_Position", "End_Position"),
    "msk_chord_mutations": MutationColumns("Chromosome", "Start_Position", "End_Position"),
}


def open_chain(path: Path) -> ChainFile:
    """GRCh37 -> GRCh38 chain; positions in and out are 1-based."""
    return ChainFile(str(path), one_based=True)


# --------------------------------------------------------------------------- one call

_COMPLEMENT = str.maketrans("ACGTNacgtn", "TGCANtgcan")


def reverse_complement(allele: str | None) -> str | None:
    """Reverse complement of an allele; `-` (MAF empty allele) and None are unchanged."""
    if allele is None or allele == "-":
        return allele
    return allele.translate(_COMPLEMENT)[::-1]


def ucsc_chrom(chrom: str) -> str:
    """GRCh37 chromosome name (`5`, `X`, `MT`) to the UCSC name used by the chain (`chr5`)."""
    chrom = chrom.removeprefix("chr")
    return "chrM" if chrom in ("M", "MT") else f"chr{chrom}"


def alt_allele(ref: str | None, allele1: str | None, allele2: str | None) -> str | None:
    """MAF alternate allele: Tumor_Seq_Allele2, or Allele1 when Allele2 equals the reference."""
    if allele2 is not None and allele2 != ref:
        return allele2
    return allele1 if allele1 != ref else allele2


@dataclass(frozen=True)
class Lifted:
    status: str
    chrom: str | None = None
    start: int | None = None
    end: int | None = None
    strand: str | None = None


def lift_interval(
    chain: ChainFile, chrom: str | None, start: int | None, end: int | None
) -> Lifted:
    """Lift a 1-based closed interval. Only `ok` and `non_primary` results carry coordinates."""
    if chrom is None or start is None or end is None:
        return Lifted("unmapped")
    target = chain[ucsc_chrom(chrom)]
    start_hits = target[start]
    end_hits = start_hits if end == start else target[end]
    if not start_hits or not end_hits:
        return Lifted("unmapped")
    if len(start_hits) > 1 or len(end_hits) > 1:
        return Lifted("multiple")
    (s_chrom, s_pos, s_strand), (e_chrom, e_pos, e_strand) = start_hits[0], end_hits[0]
    if s_chrom != e_chrom or s_strand != e_strand or abs(e_pos - s_pos) != end - start:
        return Lifted("split")
    status = "ok" if s_chrom in PRIMARY_CHROMS else "non_primary"
    return Lifted(status, s_chrom, min(s_pos, e_pos), max(s_pos, e_pos), s_strand)


# --------------------------------------------------------------------------- AlphaMissense check

_CHROM_INDEX = {f"chr{c}": i for i, c in enumerate([*map(str, range(1, 23)), "X", "Y", "M"], 1)}
_BASE_CODE = {"A": 0, "C": 1, "G": 2, "T": 3}
AM_COLUMNS = [
    "CHROM",
    "POS",
    "REF",
    "ALT",
    "genome",
    "uniprot_id",
    "transcript_id",
    "protein_variant",
    "am_pathogenicity",
    "am_class",
]


def _position_keys(chrom: np.ndarray, pos: np.ndarray, ref: np.ndarray) -> np.ndarray:
    """int64 key for (chrom, pos, ref base); -1 where any part is not encodable."""
    c = np.array([_CHROM_INDEX.get(x, 0) for x in chrom], dtype=np.int64)
    b = np.array([_BASE_CODE.get(x, -1) for x in ref], dtype=np.int64)
    keys = ((c << 32) + pos.astype(np.int64)) * 4 + b
    keys[(c == 0) | (b < 0)] = -1
    return keys


def _in_sorted(values: np.ndarray, sorted_unique: np.ndarray) -> np.ndarray:
    if len(sorted_unique) == 0:
        return np.zeros(len(values), dtype=bool)
    idx = np.clip(np.searchsorted(sorted_unique, values), 0, len(sorted_unique) - 1)
    return np.asarray(sorted_unique[idx] == values)


@dataclass(frozen=True)
class RefIndex:
    """Sorted unique (chrom, pos, ref) keys and (chrom, pos) keys from AlphaMissense."""

    with_ref: np.ndarray
    positions: np.ndarray

    def check(self, keys: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """(position present, same ref) for each key."""
        return _in_sorted(keys // 4, self.positions), _in_sorted(keys, self.with_ref)


def load_alphamissense_index(path: Path) -> RefIndex:
    """Read CHROM, POS, REF from AlphaMissense_hg38.tsv.gz (3 comment lines, then a header)."""
    reader = pacsv.open_csv(
        path,
        read_options=pacsv.ReadOptions(skip_rows=4, column_names=AM_COLUMNS),
        parse_options=pacsv.ParseOptions(delimiter="\t"),
        convert_options=pacsv.ConvertOptions(
            include_columns=["CHROM", "POS", "REF"],
            column_types={"CHROM": pa.string(), "POS": pa.int64(), "REF": pa.string()},
        ),
    )
    parts = []
    for batch in reader:
        keys = _position_keys(
            batch.column("CHROM").to_numpy(zero_copy_only=False),
            batch.column("POS").to_numpy(),
            batch.column("REF").to_numpy(zero_copy_only=False),
        )
        parts.append(np.unique(keys[keys >= 0]))
    with_ref = np.unique(np.concatenate(parts)) if parts else np.empty(0, dtype=np.int64)
    return RefIndex(with_ref, np.unique(with_ref // 4))


# --------------------------------------------------------------------------- tables


@dataclass
class LiftReport:
    table: str
    rows: int = 0
    status: Counter[str] = field(default_factory=Counter)
    minus_strand: int = 0
    missense_snvs_ok: int = 0  # lifted (ok) missense SNVs, before the reference check
    am_position_found: int = 0
    am_ref_match: int = 0
    seconds: float = 0.0

    def as_dict(self) -> dict[str, Any]:
        return {
            "table": self.table,
            "rows": self.rows,
            "status": {s: self.status.get(s, 0) for s in STATUSES},
            "minus_strand": self.minus_strand,
            "missense_snvs_ok": self.missense_snvs_ok,
            "am_position_found": self.am_position_found,
            "am_ref_match": self.am_ref_match,
            "seconds": round(self.seconds, 1),
        }


def _values(batch: pa.RecordBatch, name: str) -> list[Any]:
    """Column as a Python list; all None if the table lacks it (e.g. no Tumor_Seq_Allele1)."""
    if name not in batch.schema.names:
        return [None] * batch.num_rows
    values: list[Any] = batch.column(name).to_pylist()
    return values


def _lift_columns(
    batch: pa.RecordBatch, cols: MutationColumns, chain: ChainFile, report: LiftReport
) -> dict[str, list[Any]]:
    out: dict[str, list[Any]] = {name: [] for name in LIFT_COLUMNS}
    rows = zip(
        *(
            _values(batch, c)
            for c in (cols.chrom, cols.start, cols.end, cols.ref, cols.allele1, cols.allele2)
        ),
        strict=True,
    )
    for chrom, start, end, ref, allele1, allele2 in rows:
        lifted = lift_interval(chain, chrom, start, end)
        ref_38 = alt_38 = None
        if lifted.status in ("ok", "non_primary"):
            ref_38, alt_38 = ref, alt_allele(ref, allele1, allele2)
            if lifted.strand == "-":
                ref_38, alt_38 = reverse_complement(ref_38), reverse_complement(alt_38)
                report.minus_strand += 1
        out["chrom_38"].append(lifted.chrom)
        out["start_38"].append(lifted.start)
        out["end_38"].append(lifted.end)
        out["ref_38"].append(ref_38)
        out["alt_38"].append(alt_38)
        out["strand_38"].append(lifted.strand)
        out["liftover_status"].append(lifted.status)
    return out


def _check_refs(
    batch: pa.RecordBatch,
    cols: MutationColumns,
    lifted: dict[str, list[Any]],
    ref_index: RefIndex | None,
    report: LiftReport,
) -> None:
    """Flag lifted missense SNVs whose GRCh38 position is in AlphaMissense with another ref."""
    status = np.array(lifted["liftover_status"], dtype=object)
    variant_type = np.array(_values(batch, cols.variant_type), dtype=object)
    classification = np.array(_values(batch, cols.classification), dtype=object)
    missense_snv = (
        (status == "ok") & (variant_type == "SNP") & (classification == "Missense_Mutation")
    )
    idx = np.flatnonzero(missense_snv)
    report.missense_snvs_ok += len(idx)
    if ref_index is None or len(idx) == 0:
        return
    keys = _position_keys(
        np.array([lifted["chrom_38"][i] for i in idx], dtype=object),
        np.array([lifted["start_38"][i] for i in idx], dtype=np.int64),
        np.array([lifted["ref_38"][i] for i in idx], dtype=object),
    )
    found, same = ref_index.check(keys)
    report.am_position_found += int(found.sum())
    report.am_ref_match += int(same.sum())
    for i in idx[found & ~same]:
        lifted["liftover_status"][i] = "ref_mismatch"


def _output_schema(schema: pa.Schema) -> pa.Schema:
    """Input schema without old lift columns, plus the lift columns, with pandas metadata."""
    base = pa.schema([f for f in schema if f.name not in LIFT_COLUMNS])
    metadata = dict(schema.metadata or {})
    if b"pandas" in metadata:
        pandas_meta = json.loads(metadata[b"pandas"])
        extra = pa.Schema.from_pandas(
            pd.DataFrame({k: pd.Series(dtype=v) for k, v in _LIFT_DTYPES.items()}),
            preserve_index=False,
        ).pandas_metadata
        pandas_meta["columns"] = [
            c for c in pandas_meta["columns"] if c["name"] not in LIFT_COLUMNS
        ] + extra["columns"]
        metadata[b"pandas"] = json.dumps(pandas_meta).encode()
    return pa.schema([*base, *_LIFT_FIELDS], metadata=metadata)


def lift_table(
    path: Path,
    cols: MutationColumns,
    chain: ChainFile,
    ref_index: RefIndex | None = None,
    *,
    batch_rows: int = BATCH_ROWS,
) -> LiftReport:
    """Add the GRCh38 columns to a mutation Parquet table in place, batch by batch."""
    started = time.monotonic()
    report = LiftReport(path.stem)
    source = pq.ParquetFile(path)
    schema = _output_schema(source.schema_arrow)
    tmp = path.with_suffix(".parquet.tmp")
    with pq.ParquetWriter(tmp, schema) as writer:
        for batch in source.iter_batches(batch_size=batch_rows):
            lifted = _lift_columns(batch, cols, chain, report)
            _check_refs(batch, cols, lifted, ref_index, report)
            arrays = [batch.column(f.name) for f in schema if f.name not in LIFT_COLUMNS]
            arrays += [pa.array(lifted[f.name], f.type) for f in _LIFT_FIELDS]
            writer.write_batch(pa.record_batch(arrays, schema=schema))
            report.rows += batch.num_rows
            report.status.update(lifted["liftover_status"])
    tmp.replace(path)
    report.seconds = time.monotonic() - started
    return report


def lift_all(
    processed_dir: Path,
    chain_path: Path,
    alphamissense_path: Path | None,
    log: Callable[[str], None] = print,
) -> list[LiftReport]:
    """Lift the mutation tables present (PCAWG, TCGA and, if built, MSK-CHORD); write
    data/processed/liftover_report.json."""
    if not chain_path.is_file():
        raise FileNotFoundError(f"missing {chain_path} (run `veritum data fetch ucsc_chain`)")
    chain = open_chain(chain_path)
    ref_index = None
    if alphamissense_path is not None and alphamissense_path.is_file():
        log("reading AlphaMissense positions for the reference-allele check ...")
        ref_index = load_alphamissense_index(alphamissense_path)
    else:
        log("AlphaMissense not found: skipping the reference-allele check")
    reports = []
    for name, cols in MUTATION_TABLES.items():
        path = processed_dir / f"{name}.parquet"
        if not path.is_file() and name == "msk_chord_mutations":
            continue  # optional (MSI refit only)
        log(f"lifting {name} ...")
        report = lift_table(path, cols, chain, ref_index)
        log(f"  {report.rows} rows, {dict(report.status)} ({report.seconds:.0f} s)")
        reports.append(report)
    out = processed_dir / "liftover_report.json"
    out.write_text(json.dumps([r.as_dict() for r in reports], indent=2) + "\n", encoding="utf-8")
    return reports
