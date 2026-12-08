"""Parquet files sorted by an int64 `key` column (chromosome << 32 | position).

Built once in `data/processed/knowledge/`; a lookup reads only the row group(s) whose key range
contains the query, using the row-group statistics, so it takes milliseconds.
"""

from __future__ import annotations

import shutil
import threading
from collections.abc import Iterable
from functools import lru_cache
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from veritum.tools.base import IndexMissingError

KEY = "key"
ROW_GROUP_ROWS = 32_768


def build_sorted_index(
    tables: Iterable[pa.Table],
    out: Path,
    row_group_rows: int = ROW_GROUP_ROWS,
    force: bool = False,
) -> int:
    """Write `tables` (each with an int64 `key` column) to `out`, sorted by key.

    Input may arrive in any order: rows are first split into one part file per chromosome,
    then each chromosome is sorted in memory and appended in key order. An existing `out` is
    kept unless `force` (index names carry the source file's sha256 prefix).
    """
    if out.is_file() and not force:
        return int(pq.ParquetFile(out).metadata.num_rows)
    parts_dir = out.with_name(out.name + ".parts")
    shutil.rmtree(parts_dir, ignore_errors=True)
    parts_dir.mkdir(parents=True)
    writers: dict[int, pq.ParquetWriter] = {}
    schema: pa.Schema | None = None
    try:
        for table in tables:
            schema = schema or table.schema
            chrom = pc.shift_right(table[KEY], 32)
            for c in np.unique(chrom.to_numpy()):
                part = table.filter(pc.equal(chrom, int(c)))
                if int(c) not in writers:
                    writers[int(c)] = pq.ParquetWriter(parts_dir / f"{int(c):02d}.parquet", schema)
                writers[int(c)].write_table(part)
    finally:
        for writer in writers.values():
            writer.close()
    if schema is None:
        raise ValueError(f"no rows to index for {out}")
    rows = 0
    tmp = out.with_suffix(".tmp")
    with pq.ParquetWriter(tmp, schema) as writer:
        for c in sorted(writers):
            table = pq.read_table(parts_dir / f"{c:02d}.parquet").sort_by(KEY)
            writer.write_table(table, row_group_size=row_group_rows)
            rows += table.num_rows
    shutil.rmtree(parts_dir)
    tmp.replace(out)
    return rows


class SortedKeyIndex:
    """Read-side of a sorted Parquet index."""

    def __init__(self, path: Path) -> None:
        if not path.is_file():
            raise IndexMissingError(f"missing index {path}; run `veritum data setup`")
        self.path = path
        self.file = pq.ParquetFile(path)
        # One ParquetFile is shared by all callers (open_index is cached); pyarrow's read cache
        # is not safe for concurrent reads, so reads are serialized.
        self._lock = threading.Lock()
        meta = self.file.metadata
        col = self.file.schema_arrow.get_field_index(KEY)
        stats = [meta.row_group(i).column(col).statistics for i in range(meta.num_row_groups)]
        self.mins = np.array([s.min for s in stats], dtype=np.int64)
        self.maxs = np.array([s.max for s in stats], dtype=np.int64)

    def lookup(self, key: int) -> pa.Table:
        """All rows with this key (empty table if none)."""
        first = int(np.searchsorted(self.maxs, key, side="left"))
        groups = []
        i = first
        while i < len(self.mins) and self.mins[i] <= key:
            groups.append(i)
            i += 1
        if not groups:
            return self.file.schema_arrow.empty_table()
        with self._lock:
            table = self.file.read_row_groups(groups)
        return table.filter(pc.equal(table[KEY], key))

    def lookup_range(self, lo: int, hi: int) -> pa.Table:
        """All rows with lo <= key <= hi (empty table if none)."""
        first = int(np.searchsorted(self.maxs, lo, side="left"))
        groups = []
        i = first
        while i < len(self.mins) and self.mins[i] <= hi:
            groups.append(i)
            i += 1
        if not groups:
            return self.file.schema_arrow.empty_table()
        with self._lock:
            table = self.file.read_row_groups(groups)
        keys = table[KEY]
        return table.filter(pc.and_(pc.greater_equal(keys, lo), pc.less_equal(keys, hi)))


@lru_cache(maxsize=16)
def open_index(path: Path) -> SortedKeyIndex:
    return SortedKeyIndex(path)
