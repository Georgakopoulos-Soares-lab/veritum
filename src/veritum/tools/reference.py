"""GRCh38 reference sequence (UCSC hg38, primary chromosomes) with random access.

`veritum data setup` turns `data/raw/grch38/hg38.fa.gz` into an uncompressed,
upper-case FASTA of the primary chromosomes (chr1-22, X, Y, M) with a samtools-style `.fai`
index under `data/processed/reference/`. `Reference.fetch` reads any 1-based closed interval.
"""

from __future__ import annotations

import gzip
import mmap
from collections.abc import Iterator
from dataclasses import dataclass
from functools import cache
from pathlib import Path

import numpy as np

from veritum.tools.base import ToolContext, ToolError
from veritum.tools.variants import CHROM_INDEX

SOURCE, RAW = "grch38", "hg38.fa.gz"
LINE = 60
# Base codes used by the numpy helpers: A=0, C=1, G=2, T=3, anything else (N) = 4.
CODE = np.full(256, 4, dtype=np.uint8)
for _i, _b in enumerate(b"ACGT"):
    CODE[_b] = _i
    CODE[_b + 32] = _i  # lower case


def reference_path(ctx: ToolContext) -> Path:
    return ctx.processed(f"reference/hg38.primary.{ctx.data_sha(SOURCE, RAW)[:12]}.fa")


def data_version(ctx: ToolContext) -> str:
    return f"hg38:{ctx.data_sha(SOURCE, RAW)[:12]}"


def _records(path: Path) -> Iterator[tuple[str, bytes]]:
    name: str | None = None
    parts: list[bytes] = []
    with gzip.open(path, "rb") as fh:
        for line in fh:
            if line.startswith(b">"):
                if name is not None:
                    yield name, b"".join(parts)
                name, parts = line[1:].split()[0].decode(), []
            elif name is not None and name in CHROM_INDEX:
                parts.append(line.rstrip())
    if name is not None:
        yield name, b"".join(parts)


def write_fasta(records: Iterator[tuple[str, bytes]], out: Path) -> dict[str, int]:
    """Upper-case FASTA (LINE bases per line) plus `.fai`; returns chromosome lengths."""
    lengths: dict[str, int] = {}
    tmp = out.with_suffix(".fa.tmp")
    fai_lines = []
    with tmp.open("wb") as fh:
        for name, seq in records:
            if name not in CHROM_INDEX or not seq:
                continue
            seq = seq.upper()
            fh.write(f">{name}\n".encode())
            offset = fh.tell()
            for i in range(0, len(seq), LINE):
                fh.write(seq[i : i + LINE] + b"\n")
            lengths[name] = len(seq)
            fai_lines.append(f"{name}\t{len(seq)}\t{offset}\t{LINE}\t{LINE + 1}\n")
    tmp.replace(out)
    Path(f"{out}.fai").write_text("".join(fai_lines), encoding="utf-8")
    return lengths


def build_reference(ctx: ToolContext, force: bool = False) -> Path:
    out = reference_path(ctx)
    if out.is_file() and Path(f"{out}.fai").is_file() and not force:
        return out
    out.parent.mkdir(parents=True, exist_ok=True)
    write_fasta(_records(ctx.raw(SOURCE, RAW)), out)
    return out


@dataclass(frozen=True)
class _Entry:
    length: int
    offset: int
    bases: int
    width: int


class Reference:
    """Random access to an indexed FASTA (1-based closed intervals, upper case)."""

    def __init__(self, path: Path) -> None:
        fai = Path(f"{path}.fai")
        if not path.is_file() or not fai.is_file():
            raise ToolError(f"missing reference {path}; run `veritum data setup`")
        self.path = path
        self.index: dict[str, _Entry] = {}
        for line in fai.read_text(encoding="utf-8").splitlines():
            name, length, offset, bases, width = line.split("\t")[:5]
            self.index[name] = _Entry(int(length), int(offset), int(bases), int(width))
        self._file = path.open("rb")
        self._map = mmap.mmap(self._file.fileno(), 0, access=mmap.ACCESS_READ)

    def length(self, chrom: str) -> int:
        return self.index[chrom].length

    def _byte(self, e: _Entry, pos0: int) -> int:
        return e.offset + (pos0 // e.bases) * e.width + pos0 % e.bases

    def fetch(self, chrom: str, start: int, end: int) -> str:
        """Bases start..end (1-based, inclusive); positions outside the chromosome are N."""
        e = self.index.get(chrom)
        if e is None or end < start:
            return "N" * max(0, end - start + 1)
        lo, hi = max(start, 1), min(end, e.length)
        if hi < lo:
            return "N" * (end - start + 1)
        raw = self._map[self._byte(e, lo - 1) : self._byte(e, hi - 1) + 1]
        seq = raw.replace(b"\n", b"").decode()
        return "N" * (lo - start) + seq + "N" * (end - hi)

    def codes(self, chrom: str, start: int = 1, end: int | None = None) -> np.ndarray:
        """Base codes (A0 C1 G2 T3 N4) of start..end (default: the whole chromosome)."""
        end = self.length(chrom) if end is None else end
        return CODE[np.frombuffer(self.fetch(chrom, start, end).encode(), dtype=np.uint8)]


@cache
def _open(path: Path) -> Reference:
    return Reference(path)


def load_reference(ctx: ToolContext) -> Reference:
    return _open(reference_path(ctx))
