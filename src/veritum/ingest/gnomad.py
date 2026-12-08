"""gnomAD v4.1 exome allele frequencies for chosen regions, read by HTTP range.

Only the allele-frequency fields are kept (AC, AN, AF, AF_grpmax, grpmax, fafmax_faf95_max and
FILTER). Every other INFO field is dropped while parsing and never stored: some are bundled
annotations under their own licenses (e.g. SpliceAI scores, CC BY-NC), which we do not use.

How: the per-chromosome tabix index (`.tbi`, a few tens of KB) is downloaded through the normal
manifest fetch (source `gnomad`). For each chromosome, the index gives the BGZF byte ranges that
cover the requested regions; those ranges are fetched with HTTP Range requests, decompressed and
parsed, and rows outside the regions are dropped. The result is one gzipped TSV per chromosome
under data/raw/gnomad/extracts/, recorded in the manifest (url = the VCF it was read from; the
regions and settings in `notes` and in a `.regions.tsv` next to it). Nothing here needs tabix,
htslib or pysam: the BGZF and tabix formats are read with the standard library (SAM/BAM spec,
"BGZF compression format" and "Tabix index file format").

Terms (checked 2026-11-16): primary data CC0, no reidentification attempts, attribution
requested (cite Chen et al. 2023, Nature, doi:10.1038/s41586-023-06045-0).
"""

from __future__ import annotations

import bisect
import gzip
import hashlib
import io
import struct
import urllib.request
import zlib
from collections.abc import Callable, Iterable, Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

from veritum.ingest.manifest import (
    ManifestEntry,
    load_manifest,
    save_manifest,
    sha256_file,
    utc_now,
)
from veritum.ingest.sources import GNOMAD_CHROMOSOMES, GNOMAD_EXOMES_PATH, check_allowed

RELEASE = "4.1"
EXOMES_BASE = f"https://storage.googleapis.com{GNOMAD_EXOMES_PATH}"
LICENCE = "CC0 (gnomAD primary data); cite Chen et al. 2023; no reidentification"
CHROMOSOMES = GNOMAD_CHROMOSOMES
# INFO fields kept (all Number=A or 1; gnomAD sites VCFs are split to one ALT per row).
FIELDS = ("AC", "AN", "AF", "AF_grpmax", "grpmax", "fafmax_faf95_max")
COLUMNS = ("chrom", "pos", "ref", "alt", "filter", *FIELDS)
MAX_BLOCK = 1 << 16  # a BGZF block is at most 64 KiB, compressed or not


def vcf_name(chrom: str) -> str:
    return f"gnomad.exomes.v{RELEASE}.sites.{chrom}.vcf.bgz"


def vcf_url(chrom: str) -> str:
    return EXOMES_BASE + vcf_name(chrom)


# --------------------------------------------------------------------------- tabix index


def reg2bins(beg: int, end: int) -> list[int]:
    """Bins that may hold records overlapping 0-based half-open [beg, end) (tabix/BAM scheme)."""
    end -= 1
    bins = [0]
    for shift, offset in ((26, 1), (23, 9), (20, 73), (17, 585), (14, 4681)):
        bins.extend(range(offset + (beg >> shift), offset + (end >> shift) + 1))
    return bins


@dataclass(frozen=True)
class RefIndex:
    bins: dict[int, list[tuple[int, int]]]  # bin -> [(virtual start, virtual end)]
    linear: list[int]  # smallest virtual offset per 16 kb window


@dataclass(frozen=True)
class TabixIndex:
    names: list[str]
    refs: dict[str, RefIndex]

    def chunks(self, chrom: str, beg: int, end: int) -> list[tuple[int, int]]:
        """Virtual-offset chunks covering 0-based half-open [beg, end), sorted and merged."""
        ref = self.refs.get(chrom)
        if ref is None:
            return []
        window = beg >> 14
        min_off = ref.linear[min(window, len(ref.linear) - 1)] if ref.linear else 0
        found = [(s, e) for b in reg2bins(beg, end) for s, e in ref.bins.get(b, []) if e > min_off]
        return merge_virtual(found)


def merge_virtual(chunks: Iterable[tuple[int, int]]) -> list[tuple[int, int]]:
    out: list[tuple[int, int]] = []
    for s, e in sorted(chunks):
        if out and s <= out[-1][1]:
            out[-1] = (out[-1][0], max(out[-1][1], e))
        else:
            out.append((s, e))
    return out


def parse_tbi(data: bytes) -> TabixIndex:
    """Parse a decompressed .tbi file."""
    if data[:4] != b"TBI\x01":
        raise ValueError("not a tabix index (bad magic)")
    n_ref, _fmt, _cseq, _cbeg, _cend, _meta, _skip, l_nm = struct.unpack_from("<8i", data, 4)
    pos = 36
    names = [n.decode() for n in data[pos : pos + l_nm].split(b"\x00") if n]
    pos += l_nm
    refs: dict[str, RefIndex] = {}
    for i in range(n_ref):
        (n_bin,) = struct.unpack_from("<i", data, pos)
        pos += 4
        bins: dict[int, list[tuple[int, int]]] = {}
        for _ in range(n_bin):
            b, n_chunk = struct.unpack_from("<Ii", data, pos)
            pos += 8
            flat = struct.unpack_from(f"<{2 * n_chunk}Q", data, pos)
            pos += 16 * n_chunk
            bins[b] = list(zip(flat[0::2], flat[1::2], strict=True))
        (n_intv,) = struct.unpack_from("<i", data, pos)
        pos += 4
        linear = list(struct.unpack_from(f"<{n_intv}Q", data, pos))
        pos += 8 * n_intv
        refs[names[i]] = RefIndex(bins, linear)
    return TabixIndex(names, refs)


def read_tbi(path: Path) -> TabixIndex:
    return parse_tbi(gzip.decompress(path.read_bytes()))


# --------------------------------------------------------------------------- BGZF


def bgzf_decompress(data: bytes) -> tuple[bytes, list[int]]:
    """Decompress whole BGZF blocks from `data` (a trailing partial block is ignored).

    Returns the text and the compressed offset (within `data`) where each block starts, in
    the same order, so virtual offsets can be mapped onto the text if needed.
    """
    out = io.BytesIO()
    starts: list[int] = []
    pos = 0
    while pos + 18 <= len(data):
        if data[pos : pos + 4] != b"\x1f\x8b\x08\x04":
            raise ValueError(f"not a BGZF block at offset {pos}")
        (xlen,) = struct.unpack_from("<H", data, pos + 10)
        bsize = None
        extra = pos + 12
        while extra < pos + 12 + xlen:
            si1, si2, slen = struct.unpack_from("<BBH", data, extra)
            if si1 == 66 and si2 == 67:
                (bsize,) = struct.unpack_from("<H", data, extra + 4)
            extra += 4 + slen
        if bsize is None:
            raise ValueError(f"BGZF block without BSIZE at offset {pos}")
        end = pos + bsize + 1
        if end > len(data):
            break
        starts.append(pos)
        out.write(zlib.decompress(data[pos + 12 + xlen : end - 8], -15))
        pos = end
    return out.getvalue(), starts


# --------------------------------------------------------------------------- VCF rows


Row = tuple[str, int, str, str, str, int | None, int | None, float | None, float | None,
            str | None, float | None]  # fmt: skip


def _info_value(info: bytes, key: bytes) -> bytes | None:
    """Value of `key` in a VCF INFO string (exact key match), else None."""
    start = 0
    needle = key + b"="
    while True:
        i = info.find(needle, start)
        if i < 0:
            return None
        if i == 0 or info[i - 1 : i] == b";":
            j = info.find(b";", i)
            return info[i + len(needle) : (None if j < 0 else j)]
        start = i + 1


def _int(raw: bytes | None) -> int | None:
    return None if raw is None or raw in (b".", b"") else int(raw)


def _float(raw: bytes | None) -> float | None:
    return None if raw is None or raw in (b".", b"") else float(raw)


def parse_line(line: bytes) -> Row | None:
    """One VCF data line -> (chrom, pos, ref, alt, filter, *FIELDS); None for headers."""
    if not line or line.startswith(b"#"):
        return None
    parts = line.split(b"\t", 8)
    if len(parts) < 8:
        return None
    chrom, pos, _id, ref, alt, _qual, filt, info = parts[:8]
    values = {k: _info_value(info, k.encode()) for k in FIELDS}
    grp = values["grpmax"]
    return (
        chrom.decode(),
        int(pos),
        ref.decode(),
        alt.decode(),
        filt.decode(),
        _int(values["AC"]),
        _int(values["AN"]),
        _float(values["AF"]),
        _float(values["AF_grpmax"]),
        None if grp is None or grp == b"." else grp.decode(),
        _float(values["fafmax_faf95_max"]),
    )


def in_segments(pos: int, starts: Sequence[int], ends: Sequence[int]) -> bool:
    """Is 1-based `pos` inside one of the sorted, non-overlapping closed segments?"""
    i = bisect.bisect_right(starts, pos) - 1
    return i >= 0 and pos <= ends[i]


# --------------------------------------------------------------------------- fetching

RangeFetcher = Callable[[str, int, int], bytes]  # (url, first byte, last byte) -> bytes


def http_range(url: str, first: int, last: int, timeout: float = 120.0) -> bytes:
    check_allowed(url)
    from veritum.ingest.fetch import USER_AGENT

    request = urllib.request.Request(
        url, headers={"User-Agent": USER_AGENT, "Range": f"bytes={first}-{last}"}
    )
    for attempt in range(4):
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                if response.status != 206:
                    raise OSError(f"expected 206 Partial Content, got {response.status}")
                data: bytes = response.read()
            if len(data) != last - first + 1 and len(data) < MAX_BLOCK:
                raise OSError(f"short range read for {url}: {len(data)} bytes")
            return data
        except OSError:
            if attempt == 3:
                raise
    raise AssertionError("unreachable")


def byte_ranges(
    chunks: Iterable[tuple[int, int]], gap: int = 4 * MAX_BLOCK
) -> list[tuple[int, int]]:
    """Compressed byte ranges [first, last] that cover the chunks' BGZF blocks; ranges closer
    than `gap` bytes are joined (fewer requests, a little more data)."""
    out: list[tuple[int, int]] = []
    for vs, ve in sorted(chunks):
        first, last = vs >> 16, (ve >> 16) + MAX_BLOCK - 1
        if out and first <= out[-1][1] + gap:
            out[-1] = (out[-1][0], max(out[-1][1], last))
        else:
            out.append((first, last))
    return out


@dataclass
class ExtractStats:
    chrom: str
    segments: int
    requests: int
    bytes_fetched: int
    lines_read: int
    rows_in_regions: int
    rows_kept: int


def extract_rows(
    chrom: str,
    segments: Sequence[tuple[int, int]],
    index: TabixIndex,
    fetch: RangeFetcher,
    keep: Callable[[Row], bool],
    url: str,
    workers: int = 8,
) -> tuple[list[Row], ExtractStats]:
    """Rows of the VCF at `url` that lie in the closed 1-based `segments` and pass `keep`."""
    segs = sorted(segments)
    starts = [s for s, _ in segs]
    ends = [e for _, e in segs]
    chunks = [c for s, e in segs for c in index.chunks(chrom, s - 1, e)]
    ranges = byte_ranges(chunks)

    def work(rng: tuple[int, int]) -> tuple[int, int, int, list[Row]]:
        raw = fetch(url, rng[0], rng[1])
        text, _ = bgzf_decompress(raw)
        n_lines = n_in = 0
        rows: list[Row] = []
        seen_first = rng[0] == 0
        for line in text.split(b"\n")[:-1]:  # the last piece may be a partial line
            if not seen_first:
                # Ranges start at a block boundary, which need not be a line start.
                seen_first = True
                if not line[:5].startswith(b"chr") or line.count(b"\t") < 7:
                    continue
            n_lines += 1
            if line.startswith(b"#"):
                continue
            tab1 = line.find(b"\t")
            tab2 = line.find(b"\t", tab1 + 1)
            if line[:tab1].decode() != chrom:
                continue
            try:
                pos = int(line[tab1 + 1 : tab2])
            except ValueError:
                continue
            if not in_segments(pos, starts, ends):
                continue
            row = parse_line(line)
            if row is None:
                continue
            n_in += 1
            if keep(row):
                rows.append(row)
        return len(raw), n_lines, n_in, rows

    with ThreadPoolExecutor(max_workers=workers) as pool:
        results = list(pool.map(work, ranges))
    unique: dict[tuple[int, str, str], Row] = {}
    for _, _, _, rows in results:
        for row in rows:
            unique[(row[1], row[2], row[3])] = row  # overlapping ranges can repeat a line
    kept = sorted(unique.values(), key=lambda r: (r[1], r[2], r[3]))
    stats = ExtractStats(
        chrom=chrom,
        segments=len(segs),
        requests=len(ranges),
        bytes_fetched=sum(r[0] for r in results),
        lines_read=sum(r[1] for r in results),
        rows_in_regions=sum(r[2] for r in results),
        rows_kept=len(kept),
    )
    return kept, stats


def keep_snv_min_af(min_af_grpmax: float) -> Callable[[Row], bool]:
    """Keep SNVs with AC > 0 and AF_grpmax >= `min_af_grpmax` (any FILTER; stored)."""

    def keep(row: Row) -> bool:
        ref, alt, ac, af_grp = row[2], row[3], row[5], row[8]
        return (
            len(ref) == 1
            and len(alt) == 1
            and (ac or 0) > 0
            and af_grp is not None
            and af_grp >= min_af_grpmax
        )

    return keep


def write_rows(rows: Iterable[Row], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    # mtime=0: the same rows give byte-identical files (stable sha256 in the manifest).
    with tmp.open("wb") as raw, gzip.GzipFile(fileobj=raw, mode="wb", mtime=0) as fh:
        fh.write(("\t".join(COLUMNS) + "\n").encode())
        for row in rows:
            fh.write(("\t".join("" if v is None else str(v) for v in row) + "\n").encode())
    tmp.replace(path)


def regions_text(segments_by_gene: dict[str, list[tuple[int, int]]], chrom: str) -> str:
    lines = ["gene\tchrom\tstart\tend"]
    for gene in sorted(segments_by_gene):
        lines += [f"{gene}\t{chrom}\t{s}\t{e}" for s, e in segments_by_gene[gene]]
    return "\n".join(lines) + "\n"


def read_regions(text: str) -> dict[str, list[tuple[int, int]]]:
    """Inverse of `regions_text`: gene -> [(start, end), ...] in file order."""
    out: dict[str, list[tuple[int, int]]] = {}
    lines = text.splitlines()
    if not lines or lines[0].split("\t") != ["gene", "chrom", "start", "end"]:
        raise ValueError("not a regions file (header gene, chrom, start, end)")
    for line in lines[1:]:
        if line.strip():
            gene, _, start, end = line.split("\t")
            out.setdefault(gene, []).append((int(start), int(end)))
    return out


def extract_path(data_dir: Path, chrom: str) -> Path:
    return data_dir / "raw" / "gnomad" / "extracts" / f"gnomad.exomes.v{RELEASE}.af.{chrom}.tsv.gz"


def extract_chromosome(
    data_dir: Path,
    chrom: str,
    segments_by_gene: dict[str, list[tuple[int, int]]],
    min_af_grpmax: float,
    fetch: RangeFetcher = http_range,
    workers: int = 8,
) -> ExtractStats:
    """Extract one chromosome's regions and record the file in data/manifest.yaml."""
    tbi = data_dir / "raw" / "gnomad" / f"{vcf_name(chrom)}.tbi"
    if not tbi.is_file():
        raise FileNotFoundError(f"{tbi} missing; run `veritum data fetch gnomad`")
    index = read_tbi(tbi)
    segments = [seg for segs in segments_by_gene.values() for seg in segs]
    url = vcf_url(chrom)
    rows, stats = extract_rows(
        chrom, segments, index, fetch, keep_snv_min_af(min_af_grpmax), url, workers
    )
    out = extract_path(data_dir, chrom)
    write_rows(rows, out)
    regions = out.with_name(out.name.replace(".tsv.gz", ".regions.tsv"))
    text = regions_text(segments_by_gene, chrom)
    regions.write_text(text, encoding="utf-8")
    manifest_path = data_dir / "manifest.yaml"
    manifest = load_manifest(manifest_path)
    regions_sha = hashlib.sha256(text.encode()).hexdigest()[:12]
    for path, notes in (
        (
            out,
            f"gnomAD v{RELEASE} exomes, AF fields only ({', '.join(FIELDS)}, FILTER), SNVs with "
            f"AC > 0 and AF_grpmax >= {min_af_grpmax:g} in {len(segments)} regions of "
            f"{len(segments_by_gene)} genes (regions sha256:{regions_sha}); read by HTTP range "
            f"via the .tbi; {stats.bytes_fetched} bytes fetched in {stats.requests} requests",
        ),
        (regions, f"Regions read from {vcf_name(chrom)} for the extract next to this file"),
    ):
        manifest.upsert(
            ManifestEntry(
                source="gnomad",
                url=url,
                local_path=path.relative_to(data_dir.parent).as_posix(),
                bytes=path.stat().st_size,
                sha256=sha256_file(path),
                downloaded_at=utc_now(),
                licence=LICENCE,
                notes=notes,
            )
        )
    save_manifest(manifest, manifest_path)
    return stats


def read_extract(path: Path) -> Iterator[dict[str, object]]:
    """Rows of an extract file as dicts (numbers parsed, empty -> None)."""
    with gzip.open(path, "rt", encoding="utf-8") as fh:
        header = fh.readline().rstrip("\n").split("\t")
        for line in fh:
            values = line.rstrip("\n").split("\t")
            row: dict[str, object] = {}
            for k, v in zip(header, values, strict=True):
                if v == "":
                    row[k] = None
                elif k in ("pos", "AC", "AN"):
                    row[k] = int(v)
                elif k in ("AF", "AF_grpmax", "fafmax_faf95_max"):
                    row[k] = float(v)
                else:
                    row[k] = v
            yield row
