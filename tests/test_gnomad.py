"""gnomAD v4.1 range reader: tabix index, BGZF, VCF rows, extracts. Offline."""

from __future__ import annotations

import gzip
import struct
import zlib
from pathlib import Path

import pytest

from veritum.ingest import gnomad
from veritum.ingest.manifest import load_manifest
from veritum.ingest.sources import SOURCES_BY_NAME, DisallowedURLError, check_allowed

INFO = (
    "AC={ac};AN=100;AF={af};AC_grpmax=1;AF_grpmax={grp};grpmax=nfe;fafmax_faf95_max=0.001;"
    "spliceai_ds_max=0.9;AF_XX=0.5"
)


def bgzf_block(data: bytes) -> bytes:
    c = zlib.compressobj(6, zlib.DEFLATED, -15)
    comp = c.compress(data) + c.flush()
    header = (
        b"\x1f\x8b\x08\x04\x00\x00\x00\x00\x00\xff"
        + struct.pack("<H", 6)
        + b"BC"
        + struct.pack("<HH", 2, len(comp) + 25)
    )
    return header + comp + struct.pack("<II", zlib.crc32(data) & 0xFFFFFFFF, len(data))


def vcf_line(pos: int, ref: str, alt: str, af: float, grp: float, filt: str = "PASS") -> bytes:
    info = INFO.format(ac=int(af * 100) or 0, af=af, grp=grp)
    return f"chr17\t{pos}\t.\t{ref}\t{alt}\t.\t{filt}\t{info}\n".encode()


def build_vcf(lines: list[bytes], per_block: int = 2) -> tuple[bytes, bytes]:
    """BGZF VCF and its (gzipped) tabix index; each line in the 16 kb leaf bin of its POS."""
    header = b"##fileformat=VCFv4.2\n#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\n"
    blob = bgzf_block(header)
    bins: dict[int, list[tuple[int, int]]] = {}
    linear: dict[int, int] = {}
    for i in range(0, len(lines), per_block):
        coffset = len(blob)
        uoff = 0
        for line in lines[i : i + per_block]:
            pos = int(line.split(b"\t")[1])
            start, end = (coffset << 16) | uoff, (coffset << 16) | (uoff + len(line))
            bins.setdefault(4681 + ((pos - 1) >> 14), []).append((start, end))
            linear.setdefault((pos - 1) >> 14, start)
            uoff += len(line)
        blob += bgzf_block(b"".join(lines[i : i + per_block]))
    blob += bgzf_block(b"")  # EOF marker block
    name = b"chr17\x00"
    tbi = b"TBI\x01" + struct.pack("<8i", 1, 2, 1, 2, 0, ord("#"), 0, len(name)) + name
    tbi += struct.pack("<i", len(bins))
    for b, chunks in sorted(bins.items()):
        tbi += struct.pack("<Ii", b, len(chunks))
        for s, e in chunks:
            tbi += struct.pack("<QQ", s, e)
    n_intv = max(linear) + 1
    offs = [linear.get(i, 0) for i in range(n_intv)]
    tbi += struct.pack("<i", n_intv) + struct.pack(f"<{n_intv}Q", *offs)
    return blob, gzip.compress(tbi)


LINES = [
    vcf_line(100, "A", "G", 0.01, 0.02),
    vcf_line(150, "C", "T", 0.00001, 0.00002),
    vcf_line(200, "G", "GA", 0.05, 0.05),  # indel
    vcf_line(20_000, "T", "C", 0.3, 0.4, "AS_VQSR"),
    vcf_line(20_010, "T", "A", 0.2, 0.25),
    vcf_line(40_000, "A", "C", 0.1, 0.1),
]


def test_reg2bins_known_values() -> None:
    bins = gnomad.reg2bins(0, 1)
    assert bins == [0, 1, 9, 73, 585, 4681]
    assert 4681 + 1 in gnomad.reg2bins(16_384, 16_385)


def test_parse_tbi_and_chunks() -> None:
    _, tbi = build_vcf(LINES)
    index = gnomad.parse_tbi(gzip.decompress(tbi))
    assert index.names == ["chr17"]
    assert index.chunks("chr17", 99, 100)  # first leaf bin
    assert index.chunks("chr1", 0, 10) == []
    with pytest.raises(ValueError):
        gnomad.parse_tbi(b"XXXX")


def test_bgzf_roundtrip_and_partial_block() -> None:
    blob = bgzf_block(b"hello\n") + bgzf_block(b"world\n")
    text, starts = gnomad.bgzf_decompress(blob)
    assert text == b"hello\nworld\n"
    assert starts == [0, len(bgzf_block(b"hello\n"))]
    text, _ = gnomad.bgzf_decompress(blob[:-5])  # trailing partial block ignored
    assert text == b"hello\n"
    with pytest.raises(ValueError):
        gnomad.bgzf_decompress(b"not a bgzf block at all")


def test_parse_line_keeps_af_fields_only() -> None:
    row = gnomad.parse_line(LINES[0].rstrip(b"\n"))
    assert row == ("chr17", 100, "A", "G", "PASS", 1, 100, 0.01, 0.02, "nfe", 0.001)
    assert gnomad.parse_line(b"#CHROM\tPOS") is None
    # AF is matched as a whole key, not inside AF_grpmax or AF_XX.
    assert gnomad._info_value(b"AF_XX=0.5;AF=0.1", b"AF") == b"0.1"
    assert gnomad._info_value(b"AC=1", b"AF") is None


def test_byte_ranges_merge_close_chunks() -> None:
    ranges = gnomad.byte_ranges([(0 << 16, 10 << 16), (20 << 16, 30 << 16)], gap=100)
    assert ranges == [(0, 30 + gnomad.MAX_BLOCK - 1)]
    far = gnomad.byte_ranges([(0, 1), (10**9 << 16, (10**9 + 1) << 16)], gap=100)
    assert len(far) == 2


def test_extract_rows_reads_only_regions() -> None:
    blob, tbi = build_vcf(LINES)
    index = gnomad.parse_tbi(gzip.decompress(tbi))
    calls: list[tuple[int, int]] = []

    def fetch(url: str, first: int, last: int) -> bytes:
        calls.append((first, last))
        return blob[first : last + 1]

    keep = gnomad.keep_snv_min_af(0.0001)
    rows, st = gnomad.extract_rows(
        "chr17", [(90, 210), (20_000, 20_005)], index, fetch, keep, "u", workers=1
    )
    # 150 is below the AF cut-off, 200 is an indel, 20_010 and 40_000 are outside the regions;
    # the AS_VQSR row is kept (FILTER is stored, applied later).
    assert [(r[1], r[3], r[4]) for r in rows] == [(100, "G", "PASS"), (20_000, "C", "AS_VQSR")]
    assert st.rows_in_regions == 4 and st.rows_kept == 2 and calls


def test_extract_chromosome_writes_extract_and_manifest(tmp_path: Path) -> None:
    blob, tbi = build_vcf(LINES)
    data = tmp_path / "data"
    raw = data / "raw" / "gnomad"
    raw.mkdir(parents=True)
    (raw / f"{gnomad.vcf_name('chr17')}.tbi").write_bytes(tbi)
    st = gnomad.extract_chromosome(
        data,
        "chr17",
        {"GENE1": [(90, 210)], "GENE2": [(40_000, 40_000)]},
        0.0001,
        fetch=lambda url, a, b: blob[a : b + 1],
        workers=1,
    )
    assert st.rows_kept == 2
    rows = list(gnomad.read_extract(gnomad.extract_path(data, "chr17")))
    assert [r["pos"] for r in rows] == [100, 40_000]
    assert rows[0]["AF_grpmax"] == 0.02 and "spliceai_ds_max" not in rows[0]
    manifest = load_manifest(data / "manifest.yaml")
    paths = sorted(e.local_path for e in manifest.files)
    assert paths == [
        "data/raw/gnomad/extracts/gnomad.exomes.v4.1.af.chr17.regions.tsv",
        "data/raw/gnomad/extracts/gnomad.exomes.v4.1.af.chr17.tsv.gz",
    ]
    assert all(e.url == gnomad.vcf_url("chr17") for e in manifest.files)
    # Same rows -> same bytes (stable sha256).
    first = gnomad.extract_path(data, "chr17").read_bytes()
    gnomad.extract_chromosome(
        data, "chr17", {"GENE1": [(90, 210)], "GENE2": [(40_000, 40_000)]}, 0.0001,
        fetch=lambda url, a, b: blob[a : b + 1], workers=1,
    )  # fmt: skip
    assert gnomad.extract_path(data, "chr17").read_bytes() == first


def test_gnomad_urls_allowed_only_for_v41_exomes() -> None:
    for remote in SOURCES_BY_NAME["gnomad"].files:
        check_allowed(remote.url)
    check_allowed(gnomad.vcf_url("chr1"))
    assert len(SOURCES_BY_NAME["gnomad"].files) == 24
    with pytest.raises(DisallowedURLError):
        check_allowed(
            "https://storage.googleapis.com/gcp-public-data--gnomad/release/4.1/vcf/genomes/x.vcf.bgz"
        )
    with pytest.raises(DisallowedURLError):
        check_allowed("https://storage.googleapis.com/some-other-bucket/file.vcf.bgz")
