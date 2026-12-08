"""Horak et al. 2022 oncogenicity SOP variants (evaluation only, never redistributed).

Reads supplementary table 3 (the 70 missense variants with GRCh37 and GRCh38 coordinates and the
expert oncogenicity classification) and table 1 (all 94 SOP test variants, for a cross-check).
Only the identifiers, coordinates and the SOP result (class, points, codes) are kept; the
computational predictions and the OncoKB links in table 3 are not read.

GRCh38 coordinates come from lifting the table's GRCh37 position with the UCSC chain (rule 5:
lift GRCh37 inputs before use). Each lifted variant is checked twice: against the table's own
GRCh38 position, and against the GRCh38 reference base (UCSC hg38). Status:

- ok: lifts uniquely to a primary chromosome, agrees with the table's GRCh38 position, and the
  reference base matches;
- lift_disagrees: lifts, but not to the table's GRCh38 position;
- ref_mismatch: lifts to the table's position, but the GRCh38 base is not the table's reference;
- unmapped / multiple / split / non_primary: the liftover statuses (`ingest/lift.py`).

Only `ok` variants get a GRCh38 key; the others are listed with their status.
"""

from __future__ import annotations

import gzip
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import openpyxl

from veritum.benchmarks.variants import short_protein
from veritum.ingest.lift import lift_interval, open_chain

SOURCE = "horak2022"
TABLE1 = "NIHMS1781706-supplement-1.xlsx"
TABLE3 = "NIHMS1781706-supplement-3.xlsx"
CLASSES = ("Oncogenic", "Likely Oncogenic", "Uncertain Significance", "Likely Benign", "Benign")

# table 3 columns (0-based), from its two header rows
T3 = {
    "gene": 0,
    "hgvs_c": 1,
    "protein_3": 2,
    "protein_1": 3,
    "hgvs_g38": 4,
    "hgvs_g37": 5,
    "chrom_38": 6,
    "pos_38": 7,
    "strand_38": 8,
    "ref_38": 9,
    "alt_38": 10,
    "chrom_37": 11,
    "pos_37": 12,
    "ref_37": 13,
    "alt_37": 14,
    "oncogenicity": 15,
    "points": 16,
    "sop_codes": 17,
}
T3_HEADER = ("Gene", "DNA change (c.)")
T1_HEADER = ("Gene", "DNA change")


class HorakFormatError(ValueError):
    pass


@dataclass(frozen=True)
class HorakVariant:
    row: int  # 1-based spreadsheet row
    gene: str
    hgvs_c: str
    protein_change: str  # short form, e.g. D835Y
    hgvs_g37: str
    chrom_37: str
    pos_37: int
    ref: str
    alt: str
    table_chrom_38: str
    table_pos_38: int
    oncogenicity: str
    points: int | None
    sop_codes: str

    @property
    def record_id(self) -> str:
        return f"Horak2022:ST3:row{self.row}"


@dataclass(frozen=True)
class Mapped:
    variant: HorakVariant
    status: str
    chrom_38: str | None = None
    pos_38: int | None = None
    grch38_base: str | None = None

    def row(self) -> dict[str, Any]:
        v = self.variant
        ok = self.status == "ok"
        return {
            "item_id": f"HORAK:{v.gene}:{v.protein_change}",
            "source_record_id": v.record_id,
            "gene": v.gene,
            "protein_change": v.protein_change,
            "hgvs_c": v.hgvs_c,
            "grch37": f"chr{v.chrom_37}:{v.pos_37}:{v.ref}:{v.alt}",
            "liftover_status": self.status,
            "chrom": self.chrom_38 if ok else None,
            "start": self.pos_38 if ok else None,
            "ref": v.ref if ok else None,
            "alt": v.alt if ok else None,
            "table_grch38": f"{v.table_chrom_38}:{v.table_pos_38}",
            "grch38_base": self.grch38_base,
            "oncogenicity": v.oncogenicity,
            "points": v.points,
            "sop_codes": v.sop_codes,
        }


def _text(value: Any) -> str:
    return "" if value is None else " ".join(str(value).split())


def _rows(path: Path) -> list[tuple[Any, ...]]:
    wb = openpyxl.load_workbook(path, read_only=True, data_only=True)
    try:
        return [tuple(r) for r in wb.worksheets[0].iter_rows(values_only=True)]
    finally:
        wb.close()


def _header_index(rows: list[tuple[Any, ...]], header: tuple[str, ...]) -> int:
    for i, r in enumerate(rows):
        if tuple(_text(x) for x in r[: len(header)]) == header:
            return i
    raise HorakFormatError(f"header {header} not found")


def parse_points(value: Any) -> int | None:
    """'10 points' -> 10; '-1 point' -> -1; blank -> None."""
    text = _text(value).split(" ")[0] if _text(value) else ""
    try:
        return int(text)
    except ValueError:
        return None


def normalize_class(value: Any) -> str:
    """Table spellings ('Likely Oncogenic', 'VUS', 'Uncertain significance') to CLASSES."""
    text = _text(value)
    low = text.lower()
    if low in ("vus", "uncertain significance", "variant of uncertain significance"):
        return "Uncertain Significance"
    for c in CLASSES:
        if low == c.lower():
            return c
    raise HorakFormatError(f"unknown oncogenicity class {text!r}")


def read_table3(path: Path) -> list[HorakVariant]:
    rows = _rows(path)
    start = _header_index(rows, T3_HEADER) + 1
    out = []
    for i, r in enumerate(rows[start:], start + 1):
        if not _text(r[T3["gene"]]):
            continue

        def col(name: str, r: tuple[Any, ...] = r) -> str:
            return _text(r[T3[name]])

        out.append(
            HorakVariant(
                row=i,
                gene=col("gene"),
                hgvs_c=col("hgvs_c").replace(" ", ""),
                protein_change=short_protein(col("protein_1")),
                hgvs_g37=col("hgvs_g37").replace(" ", ""),
                chrom_37=col("chrom_37").removeprefix("chr"),
                pos_37=int(float(col("pos_37"))),
                ref=col("ref_37").upper(),
                alt=col("alt_37").upper(),
                table_chrom_38=col("chrom_38")
                if col("chrom_38").startswith("chr")
                else f"chr{col('chrom_38')}",
                table_pos_38=int(float(col("pos_38"))),
                oncogenicity=normalize_class(r[T3["oncogenicity"]]),
                points=parse_points(r[T3["points"]]),
                sop_codes=col("sop_codes"),
            )
        )
    return out


def read_table1(path: Path) -> list[tuple[str, str, str]]:
    """(gene, HGVS c., protein 1-letter) of every SOP test variant."""
    rows = _rows(path)
    start = _header_index(rows, T1_HEADER) + 1
    return [
        (_text(r[0]), _text(r[1]).replace(" ", ""), _text(r[3]))
        for r in rows[start:]
        if _text(r[0])
    ]


def reference_bases(
    fasta_gz: Path, wanted: Iterable[tuple[str, int]]
) -> dict[tuple[str, int], str]:
    """Upper-case base at each (UCSC chromosome, 1-based position), streaming a gzipped FASTA."""
    need: dict[str, set[int]] = {}
    for chrom, pos in wanted:
        need.setdefault(chrom, set()).add(pos)
    out: dict[tuple[str, int], str] = {}
    for chrom, offset, line in _fasta_lines(fasta_gz, set(need)):
        end = offset + len(line)
        for pos in need[chrom]:
            if offset < pos <= end:
                out[(chrom, pos)] = line[pos - offset - 1].upper()
    return out


def _fasta_lines(path: Path, chroms: set[str]) -> Iterator[tuple[str, int, str]]:
    """(chromosome, bases before this line, line) for the wanted chromosomes only."""
    current, offset, left = "", 0, set(chroms)
    with gzip.open(path, "rt") as fh:
        for raw in fh:
            if raw.startswith(">"):
                if current in left:
                    left.discard(current)
                    if not left:
                        return
                current, offset = raw[1:].split()[0], 0
                continue
            line = raw.rstrip("\n")
            if current in left:
                yield current, offset, line
            offset += len(line)


def map_variants(variants: list[HorakVariant], chain_path: Path, fasta_gz: Path) -> list[Mapped]:
    chain = open_chain(chain_path)
    lifted = {
        v.row: lift_interval(chain, v.chrom_37, v.pos_37, v.pos_37 + len(v.ref) - 1)
        for v in variants
    }
    wanted = [(lf.chrom, lf.start) for lf in lifted.values() if lf.chrom and lf.start]
    bases = reference_bases(fasta_gz, wanted)
    out = []
    for v in variants:
        lf = lifted[v.row]
        if lf.status != "ok" or lf.chrom is None or lf.start is None:
            out.append(Mapped(v, lf.status, lf.chrom, lf.start))
            continue
        if lf.strand != "+":
            out.append(Mapped(v, "split", lf.chrom, lf.start))  # minus-strand chain block
            continue
        base = bases.get((lf.chrom, lf.start))
        if (lf.chrom, lf.start) != (v.table_chrom_38, v.table_pos_38):
            status = "lift_disagrees"
        elif base != v.ref[0]:
            status = "ref_mismatch"
        else:
            status = "ok"
        out.append(Mapped(v, status, lf.chrom, lf.start, base))
    return out


def build_horak(data_dir: Path) -> dict[str, Any] | None:
    """Rows and counts, or None when the two tables are not in `data/raw/horak2022`."""
    raw = data_dir / "raw" / SOURCE
    if not (raw / TABLE1).is_file() or not (raw / TABLE3).is_file():
        return None
    variants = read_table3(raw / TABLE3)
    table1 = read_table1(raw / TABLE1)
    mapped = map_variants(
        variants,
        data_dir / "raw" / "ucsc_chain" / "hg19ToHg38.over.chain.gz",
        data_dir / "raw" / "grch38" / "hg38.fa.gz",
    )
    in_t1 = {(g, c) for g, c, _ in table1}
    rows = [m.row() for m in mapped]
    statuses: dict[str, int] = {}
    classes: dict[str, int] = {}
    for m in mapped:
        statuses[m.status] = statuses.get(m.status, 0) + 1
        classes[m.variant.oncogenicity] = classes.get(m.variant.oncogenicity, 0) + 1
    counts = {
        "table1_variants": len(table1),
        "table3_variants": len(variants),
        "table3_not_in_table1": sorted(
            f"{v.gene} {v.hgvs_c}" for v in variants if (v.gene, v.hgvs_c) not in in_t1
        ),
        "mapped_grch38": statuses.get("ok", 0),
        "unmapped_grch38": sorted(
            f"{m.variant.gene} {m.variant.protein_change} ({m.status})"
            for m in mapped
            if m.status != "ok"
        ),
        "by_status": dict(sorted(statuses.items())),
        "by_class": {c: classes.get(c, 0) for c in CLASSES},
    }
    return {"rows": rows, "counts": counts}
