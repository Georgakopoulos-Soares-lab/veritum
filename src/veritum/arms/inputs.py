"""Which variants the arms run on: the dev slice, the pilot slice or, in the main test runs only,
the sealed test slice. The correctness sets (Horak, time-held-out) are in `arms/sets.py`.

Dev and pilot rows come from the collector batch inputs of the frozen evaluation set
(`data/benchmark/s4/dev.tsv`, `pilot.tsv`) joined to `manifest.tsv` for the item ID, the slice and
the MAF's HGVSc. A row whose manifest slice is not the requested one is refused. The pilot slice
needs `allow_pilot=True` (the pilot and its one re-check).

There is no TSV for the test slice: its rows are built from the frozen `manifest.tsv` with the
same rule the evaluation-set build used for `dev.tsv` and `pilot.tsv` (`benchmarks/build.batch_row`:
the id is the item ID with `:` as `_`, a MAF splice placeholder is no protein change), so nothing
frozen is rewritten (freeze.json and the references stay as they are). A test checks that the rule
gives the dev and pilot TSVs row for row. The test slice loads only with `confirm_test=True` (the
CLI's `--confirm-test-slice`), so it cannot be loaded by accident.
"""

from __future__ import annotations

import csv
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from veritum import paths

SLICES = ("dev", "pilot", "test")
TSV_SLICES = ("dev", "pilot")


class SliceRefusedError(ValueError):
    """A request for variants outside the allowed slices."""


@dataclass(frozen=True)
class ArmVariant:
    """One variant as every arm gets it."""

    item_id: str  # manifest item_id, e.g. TCGA:TCGA-CM-5864-01:chr1:114713909:G:T
    name: str  # file-safe id from the batch TSV
    slice: str
    chrom: str
    pos: int
    ref: str
    alt: str
    cancer_type: str
    gene: str | None
    protein_change: str | None
    sample_id: str | None
    hgvsc: str | None = None

    @property
    def label(self) -> str:
        change = self.protein_change or "(no protein change)"
        return f"{self.gene or '(no gene)'} {change} {self.cancer_type}"


def benchmark_dir() -> Path:
    return paths.data_dir() / "benchmark" / "s4"


def _rows(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh, delimiter="\t"))


def manifest_index(path: Path) -> dict[tuple[str, str, str, str, str], dict[str, str]]:
    """(sample_id, chrom, start, ref, alt) -> manifest row."""
    return {
        (r["sample_id"], r["chrom"], r["start"], r["ref"], r["alt"]): r
        for r in _rows(path)
        if r.get("set") in ("report", "dev")
    }


def batch_row(m: dict[str, str]) -> dict[str, str]:
    """A manifest row as a collector batch row, by the evaluation-set build's rule
    (`build.batch_row`)."""
    protein = m.get("protein_change") or ""
    return {
        "id": m["item_id"].replace(":", "_"),
        "chrom": m["chrom"],
        "pos": m["start"],
        "ref": m["ref"],
        "alt": m["alt"],
        "cancer_type": m["cancer_type"],
        "gene": m.get("gene") or "",
        "protein_change": "" if protein.endswith("_splice") else protein,
        "sample_id": m.get("sample_id") or "",
    }


def manifest_batch_rows(path: Path, slice_name: str) -> list[dict[str, str]]:
    """Batch rows of one slice of the report and dev sets, in manifest order."""
    return [batch_row(m) for m in manifest_index(path).values() if m["slice"] == slice_name]


def load_slice(
    slice_name: str,
    ids: Sequence[str] = (),
    *,
    allow_pilot: bool = False,
    confirm_test: bool = False,
    folder: Path | None = None,
) -> list[ArmVariant]:
    """Variants of the dev, pilot or test slice, in TSV (test: manifest) order; `ids` keeps only
    those rows (by TSV id or item_id, in the order given)."""
    if slice_name not in SLICES:
        raise SliceRefusedError(f"slice {slice_name!r}: arms run only on {', '.join(SLICES)}")
    if slice_name == "pilot" and not allow_pilot:
        raise SliceRefusedError(
            "the pilot slice runs only in the pilot (pass allow_pilot=True there)"
        )
    if slice_name == "test" and not confirm_test:
        raise SliceRefusedError(
            "the sealed test slice loads only in the test runs, with confirm_test=True "
            "(`veritum arms run --slice test --confirm-test-slice`)"
        )
    base = folder or benchmark_dir()
    index = manifest_index(base / "manifest.tsv")
    rows = (
        _rows(base / f"{slice_name}.tsv")
        if slice_name in TSV_SLICES
        else manifest_batch_rows(base / "manifest.tsv", slice_name)
    )
    out: list[ArmVariant] = []
    for row in rows:
        key = (row["sample_id"], row["chrom"], row["pos"], row["ref"], row["alt"])
        m = index.get(key)
        if m is None:
            raise SliceRefusedError(f"{row['id']}: not in the manifest")
        if m["slice"] != slice_name:
            raise SliceRefusedError(f"{row['id']}: manifest slice is {m['slice']!r}")
        out.append(
            ArmVariant(
                item_id=m["item_id"],
                name=row["id"],
                slice=slice_name,
                chrom=row["chrom"],
                pos=int(row["pos"]),
                ref=row["ref"],
                alt=row["alt"],
                cancer_type=row["cancer_type"],
                gene=row.get("gene") or None,
                protein_change=row.get("protein_change") or None,
                sample_id=row.get("sample_id") or None,
                hgvsc=m.get("hgvsc") or None,
            )
        )
    if ids:
        by = {v.name: v for v in out} | {v.item_id: v for v in out}
        missing = [i for i in ids if i not in by]
        if missing:
            raise SliceRefusedError(f"not in the {slice_name} slice: {', '.join(missing)}")
        out = [by[i] for i in ids]
    return out
