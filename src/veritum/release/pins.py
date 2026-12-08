"""Pinned data versions for a fresh install (`configs/data_pins.yaml`).

Exported from `data/manifest.yaml` by `veritum data pins` (metadata only: paths, URLs, sizes,
sha256, licenses; never data). Each raw file says how a fresh install gets it:

- `download`: from its URL; the file must match the pinned sha256. Some URLs serve the latest
  release (the CIViC nightly, the current ClinVar, the openFDA export), so a later download no
  longer matches; `veritum data setup` then reports that the pinned version is not at the URL.
- `extract`: a gnomAD extract (AF fields of chosen regions, read by HTTP range with
  `veritum data gnomad-extract`); the URL is the gnomAD VCF it was read from, which is never
  downloaded whole.
- `manual`: no downloadable URL (an R export, a file downloaded by hand in a browser).

Each processed table the dev variants read (`minimal`) says how it is built: `tool` (a VERITUM
tool or `veritum data setup` builds it from raw files), `keyed` (needs AlphaGenome outputs: the
user's own key, or a copy) or `command` (built from the open-tier downloads by a
`veritum data build-*` command, or copied from the data deposit).
Raw files have a `role`: `evidence` (read by tools) or `evaluation` (benchmarks only).
"""

from __future__ import annotations

import datetime as dt
from collections.abc import Iterable
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict

from veritum.ingest.manifest import Manifest
from veritum.paths import REPO_ROOT

PINS_PATH = REPO_ROOT / "configs" / "data_pins.yaml"
EVALUATION_SOURCES = frozenset({"civicfact", "horak2022", "pmc_idconv"})
MANUAL_URL_PREFIXES = ("r:",)
MANUAL_SOURCES = frozenset({"horak2022"})  # downloaded by hand (PMC answers scripts with a CAPTCHA)

How = Literal["download", "extract", "manual"]
Built = Literal["tool", "keyed", "command"]
Role = Literal["evidence", "evaluation"]


class RawPin(BaseModel):
    model_config = ConfigDict(extra="forbid")

    source: str
    local_path: str  # as in data/manifest.yaml: data/raw/<source>/<file>
    url: str
    bytes: int
    sha256: str
    licence: str
    notes: str = ""
    how: How
    role: Role
    minimal: bool = False


class ProcessedPin(BaseModel):
    model_config = ConfigDict(extra="forbid")

    local_path: str  # data/processed/...
    bytes: int
    sha256: str
    built: Built
    builder: str
    # Kept on copy: tumour_context puts the mutation table's size and mtime in its version.
    mtime_ns: int | None = None
    minimal: bool = True


class Pins(BaseModel):
    model_config = ConfigDict(extra="forbid")

    exported_at: dt.date
    note: str
    raw: list[RawPin]
    processed: list[ProcessedPin]


# processed/<prefix> -> (how it is built, by what)
_BUILDERS: tuple[tuple[str, Built, str], ...] = (
    ("processed/knowledge/alphamissense_", "tool", "AlphaMissense index (from the raw TSV)"),
    ("processed/knowledge/clinvar_", "tool", "ClinVar index (from the raw VCF)"),
    ("processed/gencode/", "tool", "GENCODE tables (from the raw GTF)"),
    ("processed/reference/", "tool", "hg38 primary FASTA and .fai (from hg38.fa.gz)"),
    ("processed/openfda/drug_label_index", "tool", "FDA label index (from the openFDA export)"),
    (
        "processed/context/territory.",
        "tool",
        "tumor-context territory (from GENCODE tables; built by tumour_context on first use)",
    ),
    (
        "processed/avi/saturation/",
        "keyed",
        "selection_level gene table: AlphaGenome Atlas saturation query (user's key) and "
        "AlphaMissense",
    ),
    ("processed/t2/", "command", "veritum data build-t2 (after build-cohorts and build-cn)"),
    ("processed/tcga_msi.parquet", "command", "veritum data build-tcga-msi (after build-cohorts)"),
    ("processed/tcga_", "command", "veritum data build-cohorts"),
    ("processed/pcawg_cn_segments", "command", "veritum data build-cn (after build-cohorts)"),
    ("processed/pcawg_", "command", "veritum data build-cohorts"),
    ("processed/knowledge/pcawg_protein_changes", "command", "veritum data build-cohorts"),
    (
        "processed/calibration/",
        "keyed",
        "veritum calibrate labels --build-missing, then fit (needs AVI gene tables for every "
        "cancer gene)",
    ),
)


def processed_kind(local_path: str) -> tuple[Built, str]:
    """How a processed file is built, from its path (data/processed/...)."""
    rel = local_path.split("/", 1)[1] if local_path.startswith("data/") else local_path
    for prefix, built, builder in _BUILDERS:
        if rel.startswith(prefix):
            return built, builder
    return "command", "no build command; copy it from the data deposit (--processed-from)"


def raw_how(source: str, url: str, local_path: str) -> How:
    if source in MANUAL_SOURCES or url.startswith(MANUAL_URL_PREFIXES) or "://" not in url:
        return "manual"
    if source == "gnomad" and "/extracts/" in local_path:
        return "extract"
    return "download"


def export_pins(
    manifest: Manifest,
    minimal_reads: Iterable[str],
    data_dir: Path | None = None,
    today: dt.date | None = None,
) -> Pins:
    """Pins from the manifest. `minimal_reads`: data-folder paths (raw/..., processed/...) that
    the dev variants read (from a traced run). Added: the raw inputs of the minimal `tool`
    tables and the tables tools read only through the manifest or their mtime
    (`setup.MINIMAL_BUILD_INPUTS`, `MINIMAL_BUILD_PREFIXES`, `MINIMAL_EXTRA_PROCESSED`).
    `data_dir`, when given, supplies each processed table's mtime."""
    from veritum.release.setup import MINIMAL_EXTRA_PROCESSED, is_minimal_input

    reads = {r if r.startswith("data/") else f"data/{r}" for r in minimal_reads}
    reads |= {f"data/{p}" for p in MINIMAL_EXTRA_PROCESSED}
    raw = [
        RawPin(
            source=e.source,
            local_path=e.local_path,
            url=e.url,
            bytes=e.bytes,
            sha256=e.sha256,
            licence=e.licence,
            notes=e.notes,
            how=raw_how(e.source, e.url, e.local_path),
            role="evaluation" if e.source in EVALUATION_SOURCES else "evidence",
            minimal=e.local_path in reads or is_minimal_input(e.local_path.split("/", 1)[1]),
        )
        for e in sorted(manifest.files, key=lambda x: x.local_path)
    ]
    known = {c.local_path: (c.bytes, c.sha256) for c in manifest.copied}
    known |= {d.local_path: (d.bytes, d.sha256) for d in manifest.derived}
    processed = []
    for path in sorted(p for p in reads if p.startswith("data/processed/")):
        if path not in known:
            raise ValueError(f"{path} is read by the dev variants but not in the manifest")
        built, builder = processed_kind(path)
        size, sha = known[path]
        local = data_dir / path.split("/", 1)[1] if data_dir is not None else None
        mtime = local.stat().st_mtime_ns if local is not None and local.is_file() else None
        processed.append(
            ProcessedPin(
                local_path=path, bytes=size, sha256=sha, built=built, builder=builder,
                mtime_ns=mtime,
            )
        )  # fmt: skip
    return Pins(
        exported_at=today or dt.date.today(),
        note=(
            "Pinned data versions for `veritum data setup` (exported from data/manifest.yaml by "
            "`veritum data pins`). Metadata only; no data. `minimal` marks what the three dev "
            "variants read."
        ),
        raw=raw,
        processed=processed,
    )


def write_pins(pins: Pins, path: Path = PINS_PATH) -> None:
    header = (
        "# Pinned data versions for a fresh install (veritum data setup). Generated by\n"
        "# `veritum data pins`; do not edit by hand. Metadata only (no data).\n"
    )
    body = yaml.safe_dump(pins.model_dump(mode="json"), sort_keys=False, width=100)
    path.write_text(header + body, encoding="utf-8")


def load_pins(path: Path = PINS_PATH) -> Pins:
    return Pins.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")))
