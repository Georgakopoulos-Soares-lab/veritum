"""Data deposit, the data archive (formerly "part 1"): staged here, never uploaded by this code.

What goes in (each file with its sha256, size, license and source; `veritum data deposit`):

- the frozen evaluation set (`data/benchmark/s4/`, freeze v4), without the Horak gold and the
  CIViC-Fact pairs (never redistributed);
- the processed tables (cohort, copy-number, MSI and RNA tables, which the `veritum data build-*`
  commands rebuild identically, and the AlphaGenome-derived tables), without the ones
  `veritum data setup` builds;
- the pinned raw files that can no longer be downloaded (CIViC nightlies, the openFDA export,
  the current ClinVar VCF), the gnomAD extracts (no direct URL) and the TCGAbiolinks exports;
- recorded service responses whose terms allow it: the literature sentences the saved
  reports quote (not the responses), and the MaveDB responses of CC0 and CC BY score sets with
  publication abstracts removed;
- the AlphaGenome-bearing original versions of two example reports and of the planted test
  fixtures (the repository copies have synthetic values), with the AlphaGenome output notice.
- the record's README, license and AlphaGenome notice files (`DEPOSIT_NOTICES`, from `docs/`;
  the same files go into the runs archive).

Files are hard-linked from the data folder when `link` is set (same disk; no extra space), else
copied. Every write stays inside this repo (`veritum.guard`).
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import urllib.parse
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from veritum.ingest.manifest import Manifest
from veritum.release.mavedb_licenses import deposit_body, score_set_licenses

AG_TERMS = (
    "AlphaGenome Output Terms of Use (research outputs, non-commercial use only, not for "
    "training other models; see ALPHAGENOME_OUTPUT_NOTICE.txt)"
)
TCGA = "TCGA open tier (NIH open access, GDC); TCGA Research Network acknowledgment"
PCAWG = "PCAWG open tier (ICGC donors); cite the PCAWG Consortium, Nature 2020"

# Evaluation set (data/benchmark/s4/, freeze v4): file -> what it derives from.
EVALUATION: dict[str, str] = {
    "freeze.json": "VERITUM freeze record (hashes and aggregate counts only)",
    "manifest.tsv": f"VERITUM selection over {TCGA} and PCAWG; reference counts per source",
    "references.jsonl": "Reference records: CIViC (CC0), ClinVar (public domain), Cancer Hotspots "
    "counts (cite Chang et al. 2016, 2018), MaveDB CC0 sets, gnomAD (CC0), openFDA (CC0), PMIDs",
    "dev.tsv": "VERITUM dev slice (TCGA / PCAWG open tier)",
    "pilot.tsv": "VERITUM pilot slice (TCGA open tier)",
    "heldout.jsonl": "Time-held-out CIViC items (CC0) with their citations",
    "excluded_patients.tsv": "TCGA patients and PCAWG donors excluded from the evaluation set "
    "(preliminary development and preliminary testing cases)",
    "summary.json": "VERITUM evaluation-set summary (aggregate counts)",
    "oa_status_v3.json": "Open-access status of the reference PMIDs (NCBI PMC ID Converter)",
    "contamination_requests.jsonl": "VERITUM contamination-probe requests (VERITUM text)",
    "s13_subset.tsv": "IDs of the 139 test variants with code-retrievable references (VERITUM)",
}
EVALUATION_EXCLUDED: dict[str, str] = {
    "horak.jsonl": "Horak et al. 2022 per-variant gold: the raw supplement is never "
    "redistributed; cite the paper (PMC9081216)",
    "civicfact_pairs.jsonl.gz": "CIViC-Fact pairs: never shipped; results are "
    "reported as aggregates only",
    "v1/, v2/, v3/": "superseded freezes (freeze.json records what changed)",
}

# Frozen exclusion inputs of the evaluation-set build (data/benchmark/exclusions/).
EXCLUSION_INPUTS: dict[str, str] = {
    "preliminary_cases.tsv": "TCGA patients and PCAWG donors used in preliminary development or "
    "preliminary testing (TCGA and PCAWG open tier IDs)",
    "excluded_variants.tsv": "Variant keys excluded from the evaluation set (GRCh38)",
    "excluded_gene_changes.tsv": "Gene-protein changes excluded from the evaluation set",
}
# Processed files of preliminary-development tooling that no reported result reads (the
# development-case files also list patients of a clinical panel cohort): not deposited.
NOT_DEPOSITED_PROCESSED = (
    "dev_cases.tsv",
    "context/dev_selection",
    "context/dev_hyper_genes",
    "avi/inputs/dev_cases",
    # Outputs of the optional local AlphaGenome model from preliminary testing (not read by any
    # reported result; they record local run paths).
    "alphagenome/t2_local",
    "alphagenome/concordance",
    "alphagenome/api_test",
)
# Raw snapshots the calibration labels are built from (`veritum calibrate labels`).
CALIBRATION_SNAPSHOTS = ("raw/clinvar/archive/clinvar_20250106", "raw/civic/01-Jan-2025/")

# Processed tables `veritum data setup` builds from downloadable files: not deposited.
BUILT_BY_SETUP = (
    "gencode/",
    "reference/",
    "knowledge/alphamissense_",
    "knowledge/clinvar_",
    "openfda/",
)
ALPHAGENOME_DERIVED = (
    "avi/",
    "alphagenome/",
    "calibration/",
    "t2/burden_table",
    "context/dev_selection",
)
# Raw files that can no longer be downloaded from their pinned URL:
# the URL serves the latest release only.
NOT_DOWNLOADABLE_AGAIN = (
    "raw/civic/",
    "raw/openfda/",
    "raw/clinvar/clinvar.vcf.gz",
)
RAW_LICENSE = {
    "civic": "CC0 (CIViC)",
    "openfda": "CC0 1.0 (openFDA); data provided by the U.S. Food and Drug Administration",
    "clinvar": "Public domain (NCBI ClinVar)",
    "gnomad": "CC0 (gnomAD v4.1 primary data); cite Chen et al. 2023; no reidentification",
    "tcga_msi": f"{TCGA}; exported with TCGAbiolinks 2.40.0 (cite Colaprico et al. 2016)",
    "tcga_subtypes": f"{TCGA}; exported with TCGAbiolinks 2.40.0 (cite Colaprico et al. 2016 "
    "and the PanCanAtlas and marker papers)",
}


@dataclass(frozen=True)
class Item:
    """One file of the deposit: `dest` inside the deposit, from `src` or from `content`."""

    dest: str
    license: str
    source: str
    src: Path | None = None
    content: bytes | None = None


@dataclass(frozen=True)
class Staged:
    dest: str
    bytes: int
    sha256: str
    license: str
    source: str


def processed_license(rel: str) -> str:
    """License text of a processed table (`rel` under data/processed/)."""
    if rel.startswith(ALPHAGENOME_DERIVED):
        return AG_TERMS
    if rel.startswith(("tcga_", "context/msi_features_tcga")):
        return TCGA
    if rel.startswith(("pcawg_", "knowledge/pcawg_")):
        return PCAWG
    if rel.startswith("t2/"):
        return f"{PCAWG}; GTEx summary values (cite GTEx Consortium 2013)"
    return "VERITUM derived record (open-tier inputs)"


def processed_items(data_dir: Path, manifest: Manifest) -> tuple[list[Item], list[str]]:
    """The processed tables VERITUM cannot build, and the ones left out (built by setup)."""
    items, built = [], []
    entries = [(e.local_path, "copied from preliminary development") for e in manifest.copied]
    entries += [(e.local_path, f"built by VERITUM tool {e.tool}") for e in manifest.derived]
    for local_path, how in sorted(entries):
        if not local_path.startswith("data/processed/"):
            continue
        rel = local_path.removeprefix("data/processed/")
        if rel.startswith(BUILT_BY_SETUP):
            built.append(local_path)
            continue
        if rel.startswith(NOT_DEPOSITED_PROCESSED):
            continue
        items.append(
            Item(f"processed/{rel}", processed_license(rel), how, src=data_dir / "processed" / rel)
        )
    return items, built


def raw_items(data_dir: Path, manifest: Manifest) -> list[Item]:
    """Pinned raw files that cannot be downloaded again, gnomAD extracts, TCGAbiolinks exports."""
    out = []
    for e in sorted(manifest.files, key=lambda e: e.local_path):
        rel = e.local_path.removeprefix("data/")
        extract = e.source == "gnomad" and "/extracts/" in e.local_path  # as in release.pins
        keep = (
            rel.startswith(NOT_DOWNLOADABLE_AGAIN)
            or rel.startswith(CALIBRATION_SNAPSHOTS)
            or extract
            or e.source in ("tcga_msi", "tcga_subtypes")
        )
        if keep and e.source in RAW_LICENSE:
            out.append(Item(rel, RAW_LICENSE[e.source], e.url, src=data_dir / rel))
    return out


def exclusion_items(exclusions_dir: Path) -> list[Item]:
    return [
        Item(f"benchmark/exclusions/{name}", "see source", what, src=exclusions_dir / name)
        for name, what in EXCLUSION_INPUTS.items()
    ]


def evaluation_items(benchmark_dir: Path) -> list[Item]:
    return [
        Item(f"evaluation/{name}", "see source", what, src=benchmark_dir / name)
        for name, what in EVALUATION.items()
    ]


def _reports(paths: Iterable[Path]) -> Iterator[dict[str, Any]]:
    for path in paths:
        if not path.exists():
            continue  # a run folder that is not there has no reports
        files = sorted(path.rglob("*.json")) if path.is_dir() else [path]
        for f in files:
            try:
                data = json.loads(f.read_text(encoding="utf-8"))
            except (ValueError, UnicodeDecodeError):
                continue
            report = data.get("report") if isinstance(data, dict) else None
            report = report if isinstance(report, dict) else data
            if isinstance(report, dict) and isinstance(report.get("lines"), list):
                yield report


def quote_snippets(paths: Iterable[Path]) -> list[dict[str, Any]]:
    """Every distinct quoted sentence in the saved reports under `paths` (the sentences the
    reports already quote, never the service responses), sorted."""
    seen: dict[tuple[Any, ...], dict[str, Any]] = {}
    for report in _reports(paths):
        for line in report["lines"]:
            q = line.get("quote") if isinstance(line, dict) else None
            if not q:
                continue
            row = {
                "identifier": q.get("identifier"),
                "field": q.get("field"),
                "start": q.get("start"),
                "end": q.get("end"),
                "sentence": q.get("sentence"),
                "verification": q.get("verification"),
                "source": line.get("source"),
                "source_record_id": line.get("source_record_id"),
            }
            key = tuple(row[k] for k in ("identifier", "field", "start", "end", "sentence"))
            seen.setdefault(key, row)
    return [seen[k] for k in sorted(seen, key=lambda k: tuple(str(x) for x in k))]


def mavedb_items(cache_dir: Path) -> tuple[list[Item], int]:
    """Cached MaveDB responses as deposited: gene listings and score-set responses of
    CC0 and CC BY sets, abstracts removed; the score data of other sets are left out (count)."""
    allowed = {r.urn for r in score_set_licenses(cache_dir) if r.depositable}
    items, left_out = [], 0
    for path in sorted(cache_dir.glob("*.json")):
        record = json.loads(path.read_text(encoding="utf-8"))
        url, body = str(record.get("url", "")), record.get("body")
        if "/score-sets/" in url:
            urn = urllib.parse.unquote(url.split("/score-sets/", 1)[1].split("/", 1)[0])
            if urn not in allowed:
                left_out += 1
                continue
        if body is not None and not url.endswith("/scores"):
            try:
                body = json.dumps(deposit_body(json.loads(body)))
            except ValueError:
                pass
        out = dict(record) | {"body": body}
        items.append(
            Item(
                f"responses/mavedb/{path.name}",
                "CC0 or CC BY (per score set: docs/mavedb-licenses.md); abstracts removed",
                url,
                content=(json.dumps(out) + "\n").encode("utf-8"),
            )
        )
    return items, left_out


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def stage(items: Iterable[Item], out: Path, link: bool = True) -> list[Staged]:
    """Write each item under `out` (hard link or copy for files) and checksum it."""
    rows = []
    for item in items:
        target = out / item.dest
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.exists():
            target.unlink()
        if item.content is not None:
            target.write_bytes(item.content)
        elif item.src is not None:
            if link:
                os.link(item.src, target)
            else:
                shutil.copyfile(item.src, target)
        else:
            raise ValueError(f"{item.dest}: no source and no content")
        rows.append(
            Staged(item.dest, target.stat().st_size, sha256_of(target), item.license, item.source)
        )
    return rows


# The record's README, license and AlphaGenome notice: deposit path -> source in this repo. Both
# archives carry the same three files at their top level.
DEPOSIT_NOTICES: dict[str, str] = {
    "README.md": "docs/deposit-README.md",
    "LICENSES.md": "docs/deposit-licenses.md",
    "ALPHAGENOME_OUTPUT_NOTICE.txt": "docs/ALPHAGENOME_OUTPUT_NOTICE.txt",
}


def notice_items(repo: Path) -> list[Item]:
    """The DEPOSIT_NOTICES files as deposit items, read from the repo at `repo`."""
    return [
        Item(dest, "notice", src, content=(repo / src).read_bytes())
        for dest, src in DEPOSIT_NOTICES.items()
    ]


def refresh(out: Path, notices: Iterable[Item] = ()) -> list[Staged]:
    """Recompute bytes and sha256 of every file in a staged deposit's MANIFEST.tsv (after an
    in-place edit, such as the leak check's removals) and rewrite MANIFEST.tsv and FILES.md.
    Each of `notices` is written first (replacing the staged copy) and added to the manifest if
    it is not there yet."""
    lines = (out / "MANIFEST.tsv").read_text("utf-8").splitlines()[1:]
    notices = list(notices)
    for item in notices:
        if item.content is None:
            raise ValueError(f"{item.dest}: a notice needs content")
        (out / item.dest).write_bytes(item.content)
    rows = []
    for line in lines:
        dest, _, _, license_, source = line.split("\t")
        path = out / dest
        rows.append(Staged(dest, path.stat().st_size, sha256_of(path), license_, source))
    known = {r.dest for r in rows}
    for item in notices:
        if item.dest not in known:
            path = out / item.dest
            rows.append(
                Staged(item.dest, path.stat().st_size, sha256_of(path), item.license, item.source)
            )
    (out / "MANIFEST.tsv").write_text(manifest_tsv(rows), encoding="utf-8")
    (out / "FILES.md").write_text(files_markdown(rows), encoding="utf-8")
    return rows


def manifest_tsv(rows: Iterable[Staged]) -> str:
    lines = ["path\tbytes\tsha256\tlicense\tsource"]
    lines += [f"{r.dest}\t{r.bytes}\t{r.sha256}\t{r.license}\t{r.source}" for r in rows]
    return "\n".join(lines) + "\n"


# Saved reports whose quoted sentences go into the deposit (the frozen runs; arms 3-5 carry the
# collector's lines).
DEFAULT_REPORTS = (
    "s8-dev/arms/arm3",
    "s8-dev/arms/arm4",
    "s8-dev/arms/arm5",
    "s9-test/arms/arm3",
    "s9-test/arms/arm4",
    "s9-test/arms/arm5",
    "s9-horak/arms/arm4",
    "s9-heldout/arms/arm4",
    "s11-dev/arms/arm4",
)
# Files whose repository copies had their AlphaGenome values replaced by synthetic ones; the
# originals go only into the deposit (`veritum data deposit --originals-from <folder>`).
ORIGINALS = (
    "examples/example_2_notch2_c403y_vus.json",
    "examples/example_3_ccdc50_pcawg_splice.json",
    "tests/fixtures/s5_planted/contexts.json",
    "tests/fixtures/s5_planted/planted.jsonl",
)
GROUP_OVER = 25  # folders with more files are one row in FILES.md (every file is in MANIFEST.tsv)


def group_of(dest: str, counts: dict[str, int]) -> str:
    """The folder `dest` is listed under in FILES.md: its own path, or its first two folders
    when that folder holds more than GROUP_OVER files."""
    parts = dest.split("/")
    folder = "/".join(parts[:2]) + "/" if len(parts) > 2 else ""
    return folder if folder and counts.get(folder, 0) > GROUP_OVER else dest


def files_markdown(rows: list[Staged]) -> str:
    """One table row per file, or per large folder (count, bytes, sha256 of its MANIFEST rows)."""
    counts: dict[str, int] = {}
    for r in rows:
        parts = r.dest.split("/")
        if len(parts) > 2:
            key = "/".join(parts[:2]) + "/"
            counts[key] = counts.get(key, 0) + 1
    groups: dict[str, list[Staged]] = {}
    for r in rows:
        groups.setdefault(group_of(r.dest, counts), []).append(r)
    out = [
        "| Path | Files | Bytes | sha256 | License | Source |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for key in sorted(groups):
        g = groups[key]
        if len(g) == 1 and g[0].dest == key:
            r = g[0]
            out.append(
                f"| `{r.dest}` | 1 | {r.bytes:,} | `{r.sha256}` | {r.license} | {r.source} |"
            )
            continue
        listing = manifest_tsv(sorted(g, key=lambda r: r.dest)).encode("utf-8")
        licenses = "; ".join(sorted({r.license for r in g}))
        sources = sorted({r.source for r in g})
        source = sources[0] if len(sources) == 1 else f"{len(sources)} sources (MANIFEST.tsv)"
        out.append(
            f"| `{key}` | {len(g):,} | {sum(r.bytes for r in g):,} | "
            f"`{hashlib.sha256(listing).hexdigest()}` (its MANIFEST.tsv rows) | {licenses} | "
            f"{source} |"
        )
    return "\n".join(out) + "\n"
