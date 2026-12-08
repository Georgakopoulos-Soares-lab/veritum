"""Synthetic data/ directory for the knowledge tools (manifest + raw files + indexes).

Built from tests/fixtures/knowledge and tests/fixtures/liftover. Snapshot files are placed at
the paths of the snapshots the packaged snapshots.yaml serves: the normal-mode releases
(ClinVar `20261101`, CIViC `nightly-2026-11-07` since the 2026-11-20 pinning) and `20240107` /
`01-Jan-2024`. Cancer Hotspots is a placeholder file: tests replace `hotspots.load`.
"""

from __future__ import annotations

import datetime as dt
import gzip
import shutil
import zipfile
from pathlib import Path

import pandas as pd

from veritum.ingest.manifest import Manifest, ManifestEntry, save_manifest, sha256_file
from veritum.tools import alphamissense, clinvar
from veritum.tools.base import ToolContext
from veritum.tools.hotspots import Hotspots
from veritum.tools.snapshots import select_snapshot

FIXTURES = Path(__file__).parent / "fixtures"
KNOWLEDGE = FIXTURES / "knowledge"
CIVIC_KINDS = ("VariantSummaries", "MolecularProfileSummaries", "ClinicalEvidenceSummaries")


def _gzip(src: Path, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    with src.open("rb") as fin, gzip.open(dest, "wb") as fout:
        shutil.copyfileobj(fin, fout)


def _copy(src: Path, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy(src, dest)


def make_knowledge_ctx(root: Path) -> ToolContext:
    data = root / "data"
    raw = data / "raw"
    _gzip(
        FIXTURES / "liftover" / "alphamissense.tsv", raw / "alphamissense/AlphaMissense_hg38.tsv.gz"
    )
    _gzip(
        FIXTURES / "liftover" / "synthetic.over.chain", raw / "ucsc_chain/hg19ToHg38.over.chain.gz"
    )
    _gzip(
        KNOWLEDGE / "clinvar_current.vcf", raw / "clinvar" / select_snapshot("clinvar", None).path()
    )
    _gzip(
        KNOWLEDGE / "clinvar_20240107.vcf",
        raw / "clinvar" / select_snapshot("clinvar", "2024-01-07").path(),
    )
    nightly = select_snapshot("civic", None)
    old = select_snapshot("civic", "2024-01-01")
    for kind in CIVIC_KINDS:
        _copy(KNOWLEDGE / "civic" / f"{kind}.tsv", raw / "civic" / nightly.path(kind))
        _copy(KNOWLEDGE / "civic" / f"{kind}.tsv", raw / "civic" / old.path(kind))
    # The older CIViC release has only EID10, at level B.
    old_evidence = raw / "civic" / old.path("ClinicalEvidenceSummaries")
    ev = pd.read_csv(old_evidence, sep="\t", dtype=str)
    ev = ev[ev["evidence_id"] == "10"].assign(evidence_level="B")
    ev.to_csv(old_evidence, sep="\t", index=False)
    _gzip(KNOWLEDGE / "gencode.gtf", raw / "gencode/gencode.v46.basic.annotation.gtf.gz")
    hotspots = raw / "cancer_hotspots/hotspots_v2.xls"
    hotspots.parent.mkdir(parents=True, exist_ok=True)
    hotspots.write_bytes(b"placeholder; tests replace hotspots.load")
    intogen = raw / "intogen/IntOGen-Drivers-20240920.zip"
    intogen.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(intogen, "w") as zf:
        zf.write(
            KNOWLEDGE / "intogen_compendium.tsv",
            "2024-06-18_IntOGen-Drivers/Compendium_Cancer_Genes.tsv",
        )

    manifest = Manifest()
    for path in sorted(p for p in raw.rglob("*") if p.is_file()):
        rel = path.relative_to(raw)
        manifest.upsert(
            ManifestEntry(
                source=rel.parts[0],
                url=f"https://example.org/{rel}",
                local_path=f"data/raw/{rel}",
                bytes=path.stat().st_size,
                sha256=sha256_file(path),
                downloaded_at=dt.datetime(2026, 11, 7, tzinfo=dt.UTC),
                licence="synthetic",
                notes="test fixture",
            )
        )
    save_manifest(manifest, data / "manifest.yaml")

    ctx = ToolContext(
        data_dir=data, cache_path=root / "cache/tools.sqlite", runs_dir=root / "runs", run_id="test"
    )
    alphamissense.build_index(ctx)
    for snap in (select_snapshot("clinvar", None), select_snapshot("clinvar", "2024-01-07")):
        clinvar.build_index(ctx, snap)
    return ctx


def synthetic_hotspots() -> Hotspots:
    snv = pd.DataFrame(
        {
            "Hugo_Symbol": ["GENEA", "GENEA"],
            "Amino_Acid_Position": ["12", "12"],
            "Reference_Amino_Acid": ["G:50", "G:50"],
            "Variant_Amino_Acid": ["D:30", "V:20"],
            "Mutation_Count": ["50", "50"],
            "qvalue": ["0.0001", "0.0001"],
            "Total_Samples": ["1000", "1000"],
        }
    )
    indel = pd.DataFrame(
        {
            "Hugo_Symbol": ["GENEA"],
            "Amino_Acid_Position": ["40-44"],
            "Variant_Amino_Acid": ["E40_A44del:12|E40_A44delinsK:3"],
            "Mutation_Count": ["15"],
            "qvalue": ["0.002"],
            "start": [40],
            "end": [44],
        }
    )
    return Hotspots(snv, indel)
