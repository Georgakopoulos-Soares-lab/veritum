"""Published TCGA MSI calls (`veritum data build-tcga-msi`).

`scripts/r/export_tcga_msi.R` exports `TCGAbiolinks::TCGAquery_subtype()` (the TCGA
marker-paper subtype tables; the only TCGAbiolinks route used) to `data/raw/tcga_msi/`. This
module registers those files in the manifest and builds `data/processed/tcga_msi.parquet`: one
row per TCGA sample of a patient with a call, with the published status (MSI-H, or MSS for
MSS and MSI-L), the raw value, the subtype table and the source paper.

A patient in two tables (the ESCA paper also covers gastric tumors) takes the call of the
table of its own cancer type; a disagreement between tables is recorded.
"""

from __future__ import annotations

import datetime as dt
from pathlib import Path

import pandas as pd

from veritum.ingest.manifest import ManifestEntry, load_manifest, save_manifest, sha256_file

SOURCE = "tcga_msi"
FILES = ("tcga_msi_subtype.tsv", "export_info.tsv")
LICENCE = "TCGA open data (marker-paper supplementary tables via TCGAbiolinks, Artistic-2.0)"
# Subtype table -> (cancer types it covers, source paper DOI) (TCGAbiolinks 2.40.0).
TABLES = {
    "COAD": (("COAD", "READ"), "10.1038/nature11252"),
    "ESCA": (("ESCA", "STAD"), "10.1038/nature20805"),
    "STAD": (("STAD",), "10.1038/nature13480"),
    "UCEC": (("UCEC",), "10.1038/nature12113"),
}
STATUS = {"MSI-H": "MSI-H", "MSI-L": "MSS", "MSS": "MSS"}


def raw_dir(data_dir: Path) -> Path:
    return data_dir / "raw" / SOURCE


def register(data_dir: Path) -> list[str]:
    """Add the exported files to data/manifest.yaml (url names the R function and version)."""
    folder = raw_dir(data_dir)
    info = pd.read_csv(folder / "export_info.tsv", sep="\t").set_index("key")["value"]
    exported = pd.Timestamp(str(info["exported_at"]).replace(" UTC", "")).tz_localize("UTC")
    manifest_path = data_dir / "manifest.yaml"
    manifest = load_manifest(manifest_path)
    done = []
    for name in FILES:
        path = folder / name
        local = f"{data_dir.name}/raw/{SOURCE}/{name}"
        manifest.upsert(
            ManifestEntry(
                source=SOURCE,
                url=f"r:TCGAbiolinks::TCGAquery_subtype@{info['TCGAbiolinks']}",
                local_path=local,
                bytes=path.stat().st_size,
                sha256=sha256_file(path),
                downloaded_at=exported.to_pydatetime().astimezone(dt.UTC),
                licence=LICENCE,
                notes=f"exported by scripts/r/export_tcga_msi.R (tables {info['tables']})",
            )
        )
        done.append(local)
    save_manifest(manifest, manifest_path)
    return done


def build_calls(raw: pd.DataFrame, samples: pd.DataFrame) -> pd.DataFrame:
    """Per-sample published calls from the exported table and tcga_samples."""
    raw = raw.copy()
    raw["status"] = raw["msi_status_raw"].map(STATUS)
    raw = raw[raw["status"].notna()]
    merged = samples[["sample_id", "patient_id", "cancer_type"]].merge(
        raw, left_on="patient_id", right_on="patient", how="inner"
    )
    pairs = list(zip(merged["cancer_type"], merged["subtype_table"], strict=True))
    merged = merged[[ct in TABLES[t][0] for ct, t in pairs]]  # tables covering its type only
    # own table: named after the cancer type (READ's table is COAD's)
    merged["own_table"] = [
        t == ct or (t == "COAD" and ct == "READ")
        for ct, t in zip(merged["cancer_type"], merged["subtype_table"], strict=True)
    ]
    rows = []
    for sample_id, group in merged.groupby("sample_id", sort=True):
        chosen = group[group["own_table"]] if group["own_table"].any() else group
        first = chosen.iloc[0]
        rows.append(
            {
                "sample_id": sample_id,
                "patient_id": first["patient_id"],
                "cancer_type": first["cancer_type"],
                "msi_published": first["status"],
                "msi_status_raw": first["msi_status_raw"],
                "subtype_table": first["subtype_table"],
                "source_doi": TABLES[first["subtype_table"]][1],
                "tables": ",".join(sorted(group["subtype_table"])),
                "tables_disagree": group["status"].nunique() > 1,
            }
        )
    return pd.DataFrame(rows)


def build(data_dir: Path) -> dict[str, object]:
    register(data_dir)
    raw = pd.read_csv(raw_dir(data_dir) / FILES[0], sep="\t", dtype=str, keep_default_na=False)
    samples = pd.read_parquet(data_dir / "processed" / "tcga_samples.parquet")
    calls = build_calls(raw, samples)
    out = data_dir / "processed" / "tcga_msi.parquet"
    calls.to_parquet(out, index=False)
    return {
        "rows_exported": len(raw),
        "samples_with_call": len(calls),
        "by_cancer_type": {
            f"{ct} {st}": int(n)
            for (ct, st), n in calls.groupby(["cancer_type", "msi_published"]).size().items()
        },
        "tables_disagree": int(calls["tables_disagree"].sum()),
        "out": str(out),
    }
