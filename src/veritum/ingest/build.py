"""Tidy per-cohort tables in data/processed/ (Parquet). Tables and their files: docs/data.md.

Large MAFs are streamed in chunks. PCAWG, MC3 and MSK-CHORD calls are GRCh37; they are written
on GRCh37 with a `build` column, and `lift.lift_all` then adds the GRCh38 columns
(`veritum data build-cohorts` runs both).
"""

from __future__ import annotations

import re
import tarfile
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import IO, Any

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

CHUNK_ROWS = 500_000
EXOME_MB = 30.0
GENOME_MB = 3000.0
NONSYNONYMOUS = frozenset(
    {
        "Missense_Mutation",
        "Nonsense_Mutation",
        "Frame_Shift_Del",
        "Frame_Shift_Ins",
        "In_Frame_Del",
        "In_Frame_Ins",
        "Splice_Site",
        "Nonstop_Mutation",
        "Translation_Start_Site",
    }
)
MSK_TAR_DIR = "msk_chord_2024"


@dataclass(frozen=True)
class RawPaths:
    """Input files under data/raw/, as laid out by `veritum data setup` / `veritum data fetch`."""

    root: Path

    def _p(self, rel: str) -> Path:
        return self.root / rel

    @property
    def pcawg_maf(self) -> Path:
        return self._p(
            "pcawg/consensus_snv_indel/final_consensus_passonly.snv_mnv_indel.icgc.public.maf.gz"
        )

    @property
    def pcawg_clinical(self) -> Path:
        return self._p("pcawg/clinical_and_histology/pcawg_donor_clinical_August2016_v9.xlsx")

    @property
    def pcawg_histology(self) -> Path:
        return self._p("pcawg/clinical_and_histology/pcawg_specimen_histology_August2016_v9.xlsx")

    @property
    def pcawg_release(self) -> Path:
        return self._p("pcawg/data_releases/latest/release_may2016.v1.4.tsv")

    @property
    def pcawg_purity(self) -> Path:
        return self._p("pcawg/consensus_cnv/consensus.20170217.purity.ploidy.txt.gz")

    @property
    def pcawg_rna_metadata(self) -> Path:
        return self._p("pcawg/transcriptome/metadata/rnaseq.extended.metadata.aliquot_id.V4.tsv.gz")

    @property
    def pcawg_rna_aliquot_include(self) -> Path:
        return self._p("pcawg/transcriptome/qc/aliquot_include_list.tsv.gz")

    @property
    def tcga_maf(self) -> Path:
        return self._p("tcga/mc3.v0.2.8.PUBLIC.maf.gz")

    @property
    def tcga_cdr(self) -> Path:
        return self._p("tcga/TCGA-CDR-SupplementalTableS1.xlsx")

    @property
    def tcga_expression(self) -> Path:
        return self._p("tcga/EBPlusPlusAdjustPANCAN_IlluminaHiSeq_RNASeqV2.geneExp.tsv")

    @property
    def msk_tar(self) -> Path:
        return self._p("msk_chord/msk_chord_2024.tar.gz")

    @property
    def ucsc_chain(self) -> Path:
        return self._p("ucsc_chain/hg19ToHg38.over.chain.gz")

    @property
    def alphamissense(self) -> Path:
        return self._p("alphamissense/AlphaMissense_hg38.tsv.gz")


# --------------------------------------------------------------------------- helpers


def _missing(df: pd.DataFrame, columns: Iterable[str], what: str) -> None:
    absent = [c for c in columns if c not in df.columns]
    if absent:
        raise ValueError(f"{what} is missing expected columns: {', '.join(absent)}")


def _na_brackets(series: pd.Series) -> pd.Series:
    """TCGA uses '[Not Available]' style placeholders; make them missing."""
    return series.where(~series.astype("str").str.fullmatch(r"\[.*\]"), other=pd.NA)


def _cast(df: pd.DataFrame, ints: Iterable[str] = (), floats: Iterable[str] = ()) -> pd.DataFrame:
    for col in ints:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce").astype("Int64")
    for col in floats:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce").astype("float64")
    return df


def stream_tsv_to_parquet(
    source: Path | IO[bytes],
    out: Path,
    *,
    usecols: list[str] | None = None,
    ints: Iterable[str] = (),
    floats: Iterable[str] = (),
    extra: dict[str, Any] | None = None,
    on_chunk: Callable[[pd.DataFrame], None] | None = None,
    comment: str | None = None,
    chunk_rows: int = CHUNK_ROWS,
) -> int:
    """Copy a (gzipped) TSV to Parquet chunk by chunk. Text columns stay text."""
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".parquet.tmp")
    writer: pq.ParquetWriter | None = None
    rows = 0
    reader = pd.read_csv(
        source,
        sep="\t",
        dtype=str,
        usecols=usecols,
        chunksize=chunk_rows,
        comment=comment,
        compression="infer" if isinstance(source, Path) else None,
        low_memory=False,
    )
    try:
        for chunk in reader:
            chunk = _cast(chunk, ints, floats)
            for key, value in (extra or {}).items():
                chunk[key] = value
            if on_chunk:
                on_chunk(chunk)
            if writer is None:
                schema = pa.Schema.from_pandas(chunk, preserve_index=False)
                writer = pq.ParquetWriter(tmp, schema)
            writer.write_table(
                pa.Table.from_pandas(chunk, schema=writer.schema, preserve_index=False)
            )
            rows += len(chunk)
    finally:
        if writer is not None:
            writer.close()
    if writer is None:
        raise ValueError(f"no rows read from {source}")
    tmp.replace(out)
    return rows


def write_parquet(df: pd.DataFrame, out: Path) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out, index=False)


# --------------------------------------------------------------------------- PCAWG

PCAWG_MAF_INTS = ("Start_position", "End_position", "t_alt_count", "t_ref_count", "i_NumCallers")
PCAWG_MAF_FLOATS = ("i_VAF", "gc_content")


def build_pcawg_mutations(maf: Path, out: Path) -> dict[str, int]:
    """Write the open PCAWG MAF to Parquet; return mutation counts per ICGC donor."""
    counts: dict[str, int] = {}

    def count(chunk: pd.DataFrame) -> None:
        _missing(chunk, ["Donor_ID", "Tumor_Sample_Barcode", "Chromosome"], "PCAWG MAF")
        for donor, n in chunk["Donor_ID"].value_counts().items():
            counts[str(donor)] = counts.get(str(donor), 0) + int(n)

    stream_tsv_to_parquet(
        maf,
        out,
        ints=PCAWG_MAF_INTS,
        floats=PCAWG_MAF_FLOATS,
        extra={"build": "GRCh37"},
        on_chunk=count,
    )
    return counts


def build_pcawg_donors(paths: RawPaths, mutation_counts: dict[str, int]) -> pd.DataFrame:
    """One row per PCAWG donor in the clinical file."""
    clinical = pd.read_excel(paths.pcawg_clinical, dtype=str)
    _missing(
        clinical,
        ["icgc_donor_id", "project_code", "donor_sex", "donor_vital_status"],
        "PCAWG clinical",
    )
    histology = pd.read_excel(paths.pcawg_histology, dtype=str)
    release = pd.read_csv(paths.pcawg_release, sep="\t", dtype=str)
    purity = pd.read_csv(paths.pcawg_purity, sep="\t", dtype=str)
    rna = pd.read_csv(paths.pcawg_rna_metadata, sep="\t", dtype=str)
    rna_include = pd.read_csv(paths.pcawg_rna_aliquot_include, sep="\t", header=None, dtype=str)
    _missing(
        release,
        ["icgc_donor_id", "tumor_wgs_aliquot_id", "tumor_wgs_icgc_specimen_id"],
        "PCAWG release",
    )
    _missing(purity, ["samplename", "purity", "ploidy"], "PCAWG purity/ploidy")
    _missing(rna, ["aliquot_id", "icgc_donor_id", "tumor.normal"], "PCAWG RNA metadata")

    # First tumor WGS aliquot/specimen per donor (63 donors have more than one).
    rel = release[["icgc_donor_id", "tumor_wgs_aliquot_id", "tumor_wgs_icgc_specimen_id"]].copy()
    rel["tumor_wgs_aliquot_id"] = rel["tumor_wgs_aliquot_id"].str.split(",").str[0]
    rel["tumor_wgs_icgc_specimen_id"] = rel["tumor_wgs_icgc_specimen_id"].str.split(",").str[0]
    rel = rel.drop_duplicates("icgc_donor_id")

    hist = histology.rename(columns={"# icgc_specimen_id": "icgc_specimen_id"})
    hist = hist[["icgc_specimen_id", "histology_abbreviation"]].drop_duplicates("icgc_specimen_id")
    pur = purity[["samplename", "purity", "ploidy"]].rename(
        columns={"samplename": "tumor_wgs_aliquot_id"}
    )

    included = set(rna_include[0])
    tumour_rna = rna[(rna["tumor.normal"] == "tumor") & rna["aliquot_id"].isin(included)]
    tumour_rna = (
        tumour_rna.sort_values("aliquot_id")
        .drop_duplicates("icgc_donor_id")[["icgc_donor_id", "aliquot_id"]]
        .rename(columns={"aliquot_id": "rna_aliquot_id"})
    )

    df = clinical.rename(
        columns={
            "donor_sex": "sex",
            "donor_age_at_diagnosis": "age_at_diagnosis",
            "donor_vital_status": "vital_status",
            "donor_survival_time": "survival_time_days",
            "donor_interval_of_last_followup": "last_followup_days",
        }
    )
    df = df[
        [
            "icgc_donor_id",
            "project_code",
            "sex",
            "age_at_diagnosis",
            "vital_status",
            "survival_time_days",
            "last_followup_days",
        ]
    ]
    df = df.merge(rel, on="icgc_donor_id", how="left")
    df = df.merge(
        hist, left_on="tumor_wgs_icgc_specimen_id", right_on="icgc_specimen_id", how="left"
    )
    df = df.drop(columns=["icgc_specimen_id"]).rename(
        columns={"histology_abbreviation": "histology"}
    )
    df = df.merge(pur, on="tumor_wgs_aliquot_id", how="left")
    df = df.merge(tumour_rna, on="icgc_donor_id", how="left")
    df = _cast(
        df,
        ints=["survival_time_days", "last_followup_days"],
        floats=["age_at_diagnosis", "purity", "ploidy"],
    )
    df["os_event"] = df["vital_status"].map({"deceased": 1, "alive": 0}).astype("Int64")
    df["os_days"] = df["survival_time_days"].fillna(df["last_followup_days"])
    df["mutation_count"] = df["icgc_donor_id"].map(mutation_counts).astype("Int64")
    df["mutations_per_mb"] = df["mutation_count"].astype("float64") / GENOME_MB
    df["has_open_wgs"] = df["icgc_donor_id"].isin(mutation_counts.keys())
    df["has_rna"] = df["rna_aliquot_id"].notna()
    return df.sort_values("icgc_donor_id").reset_index(drop=True)


# --------------------------------------------------------------------------- TCGA

MC3_REQUIRED = [
    "Hugo_Symbol",
    "Chromosome",
    "Start_Position",
    "End_Position",
    "Variant_Classification",
    "Variant_Type",
    "Reference_Allele",
    "Tumor_Seq_Allele2",
    "Tumor_Sample_Barcode",
    "HGVSp_Short",
    "FILTER",
]
MC3_OPTIONAL = [
    "Entrez_Gene_Id",
    "NCBI_Build",
    "Strand",
    "Tumor_Seq_Allele1",
    "dbSNP_RS",
    "Matched_Norm_Sample_Barcode",
    "HGVSc",
    "HGVSp",
    "Transcript_ID",
    "Exon_Number",
    "Protein_position",
    "Consequence",
    "t_depth",
    "t_ref_count",
    "t_alt_count",
    "n_depth",
]
MC3_INTS = ("Start_Position", "End_Position", "t_depth", "t_ref_count", "t_alt_count", "n_depth")


@dataclass
class AliquotCounts:
    """Per-aliquot MC3 counts: all rows, PASS rows, PASS nonsynonymous rows."""

    total: dict[str, int] = field(default_factory=dict)
    passed: dict[str, int] = field(default_factory=dict)
    nonsyn: dict[str, int] = field(default_factory=dict)

    def add(self, chunk: pd.DataFrame) -> None:
        passed = chunk["FILTER"] == "PASS"
        nonsyn = passed & chunk["Variant_Classification"].isin(NONSYNONYMOUS)
        for target, mask in ((self.total, None), (self.passed, passed), (self.nonsyn, nonsyn)):
            rows = chunk if mask is None else chunk[mask]
            for barcode, n in rows["Tumor_Sample_Barcode"].value_counts().items():
                target[str(barcode)] = target.get(str(barcode), 0) + int(n)


def _tsv_header(path: Path) -> list[str]:
    opener: Callable[..., IO[str]]
    if path.suffix == ".gz":
        import gzip

        opener = gzip.open
    else:
        opener = open
    with opener(path, "rt", encoding="utf-8") as handle:
        return [c.strip().strip('"') for c in handle.readline().rstrip("\n").split("\t")]


def build_tcga_mutations(maf: Path, out: Path) -> AliquotCounts:
    header = _tsv_header(maf)
    absent = [c for c in MC3_REQUIRED if c not in header]
    if absent:
        raise ValueError(f"MC3 MAF is missing expected columns: {', '.join(absent)}")
    usecols = MC3_REQUIRED + [c for c in MC3_OPTIONAL if c in header]
    counts = AliquotCounts()

    def add_ids(chunk: pd.DataFrame) -> None:
        counts.add(chunk)
        chunk["sample_id"] = chunk["Tumor_Sample_Barcode"].str[:15]
        chunk["patient_id"] = chunk["Tumor_Sample_Barcode"].str[:12]

    stream_tsv_to_parquet(
        maf, out, usecols=usecols, ints=MC3_INTS, extra={"build": "GRCh37"}, on_chunk=add_ids
    )
    return counts


def tcga_expression_samples(path: Path) -> set[str]:
    """Sample barcodes (15 characters) that have a column in the expression matrix."""
    return {c[:15] for c in _tsv_header(path)[1:]}


def _is_tumour_barcode(sample_id: str) -> bool:
    code = sample_id[13:15]
    return code.isdigit() and 1 <= int(code) <= 9


CDR_COLUMNS = {
    "bcr_patient_barcode": "patient_id",
    "type": "cancer_type",
    "age_at_initial_pathologic_diagnosis": "age_at_diagnosis",
    "ajcc_pathologic_tumor_stage": "stage",
    "OS": "os_event",
    "OS.time": "os_days",
    "PFI": "pfi_event",
    "PFI.time": "pfi_days",
    "DSS": "dss_event",
    "DSS.time": "dss_days",
    "DFI": "dfi_event",
    "DFI.time": "dfi_days",
}


def build_tcga_samples(
    cdr_path: Path, counts: AliquotCounts, expression_samples: set[str]
) -> pd.DataFrame:
    """One row per TCGA tumor sample with MC3 calls and/or expression."""
    cdr = pd.read_excel(cdr_path, sheet_name="TCGA-CDR", dtype=str)
    _missing(cdr, CDR_COLUMNS, "TCGA-CDR")
    cdr = cdr[list(CDR_COLUMNS)].rename(columns=CDR_COLUMNS)
    cdr["stage"] = _na_brackets(cdr["stage"])
    cdr = _cast(
        cdr,
        ints=["os_event", "pfi_event", "dss_event", "dfi_event"],
        floats=["age_at_diagnosis", "os_days", "pfi_days", "dss_days", "dfi_days"],
    )

    aliquots = pd.DataFrame(
        {
            "aliquot": pd.Series(list(counts.total), dtype="str"),
            "mutation_count_all": pd.Series(list(counts.total.values()), dtype="int64"),
        }
    )
    aliquots["mutation_count"] = aliquots["aliquot"].map(counts.passed).fillna(0).astype(int)
    aliquots["nonsynonymous_count"] = aliquots["aliquot"].map(counts.nonsyn).fillna(0).astype(int)
    aliquots["sample_id"] = aliquots["aliquot"].str[:15]
    # Several aliquots of one sample: keep the one with most PASS calls.
    aliquots = aliquots.sort_values(["sample_id", "mutation_count", "aliquot"], ascending=[1, 0, 1])
    per_sample = aliquots.drop_duplicates("sample_id").rename(columns={"aliquot": "mc3_aliquot"})

    sample_ids = sorted(
        s for s in set(per_sample["sample_id"]) | expression_samples if _is_tumour_barcode(s)
    )
    df = pd.DataFrame({"sample_id": pd.Series(sample_ids, dtype="str")})
    df["patient_id"] = df["sample_id"].str[:12]
    df = df.merge(per_sample, on="sample_id", how="left")
    for col in ("mutation_count", "mutation_count_all", "nonsynonymous_count"):
        df[col] = df[col].astype("Int64")
    df["tmb_per_mb"] = df["nonsynonymous_count"].astype("float64") / EXOME_MB
    df["has_mutations"] = df["mc3_aliquot"].notna()
    df["has_expression"] = df["sample_id"].isin(expression_samples)
    df = df.merge(cdr, on="patient_id", how="left")
    lead = ["sample_id", "patient_id", "cancer_type", "age_at_diagnosis", "stage"]
    return df[lead + [c for c in df.columns if c not in lead]]


# --------------------------------------------------------------------------- MSK-CHORD

MSK_SAMPLE_COLUMNS = {
    "SAMPLE_ID": "sample_id",
    "PATIENT_ID": "patient_id",
    "CANCER_TYPE": "cancer_type",
    "CANCER_TYPE_DETAILED": "cancer_type_detailed",
    "ONCOTREE_CODE": "oncotree_code",
    "SAMPLE_TYPE": "sample_type",
    "GENE_PANEL": "gene_panel",
    "TUMOR_PURITY": "tumor_purity",
    "TMB_NONSYNONYMOUS": "tmb_per_mb",
    "MSI_SCORE": "msi_score",
    "MSI_TYPE": "msi_type",
}
MSK_PATIENT_COLUMNS = {
    "PATIENT_ID": "patient_id",
    "GENDER": "sex",
    "CURRENT_AGE_DEID": "current_age",
    "STAGE_HIGHEST_RECORDED": "stage_highest_recorded",
    "OS_MONTHS": "os_months",
    "OS_STATUS": "os_status",
}
MSK_MUTATION_INTS = ("Start_Position", "End_Position", "t_depth", "t_ref_count", "t_alt_count")


def _msk_member(tar: tarfile.TarFile, name: str) -> IO[bytes]:
    handle = tar.extractfile(f"{MSK_TAR_DIR}/{name}")
    if handle is None:
        raise ValueError(f"{name} not found in the MSK-CHORD archive")
    return handle


def build_msk_chord(tar_path: Path, mutations_out: Path) -> pd.DataFrame:
    """Write msk_chord_mutations; return msk_chord_samples (one row per sample)."""
    with tarfile.open(tar_path, "r:gz") as tar:
        samples = pd.read_csv(
            _msk_member(tar, "data_clinical_sample.txt"), sep="\t", comment="#", dtype=str
        )
        patients = pd.read_csv(
            _msk_member(tar, "data_clinical_patient.txt"), sep="\t", comment="#", dtype=str
        )
        _missing(samples, MSK_SAMPLE_COLUMNS, "MSK-CHORD sample table")
        _missing(patients, MSK_PATIENT_COLUMNS, "MSK-CHORD patient table")
        counts: dict[str, int] = {}

        def count(chunk: pd.DataFrame) -> None:
            _missing(chunk, ["Tumor_Sample_Barcode", "Hugo_Symbol"], "MSK-CHORD mutations")
            for barcode, n in chunk["Tumor_Sample_Barcode"].value_counts().items():
                counts[str(barcode)] = counts.get(str(barcode), 0) + int(n)

        stream_tsv_to_parquet(
            _msk_member(tar, "data_mutations.txt"),
            mutations_out,
            ints=MSK_MUTATION_INTS,
            comment="#",
            on_chunk=count,
        )

    df = samples[list(MSK_SAMPLE_COLUMNS)].rename(columns=MSK_SAMPLE_COLUMNS)
    df = df.merge(
        patients[list(MSK_PATIENT_COLUMNS)].rename(columns=MSK_PATIENT_COLUMNS),
        on="patient_id",
        how="left",
    )
    df = _cast(df, floats=["tumor_purity", "tmb_per_mb", "msi_score", "current_age", "os_months"])
    df["os_event"] = df["os_status"].str.split(":").str[0].astype("Int64")
    df["mutation_count"] = df["sample_id"].map(counts).fillna(0).astype("Int64")
    return df.sort_values("sample_id").reset_index(drop=True)


# --------------------------------------------------------------------------- all

TABLES = (
    "pcawg_mutations",
    "pcawg_donors",
    "tcga_mutations",
    "tcga_samples",
    "msk_chord_mutations",
    "msk_chord_samples",
)


def build_all(
    raw_dir: Path,
    out_dir: Path,
    log: Callable[[str], None] = print,
    with_msk: bool | None = None,
) -> dict[str, Path]:
    """Build the PCAWG and TCGA tables (and the two MSK-CHORD tables when `with_msk` is true,
    or, by default, when the MSK-CHORD archive is present). Inputs must already be fetched.

    MSK-CHORD is not used by the reports; it is read only to refit the mutation-based MSI
    thresholds (`veritum context fit-msi`). Readers download it themselves from cBioPortal
    (study msk_chord_2024, CC BY-NC-ND 4.0)."""
    paths = RawPaths(raw_dir)
    msk = paths.msk_tar.is_file() if with_msk is None else with_msk
    names = [n for n in TABLES if msk or not n.startswith("msk_chord")]
    out = {name: out_dir / f"{name}.parquet" for name in names}
    needed = [
        paths.pcawg_maf,
        paths.pcawg_clinical,
        paths.pcawg_histology,
        paths.pcawg_release,
        paths.pcawg_purity,
        paths.pcawg_rna_metadata,
        paths.pcawg_rna_aliquot_include,
        paths.tcga_maf,
        paths.tcga_cdr,
        paths.tcga_expression,
        *([paths.msk_tar] if msk else []),
    ]
    missing = [str(p) for p in needed if not p.is_file()]
    if missing:
        raise FileNotFoundError(
            "missing inputs (run `veritum data setup` or `veritum data fetch`):\n  "
            + "\n  ".join(missing)
        )
    out_dir.mkdir(parents=True, exist_ok=True)

    log("pcawg_mutations ...")
    pcawg_counts = build_pcawg_mutations(paths.pcawg_maf, out["pcawg_mutations"])
    log("pcawg_donors ...")
    write_parquet(build_pcawg_donors(paths, pcawg_counts), out["pcawg_donors"])
    log("tcga_mutations ...")
    tcga_counts = build_tcga_mutations(paths.tcga_maf, out["tcga_mutations"])
    log("tcga_samples ...")
    expression = tcga_expression_samples(paths.tcga_expression)
    write_parquet(build_tcga_samples(paths.tcga_cdr, tcga_counts, expression), out["tcga_samples"])
    if msk:
        log("msk_chord_mutations and msk_chord_samples ...")
        write_parquet(
            build_msk_chord(paths.msk_tar, out["msk_chord_mutations"]), out["msk_chord_samples"]
        )
    return out


# --------------------------------------------------------------------------- POLE

POLE_EXO_RANGE = (268, 471)  # POLE exonuclease domain, amino acids


def pole_exo_samples(mutations: pd.DataFrame, sample_column: str) -> set[str]:
    """Samples with a missense mutation in the POLE exonuclease domain.

    If the table has a FILTER column (MC3), only PASS calls count.
    """
    keep = (mutations["Hugo_Symbol"] == "POLE") & (
        mutations["Variant_Classification"] == "Missense_Mutation"
    )
    if "FILTER" in mutations.columns:
        keep &= mutations["FILTER"] == "PASS"
    pole = mutations[keep]
    positions = pole["HGVSp_Short"].astype("str").map(_protein_position)
    lo, hi = POLE_EXO_RANGE
    hits = pole[positions.between(lo, hi)]
    return set(hits[sample_column].astype(str))


def _protein_position(hgvsp: str) -> float:
    match = re.match(r"p\.[A-Z*](\d+)", hgvsp or "")
    return float(match.group(1)) if match else float("nan")
