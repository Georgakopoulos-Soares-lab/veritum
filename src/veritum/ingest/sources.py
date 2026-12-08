"""Registry of the open data files v1 downloads (see docs/data-sources.md).

Every URL must pass `check_allowed`: a fixed set of open hosts, no reads/coverage files,
nothing from a controlled tier and no PCAWG TCGA-donor calls.
"""

from __future__ import annotations

from dataclasses import dataclass
from urllib.parse import urlparse

from veritum.tools.snapshots import snapshots

PCAWG_BASE = "https://object.genomeinformatics.org/icgc25k-open/PCAWG/"
GDC_DATA = "https://api.gdc.cancer.gov/data/"


@dataclass(frozen=True)
class RemoteFile:
    url: str
    filename: str  # path under data/raw/<source>/
    notes: str = ""


@dataclass(frozen=True)
class Source:
    name: str
    licence: str
    files: tuple[RemoteFile, ...]


class DisallowedURLError(ValueError):
    pass


ALLOWED_HOSTS = {
    "object.genomeinformatics.org",
    "api.gdc.cancer.gov",
    "datahub.assets.cbioportal.org",
    "civicdb.org",
    "ftp.ncbi.nlm.nih.gov",
    "www.cancerhotspots.org",
    "www.intogen.org",
    "storage.googleapis.com",
    "hgdownload.soe.ucsc.edu",
    "ftp.ebi.ac.uk",
    "download.open.fda.gov",  # openFDA drug label bulk files (docs/data-sources.md)
    "api.fda.gov",  # the openFDA download index only
    "raw.githubusercontent.com",  # CIViC-Fact (evaluation only), pinned to CIVICFACT_COMMIT
    "pmc.ncbi.nlm.nih.gov",  # Horak et al. 2022 supplementary tables (PMC9081216)
}
# Raw reads, alignments and coverage tracks are never downloaded.
BLOCKED_SUFFIXES = (
    ".bam",
    ".bai",
    ".cram",
    ".crai",
    ".fastq",
    ".fastq.gz",
    ".fq",
    ".fq.gz",
    ".wig",
    ".wig.gz",
    ".bw",
    ".bigwig",
)
BLOCKED_WORDS = ("controlled", "protected", "dbgap")


# gnomAD v4.1 exome sites VCFs: only their .tbi indexes are downloaded whole; the
# VCFs are read by HTTP range for chosen regions (ingest/gnomad.py).
GNOMAD_EXOMES_PATH = "/gcp-public-data--gnomad/release/4.1/vcf/exomes/"  # lower case
GNOMAD_CHROMOSOMES = tuple(f"chr{c}" for c in [*map(str, range(1, 23)), "X", "Y"])

# GRCh38 reference sequence (trinucleotide contexts, homopolymers).
UCSC_HG38_FASTA_PATH = "/goldenpath/hg38/bigzips/hg38.fa.gz"  # lower case, as compared

# openFDA drug label bulk export (terms checked 2026-11-22, docs/data-sources.md). openFDA
# serves only its newest weekly export at fixed file names, so the export is pinned here by date
# and part count (from https://api.fda.gov/download.json); `veritum data fetch openfda` also saves
# that index and checks its export date (ingest/openfda.py).
OPENFDA_INDEX_URL = "https://api.fda.gov/download.json"
OPENFDA_LABEL_EXPORT = "2026-11-20"
OPENFDA_LABEL_PARTS = 14
OPENFDA_LABEL_DIR = f"drug-label-{OPENFDA_LABEL_EXPORT}"

# Evaluation set (docs/data-sources.md): CIViC-Fact build v2026.06.09, pinned to its release
# tag's commit so the raw URLs cannot serve other bytes; Horak et al. 2022 supplementary tables
# (PMC serves them behind a browser check, so they are downloaded by hand and registered with
# `veritum bench register-local`).
CIVICFACT_BUILD = "2026.06.09"
CIVICFACT_COMMIT = "1e7d58550fedf88eaf8884028cc7dbc703256037"
CIVICFACT_RAW = (
    f"https://raw.githubusercontent.com/creisle/civicfact/{CIVICFACT_COMMIT}"
    f"/data_builder/builds/civicfact-{CIVICFACT_BUILD}/"
)
HORAK_BIN = "https://pmc.ncbi.nlm.nih.gov/articles/instance/9081216/bin/"

# PMIDs cited by CIViC items of the evaluation report set whose PMC status was in no local
# source (literature cache, CIViC-Fact documents); one PMC ID Converter request.
IDCONV_PMIDS = (
    "9136983 12009017 12461689 12483530 15647370 15728811 16174717 16497971 16841094 17202311 "
    "17726540 18089823 18227510 18316791 18408761 18794803 19915144 20008640 20085938 20538800 "
    "20609353 20975057 21430269 21558396 21594703 21732342 21997850 22025163 22246397 22616558 "
    "23014527 23313110 23515407 23565280 23888070 24354346 24576830 24583796 24636847 25056119 "
    "25265494 25524477 25583779 25589621 25666295 25766722 25923550 25989278 26351323 26436839 "
    "26490654 26557775 26720284 26729184 26739882 27044931 27048246 27927983 27959684 28040692 "
    "28269754 29588308 29670690 29903880 32523649 34159682 34272467 37059834 38470950 38603650 "
    "40699829 40845250 41104928 42018965"
).split()
IDCONV_URL = (
    "https://pmc.ncbi.nlm.nih.gov/tools/idconv/api/v1/articles/?tool=veritum&format=json&ids="
    + ",".join(IDCONV_PMIDS)
)
IDCONV_FILE = "idconv-civic-unknown-2026-11-22.json"


def check_allowed(url: str) -> None:
    """Raise DisallowedURLError unless `url` is an allowed open-data URL."""
    parsed = urlparse(url)
    path = parsed.path.lower()
    if parsed.scheme != "https":
        raise DisallowedURLError(f"only https URLs are allowed: {url}")
    if parsed.hostname not in ALLOWED_HOSTS:
        raise DisallowedURLError(f"host not in the open-data allowlist: {url}")
    if path.endswith(BLOCKED_SUFFIXES):
        raise DisallowedURLError(
            f"reads, alignments and coverage files are never downloaded: {url}"
        )
    if any(word in url.lower() for word in BLOCKED_WORDS):
        raise DisallowedURLError(f"URL looks like controlled-tier data: {url}")
    if parsed.hostname == "object.genomeinformatics.org":
        if not path.startswith("/icgc25k-open/"):
            raise DisallowedURLError(f"only the icgc25k-open bucket is allowed: {url}")
        if ".tcga." in path or "tcga" in path.rsplit("/", 1)[-1]:
            raise DisallowedURLError(f"PCAWG TCGA-donor calls are not allowed: {url}")
    if parsed.hostname == "storage.googleapis.com" and not path.startswith(
        ("/dm_alphamissense/", GNOMAD_EXOMES_PATH)
    ):
        raise DisallowedURLError(
            f"only the AlphaMissense bucket and gnomAD v4.1 exome VCFs are allowed: {url}"
        )
    if parsed.hostname == "hgdownload.soe.ucsc.edu" and not (
        path.endswith(".over.chain.gz") or path == UCSC_HG38_FASTA_PATH
    ):
        raise DisallowedURLError(
            f"only liftOver chain files and the hg38 FASTA are allowed from UCSC: {url}"
        )
    if parsed.hostname == "ftp.ebi.ac.uk" and not path.startswith(
        "/pub/databases/gencode/gencode_human/"
    ):
        raise DisallowedURLError(f"only GENCODE human annotation is allowed from EBI: {url}")
    if parsed.hostname == "download.open.fda.gov" and not path.startswith("/drug/label/"):
        raise DisallowedURLError(f"only drug label files are allowed from openFDA: {url}")
    if parsed.hostname == "api.fda.gov" and path != "/download.json":
        raise DisallowedURLError(f"only the openFDA download index is allowed: {url}")


def _pcawg(key: str, notes: str = "") -> RemoteFile:
    return RemoteFile(PCAWG_BASE + key, key, notes)


SOURCES: tuple[Source, ...] = (
    Source(
        "pcawg",
        "PCAWG open tier (ICGC donors)",
        (
            _pcawg(
                "consensus_snv_indel/final_consensus_passonly.snv_mnv_indel.icgc.public.maf.gz",
                "Open consensus SNV/MNV/indel calls, GRCh37",
            ),
            _pcawg("consensus_snv_indel/README.md"),
            _pcawg("clinical_and_histology/pcawg_donor_clinical_August2016_v9.xlsx"),
            _pcawg("clinical_and_histology/pcawg_specimen_histology_August2016_v9.xlsx"),
            _pcawg("clinical_and_histology/README.pcawg_donor_clinical_August2016_v9.pdf"),
            _pcawg("clinical_and_histology/README.pcawg_specimen_histology_August2016_v9.pdf"),
            _pcawg("consensus_cnv/consensus.20170217.purity.ploidy.txt.gz"),
            _pcawg("consensus_cnv/consensus.20170119.somatic.cna.icgc.public.tar.gz"),
            _pcawg("consensus_cnv/gene_level_calls/all_samples.consensus_CN.by_gene.170214.txt.gz"),
            _pcawg("data_releases/latest/release_may2016.v1.4.tsv"),
            _pcawg("data_releases/latest/pcawg_sample_sheet.tsv"),
            _pcawg("transcriptome/gene_expression/tophat_star_fpkm_uq.v2_aliquot_gl.tsv.gz"),
            _pcawg(
                "transcriptome/gene_expression/GTEx.tophat2.gene.fpkm.tsv.gz",
                "GTEx normal-tissue expression shipped with PCAWG RNA",
            ),
            _pcawg("transcriptome/gene_expression/README.md"),
            _pcawg("transcriptome/recurrence_analyses/ase_fwer5_ratio2.tsv.gz"),
            _pcawg("transcriptome/recurrence_analyses/expr_outlier_gene_centric.tsv.gz"),
            _pcawg("transcriptome/recurrence_analyses/README.md"),
            _pcawg(
                "transcriptome/alternative_splicing/"
                "merge_graphs_all_events_C2.psi_dev_histo_per_gene_func.tsv.gz"
            ),
            _pcawg("transcriptome/alternative_splicing/README.md"),
            _pcawg("transcriptome/metadata/rnaseq.extended.metadata.aliquot_id.V4.tsv.gz"),
            _pcawg("transcriptome/qc/donor_include_list.tsv.gz"),
            _pcawg("transcriptome/qc/aliquot_include_list.tsv.gz"),
        ),
    ),
    Source(
        "tcga",
        "NIH open access (GDC PanCanAtlas)",
        (
            RemoteFile(
                GDC_DATA + "1c8cfe5f-e52d-41ba-94da-f15ea1337efc",
                "mc3.v0.2.8.PUBLIC.maf.gz",
                "MC3 public MAF, germline-masked, GRCh37",
            ),
            RemoteFile(
                GDC_DATA + "1b5f413e-a8d1-4d10-92eb-7c4ae739ed81",
                "TCGA-CDR-SupplementalTableS1.xlsx",
                "TCGA Clinical Data Resource",
            ),
            RemoteFile(
                GDC_DATA + "3586c0da-64d0-4b74-a449-5ff4d9136611",
                "EBPlusPlusAdjustPANCAN_IlluminaHiSeq_RNASeqV2.geneExp.tsv",
                "Batch-corrected gene expression",
            ),
        ),
    ),
    Source(
        "msk_chord",
        "CC BY-NC-ND",
        (
            RemoteFile(
                "https://datahub.assets.cbioportal.org/msk_chord_2024.tar.gz",
                "msk_chord_2024.tar.gz",
                "cBioPortal study msk_chord_2024 (cBioPortal study_download_url)",
            ),
        ),
    ),
    Source(
        "civic",
        "CC0",
        tuple(
            RemoteFile(url, path, f"CIViC release {snap.release} (snapshot {snap.date})")
            for snap in snapshots()["civic"]
            for path, url in snap.files().items()
        ),
    ),
    Source(
        "clinvar",
        "Public domain",
        (
            *(
                RemoteFile(url, path, f"GRCh38 VCF release {snap.release} (snapshot {snap.date})")
                for snap in snapshots()["clinvar"]
                for path, url in snap.files().items()
            ),
            # the md5 and tabix index of each dated release (same archive folder)
            *(
                RemoteFile(
                    url + ext,
                    path + ext,
                    f"GRCh38 VCF release {snap.release} {what} (snapshot {snap.date})",
                )
                for snap in snapshots()["clinvar"]
                if snap.release != "current"
                for path, url in snap.files().items()
                for ext, what in ((".md5", "md5"), (".tbi", "tabix index"))
            ),
            *(
                RemoteFile(
                    f"https://ftp.ncbi.nlm.nih.gov/pub/clinvar/vcf_GRCh38/clinvar.vcf.gz{ext}",
                    f"clinvar.vcf.gz{ext}",
                    "Current weekly GRCh38 VCF",
                )
                for ext in (".tbi", ".md5")
            ),
        ),
    ),
    Source(
        "cancer_hotspots",
        "No data licence stated; used by project decision (cite Chang et al. 2016, 2018)",
        (
            RemoteFile(
                "https://www.cancerhotspots.org/files/hotspots_v2.xls",
                "hotspots_v2.xls",
                "Cancer Hotspots v2 (single-residue and indel hotspots)",
            ),
        ),
    ),
    Source(
        "intogen",
        "CC0",
        (
            RemoteFile(
                "https://www.intogen.org/download?file=IntOGen-Drivers-20240920.zip",
                "IntOGen-Drivers-20240920.zip",
                "IntOGen 2024.09.20 driver compendium",
            ),
        ),
    ),
    Source(
        "alphamissense",
        "CC BY 4.0",
        (
            RemoteFile(
                "https://storage.googleapis.com/dm_alphamissense/AlphaMissense_hg38.tsv.gz",
                "AlphaMissense_hg38.tsv.gz",
                "Precomputed GRCh38 missense scores; same file as Zenodo 10813168 v3 (CC BY 4.0;"
                " the file header's CC BY-NC-SA 4.0 line is outdated)",
            ),
        ),
    ),
    Source(
        "ucsc_chain",
        "UCSC Genome Browser, freely usable",
        (
            RemoteFile(
                "https://hgdownload.soe.ucsc.edu/goldenPath/hg19/liftOver/hg19ToHg38.over.chain.gz",
                "hg19ToHg38.over.chain.gz",
                "UCSC liftOver chain, GRCh37 (hg19) to GRCh38 (hg38)",
            ),
        ),
    ),
    Source(
        "grch38",
        "UCSC Genome Browser, freely usable",
        (
            RemoteFile(
                "https://hgdownload.soe.ucsc.edu/goldenPath/hg38/bigZips/hg38.fa.gz",
                "hg38.fa.gz",
                "GRCh38 (UCSC hg38, Dec. 2013 release) genome FASTA, soft-masked",
            ),
        ),
    ),
    Source(
        "gencode",
        "Open (GENCODE data are freely available, no restrictions)",
        (
            RemoteFile(
                "https://ftp.ebi.ac.uk/pub/databases/gencode/Gencode_human/release_46/"
                "gencode.v46.basic.annotation.gtf.gz",
                "gencode.v46.basic.annotation.gtf.gz",
                "GENCODE v46 basic annotation, GRCh38 primary chromosomes (TSS, exons, UTRs)",
            ),
        ),
    ),
    Source(
        "gnomad",
        "CC0 (gnomAD primary data); cite Chen et al. 2023; no reidentification",
        tuple(
            RemoteFile(
                f"https://storage.googleapis.com{GNOMAD_EXOMES_PATH}"
                f"gnomad.exomes.v4.1.sites.{chrom}.vcf.bgz.tbi",
                f"gnomad.exomes.v4.1.sites.{chrom}.vcf.bgz.tbi",
                "gnomAD v4.1 exomes tabix index (the VCF itself is read by range for chosen"
                " regions only: `veritum data gnomad-extract`)",
            )
            for chrom in GNOMAD_CHROMOSOMES
        ),
    ),
    Source(
        "openfda",
        "CC0 1.0 (openFDA terms: public domain); credit: Data provided by the U.S. Food and Drug"
        " Administration (https://open.fda.gov)",
        (
            RemoteFile(
                OPENFDA_INDEX_URL,
                f"{OPENFDA_LABEL_DIR}/download.json",
                "openFDA download index at fetch time (export dates, part lists, record counts)",
            ),
            *(
                RemoteFile(
                    f"https://download.open.fda.gov/drug/label/"
                    f"drug-label-{k:04d}-of-{OPENFDA_LABEL_PARTS:04d}.json.zip",
                    f"{OPENFDA_LABEL_DIR}/drug-label-{k:04d}-of-{OPENFDA_LABEL_PARTS:04d}.json.zip",
                    f"openFDA drug label export {OPENFDA_LABEL_EXPORT}, part {k} of "
                    f"{OPENFDA_LABEL_PARTS} (SPL labels as JSON)",
                )
                for k in range(1, OPENFDA_LABEL_PARTS + 1)
            ),
        ),
    ),
    Source(
        "civicfact",
        "No new terms: each entry inherits its source article's license (field document.license);"
        " the most restrictive in build v2026.06.09 is CC BY-NC-SA (data_builder/README.md)",
        tuple(
            RemoteFile(
                CIVICFACT_RAW + name,
                f"civicfact-{CIVICFACT_BUILD}/{name}",
                f"CIViC-Fact build v{CIVICFACT_BUILD} ({what}), release tag v{CIVICFACT_BUILD},"
                f" commit {CIVICFACT_COMMIT[:12]}",
            )
            for name, what in (
                ("data.jsonl.gz", "claim/evidence pairs with labels"),
                ("retrieval.jsonl.gz", "CIViC claims with annotated evidence spans"),
            )
        ),
    ),
    Source(
        "horak2022",
        'NIH author manuscript in PMC: "This file is available for text mining. It may also be'
        ' used consistent with the principles of fair use under the copyright law."',
        tuple(
            RemoteFile(
                HORAK_BIN + name,
                name,
                f"Horak et al. 2022 (Genet Med 24:986, PMID 35101336, PMC9081216), {what};"
                " downloaded by hand (PMC answers scripts with a browser check)",
            )
            for name, what in (
                ("NIHMS1781706-supplement-1.xlsx", "supplementary table 1 (all 94 SOP variants)"),
                (
                    "NIHMS1781706-supplement-3.xlsx",
                    "supplementary table 3 (70 missense variants: coordinates, SOP results)",
                ),
            )
        ),
    ),
    Source(
        "pmc_idconv",
        "NCBI PMC ID Converter API (NCBI E-utilities family); identifiers only, freely available"
        " under the NCBI website and data usage policies",
        (
            RemoteFile(
                IDCONV_URL,
                IDCONV_FILE,
                f"PMC IDs of {len(IDCONV_PMIDS)} CIViC PMIDs with unknown open-access status"
                " (evaluation report set), one request",
            ),
        ),
    ),
)

SOURCES_BY_NAME = {s.name: s for s in SOURCES}
