# Data

VERITUM reads its data from one folder, `data/` in the repository by default (`configs/paths.yaml`,
`data_dir: data`; override with `VERITUM_DATA_DIR`; the folder must be named `data`). The folder is
gitignored. `data/manifest.yaml` records every file with its URL, size, sha256, download time and
license; tools put the sha256 of what they read into their version strings, so a report names the
exact data it was built from. VERITUM never writes outside the repository folder
(`src/veritum/guard.py`), so a data folder set elsewhere is only read.

Sources, versions and terms: [data-sources.md](data-sources.md). Only open data are used; never
controlled-access data, COSMIC, OncoKB, GENIE or Hartwig.

## Layout

| Folder | What it holds | How it is made |
| --- | --- | --- |
| `raw/<source>/` | Downloaded files, as published | `veritum data setup` (pinned versions, sha256 checked) or `veritum data fetch <source>` |
| `processed/gencode/`, `processed/reference/`, `processed/knowledge/` | GENCODE v46 tables, hg38 FASTA, AlphaMissense and ClinVar indexes | `veritum data setup` |
| `processed/openfda/` | FDA label index | `veritum data setup` / `veritum therapy fda-index` |
| `processed/pcawg_*.parquet`, `processed/tcga_*.parquet`, `processed/knowledge/pcawg_protein_changes.parquet` | PCAWG and TCGA open-tier mutation, donor and sample tables, lifted to GRCh38 | `veritum data build-cohorts` |
| `processed/pcawg_cn_segments.parquet` | PCAWG consensus copy-number segments, lifted to GRCh38 | `veritum data build-cn` |
| `processed/t2/` | Same-donor RNA tables of the PCAWG donors with open WGS and RNA-seq | `veritum data build-t2` |
| `processed/tcga_msi.parquet` | Published TCGA MSI calls | `Rscript scripts/r/export_tcga_msi.R`, then `veritum data build-tcga-msi` |
| `raw/gnomad/extracts/` | gnomAD v4.1 exome allele frequencies (AF fields only) for the cancer genes' canonical CDS | `veritum data gnomad-extract` |
| `processed/avi/`, `processed/alphagenome/`, `processed/calibration/`, `processed/context/` | AlphaGenome Atlas (AVI) gene tables, AlphaGenome predictions, score calibrations, tumor-context tables | need an AlphaGenome key (`veritum avi`, `veritum calibrate`, `veritum context`), or copy from the deposit's data archive ([10.5281/zenodo.24985157](https://doi.org/10.5281/zenodo.24985157)) |
| `benchmark/s4/` | The frozen evaluation set | the deposit's data archive ([10.5281/zenodo.24985157](https://doi.org/10.5281/zenodo.24985157); `evaluation/`); `veritum bench build` and `freeze` with the Horak supplement and CIViC-Fact |

## The processed cohort tables

All built from pinned open-tier files (`configs/data_pins.yaml`); every builder reproduces the
released table identically (METHODS_NOTES.md, section 7).

- **Cohorts** (`build-cohorts`): the PCAWG consensus SNV/indel MAF (open tier, ICGC donors) with
  the PCAWG clinical, histology, release, purity and RNA-seq metadata tables; the TCGA MC3 public
  MAF with TCGA-CDR and the EB++ expression header. GRCh37 calls are lifted to GRCh38 with the
  UCSC hg19ToHg38 chain; the reference allele is checked against AlphaMissense where it covers
  the position. Then the PCAWG missense SNVs get their AlphaMissense protein change.
- **Copy number** (`build-cn`): the PCAWG consensus copy-number segments of the open-WGS donors,
  lifted to GRCh38 piece by piece where a segment spans a chain break.
- **RNA** (`build-t2`): for the 388 PCAWG donors with open WGS and RNA-seq: every call within 20 bp
  of a GENCODE v46 basic exon boundary (splicing); expression-outlier gene-donor pairs (|z| ≥ 3)
  matched to the same number of non-outlier pairs (same donor, |z| < 1, same FPKM-UQ decile,
  seed 42), with the gene's consensus copy number and the noncoding calls within 100 kb of its TSS
  (expression); truncating calls in genes with an allele-specific expression result (truncating).
  The RNA tool (`tools/rna.py`) reads these tables.
- **TCGA MSI** (`build-tcga-msi`): the MSI calls of the TCGA marker papers (COAD/READ, ESCA,
  STAD, UCEC), exported from TCGAbiolinks 2.40.0 by `scripts/r/export_tcga_msi.R`; MSI-L counts as
  MSS; a patient in two tables takes the call of its own cancer type's table.
- **gnomAD** (`gnomad-extract`): the pinned v4.1 exome VCFs are read by HTTP range (via their
  `.tbi` index) for the canonical CDS of the cancer genes, keeping SNVs with AC > 0 and
  AF_grpmax ≥ 0.0001 and the AF fields only. `--regions <folder>` reads the released region lists
  to reproduce the released extracts exactly.

MSK-CHORD is not part of the data folder. It is only needed to refit the MSI thresholds (README).

## Keys and missing data

A source whose file is missing, or that needs a key you do not have, is reported as "not covered"
in the report, never as benign. AlphaGenome and AVI lines need `ALPHAGENOME_API_KEY`.
