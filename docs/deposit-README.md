# VERITUM data deposit

The data and saved run outputs behind the manuscript *VERITUM: An agentic workflow for complete,
reproducible, and citation-verified evidence reports on tumor variants* (Nayak and
Georgakopoulos-Soares). One Zenodo record: [10.5281/zenodo.24985157](https://doi.org/10.5281/zenodo.24985157). Code, frozen prompts and analysis scripts:
https://github.com/Georgakopoulos-Soares-lab/veritum.

**Research use only:** never a diagnosis or a treatment recommendation.

## Files in this record

| File | What it holds |
| --- | --- |
| `veritum-deposit-data.tar.gz` | **The data archive** (details below) |
| `veritum-deposit-runs.tar.gz` | **The runs archive** (details below) |
| `MANIFEST-data.tsv`, `MANIFEST-runs.tsv` | Each archive's `MANIFEST.tsv` (path, bytes and sha256 of every file), uploaded unpacked |
| `README.md` | This file; also at the top of each archive |
| `LICENSES.md` | The record license and each source's terms; also in each archive |
| `LEAK_CHECK.md` | The exhaustive literature leak check of both archives; also in each archive |
| `ALPHAGENOME_OUTPUT_NOTICE.txt` | The AlphaGenome Output Terms of Use notice; also in each archive |
| `SHA256SUMS` | sha256 of every other file uploaded to this record |

### The data archive

`veritum-deposit-data.tar.gz` contains:

- `evaluation/`: the frozen evaluation set, freeze v4. It holds:
  - `freeze.json`, with the sha256 of every frozen file and aggregate counts only;
  - the reference records;
  - the 310-variant test slice of TCGA and PCAWG open-tier variants, and the pilot and dev slices;
  - the time-held-out set and the contamination-probe requests;
  - open-access status, the 139-variant subset and the exclusion list.
- `benchmark/exclusions/`: the frozen exclusion inputs of the evaluation-set build.
- `processed/`: the processed tables.
  - Cohort, copy-number, MSI and RNA tables, which the repository's `veritum data build-*`
    commands rebuild identically.
  - The AlphaGenome-derived tables: AlphaGenome Atlas AVI gene tables, AlphaGenome predictions
    and score calibrations.
- `raw/`:
  - pinned raw files that are no longer served at their URLs (CIViC nightly-2026-11-07, the
    openFDA label export of 2026-11-20);
  - the ClinVar 20250106 and CIViC 01-Jan-2025 snapshots the calibration labels are built from;
  - gnomAD v4.1 allele-frequency extracts;
  - TCGAbiolinks MSI and subtype exports.
- `responses/literature_quotes.jsonl`: the verified literature sentences the saved reports quote.
- `responses/mavedb/`: cached MaveDB responses of CC0 and CC BY score sets.
- `alphagenome_originals/`: the AlphaGenome-bearing original versions of two example reports and
  of the planted test fixtures. The repository copies have synthetic values.
- `FILES.md`: one row per file or large folder, with license and source.
- `MANIFEST.tsv`.

### The runs archive

`veritum-deposit-runs.tar.gz` contains:

- `runs/`: the saved outputs of every run reported in the manuscript, under their original run
  labels. It holds:
  - every generated report of every configuration: arms 1-12 on the 310-variant test slice (three
    runs), the Horak et al. 2022 set, the time-held-out set and the contamination probe;
  - the LLM judges' verdicts and scored files;
  - the summary traces the robustness check reads;
  - the analysis outputs;
  - the hand audit (`runs/s9-test/audit/`): the sentence and literature keys and the sampling
    seeds. Its `filled/` folder holds the two filled sheets, their label checksums
    (`audit_labels.sha256`), the lock time and the report. All of these are copied unchanged.
- `SCRUB_REPORT.json`: what the release scrub removed or replaced, with counts.
  - Abstracts, full text and literature passages beyond the verified sentences were removed.
  - API keys, local paths and user names were replaced.
  - Agent message logs and spending records were not copied.
- `FILES.md`: one row per run folder.
- `MANIFEST.tsv`.

## How to use

Unpack the data archive into a folder named `data`; VERITUM checks the folder name. Then copy
`evaluation/` to `data/benchmark/s4/`, where the code reads the evaluation set. The runs archive's
`runs/` folder is the runs folder.

```bash
mkdir data && tar -xzf veritum-deposit-data.tar.gz -C data
```

```bash
mkdir -p data/benchmark && cp -R data/evaluation data/benchmark/s4
```

```bash
mkdir veritum-runs && tar -xzf veritum-deposit-runs.tar.gz -C veritum-runs
```

```bash
export VERITUM_DATA_DIR="$PWD/data" VERITUM_RUNS_DIR="$PWD/veritum-runs/runs"
```

Then follow `docs/REPRODUCE.md` in the code repository. Its commands recompute every number of
Tables 2 and 4 and Figures 3 and 4, and the numbers of Sections 4.1-4.9 that come from the reports
and verdicts. No model is called. To check the files, compare them with `MANIFEST.tsv` in each
unpacked folder, or run `shasum -a 256 -c SHA256SUMS` on the uploaded files.

What cannot be rerun from this record:

- **The judges.** Their verdicts are included. Their inputs included literature text (abstracts
  and passages) that is removed here, and the judges are paid models, so a rerun would see less
  evidence than the original judges did.
- **The Horak correctness scores (Table 3).** The saved agreement counts are included. With the
  published supplement (PMC9081216), `veritum bench build` and `veritum score correctness`
  recompute them.
- **The CIViC-Fact analysis (Section 4.7).** Only aggregate results are included.
- **Any LLM step** (summaries, verifier, agents): a rerun gives new samples.

## Not redistributed

- **Horak et al. 2022:** the expert classes and points (the gold data). Only agreement counts are
  included; obtain the supplement from PMC9081216.
- **CIViC-Fact:** the pairs and rendered claims. Only aggregate results are included; obtain them
  from the CIViC-Fact release.
- **MSK-CHORD data.** They are not used in any report, but the MSI thresholds were fitted on them;
  the repository README explains how to obtain them from cBioPortal.
- **Literature text:** full abstracts and full text of articles. Only the single verified
  sentences the reports quote are included.
- **MaveDB:** scores of score sets that are not CC0 or CC BY.
- **Never used:** COSMIC, OncoKB, GENIE, Hartwig, POG570 and any controlled-access data.
- **API keys.**

## License

The record license is **CC BY-NC 4.0** (https://creativecommons.org/licenses/by-nc/4.0/).

- Each value also keeps its source's terms (`LICENSES.md`). Where a source's terms are stricter,
  they apply to those values.
- AlphaGenome-derived values also carry the AlphaGenome Output Terms of Use: research use only; no
  commercial use; no use to train other machine-learning models; not for clinical use
  (`ALPHAGENOME_OUTPUT_NOTICE.txt`).

## How to cite

Cite the VERITUM manuscript (citation to be added) and this record:

Nayak A, Georgakopoulos-Soares I. VERITUM data deposit: data and run outputs. Zenodo. [10.5281/zenodo.24985157](https://doi.org/10.5281/zenodo.24985157)

Code: https://github.com/Georgakopoulos-Soares-lab/veritum
