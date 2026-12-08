# VERITUM

**Verified Evidence Reports for Interpreting TUMor Variants.**

For each tumor variant, VERITUM lists every piece of available evidence as a cited line (a logged
tool call or a verified quote), written by code, never chosen by an LLM. An LLM then writes a short
summary in which every sentence cites those lines, and a verifier checks each sentence against its
cited lines before the report is released.

**Research use only.** A VERITUM report is an evidence list. It is never a diagnosis or a treatment
recommendation, and a source that is "not covered" is never evidence that a variant is benign.

This repository holds the code, configuration, frozen prompts, tests and analysis scripts behind
the manuscript *VERITUM* (citation and DOI to be added). The data and the saved run outputs are in
a separate data deposit: one record, [10.5281/zenodo.24985157](https://doi.org/10.5281/zenodo.24985157), with a data archive and a runs archive (see
[Data deposit](#data-deposit)).

## Contents

| Path | What it is |
| --- | --- |
| `src/veritum/collector/`, `src/veritum/tools/` | Deterministic evidence collector and its tools (fixed tool order, typed lines) |
| `src/veritum/summary/` | Summarizer, rule checks, verifier and one revision round (frozen prompts v4) |
| `src/veritum/arms/` | The configurations compared in the paper (arms 1-12; table below) |
| `src/veritum/scoring/` | Scorer, judges (Gemini primary, Claude Opus second), stop signals, statistics |
| `src/veritum/benchmarks/` | Evaluation set build and freeze (310 test variants, references v4) |
| `src/veritum/ingest/`, `src/veritum/release/` | Data download, processed-table builders, data setup and deposit staging |
| `src/veritum/viewer/` | Static report viewer (`veritum viewer build`) and the hand-audit tooling |
| `analysis/` | Analysis scripts for every table and figure (no model calls) |
| `figures/` | Builds manuscript Figures 3, 4 and 5 from the analysis tables and a saved report |
| `configs/`, `schemas/` | Configuration, price tables, data pins; report JSON schema |
| `results/msi/` | Fit and validation of the mutation-based MSI thresholds (aggregate counts) |
| `results/audit/` | Hand-audit report, sampling seeds, label checksums and lock time |
| `docs/` | Reference docs, the pre-specified [analysis plan](docs/analysis-plan.md) (redacted copy), the [post hoc specifications](docs/posthoc-specs/) and the [redaction log](docs/redaction-log.md) |
| [`METHODS_NOTES.md`](METHODS_NOTES.md) | Frozen hashes, judge rule, deviations from the plan, data provenance |
| [`docs/REPRODUCE.md`](docs/REPRODUCE.md) | Every table, figure and reported number: command and saved output |

### Configurations (manuscript name → arm ID)

| Manuscript name | Arm | Code |
| --- | --- | --- |
| LLM alone | 1 | `arms/notools.py` |
| Single agent | 2 | `arms/tools_agent.py`, `arms/api_loop.py`, `tools/server.py` |
| VERITUM without verifier | 3 | `arms/system_arms.py` (first summary of arm 5) |
| VERITUM evidence list | 4 | `arms/system_arms.py` → `collector/collect.py` |
| VERITUM full workflow | 5 | `arms/system_arms.py` → `summary/pipeline.py` |
| Multi-agent team | 6 | `arms/multi_agent.py`, `arms/multi_prompts.py` |
| Team + verifier (post hoc) | 7 | `arms/hybrids.py` |
| Collector + team writer (post hoc) | 8 | `arms/hybrids.py` |
| Single-agent selector (post hoc) | 9 (first summary: 10) | `arms/selector.py` |
| Multi-agent selector (post hoc) | 11 (first summary: 12) | `arms/multi_selector.py` |

## Install

Needs Python 3.11 and [uv](https://docs.astral.sh/uv/). VERITUM runs on your own computer with
your own keys; there is no hosted service.

```bash
uv sync --locked
```

```bash
uv run veritum --help
```

Keys go only in a `.env` file in the repository folder (gitignored, never printed or logged):

| Variable | Needed for |
| --- | --- |
| `ANTHROPIC_API_KEY` | Summaries, the verifier, arms 1-2 and 6-12, the Opus judge (paid) |
| `GEMINI_API_KEY` | The Gemini judge and the summary-model robustness check (paid tier) |
| `ALPHAGENOME_API_KEY` | AlphaGenome and AlphaGenome Atlas (AVI) lines (optional; non-commercial use only) |
| `NCBI_API_KEY` | Optional; faster PubMed requests |

Without a key, the lines of that source are reported as "not covered". AlphaGenome can also run
from the released model weights on your own GPU (`--backend local`; optional, not used for the
reported results; the weights are under AlphaGenome's own terms). Paid calls can be capped per
run with `--max-usd` (or `VERITUM_LLM_MAX_USD`): each request reserves its worst-case cost before
it is sent and is refused if the run would pass the limit. There is no limit by default.

## Data

Data, caches and run outputs are never committed (`data/`, `cache/`, `runs/` are gitignored). The
data folder is set in `configs/paths.yaml` (`data_dir: data`; override with `VERITUM_DATA_DIR`).
VERITUM refuses to write outside this repository folder (`src/veritum/guard.py`).

Three ways to get the data (details in [docs/data.md](docs/data.md)):

1. **Download the pinned public files** and build the tables VERITUM can build directly:

   ```bash
   uv run veritum data setup --minimal --dry-run
   ```

   ```bash
   uv run veritum data setup
   ```

   Every file is checked against its pinned sha256 (`configs/data_pins.yaml`); a file that does
   not match is reported and never used. Some URLs serve only the latest release (CIViC nightly,
   openFDA export); the pinned versions are in the deposit's data archive ([10.5281/zenodo.24985157](https://doi.org/10.5281/zenodo.24985157); `--mirror <folder>`).

2. **Build the processed cohort tables** from the open-tier downloads (about 5 GB of inputs), in
   this order:

   ```bash
   uv run veritum data build-cohorts
   ```

   ```bash
   uv run veritum data build-cn
   ```

   ```bash
   uv run veritum data build-t2
   ```

   ```bash
   Rscript scripts/r/export_tcga_msi.R
   ```

   ```bash
   uv run veritum data build-tcga-msi
   ```

   ```bash
   uv run veritum data gnomad-extract
   ```

   Each builder was checked against the released tables: the rebuilt tables are identical in
   content (METHODS_NOTES.md, "Rebuilt tables").

3. **Copy the processed tables from the deposit's data archive** ([10.5281/zenodo.24985157](https://doi.org/10.5281/zenodo.24985157); `veritum data setup
   --processed-from <unpacked data archive>`). The AlphaGenome-derived tables need your own AlphaGenome key to rebuild.

**Calibration.** `veritum calibrate labels` builds the label table from the ClinVar 20250106 and
CIViC 01-Jan-2025 snapshots (both in the deposit's data archive, [10.5281/zenodo.24985157](https://doi.org/10.5281/zenodo.24985157)), gnomAD negatives, AlphaMissense and the AVI
gene tables; `veritum calibrate fit` fits the calibrations and also fixes the 640 cancer genes.
With the deposited AVI tables, `veritum calibrate labels --no-build-missing` reproduces the label
table and `fit` the calibration exactly; computing AVI scores that are not in the deposit
(`veritum context gene-tables`, or `labels --build-missing`) needs your own AlphaGenome key.

**Evaluation set.** `veritum bench build` reads the frozen exclusion inputs in
`data/benchmark/exclusions/` (TCGA patients and PCAWG donors used in VERITUM's preliminary
development and preliminary testing, and excluded variants; the deposit's data archive, [10.5281/zenodo.24985157](https://doi.org/10.5281/zenodo.24985157)).

Never used and never to be added: controlled-access data (TCGA WGS, protected MAFs, PCAWG
TCGA-donor calls, POG570, any dbGaP data), COSMIC, OncoKB, GENIE and Hartwig.

**MSK-CHORD.** The mutation-based MSI thresholds (`src/veritum/tools/selection.yaml`, `msi`) were
fitted on MSK-CHORD. MSK-CHORD data are not used in reports and are not distributed here. To refit
the thresholds (`veritum context fit-msi`), download the study `msk_chord_2024` from cBioPortal
yourself, under its CC BY-NC-ND 4.0 license, place `msk_chord_2024.tar.gz` in
`data/raw/msk_chord/` and run `veritum data build-cohorts --msk`. Cite: Jee J, et al. Automated
real-world data integration improves cancer outcome prediction. *Nature* 636, 728–736 (2024),
doi:10.1038/s41586-024-08167-5. The fit and validation outputs are in `results/msi/`.

## Quick start

The collector makes no LLM call:

```bash
uv run veritum collect --variant chr12:25245350:C:T --gene KRAS --protein-change G12D --cancer-type COADREAD --out runs/kras.json
```

```bash
uv run veritum summarize --report runs/kras.json --out runs/kras.released.json
```

```bash
uv run veritum viewer build runs/kras.released.json runs/viewer
```

The second command is paid (Claude). The viewer writes a static site with no external requests;
open `runs/viewer/index.html`. Three example reports are in `examples/`; the report format is
described in [docs/report-schema.md](docs/report-schema.md) (JSON schema:
`schemas/variant_report.schema.json`).

Docker (code only; mount the data, cache and run folders):

```bash
docker build -t veritum .
```

## Reproducing the manuscript

Every table, figure and number in the manuscript maps to a script and a saved output in
[docs/REPRODUCE.md](docs/REPRODUCE.md). In short, with the deposit ([10.5281/zenodo.24985157](https://doi.org/10.5281/zenodo.24985157)) unpacked (the data archive
as the data folder, the runs archive's `runs/` as the runs folder):

```bash
export VERITUM_DATA_DIR=/path/to/data VERITUM_RUNS_DIR=/path/to/veritum-runs/runs
```

```bash
uv run python -m analysis.main_results --runs "$VERITUM_RUNS_DIR" --out out/main --figures figures/data
```

```bash
uv run bash figures/build_figures.sh
```

The analysis scripts make no model calls. Rerunning the LLM steps themselves needs your own keys
and gives new samples (the reported runs are the saved ones).

### Figures

`bash figures/build_figures.sh` (from the repository root, inside `uv run` so that matplotlib and
Pillow are available) builds Figures 3 and 4 (matplotlib) and Figure 5 (the example report,
rendered with Playwright) into `figures/output/` (gitignored).

- Figure 5 needs Node 18+ with npm. The script runs `npm install` in `figures/` (pinned versions
  in `figures/package.json` and `package-lock.json`) and `npx playwright install chromium` (a
  one-time browser download of about 150 MB).
- Inputs: `figures/data/` (the tables written by `analysis/main_results.py` and
  `analysis/team_results.py`, and `figure_values.csv`, which `figures/extract_values.py` builds
  from the saved run outputs). Figure 5 needs the saved report
  `runs/s9-test/arms/arm5/run1/TCGA_TCGA-D5-5538-01_chr12_25245350_C_A.json` from the deposit's runs
  archive ([10.5281/zenodo.24985157](https://doi.org/10.5281/zenodo.24985157); set `VERITUM_RUNS_DIR`); without it Figure 5 is skipped.
- Figures 1, 2 and S1 are diagrams and are not built from data.

## Data deposit

One Zenodo record (DOI: [10.5281/zenodo.24985157](https://doi.org/10.5281/zenodo.24985157)) with two archives, each with the record's README, `LICENSES.md`,
`FILES.md` and `MANIFEST.tsv` at its top level:

- **The data archive** (`veritum-deposit-data.tar.gz`): the frozen evaluation set (`freeze.json`, references v4,
  slices) and its exclusion inputs, the processed tables (including the AVI gene tables and the
  calibration), pinned raw files that are no longer at their URLs, the calibration-label
  snapshots, quoted sentences and cached MaveDB responses of CC0 and CC BY score sets, with a
  sha256 manifest.
- **The runs archive** (`veritum-deposit-runs.tar.gz`): every generated report of every configuration,
  the judges' verdicts, scored files and analysis outputs, scrubbed for release (no abstracts or
  literature passages beyond the verified sentences, no Horak expert classes, no CIViC-Fact pairs,
  no MaveDB scores of non-CC0/CC BY sets, no keys or local paths), and the hand audit (filled
  sheets, keys and report, copied unchanged).

The record README says how to unpack the archives and what cannot be rerun from them.

The record is licensed CC BY-NC 4.0, with each source's terms listed in its `LICENSES.md`
([docs/deposit-licenses.md](docs/deposit-licenses.md)); AlphaGenome-derived values also carry the
AlphaGenome output terms. See [docs/deposit.md](docs/deposit.md). Never in the repository or the
deposit: COSMIC, OncoKB,
GENIE, Hartwig, POG570, TCGA controlled-access data, CIViC-Fact pairs or rendered claims, the Horak
et al. 2022 supplement or its per-variant classes, the blank hand-audit sheets, `.env` and API
keys. The filled hand-audit sheets and their keys are only in the deposit (the runs archive, [10.5281/zenodo.24985157](https://doi.org/10.5281/zenodo.24985157); the literature sheet
quotes third-party text); the audit report is in `results/audit/`.

## Attribution

Every viewer page footer carries the same attributions.

- **TCGA** (tumor context, measured RNA, the evaluation set): The results shown here are in whole or
  part based upon data generated by the TCGA Research Network: https://www.cancer.gov/tcga.
  TCGA-CDR: Liu J, et al. *Cell* 173, 400–416 (2018), doi:10.1016/j.cell.2018.02.052. MSI and
  subtype tables were exported with TCGAbiolinks 2.40.0: Colaprico A, et al. *Nucleic Acids Res*
  44, e71 (2016), doi:10.1093/nar/gkv1507 (cite the PanCanAtlas and marker papers for the
  subtypes).
- **PCAWG** (tumor context, measured RNA): ICGC/TCGA Pan-Cancer Analysis of Whole Genomes
  Consortium. *Nature* 578, 82–93 (2020), doi:10.1038/s41586-020-1969-6.
- **GTEx** (normal-tissue expression, from the summary file shipped with the PCAWG RNA data): GTEx
  Consortium. *Nat Genet* 45, 580–585 (2013), doi:10.1038/ng.2653.
- **Cancer Hotspots** (hotspot counts are shown; the file is never redistributed and is always
  downloaded from cancerhotspots.org): Chang MT, et al. *Nat Biotechnol* 34, 155–163 (2016),
  doi:10.1038/nbt.3391; Chang MT, et al. *Cancer Discov* 8, 174–183 (2018),
  doi:10.1158/2159-8290.CD-17-0321.
- **gnomAD** (population lines; AF fields only): Chen S, et al. *Nature* 625, 92–100 (2024),
  doi:10.1038/s41586-023-06045-0.
- **MaveDB** (measured lines): every score set carries its own license
  ([docs/mavedb-licenses.md](docs/mavedb-licenses.md)); cite the score set and its publication.
- **Literature lines**: each quotes one verified sentence from an open-access article, attributed by
  its PMID or PMCID; the text belongs to the article's authors and publisher. VERITUM never exports
  article text in bulk.
- **AlphaMissense** (predicted lines): Cheng J, Novati G, Pan J, et al. *Science* 381, eadg7492
  (2023), doi:10.1126/science.adg7492; predictions licensed under CC BY 4.0. Reports show the
  scores as published; the likelihood ratios and strengths are VERITUM's own calibration.
- **AlphaGenome** (predicted lines, with your own key): Avsec et al., *Nature* 2026
  (doi:10.1038/s41586-025-10014-0); Cheng et al., medRxiv 2026 (doi:10.64898/2026.09.16.26363192).
- **openFDA** (FDA label lines): Data provided by the U.S. Food and Drug Administration
  (https://open.fda.gov).
- **CIViC, ClinVar, IntOGen 2024, GENCODE v46, UCSC liftOver chain**: CC0 or public domain;
  reports name each record. All sources and their terms: [docs/data-sources.md](docs/data-sources.md).
- **Adapted code:** `src/veritum/tools/avi.py` adapts code from Google DeepMind's science-skills
  (Apache-2.0); see `NOTICE`.

### AlphaGenome terms

The AlphaGenome API is offered for **non-commercial use only**, under the AlphaGenome Terms of
Service (https://deepmind.google.com/science/alphagenome/terms). Its outputs may **not be used
commercially or to train other machine-learning models**, and they are research outputs for
theoretical modeling only, not for clinical use (AlphaGenome Output Terms of Use,
https://deepmind.google.com/science/alphagenome/output-terms;
[docs/ALPHAGENOME_OUTPUT_NOTICE.txt](docs/ALPHAGENOME_OUTPUT_NOTICE.txt)). Each user calls the API
with their own key and is bound by these terms. No AlphaGenome output ships with this code
(`examples/` and the test fixtures have none); AlphaGenome-bearing files are only in the data
deposit ([10.5281/zenodo.24985157](https://doi.org/10.5281/zenodo.24985157)), with the notice.

## Tests

```bash
uv run pytest -m "not live"
```

Four tests pin the sha256 of every frozen prompt (`tests/test_judge.py::test_prompts_frozen`,
`tests/test_multi_agent.py`, `tests/test_selector.py`, `tests/test_multi_selector.py`). Tests that
would call a paid API are marked `live` and are skipped by default.

## License

Code: Apache License 2.0 ([LICENSE](LICENSE), [NOTICE](NOTICE)). Data and run outputs keep the
terms of their sources ([docs/data-sources.md](docs/data-sources.md); the deposit's `LICENSES.md`, [10.5281/zenodo.24985157](https://doi.org/10.5281/zenodo.24985157)).
