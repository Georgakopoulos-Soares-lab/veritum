# Data deposit

The data and run outputs behind the manuscript are deposited in one Zenodo record ([10.5281/zenodo.24985157](https://doi.org/10.5281/zenodo.24985157)) with two
archives: the data archive (`veritum-deposit-data.tar.gz`) and the runs archive
(`veritum-deposit-runs.tar.gz`). The record is licensed CC BY-NC 4.0; each value also keeps its
source's terms, listed in `LICENSES.md` ([deposit-licenses.md](deposit-licenses.md)), and AlphaGenome-derived values
also carry the AlphaGenome output terms (research use; no commercial use; no use to train models).

Uploaded to the record: the two archives, their manifests unpacked (`MANIFEST-data.tsv`,
`MANIFEST-runs.tsv`), the record README, `LICENSES.md`, `LEAK_CHECK.md`,
`ALPHAGENOME_OUTPUT_NOTICE.txt` and `SHA256SUMS`. The README (`docs/deposit-README.md`),
`LICENSES.md` and the AlphaGenome notice are copied from `docs/` to the top of both archives by the
staging commands below (`DEPOSIT_NOTICES` in `src/veritum/release/deposit.py`).

## The data archive

Staged with `uv run veritum data deposit` (`src/veritum/release/deposit.py`). Layout:

- `evaluation/`: the frozen evaluation set, freeze v4 (`freeze.json` holds the sha256 of every
  frozen file and aggregate counts only; `references.jsonl`, `manifest.tsv`, the pilot and dev
  slices, the time-held-out set, the contamination-probe requests, open-access status, the
  139-variant subset and the exclusion list). Use it as `data/benchmark/s4/`.
- `benchmark/exclusions/`: the frozen exclusion inputs of the evaluation-set build (TCGA patients
  and PCAWG donors used in preliminary development and preliminary testing, excluded variant keys
  and gene-protein changes).
- `processed/` and `raw/`: same paths as under `data/`, so the folder works as `--mirror` and
  `--processed-from` for `veritum data setup`. `processed/` holds the processed tables (cohort,
  copy-number, MSI and RNA tables, which the `veritum data build-*` commands rebuild identically,
  and the AlphaGenome-derived tables, which need a key to rebuild). `raw/` holds the pinned files
  that are no longer served at their URLs (CIViC nightly-2026-11-07, the openFDA label export of
  2026-11-20), the ClinVar 20250106 and CIViC 01-Jan-2025 snapshots the calibration labels are
  built from, the gnomAD extracts and the TCGAbiolinks exports.
- `responses/literature_quotes.jsonl`: the distinct verified sentences the saved reports quote
  (identifier, field, offsets, sentence), not the service responses.
- `responses/mavedb/`: cached MaveDB responses of CC0 and CC BY score sets
  ([mavedb-licenses.md](mavedb-licenses.md)), with the publication abstracts MaveDB embeds
  removed.
- `ALPHAGENOME_OUTPUT_NOTICE.txt` at the top.

Left out: files of preliminary-development tooling that no reported result reads (the
development-case lists and selections), Cancer Hotspots (always downloaded from its source), tables VERITUM rebuilds directly
(GENCODE, hg38 FASTA, AlphaMissense, ClinVar and FDA indexes), raw files still served at their
pinned URLs (downloaded and checked by `veritum data setup`), MaveDB score tables of sets that are
not CC0 or CC BY, the Horak et al. 2022 supplement and per-variant classes (`horak.jsonl`), and the
CIViC-Fact pairs.

## The runs archive

Staged with:

```bash
uv run veritum data deposit-runs --runs /path/to/runs --out runs/deposit-runs --user-path /absolute/path/of/the/run/folder/ --user-name <local user name>
```

then add `FILES.md` and write the manifest (this also copies the current README, `LICENSES.md` and
AlphaGenome notice from `docs/`):

```bash
uv run veritum data deposit-runs-manifest --out runs/deposit-runs
```

It copies the saved run outputs that the manuscript's analyses read (`INCLUDE` in
`src/veritum/release/deposit_runs.py`): every generated report of every configuration (arms 1-12;
test slice, Horak and time-held-out sets), the judges' verdicts and scored files, the summary
traces the robustness check reads, and the analysis outputs. Folder names are the original run
labels ([REPRODUCE.md](REPRODUCE.md)).

Every JSON, JSONL, Markdown and text file is scrubbed on the way; `SCRUB_REPORT.json` counts each
kind of change:

1. Literature: abstracts and full text are removed from the logged literature tool outputs, and
   every literature passage that is not one of the verified sentences the reports quote (or an
   article title) is removed. Strings holding JSON, including JSON cut by the judge's size cap,
   are scrubbed inside. Then an exhaustive leak check (`veritum data leak-check`,
   `src/veritum/release/leak_check.py`) splits every cached abstract and full-text passage into
   sentences and searches both deposit records for every sentence of more than 10 words, except
   the verified quote sentences; any hit is removed and the check is rerun until none remain.
   The pinned CIViC releases are kept byte-identical; the few CIViC evidence statements (CC0) that
   also occur in a cached abstract are listed as an allowed exception in each archive's
   `LEAK_CHECK.md`.
2. Horak et al. 2022 expert classes, points and codes of each Horak case are removed; agreement
   counts stay.
3. CIViC-Fact: only aggregate results; no per-pair rows, rendered claims or model calls.
4. Hand audit: the keys, the sampling seeds, the two filled sheets, their label checksums
   (`audit_labels.sha256`), the lock time and the report are copied byte for byte and never
   scrubbed (`runs/s9-test/audit/`); the blank sheets are not copied.
5. MaveDB: scores of score sets that are not CC0 or CC BY are removed from tool outputs and report
   lines (the set, its URN and license stay).
6. API keys, absolute paths and user names are replaced; agent message logs (raw API exchanges
   with request metadata) are not copied (the reports keep every logged tool call).
7. Records of the authors' spending (`budget` and `spend` blocks) are dropped; reported costs are
   recomputed from logged token counts.

What cannot be rerun from the runs archive alone (also in the record README): the judges themselves (their inputs
included literature text that is removed here, and they are paid models); the Horak correctness
scores and CIViC-Fact analyses (they need the Horak supplement and the CIViC-Fact pairs, which
readers obtain from the original sources); and any LLM step (new samples). Every number in Tables
2-4 and Figures 3-4 is recomputed from the two archives by the commands in
[REPRODUCE.md](REPRODUCE.md), except the Horak column of Table 3, which is read from the saved
scores.

Files with AlphaGenome-derived values (reports with AlphaGenome or AVI lines and the tables built
from them) are under the AlphaGenome Output Terms of Use: research outputs, non-commercial use
only, not for training other models, not for clinical use.
