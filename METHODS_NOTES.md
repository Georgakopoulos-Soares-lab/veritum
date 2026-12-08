# Methods notes

Facts a reader needs to check or reproduce the study that are not in the code itself: what was
fixed before the test runs, what was added or changed later, and where each input came from. The
pre-specified analysis plan is published as a redacted copy ([docs/analysis-plan.md](docs/analysis-plan.md));
every redaction is listed in [docs/redaction-log.md](docs/redaction-log.md). Commands and saved
outputs for each table, figure and number: [docs/REPRODUCE.md](docs/REPRODUCE.md).

Dates and times are US Central (CST, UTC−6) unless marked Z (UTC).

## 1. Pre-specified analysis plan

- Drafted on 2026-11-23, before any pilot or full run; judges updated the same day; final on
  2026-11-27 (12:18), before any system code ran on the sealed test slice. Later dated changes are
  listed in the plan's own "Changes after this draft" section, including the CIViC-Fact claim
  template (written and committed on 2026-11-27, 18:58, before the CIViC-Fact rerun).
- Primary measures: citation support, completeness (recall of the frozen reference records) and
  stability across three runs. Secondary measures: correctness (SOP points rule), resistance catch
  rate, conditional resistance, informativeness guard, verifier accuracy on CIViC-Fact, cost.
- Statistics: paired differences between the full workflow and each other configuration, 95%
  intervals from a paired bootstrap over variants (2,000 resamples, seed 6301); pooled measures
  are ratios of sums over variants (`scoring/stats.py`, `analysis/paired.py`).

## 2. Judges and stop signals

- Primary judge: Gemini `gemini-4-carbon` (temperature 0, default thinking) on every run of every
  judged configuration. Second judge: Claude Opus 5.5 (adaptive thinking, effort medium) on run 1.
  Both use the same frozen prompt (judge v2, sha256 below) and see the cited evidence; tool
  outputs are shown up to 12,000 characters per call (`scoring/resolve.MAX_CHARS`).
- Judge rule: if the two judges' citation support for the full workflow differs by more than 5
  percentage points, or a stop signal that reads the judge differs between them, stop and
  investigate.
- Ten stop signals (`scoring/pilot_check.py`), applied to the pilot and to the pilot re-check of
  the frozen system; all ten passed under both judges before the test runs (judge gap 2.8
  points). Signal 10 is: "Projected cost of the full test run above a ceiling fixed before the run
  ($200 for Claude, $50 for Gemini)."

## 3. Frozen system and evaluation set

Prompt sha256 = sha256 of `json.dumps({system, user, schema[, tools]}, sort_keys=True,
ensure_ascii=False)`, logged with every call and pinned by four tests.

| Prompt | sha256 | Pinned by |
| --- | --- | --- |
| Judge v2 | `7d506dc43d5f4dab98977f44a6374619e411d892cb4283f5a639e01079fe8839` | `tests/test_judge.py::test_prompts_frozen` |
| Summarizer v4 | `2a00b6c40a697ca2d2ae0bc24ac4e30c8393ec76f3dbdebe70f7674fb3ea2db0` | same |
| Revision v4 | `fc327164cb1701b3a9224a49e7312b8fce459b60c7331b3a0a0109d20b38f81e` | same |
| Verifier v4 | `02cf02bddc8dcebcd634d9ee1a9c8f6b0abc6aac8b5aef8f379ec0da84d49033` | same |
| Arm 1 v4 | `14c725eaa0064bdd22e734a7a625cb20f9e0ecdb16258ff5c079160c2b7bbbf6` | same |
| Arm 2 v4 | `607e4ef8482fbefaf1dc8d4c9a029edd92c2150e152c7521accb7056456025bc` | same |
| Arm 6 knowledge | `5970e573f30457648e8232febb6114b280cd7ffab1b753f57be09c678195d1f4` | `tests/test_multi_agent.py` |
| Arm 6 literature | `5e23dc331fe685efd4eb89e3e90042b72f77c0691c62564291e6f243667c0af2` | same |
| Arm 6 predictions | `5733456755ea3860616c33cd3c1296b992983825a35c13abf8cb705c7cbc6e40` | same |
| Arm 6 therapy | `c0360e42f960c8f0f5cb45e8408b4552104660c455f087b306182c91fe539147` | same |
| Arm 6 tumor context | `62334041316c42348603c43331fac1642a42b6a8b54e3ff55f7ebe49f42ce936` | same |
| Arm 6 writer | `4f1cc9b0e32c46ef10fd6f45bbb2912c234ba77988a3500ca09a34ea20140a9b` | same |
| Arm 9 selector | `a0deae86c4f2a8529592d4ca5e11c41800a8437ad546fb60f42d28fdc1a42c32` | `tests/test_selector.py` |
| Arm 11 knowledge | `aa34c1dcb58622ee253534b1f73017210329b43deb6bc8f1c07dcd205ef40c72` | `tests/test_multi_selector.py` |
| Arm 11 literature | `5608abc2b7af41881ccfe7e5f57bbc6eb74163165561df07063ec78626058a8c` | same |
| Arm 11 predictions | `a7bc8f71f698d9fb709e036584a602a0aa1a76356dd369868b28f1865e0e1e36` | same |
| Arm 11 therapy | `8b444b851b1ec4595a5146e5f9394574f72e8cc9f17b52fc93f7dc61f13028c8` | same |
| Arm 11 tumor context | `f5b76868d95372ef5596ad0950c48f7fcadf936b31f3f38475c3f503335eb1a0` | same |

Models: Claude Sonnet 5.5 (summarizer, verifier, revision, arms 1, 2, 6-12; adaptive thinking,
effort medium), Claude Opus 5.5 and Gemini 4 Carbon (judges; Gemini also as summarizer in the
robustness check).

Evaluation set v4 (the deposit's data archive, `evaluation/`):

| File | sha256 |
| --- | --- |
| `freeze.json` | `7510f1dd5bd70e3ccb626920010adcd27b6a6d14c1eda1afdc3a3901f7423100` |
| `references.jsonl` | `bc60b9a0076c5ae1fe3fe3f5a50ebbe01c7ca511c5940e7fde3d9a3cc0434596` |
| `manifest.tsv` | `7c7fa0c804df9a6ac32a94fa0ac28b68a43df53e5b992d208bc5b9d0642d8587` |
| `configs/benchmark.yaml` (seed 20261122) | `8a8cffb836d93d7cde62b7cb3996b55f0dd7a73720dac78cd8cc8a47a78095ed` |
| `excluded_patients.tsv` (as frozen; replaced, see Exclusions below) | `4f24168c99e6168f09a9741e81b263a35752634281acb4d2a50d5f4c93062a02` |

`freeze.json` records the sha256 of every evaluation file (including `horak.jsonl` and the
CIViC-Fact pairs, which are never redistributed) and a `git_commit` of the authors' private
development history; that commit is not in this repository.

Files kept byte-identical although they contain internal comments, because their hashes are
recorded or used: `configs/benchmark.yaml` (its sha256 is in `freeze.json`) and
`configs/fda_labels.yaml`, `configs/drug_names.yaml`, `configs/disease_map.yaml` (their raw bytes
are hashed into the FDA label tool's version string and index file name, so editing a comment
would change every new report's tool version).

Test slice: 310 variants, 281 TCGA and 29 PCAWG, 31 cancer types (`analysis/evidence_beyond_references.py`
reports these from `manifest.tsv`). Pilot (20) and dev (20) slices are excluded from all results.

**Exclusions.** 99 TCGA patients and PCAWG donors used in the preliminary development and
preliminary testing of VERITUM's tools and agent designs are excluded from every slice: 32
preliminary development cases (22 TCGA, 10 PCAWG) and 67 preliminary testing cases (47 TCGA, 20
PCAWG). 157 variants asked about without a tumor in preliminary testing are excluded by variant
key, and 156 gene-protein changes by gene and change. The development slice is drawn from the 32
preliminary development cases only. These are frozen input files in the data deposit
(`benchmark/exclusions/`), read by `benchmarks/selection.py::load_exclusions`:

| File | Rows | sha256 |
| --- | ---: | --- |
| `preliminary_cases.tsv` | 99 | `06e3b3d7c1d4bb2b07e3bd0a8db9ba41bbf83888ab99efbf5285f93234bacf93` |
| `excluded_variants.tsv` | 157 | `1adf046a9035cdd83d8a05ccc1c3982647e3818000da99ae49f3bdce5fbab347` |
| `excluded_gene_changes.tsv` | 156 | `c62d53f0b789020e479d4a27e4bd55623a02da8c46208cb0dbff140027e6a5c3` |

They replace the files the frozen build read, which also listed 58 patients of a clinical panel
cohort that can never enter the TCGA/PCAWG pool; the reasons are now "preliminary development
case" and "preliminary testing case". A rebuild of the evaluation set with these inputs (same
code version otherwise, same data and caches) gives the same report set, pilot, test and
development slices, reference records and every other file as a rebuild with the original inputs;
only the exclusion list and the exclusion counts in `summary.json` change. The deposited files
were replaced accordingly (their old hashes are the ones recorded in `freeze.json`):

| File | Old sha256 (frozen) | New sha256 |
| --- | --- | --- |
| `excluded_patients.tsv` (157 → 99 rows) | `4f24168c99e6168f09a9741e81b263a35752634281acb4d2a50d5f4c93062a02` | `f93b295a203a2953a19d204498b6902096a6925dc3dbbacf5d3c7af36219a0f9` |
| `summary.json` (only its `excluded` block changed) | `b78cb41bac82ffb79b8933460e84e97b974b0285a351d9b13da4549fa0b7e063` | `c84abe26c04e536f6b54bf759069cea0dbb89a05c62172c7e0eed1a9263dee52` |

A fresh rebuild, with either the original or the new exclusion inputs, reproduces `manifest.tsv`
and `references.jsonl` except in 119 cache-dependent fields: 111 MaveDB reference statuses (the
frozen files say `not_available`, "gene listing not cached", where a MaveDB gene listing was
cached only after the freeze, so a rebuild says `not_found`), and 8 literature reference records
whose publication date, open-access status or PMCID were filled in by later cached answers. The
old code on the old inputs shows exactly the same differences, so they come from the caches having
grown since the freeze, not from the exclusion change. The deposit ships the frozen files, and
every reported number comes from them.

## 4. Costs

Reported costs are computed from the token counts logged with every call
(`scoring/measures.py::cost_rows`, `judge_cost_rows`) at the Batch API prices of November 2026
(`configs/llm_prices.yaml`, checked 2026-11-16 for Claude and 2026-11-19 for Gemini). At standard
(non-batch) prices they are about twice as high. They are not read from any spending record.

## 5. Deviations from the plan, and what was added later

- **Hand audit.** The audit sheets and their keys were generated on 2026-11-27 at 23:12 UTC (file
  times of the key files), with seeds 20261128 (100 summary sentences, 25 from each of arms 1, 2,
  3 and 5, run 1) and 20261129 (50 extra literature lines). The labels were locked on
  2026-12-08T00:59:06Z (`locked_at.txt`; `audit_labels.sha256` checks the two filled sheets),
  and the report was produced immediately after. The decision to report auditor-judge agreement
  only for arms 3 and 5 was made after scoring and is recorded in the analysis plan ("Changes
  after this draft", 2026-12-08); all four arms are in the report (`results/audit/`).
  Technical note: the audit sheet shows each sentence with the report lines it cites, for every
  arm (`scoring/audit.py::_cited_lines`). The judges see `scoring/resolve.py::evidence_for`, which
  gives the bundle lines for arms 3 and 5, the logged tool outputs for arm 2 and the resolved
  source records for arm 1. So the audit sheet matched the judges' input only for arms 3 and 5.
- **Multi-agent team (arm 6).** Added after the results of the first five configurations were in,
  with its own addendum to the analysis plan written and committed before any test call
  (2026-11-28, 17:33; first test outputs 18:09). It is one of the six configurations reported in
  the main results, but it was not part of the original plan.
- **Post hoc analyses**, each specified in writing (`docs/posthoc-specs/`; commit times in the
  redaction log) and labeled post hoc wherever reported:
  - summary-model robustness check (Gemini as summarizer, 50 test variants; specification
    committed 2026-11-28 13:14, first outputs 13:44);
  - failure taxonomy of the team's unsupported sentences and the hybrid configurations, arms 7
    and 8 (specification committed 2026-11-29 00:13, first outputs 00:23);
  - collector-line check (300 arm-4 lines judged against their cited tool outputs): the
    specification was committed together with its results;
  - single-agent selector, arms 9 and 10 (specification committed 13:36, addendum freezing the
    test run 14:11:25, first selector call 14:11:37);
  - multi-agent selector, arms 11 and 12 (specification 15:20, addendum 15:55, first outputs
    16:28).
- **CIViC-Fact.** The first run's input was invalid (structured records passed as sentences); each
  claim was rendered into one sentence by a template written before the rerun, and the verifier
  was rerun once on the same 398 pairs.
- **Known behavior of the frozen system** (reported as measured, not fixed): gene-wide CIViC
  items are not collected; gene-level FDA label lines are kept; stop signal 5 counts FDA records
  without label aliases (3,162 vs 3,168); THCA maps to papillary thyroid carcinoma; the verifier
  can pass a reattached count.

## 6. Mutation-based MSI thresholds

When no published MSI call exists, reports use a mutation-based call: MSI-H if TMB ≥ 11 per Mb
and the share of coding indels that are 1-bp indels at a reference homopolymer (≥ 5 bases) is
≥ 0.30 (`tools/selection.yaml`, `tools/msi.py`). The thresholds were chosen on MSK-CHORD
(msk_chord_2024; 21,795 samples, 699 MSI-unstable) by maximizing Youden's J over a fixed grid, on
2026-11-16, before any test-slice run (the test slice was first defined on 2026-11-22): sensitivity
0.960, specificity 0.987. Validated on the 808 TCGA samples with a published MSI call and PASS
MC3 calls: sensitivity 0.877, specificity 0.955. The outputs in `results/msi/` were produced by
the committed fit code applied to the saved feature tables (per cancer type in
`msi_validation_tcga.json`). MSK-CHORD
data are not used in reports and are not distributed; the thresholds were fitted on it. Readers
can refit with `veritum context fit-msi` after downloading MSK-CHORD themselves (README).

## 7. Data provenance

### Rebuilt tables

Every processed table that the tools read and that is built from open-tier downloads was rebuilt
with the commands in this repository from the pinned raw files and compared with the released
table (same columns and types, and identical content row for row):

| Command | Tables | Result |
| --- | --- | --- |
| `veritum data build-cohorts` | `pcawg_mutations` (23,159,591 rows), `pcawg_donors` (2,834), `tcga_mutations` (3,600,963), `tcga_samples` (10,960), `knowledge/pcawg_protein_changes` (111,931) | identical |
| `veritum data build-cn` | `pcawg_cn_segments` (947,936) and its report | identical |
| `veritum data build-t2` | `t2/expression` (51,638), `expression_pairs` (75,196), `splicing` (21,567), `truncating` (247), `to_score` (61,788), `t2_report.json` | identical |
| `Rscript scripts/r/export_tcga_msi.R` (R 4.6.1, TCGAbiolinks 2.40.0, TCGAbiolinksGUI.data 1.32.0) | `raw/tcga_msi/tcga_msi_subtype.tsv`, `raw/tcga_subtypes/pancanatlas_subtypes.tsv` | byte-identical |
| `veritum data build-tcga-msi` | `tcga_msi` (1,134) | identical |
| `veritum data gnomad-extract` (with the released region lists) | 24 per-chromosome extracts and region files (10.6 GB read by HTTP range) | identical |

### Calibration

The calibrations of AlphaMissense and AVI scores, and the 640 cancer genes (IntOGen 2024 genes with
a GENCODE v46 canonical CDS plus genes with a positive calibration label), come from
`veritum calibrate labels` and `veritum calibrate fit` (settings in
`src/veritum/calibration/calibration.yaml`). The labels use the ClinVar 20250106 and CIViC
01-Jan-2025 snapshots (both in the data deposit), gnomAD v4.1 negatives, AlphaMissense and the AVI
gene tables. Rebuilt offline from the deposited inputs (`--no-build-missing`), the label table
(122,609 SNVs) is identical to the stored one, the fit's calibration file is byte-identical
(sha256 `f826b5d70dc4229c9e1f5cf600a19c2ec0e7be4749986f5c05e2737cffad637d`) and the 640-gene list is
identical. Building AVI gene tables that are not in the deposit needs your own AlphaGenome key.

### AVI saturation tables

The per-gene tables of all possible coding SNVs with AlphaMissense and AlphaGenome Atlas (AVI)
scores (`data/processed/avi/saturation/`, read by `selection_level` and the calibration) were
fetched with `veritum context gene-tables <genes file>` (or `veritum calibrate labels
--build-missing`), which needs an AlphaGenome key. They are in the data deposit under the
AlphaGenome output terms.

### Tool caches

Of the 6,483 tool outputs in the test-slice reports, 243 came from cache entries made during
preliminary development. Deterministic lookups (local databases and pinned files) rerun
identically. The MaveDB 2026.3.2 responses are in the data deposit. Earlier literature answers
(LitVar2, PubMed, Europe PMC) cannot be re-fetched as they were; their verified quote sentences
are in the deposit.

### Inputs from preliminary development

The tools, the agent designs, the evaluation exclusions, the MSI thresholds (section 6), the
calibration (above), the SOP points rule and the paired-bootstrap code were first developed during
the preliminary development and preliminary testing of VERITUM. Tables that cannot be rebuilt
from public inputs alone: AVI gene tables not in the deposit (need an AlphaGenome key) and pinned
snapshots no longer served at their URLs (CIViC nightly-2026-11-07, MaveDB 2026.3.2; in the data
deposit).
