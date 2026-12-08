# Reproducing the manuscript

Every table, figure and reported number, with the command that computes it and the saved output it
comes from. None of these commands calls a model. Paths under `runs/` are in the deposit's runs
archive ([10.5281/zenodo.24985157](https://doi.org/10.5281/zenodo.24985157)); the evaluation set is in its data archive (`evaluation/`, used as `data/benchmark/s4/`).

Set up once, after unpacking the data archive into a folder named `data` and copying its
`evaluation/` to `data/benchmark/s4/` (the record README gives the commands):

```bash
export VERITUM_DATA_DIR=/path/to/data VERITUM_RUNS_DIR=/path/to/veritum-runs/runs
```

The folder names under `runs/` are run labels kept from the original runs:

| Run label | What it holds |
| --- | --- |
| `s9-test` | Main comparison on the 310 test variants: arms 1-5, three runs; Gemini verdicts on every run (`scored-gemini`), both judges on run 1 (`scored-r1-both`) |
| `s9-horak`, `s9-heldout`, `s9-probe` | Horak et al. 2022 set, time-held-out set, contamination probe (arms 1, 2, 4) |
| `s9b-civicfact` | Verifier on CIViC-Fact (aggregate results only) |
| `s10` | Main analysis output (`s10.json`, `s10-tables.md`) |
| `s10b`, `s10b-gemini-*` | Summary-model robustness check (Gemini as summarizer; post hoc) |
| `s13-test`, `s13`, `s13-horak` | Multi-agent team (arm 6): three runs, results, Horak set |
| `s13b`, `s13b-test` | Failure taxonomy and hybrid arms 7 and 8 (post hoc) |
| `s13c` | Collector-line check (post hoc) |
| `s14`, `s14-test` | Single-agent selector, arms 9 and 10 (post hoc) |
| `s14b`, `s14b-test` | Multi-agent selector, arms 11 and 12 (post hoc) |

## Commands

| Analysis | Command | Output |
| --- | --- | --- |
| Main comparison (arms 1-5) | `uv run python -m analysis.main_results --runs $VERITUM_RUNS_DIR --out out/s10 --figures figures/data` | `s10/s10.json`, `s10-tables.md`; `figures/data/fig2_completeness.csv`, `fig3_stability.csv`, `fig4_resistance_catch.csv` |
| Multi-agent team (arm 6) | `uv run python -m analysis.team_results --runs $VERITUM_RUNS_DIR --out out/s13 --figures figures/data` | `s13/part-e/s13-results.json`, `s13-tables.md`; `figures/data/s13_citation_support.csv` |
| Failure taxonomy, hybrids, gathered evidence (post hoc) | `uv run python -m analysis.posthoc_team_failures --runs $VERITUM_RUNS_DIR --out out/s13b` | `s13b/s13b-results.json`, `s13b-tables.md` |
| Collector-line check (post hoc) | copy `runs/s13c/` to `out/s13c`, then `uv run python -m analysis.posthoc_line_fidelity report --runs $VERITUM_RUNS_DIR --out out/s13c` | `s13c/s13c-results.json` |
| Single-agent selector (post hoc) | `uv run python -m analysis.posthoc_selector_results --runs $VERITUM_RUNS_DIR --out out/s14` | `s14/part-b/s14-results.json` |
| Multi-agent selector (post hoc) | `uv run python -m analysis.posthoc_team_selector_results --runs $VERITUM_RUNS_DIR --out out/s14b` | `s14b/part-b/s14b-results.json` |
| Summary-model check (post hoc) | `uv run python -m analysis.summary_model_check --runs $VERITUM_RUNS_DIR --out out/s10b` | `s10b/s10b.json` |
| Evidence beyond the references (Section 4.9) | `uv run python -m analysis.evidence_beyond_references --runs $VERITUM_RUNS_DIR --benchmark $VERITUM_DATA_DIR/benchmark/s4 --out out/ebr` | `evidence-beyond-references.json` |
| Figure values (Figures 3 and 4) | `uv run python figures/extract_values.py` | `figures/data/figure_values.csv` |
| Figures 3, 4 and 5 | `uv run bash figures/build_figures.sh` | `figures/output/` |

## Hand audit

The filled sheets, keys, seeds, label checksums and lock time are in the deposit's runs archive
([10.5281/zenodo.24985157](https://doi.org/10.5281/zenodo.24985157); `runs/s9-test/audit/` and `runs/s9-test/audit/filled/`); the report, seeds, label checksums and
lock time are also in `results/audit/`. Recompute the report from the deposit (no model call):

```bash
uv run python -m analysis.audit_helper "$VERITUM_RUNS_DIR/s9-test/audit" --sheets "$VERITUM_RUNS_DIR/s9-test/audit/filled" --out out/audit_report_check.md
```

```bash
diff out/audit_report_check.md "$VERITUM_RUNS_DIR/s9-test/audit/filled/audit_report.md"
```

The diff is empty. Check the sheets against the locked labels with
`shasum -a 256 -c audit_labels.sha256` in `filled/`. (The output must be inside the repository
folder: VERITUM's write guard refuses other paths, such as `/tmp`.)

Arms in the report: arm 1 is the LLM alone, arm 2 the single agent, arm 3 VERITUM without the
verifier and arm 5 the full workflow (25 sentences each). The manuscript's VERITUM agreement
figures are the sums of the arm 3 and arm 5 rows: auditor 50/50 sentences supported, Gemini 48/50,
Opus 49/50.

## Tables, figures and numbers

| Manuscript item | Script | Saved output (key) |
| --- | --- | --- |
| Table 1 (configurations) | descriptive; arm code in `src/veritum/arms/` | README, "Configurations" |
| Table 2, arms 1-5: citation support (Gemini runs 1-3; Opus run 1), code-retrievable recall, CIViC recall, Jaccard, cited in all 3 runs, resistance caught, cost per variant-run | `analysis.main_results` (scored by `veritum score run`) | `s9-test/scored-gemini/scored.json`, `s9-test/scored-r1-both/scored.json`, `s10/s10.json` (`paired`, `per_arm`) |
| Table 2, arm 6 column | `analysis.team_results` | `s13/part-e/s13-results.json` (`view1_all_310`) |
| Collection time, 16.6 s per arm-4 variant-run (mean of 930: 29.8 s in run 1, cold caches; about 10 s in runs 2-3; median 10.0 s) | `scoring/measures.py::cost_rows` | `s9-test/scored-gemini/scored.json` (cost rows, `seconds_per_variant`, arm 4) |
| 4.1 per-source recall; BRAF V600E thyroid; records in the agents' own tool outputs vs in their reports (arm 2: CIViC 99.0%, 1,713 of 1,731, in tool outputs; 21.0% in the report) | `analysis.team_results` | `s13-results.json` (`view1_all_310.presence`, arm 2, source civic); `s13-tables.md` |
| 4.2 citation support; team − single agent; judge agreement 96.4% (arms 1-5) and 90.0% (team) | `analysis.main_results`, `analysis.team_results`, `figures/extract_values.py` | `scored-r1-both/scored.json` (`agreement`); `figure_values.csv` (team, n = 1,833) |
| 4.2 verifier keeps 99.9% of claims; findings and drugs per summary | `analysis.main_results` (`summary_list`) | `s10/s10.json` |
| 4.4 sentences per line, lines cited, resistance lines cited, germline | `analysis.main_results` | `s10/s10.json` (`summary_vs_list`) |
| Table 3 / 4.5 Horak correctness | `veritum score correctness`, `analysis.main_results` (`horak`), `analysis.posthoc_team_failures` (gathered evidence) | `s9-horak/scored/correctness.json`, `s13-horak/scored/`, `s10/s10.json` (`horak.agreement`); needs the Horak et al. 2022 supplement to recompute (not redistributed) |
| 4.6 failure causes, 30-sentence hand check, Table 4 (arms 6, 7, 8, 3, 5 on 139 variants) | `analysis.posthoc_team_failures` | `s13b/s13b-results.json`, `s13b-tables.md`, `s13b-hand-check.md` |
| 4.6 collector-line check (300 lines) | `analysis.posthoc_line_fidelity` | `s13c/s13c-results.json`, `s13c-not-supported.md` |
| 4.6 selectors (arms 9-12) | `analysis.posthoc_selector_results`, `analysis.posthoc_team_selector_results` | `s14/part-b/`, `s14b/part-b/` |
| 4.7 CIViC-Fact | `veritum score civicfact`, `analysis.civicfact_onesided` | `s10/s10.json` (`civicfact`), `s9b-civicfact/results.json` (aggregates); needs the CIViC-Fact pairs to recompute (not redistributed) |
| 4.8 Gemini as summarizer | `analysis.summary_model_check` | `s10b/s10b.json` |
| 4.8 contamination probe, PIK3CA R38C | `veritum bench probe-parse`, `veritum score correctness` | `s9-probe/`, `s9-heldout/` |
| 4.8 tool calls and cost of the agents | `analysis.team_results` | `s13-results.json` (`agents`, `cost`) |
| 4.9 lines, literature lines, PMIDs beyond the CIViC references, AlphaGenome / AVI / MaveDB lines, RNA measurements | `analysis.evidence_beyond_references` | 3,718 lines; 698 literature lines in 92 variants; 696 of them cite one of 435 PMIDs not among that variant's CIViC references; 485 AlphaGenome, 228 AVI, 158 MaveDB lines; 17 RNA-seq measurements |
| Test slice: 281 TCGA, 29 PCAWG, 31 cancer types | `analysis.evidence_beyond_references` | `evaluation/manifest.tsv` |
| Figure 3 A-D | `figures/fig_results.py` | `figures/data/*.csv`, `figure_values.csv` |
| Figure 4 A-B | `figures/fig_results.py` | `figure_values.csv` (from `s13-results.json`, `scored-r1-both`, `s13-test` verdicts, `s10b.json`) |
| Figure 5 | `figures/report_fig.py`, `render_html_fig.js` | `s9-test/arms/arm5/run1/TCGA_TCGA-D5-5538-01_chr12_25245350_C_A.json` |

Rounding: the team's cost per variant-run is 0.0937 USD (reported 0.094); literature calls per
variant 6.45 (reported 6.5).
