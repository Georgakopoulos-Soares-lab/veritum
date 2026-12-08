# Example reports (schema v1, version 1.2.0)

Three hand-made reports built by `scripts/build_examples.py` from real tool outputs in
`cache/tools.sqlite`. No LLM was used: the summary sentences are written by the script, and the
reports have no verdicts and an empty `models` list. The builder refuses any cache miss, never
writes the cache and refuses network connections. The tool call IDs and timestamps change on
every rebuild.

| File | Variant | Tumor | What it shows |
| --- | --- | --- | --- |
| `example_1_kras_g12d_colorectal.json` | KRAS G12D, chr12:25245350 C>T | COADREAD | Known lines (Cancer Hotspots, ClinVar oncogenic), a CIViC level B resistance line (cetuximab), a calibrated AlphaMissense line; one summary sentence citing the resistance line |
| `example_2_notch2_c403y_vus.json` | NOTCH2 C403Y, chr1:119968133 C>T | HCC (PCAWG DO45227) | A missense VUS: only a prediction (calibrated AlphaMissense); Cancer Hotspots, ClinVar and CIViC listed as not covered |
| `example_3_ccdc50_pcawg_splice.json` | CCDC50 splice site, chr3:191380826 A>T | PAAD (PCAWG DO33552) | A PCAWG noncoding variant: the donor's measured CCDC50 expression (a low outlier, one gene copy) |

Example 3's measured-RNA line cites `t2_expression_pair_example`, an **example-only** call that
reads one row of the T2 table `data/processed/t2/expression_pairs.parquet` (built by
`veritum data build-t2`). The examples predate VERITUM's own tool for measured RNA
(`measured_rna`), which reads the same table.

Rebuild (data folder and cache needed): `uv run python scripts/build_examples.py`.
Validate: `uv run veritum schema validate examples/*.json`.

No example carries AlphaGenome outputs (decided 2026-11-29 under the AlphaGenome output terms):
AlphaGenome and AVI lines are left out of examples 2 and 3, and the builder makes no AlphaGenome
call. Their original versions (with the AVI line, and the AlphaGenome splicing and expression
lines) go only into
the data deposit, with the AlphaGenome output notice and its non-commercial terms
(docs/deposit.md). A report you build with your own AlphaGenome key has those lines.
