# Evidence collector

Code: `src/veritum/collector/`. The collector gathers every piece of evidence for one variant by
calling the same tools in the same order, then writes each result as a typed, cited evidence
line. **No LLM is called**: the report's `summary` and `verdicts` stay empty (the summarizer
fills them; docs/summary.md) and `models` is `[]`.

```
uv run veritum collect --variant chr12:25245350:C:T --gene KRAS --protein-change G12D \
    --cancer-type COADREAD [--sample TCGA-...|DO...] [--as-of YYYY-MM-DD] --out report.json
uv run veritum collect --batch variants.tsv --out-dir reports/ [--parallel 4]
```

Variants are GRCh38 with MAF-style alleles (`-` for an empty allele, as in the lifted tables);
the report's `variant` is written VCF-style (an indel gets its reference anchor base). The batch
TSV has columns `chrom pos ref alt cancer_type` and optional `id gene protein_change sample_id
as_of`; batch mode writes one report per row plus `batch_summary.json` (time per variant,
median and max, and the tools that computed instead of hitting the cache). Settings:
`configs/collector.yaml` (literature N, passages per paper, the AlphaGenome splice window,
per-tool time limits, batch parallelism).

**Collection time.** In development runs with warm caches the median was about 8 s per variant
(8.1 s in the first stability check below). On the test slice (310 variants, three runs of
arm 4) the mean collection time was 16.6 s per variant-run over the three runs: 29.8 s in run 1
with cold caches and about 10 s in runs 2 and 3 (median 10.0 s), from the cost rows
(`seconds_per_variant`) of `runs/s9-test/scored-gemini/scored.json`.

## Sections and tools (fixed order)

| Group | Tools | Lines |
| --- | --- | --- |
| known | `hotspot_lookup`, `clinvar_lookup`, `civic_lookup`, `intogen_driver` | Hotspot residue; one line per ClinVar oncogenicity or somatic clinical impact assertion; one per CIViC item that is not Predictive (therapy items go to the therapy section); IntOGen gene-level record |
| germline | ClinVar germline assertions; CIViC Predisposing / germline-origin items | ClinVar germline P/LP only if the gene is one of the 640 cancer genes **and** a condition passes the cancer-condition rule (`collector/conditions.py`) |
| predicted | `alphamissense_score` + `score_calibration`; `avi_score` (SNVs) + `score_calibration`; `alphagenome_score` (noncoding variants, or within 20 bp of an exon boundary; tissue from `tools/tissues.yaml`) | One line per score; a calibrated line cites the calibration call |
| measured | `mavedb_lookup` (pinned release); `measured_rna` (PCAWG donors with open RNA) | One line per MaveDB score; one per RNA measurement (expression, ASE, splicing) of the same donor |
| population | `gnomad_lookup` | Allele frequencies with the tool's reference thresholds, stated as data |
| tumor_context | `tumour_context`, `selection_level` (with a sample) | Sample features; selection level, kept apart from impact |
| literature | `litvar_lookup` (newest N = 10 PMIDs; the SNV's cDNA change is passed for the merged-concept filter), `extract_passages` (2 passages per paper), `verify_citation` | Only verified quotes; the line cites the verification call and carries the quote |
| therapy | `therapy_section`: `civic_lookup` (Predictive items), `fda_label_lookup` | One line per CIViC Predictive item and per FDA label indication or limitation that covers the variant, each with `therapies`; renumbered, the calls they cite added from the run log (see "Therapy section") |

Each group is a report section of the same name (schema 1.1.0; in 1.0.0 the gnomAD line was a
`known` line). The report's `query` block keeps the input as given.

## Rules

- **Directions**: `supports_oncogenic` / `against_oncogenic` only from a
  curated source (Cancer Hotspots; ClinVar oncogenicity Oncogenic / Likely oncogenic vs Benign /
  Likely benign; CIViC Oncogenic items, Supports vs Does Not Support) or a calibrated prediction
  with strength above `none` (AlphaMissense, AVI). Everything else is `not_assessed`. Every
  prediction is a line whatever its direction. Germline lines are never `supports_oncogenic`.
- **Wording**: predicted lines start "Predicted by <model> (<version>)" and say whether they are
  calibrated for oncogenicity; measured lines start "Measured". Texts are written by code
  (`collector/templates.py`), never put a driver/passenger label on a variant and are cut to 600
  characters.
- **Not covered**: a tool that finds nothing, does not cover the variant, is refused
  (time-freeze), fails, runs over its time limit, or does not apply (e.g. no sample given, AVI
  for an indel) produces a `NotCovered` entry and no line. Every entry cites a logged call: the
  tool's own, or a `collector_note` call that says which tool and why. A not-covered entry never
  carries a direction and is never read as benign.
- **Line IDs**: lines are sorted by group (order above), then source record ID (then source and
  text) and numbered `L01`, `L02`, ... (three digits past 99 lines), so two runs give the same
  IDs.
- **Cancer-type match**: `configs/cancer_type_names.yaml` (keyword match of CIViC diseases and
  ClinVar conditions against the report's cancer type; `any` for pan-cancer names and Cancer
  Hotspots; `not_applicable` for predictions, frequencies and literature).
- **Conflicts**: `configs/conflicts.yaml` (oncogenicity opposed; a calibrated prediction of at
  least moderate strength vs a MaveDB score in a normal-function class; sensitivity vs
  resistance for the same therapy in the same cancer type, therapies read from each therapy
  line's `therapies` field, schema 1.1.0).
- **Write guard**: every collector run is inside `veritum.guard` (no writes outside the repo);
  a tool that tries is refused and recorded as not covered (`tests/test_collector.py`).

## `measured_rna`

`src/veritum/tools/rna.py`: for a PCAWG donor in the T2 tables (388 donors with open WGS and
RNA), the donor's expression z-score at genes whose TSS is within 100 kb of the variant, the
allele-specific expression result of a truncating call, and the splicing outcome of a variant
within 20 bp of an exon boundary (the donor's PSI deviation vs the 95th percentile of its
histology). Logged and cached like every tool (`releases.yaml`: static,
sources pcawg and gencode).

## MaveDB release pin

`tools/snapshots.yaml` (`mavedb.pinned_release: 2026.3.2`): the pin is part of the tool version,
so there is no version request per call and the inherited cache entries hit. A cache miss asks
the live API which release it serves and records `mavedb_release_served` and
`mavedb_release_mismatch`; a mismatch is stated in the line text.

## Stability check (2026-11-22)

Ten dev variants from the development cases (`data/processed/dev_cases.tsv`), collected twice
in batch mode (4 at a time) after a warm-up run that filled the caches; inputs in
`runs/s2_stability/dev10.tsv` (gitignored). Both runs give **identical reports** for all 10
apart from timestamps, call IDs and the outputs' cache blocks (`collector/stability.py`); every
report validates against schema v1 and every line's and not-covered entry's `tool_call_id` is
in its `tool_calls`.

| Variant | Kind | Sample | known | germline | predicted | measured | tumor ctx | literature | lines | not found | not covered |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| KRAS G12V (COAD) | hotspot | TCGA-DM-A1D0-01 | 5 | 1 | 2 | 0 | 2 | 0 | 10 | 3 | 2 |
| EGFR L858R (LUAD) | hotspot | TCGA-86-8055-01 | 5 | 0 | 2 | 0 | 2 | 15 | 24 | 3 | 2 |
| PIK3CA H1047R (BRCA) | hotspot | TCGA-D8-A143-01 | 7 | 1 | 2 | 0 | 2 | 16 | 28 | 1 | 3 |
| SMAD4 G65E (COAD) | VUS | TCGA-AA-3984-01 | 1 | 0 | 2 | 0 | 2 | 0 | 5 | 5 | 3 |
| NF1 F2544V (COAD) | VUS | TCGA-AA-3984-01 | 1 | 0 | 7 | 0 | 2 | 0 | 10 | 5 | 2 |
| PTEN Q245* (LUSC) | truncating | TCGA-43-3920-01 | 2 | 1 | 1 | 1 | 2 | 3 | 10 | 6 | 3 |
| STK11 D53Tfs*11 (LUAD) | truncating (deletion) | TCGA-55-8092-01 | 2 | 1 | 0 | 0 | 2 | 0 | 5 | 2 | 7 |
| SMAD4 splice site (COAD) | splice | TCGA-DM-A1D9-01 | 1 | 0 | 6 | 0 | 2 | 0 | 9 | 2 | 7 |
| TP53 splice site (OV) | PCAWG noncoding/splice | DO46498 | 2 | 1 | 6 | 1 | 2 | 0 | 12 | 1 | 6 |
| HCAR1 intron (PAAD) | PCAWG noncoding | DO32980 | 0 | 0 | 3 | 1 | 2 | 0 | 6 | 3 | 6 |

No entry was refused or an error; no conflict was flagged (therapy lines were not yet part of the collector). Not-covered
sources over the 10 reports: PCAWG RNA-seq not covered 8 (TCGA samples); MaveDB not covered 7,
not found 2; CIViC not found 7; gnomAD not found 6, not covered 4 (indels, outside the
cancer-gene extract); AlphaGenome not applicable 6 (coding changes away from exon boundaries);
AlphaMissense not covered 5; LitVar2 not found 4, not covered 3 (no protein change); Cancer
Hotspots not covered 4, not found 3; ClinVar not found 3; AVI calibration not covered 3;
literature passages not found 4; AVI not applicable 1; IntOGen not found 1; ClinVar
somatic/oncogenicity not found 1.

Time per variant (cached runs): median 8.1 s, max 51.0 s (first cached run) and median 8.1 s,
max 29.0 s (second). The warm-up run, which made the uncached calls, took median 13.6 s and max
252 s (EGFR L858R: uncached literature passages and quote checks).

Uncached calls to outside services during collector development (warm-up run and development;
all others were cache hits or local computation): AlphaGenome API 2 (`alphagenome_score`), MaveDB API 3
(`mavedb_lookup`, plus their live release checks), LitVar2/NCBI 6 (`litvar_lookup`),
NCBI/Europe PMC for passages and quote checks 25 + 1 (`extract_passages`) and 28
(`verify_citation`); the first KRAS G12D test run made 10 `extract_passages` and 10
`verify_citation` calls; two direct LitVar2 checks (KRAS G12V, SMAD4 G65E) without the cache.
AlphaGenome Atlas 1: no `avi_score` call was uncached, but the uncached `selection_level` call
for HCAR1 built that gene's background table with one Atlas region query and wrote it inside
VERITUM's data folder (`data/processed/avi/saturation/ENSG00000196917...parquet`, 56 kB; not in
`data/manifest.yaml`, which lists copied files only). No LLM was called.

Finding: `litvar_lookup` answered "LitVar2 has no matching variant" for KRAS G12V, also live,
so that report had no literature lines. Fixed by using merged LitVar2 concepts (below).

## Stability rerun after the LitVar2 fix (2026-11-22)

Same 10 variants, schema 1.1.0 and `litvar_lookup/3`, collected twice: identical apart from
timestamps, call IDs and cache blocks. Literature lines before → after the LitVar2 fix:

| Variant | Before | After | LitVar2 after |
| --- | ---: | ---: | --- |
| KRAS G12V | 0 | 15 | merged concept rs121913529 (p.G12D): 1,155 of 15,418 PMIDs mention G12V, Gly12Val or c.35G>T |
| EGFR L858R | 15 | 15 | exact concept |
| PIK3CA H1047R | 16 | 16 | exact concept |
| PTEN Q245* | 3 | 3 | exact concept |
| STK11 D53Tfs*11 | 0 | 0 | merged concept at residue 53: its 1 PMID does not mention the change |
| SMAD4 G65E, NF1 F2544V | 0 | 0 | no concept |
| SMAD4 splice, TP53 splice, HCAR1 intron | 0 | 0 | no protein change (not covered) |

Times: median 7.9 s, max 67.2 s (first run: 10 `litvar_lookup` at the new version, 10
`extract_passages` and 12 `verify_citation` uncached, to LitVar2, NCBI and Europe PMC) and
median 8.2 s, max 27.3 s (second run, all cached). No derived file was built.

## Therapy section (2026-11-22)

Code: `src/veritum/collector/therapy.py` (`therapy_section`), `tools/fda_labels.py` and
`tools/fda_parse.py` (FDA labels), `tools/drugs.py` (drug names and classes),
`collector/disease_map.py`, `collector/resistance.py` (rule table). No LLM; network only for the
openFDA download.

- **CIViC lines**: every accepted Predictive item that `civic_lookup` returns for the variant
  (the exact variant on GRCh38 coordinates or gene + protein change, every molecular profile
  containing it, and the codon, exon and class variants described under "Broader CIViC items";
  gene-wide variants such as "Mutation" are not matched). Direction: Sensitivity/Response → `sensitivity`; Resistance and
  Reduced Sensitivity → `resistance`, when the item Supports it. `not_assessed`, with the reason
  in the text: items that Do Not Support, Adverse Response items, and "A AND B" profiles (they
  need another alteration too). Prognostic and Diagnostic items stay in `known`.
- **FDA lines**: `fda_label_lookup(gene, protein_change, cancer_type)` reads the label index
  built from the openFDA export of 2026-11-20 (`veritum therapy fda-index`; a derived file in
  `data/processed/openfda/`). Oncology labels whose Indications and Usage name one of the 640
  cancer genes or an alias (HER2, RAS, BRCA, ...) are split into sentences, and each sentence is
  parsed by fixed patterns (`configs/fda_labels.yaml`): exact changes, codon classes, exon
  classes (the variant's exon is computed on the GENCODE v46 canonical transcript), ITDs,
  gene-level mutations, and wild-type or absence requirements; fusions and expression are
  recognized and never matched to a small variant. Direction `sensitivity` for an indication
  covering the variant; `not_indicated` for a wild-type requirement ("RAS wild-type", "with no
  EGFR ... aberrations") or a mutation named in Limitations of Use. One label per drug (its
  NDA/BLA label, newest effective date) so generic copies do not repeat lines. Each line cites
  the tool call, whose outputs carry the label's set ID, version, effective date, the sentence
  and the biomarker as written; the line's record date is the effective date and its text names
  the match level ("gene level; it does not list which variants qualify" where that is so).
- **therapies**: normalized names (`configs/drug_names.yaml`: lower case, salt words, FDA
  prefixes and biosimilar suffixes dropped, aliases); a combination is one entry, names sorted
  and joined by " + "; CIViC Substitutes are separate entries. FDA sensitivity lines list the
  regimens the sentence states ("in combination with" partners; partners joined by "or" are
  alternatives); FDA `not_indicated` lines list the label's drug alone.
- **cancer_type_match**: `configs/disease_map.yaml` (CIViC disease → DOID → OncoTree/TCGA
  groups; FDA indication text → groups by phrase). Unmapped diseases are `other` and keep their
  name; "Cancer" and "solid tumors" are `any`.
- **Not covered**: `CIViC (therapy items)` not found (CIViC has the variant but no Predictive
  item, or no variant); `FDA label (openFDA)` not found (no indication covers the variant) or
  not covered (no gene or protein change: noncoding and splice variants).
- **Time-freeze**: openFDA serves current labels only; the download date (2026-11-22) is the
  release date of `openfda_labels` in `tools/releases.yaml` (kind `model`), so in evaluation
  mode each FDA call is flagged `released_after_cutoff` and its lines say "label served after
  the as_of date".
- **Rule table** (`configs/resistance_rules.yaml`, `veritum therapy rules`): one row per (gene,
  variant, cancer type, drug) with resistance or not-indicated evidence, from all CIViC
  Predictive items of the pinned release and the FDA index, with source IDs per direction and
  `conflict` when sensitivity evidence exists for the same key. Drug classes
  (`configs/drug_classes.yaml`) let a class name match its members (used by the verifier).
- **FDA gold list** (`tests/gold/fda_pairs.yaml`, `veritum therapy fda-gold`): 29 known pairs
  and 10 negative controls, each checked by hand against the label record: recall 29/29, false
  matches 0/10.

### Stability with therapy lines (2026-11-22)

The same ten dev variants, warm-up then two batch runs (4 at a time): **identical** reports for
all 10 (apart from timestamps, call IDs and cache blocks), every report valid under schema
1.1.0, every therapy line with `therapies` and a `tool_call_id` in its `tool_calls`. No call
computed outside the caches in either run; FDA lookups are local.

| Variant | therapy lines | CIViC sensitivity / resistance / not assessed | FDA sensitivity / not indicated | therapy conflicts |
| --- | ---: | --- | --- | ---: |
| KRAS G12V (COAD) | 15 | 3 / 7 / 1 | 1 / 3 | 0 |
| EGFR L858R (LUAD) | 66 | 44 / 1 / 2 | 11 / 8 | 0 |
| PIK3CA H1047R (BRCA) | 33 | 17 / 7 / 4 | 4 / 1 | 0 |
| SMAD4 G65E (COAD) | 0 | - | - | 0 |
| NF1 F2544V (COAD) | 0 | - | - | 0 |
| PTEN Q245* (LUSC) | 1 | - | 1 / 0 | 0 |
| STK11 D53Tfs*11 (LUAD) | 0 | - | - | 0 |
| SMAD4 splice site (COAD) | 0 | - | - | 0 |
| TP53 splice site (OV) | 0 | - | - | 0 |
| HCAR1 intron (PAAD) | 0 | - | - | 0 |

KRAS G12V's FDA lines: not indicated for cetuximab, panitumumab and tucatinib
in colorectal cancer (RAS wild-type requirements) and the avutometinib + defactinib indication
for KRAS-mutated ovarian cancer (`other`). PTEN Q245*'s line is capivasertib + fulvestrant
("PIK3CA/AKT1/PTEN-alterations", breast cancer, `other` for LUSC). Time per variant (cached
runs): median 6.9 s, max 25.5 s (run 1); median 7.4 s, max 24.7 s (run 2).

## Broader CIViC items and literature spellings (2026-11-23)

Code: `tools/civic_scope.py` (which query variants a
CIViC variant name covers), `tools/civic.py` (`civic_lookup/2`), `tools/literature/text.py` and
`tools/literature/tools.py` (`litvar_lookup/4`, `extract_passages/3`),
`calibration/consequence.py` (`indel_cdna_change`). No LLM; network only for LitVar2, PubMed
and Europe PMC.

- **CIViC levels.** `civic_lookup` still matches the exact variant first (GRCh38 coordinates,
  then gene + protein change). It now also matches the gene's CIViC variants written for a
  residue, an exon or a mutation type that covers the query: `codon` (same residue), `exon`
  (the query's exon on the GENCODE v46 canonical transcript, from `fda_labels.exon_of_codon`,
  and a matching change type) or `class` (a mutation type that follows from the consequence).
  Every item carries `match_level` (the best level among the matched variants in its molecular
  profile) and `matched_variant`; `civic_variant_ids` keeps the exact variant only, and
  `matched_variants` lists every match with its level. Gene-wide CIViC variants ("Mutation",
  "Loss", "Loss-of-function", "Wildtype", expression, amplification) are not matched (a later
  release). Directions are unchanged: a codon, exon or class item follows the same rules as an
  exact item (`sections.civic_direction`, `therapy.civic_direction`).
- **Lines.** Every CIViC line (known, germline, therapy) has `match_level` (schema 1.2.0) and
  its text names the level: "CIViC EID1000 (BRAF V600; CIViC item for BRAF V600 (codon level),
  not this exact change): level B Predictive, ..."; exact items say "CIViC item for this exact
  variant". FDA label lines carry their label match level (exact, codon, exon, class, gene).
- **Literature spellings.** `change_terms` gives each protein change's spellings and whether
  each names the full change (`exact`) or only its position (`same_position`): substitutions
  (V600E, Val600Glu), stops (Q245*, Q245X, Gln245Ter, Gln245*), frameshifts (exact D53Tfs*11,
  D53TfsX11, Asp53Thrfs*11, Asp53ThrfsTer11; same position D53Tfs, D53fs*11, D53fs, Asp53Thrfs,
  Asp53fs) and in-frame deletions, insertions, duplications and deletion-insertions (E746_A750del,
  Glu746_Ala750del), each also with "p.". cDNA: the MAF HGVSc when given (`hgvsc` batch column,
  `--hgvsc`), else computed on the canonical CDS: SNVs as before, and small deletions and
  insertions in the MAF's style with bases, shifted 3' and written as `dup` when they repeat
  ("c.157delG", "c.1882dupT"); `cdna_forms` adds the base-free and length forms
  ("c.2235_2249del", "c.2235_2249del15"). LitVar2's merged-concept filter, the `litvar_lookup`
  items (`matched_terms`, `term_match`) and `extract_passages` (every passage's `term_match`)
  use the same spellings; the collector passes the protein change and the cDNA change. A
  literature line says "mentions the exact change ('D53Tfs*11')" or "mentions the same position
  ('D53fs'), not the full change".

### Every CIViC variant name mapped to codon, exon or class

Pinned release nightly-2026-11-07, gene variants only; "Accepted items" counts the accepted
evidence items of every molecular profile that contains the variant. 76 names: 46 codon, 20
exon, 10 class (344 accepted items: 154, 139, 51).

| Level | Gene | CIViC variant | ID | Covers | Accepted items |
| --- | --- | --- | ---: | --- | ---: |
| codon | ALK | I1171 | 527 | missense substitutions of this residue | 7 |
| codon | AR | W742 | 176 | missense substitutions of this residue | 1 |
| codon | ATM | K468FS | 1166 | frameshifts starting at this residue | 1 |
| codon | ATR | I774FS | 271 | frameshifts starting at this residue | 1 |
| codon | B2M | S14FS | 616 | frameshifts starting at this residue | 1 |
| codon | BRAF | G469 | 2822 | missense substitutions of this residue | 1 |
| codon | BRAF | V600 | 17 | missense substitutions of this residue | 26 |
| codon | BRCA1 | P968FS | 477 | frameshifts starting at this residue | 2 |
| codon | DNMT3A | R882 | 32 | missense substitutions of this residue | 27 |
| codon | EGFR | G719 | 718 | missense substitutions of this residue | 2 |
| codon | EGFR | L861 | 1866 | missense substitutions of this residue | 1 |
| codon | EGFR | S720 | 720 | missense substitutions of this residue | 1 |
| codon | EZH2 | Y646 | 165 | missense substitutions of this residue | 4 |
| codon | FLT3 | D835 | 437 | missense substitutions of this residue | 6 |
| codon | FLT3 | I836 | 3232 | missense substitutions of this residue | 1 |
| codon | GNA11 | Q209 | 558 | missense substitutions of this residue | 1 |
| codon | GNAQ | Q209 | 507 | missense substitutions of this residue | 2 |
| codon | GNAS | R201 | 876 | missense substitutions of this residue | 1 |
| codon | HRAS | G12 | 5657 | missense substitutions of this residue | 1 |
| codon | HRAS | Q61 | 2570 | missense substitutions of this residue | 1 |
| codon | IDH1 | R132 | 58 | missense substitutions of this residue | 11 |
| codon | IDH2 | R140 | 62 | missense substitutions of this residue | 5 |
| codon | IDH2 | R172 | 199 | missense substitutions of this residue | 5 |
| codon | KRAS | A146 | 2979 | missense substitutions of this residue | 1 |
| codon | KRAS | G12 | 76 | missense substitutions of this residue | 10 |
| codon | KRAS | G13 | 80 | missense substitutions of this residue | 2 |
| codon | KRAS | Q61 | 203 | missense substitutions of this residue | 2 |
| codon | MLH1 | D667FS | 746 | frameshifts starting at this residue | 1 |
| codon | MLH1 | E13fs | 725 | frameshifts starting at this residue | 1 |
| codon | MLH1 | P536FS | 756 | frameshifts starting at this residue | 1 |
| codon | MLH1 | Q426FS | 744 | frameshifts starting at this residue | 1 |
| codon | MLH1 | R687FS | 735 | frameshifts starting at this residue | 1 |
| codon | MLH1 | V213FS | 750 | frameshifts starting at this residue | 1 |
| codon | MSH2 | E28FS | 763 | frameshifts starting at this residue | 1 |
| codon | MSH2 | V273FS | 762 | frameshifts starting at this residue | 1 |
| codon | MSH6 | I891FS | 765 | frameshifts starting at this residue | 1 |
| codon | NF2 | K159fs | 279 | frameshifts starting at this residue | 1 |
| codon | NF2 | Y177fs | 245 | frameshifts starting at this residue | 1 |
| codon | NOTCH1 | P2514FS | 207 | frameshifts starting at this residue | 2 |
| codon | NOTCH1 | S2275FS | 138 | frameshifts starting at this residue | 1 |
| codon | NOTCH1 | V2444FS | 137 | frameshifts starting at this residue | 1 |
| codon | NPM1 | W288FS | 87 | frameshifts starting at this residue | 3 |
| codon | NRAS | G12 | 92 | missense substitutions of this residue | 2 |
| codon | NRAS | Q61 | 94 | missense substitutions of this residue | 8 |
| codon | PTEN | V317FS | 605 | frameshifts starting at this residue | 1 |
| codon | TP53 | R249 | 119 | missense substitutions of this residue | 1 |
| exon | ASXL1 | EXON 12 MUTATION | 557 | any protein-altering change | 1 |
| exon | BRAF | Exon 15 Mutation | 2650 | any protein-altering change | 2 |
| exon | CALR | EXON 9 FRAMESHIFT | 559 | frameshift | 3 |
| exon | CTNNB1 | Exon 3 Mutation | 2892 | any protein-altering change | 3 |
| exon | EGFR | Exon 19 Deletion | 133 | in-frame deletion | 31 |
| exon | EGFR | Exon 20 Insertion | 726 | in-frame insertion | 7 |
| exon | ERBB2 | Exon 20 Insertion | 2854 | in-frame insertion | 3 |
| exon | KIT | Exon 11 Mutation | 66 | any protein-altering change | 13 |
| exon | KIT | Exon 13 Mutation | 2643 | any protein-altering change | 1 |
| exon | KIT | Exon 14 Mutation | 69 | any protein-altering change | 1 |
| exon | KIT | Exon 9 Mutation | 509 | any protein-altering change | 8 |
| exon | KRAS | Exon 2 Mutation | 75 | any protein-altering change | 11 |
| exon | NPM1 | EXON 11 MUTATION | 86 | any protein-altering change | 29 |
| exon | PDGFRA | Exon 18 Mutation | 2623 | any protein-altering change | 1 |
| exon | PIK3CA | Exon 10 Mutation | 106 | any protein-altering change | 6 |
| exon | PIK3CA | Exon 21 Mutation | 105 | any protein-altering change | 6 |
| exon | SETBP1 | Exon 4 Mutation | 350 | any protein-altering change | 1 |
| exon | STK11 | EXON 1-2 MUTATION | 303 | any protein-altering change | 1 |
| exon | WT1 | Exon 7 Mutation | 129 | any protein-altering change | 9 |
| exon | WT1 | Exon 9 Mutation | 130 | any protein-altering change | 2 |
| class | BCOR | ITD | 4527 | mutation type: duplication | 9 |
| class | BIRC3 | TRUNCATING MUTATION | 590 | mutation type: frameshift, nonsense | 1 |
| class | BRCA2 | TRUNCATING MUTATION | 708 | mutation type: frameshift, nonsense | 1 |
| class | FGFR1 | Internal Duplication | 2659 | mutation type: duplication | 1 |
| class | FLT3 | ITD | 55 | mutation type: duplication | 33 |
| class | KIT | Internal Duplication | 67 | mutation type: duplication | 1 |
| class | MEN1 | FRAMESHIFT TRUNCATION | 667 | mutation type: frameshift | 1 |
| class | MRE11 | Frameshift | 428 | mutation type: frameshift | 1 |
| class | TP53 | Truncating Mutation | 223 | mutation type: frameshift, nonsense | 2 |
| class | TSC1 | Frameshift Truncation | 124 | mutation type: frameshift | 1 |

Exon and mutation-type names left out (not small-variant consequences, ambiguous, or untyped
whole-exon deletions). "EGFR Exon 19 del" (one item) is left out because CIViC gives it no type;
the 31 items of "EGFR Exon 19 Deletion" (typed `inframe_deletion`) are matched:

| Gene | CIViC variant | ID | CIViC type | Accepted items |
| --- | --- | ---: | --- | ---: |
| ALK | Exon 2-18 Deletion | 5171 | - | 2 |
| ALK | Exon 4-11 Deletion | 550 | inframe_deletion | 1 |
| DPYD | EXON 11-19 DELETION | 2893 | inframe_deletion | 1 |
| EGFR | Exon 18 Overexpression | 375 | exon_variant | 1 |
| EGFR | Exon 19 del | 5456 | - | 1 |
| EGFR | Exon 4 Deletion | 252 | exon_loss_variant | 1 |
| EGFR | Rare Exon 18-21 Mutation | 1863 | exon_variant | 2 |
| EPCAM | 3' Exon Deletion | 823 | disruptive_inframe_deletion | 1 |
| KRAS | R164Q (exon 5b) | 1207 | missense_variant | 1 |
| LRP1B | Exon 12-22 Deletion | 266 | exon_loss_variant | 1 |
| MET | Exon 14 Skipping Mutation | 324 | exon_loss_variant | 14 |
| MYB | Truncation | 4882 | - | 1 |
| VHL | EXON 2-3 DELETION | 1940 | - | 1 |
| VHL | Exon 1 Deletion | 844 | exon_loss_variant | 3 |
| VHL | Exon 1-2 Deletion | 845 | exon_loss_variant | 1 |
| VHL | Exon 1-3 Deletion | 843 | exon_loss_variant | 2 |
| VHL | Exon 2 Deletion | 1938 | - | 1 |
| VHL | Exon 3 Deletion | 1939 | - | 4 |
| VHL | Null (Partial deletion of Exons 2 & 3) | 2036 | - | 1 |

### Before and after on the dev slice, the stability set and BRAF V600M (2026-11-23)

CIViC and literature lines from the collector's CIViC, therapy and literature steps (not the
whole report), before the change and after it:

| Set | CIViC known lines (before → after) | CIViC therapy lines (before → after) | Literature lines (before → after) |
| --- | --- | --- | --- |
| Dev slice (20) | 0 → 3 (codon 3) | 10 → 16 (exact 10, codon 6) | 36 exact → 36 exact, 0 same position |
| Stability set (10) | 5 → 21 (exact 5, codon 8, exon 8) | 86 → 98 (exact 86, codon 2, exon 10) | 49 exact → 49 exact, 0 same position |
| BRAF V600M SKCM (pilot) | 0 → 1 (codon 1) | 1 → 28 (exact 1, codon 25, exon 2) | 4 exact → 4 exact |

Variants that changed (lines added): NRAS Q61K COAD (NRAS Q61 items: known +3, therapy +5),
BRAF G469A LUAD (BRAF G469: therapy +1), KRAS G12V COAD (KRAS G12 and KRAS Exon 2 Mutation:
known +11, therapy +10), PIK3CA H1047R BRCA (PIK3CA Exon 21 Mutation: known +4, therapy +2),
STK11 D53Tfs*11 LUAD (STK11 EXON 1-2 MUTATION: known +1), BRAF V600M SKCM (BRAF V600 and BRAF Exon 15 Mutation; its
therapy lines now include EID1000, refametinib resistance, at codon level). No CIViC variant
name maps to PTEN Q245* or the dev slice's other indels and stops.

Literature lines did not change: for the indels and frameshifts of these sets LitVar2 has no
concept (ARID1A S617Qfs*2, KMT2B L796del, ZNF521 G230_D239del) or a merged residue concept whose
one PMID names neither form (STK11 D53Tfs*11), so no PMID reaches the passage step; the same
PMIDs and sentences were found for the others, all naming the exact change.

### Stability after the CIViC-level change (2026-11-23)

The 10 stability variants (`runs/s2_stability/dev10.tsv`), collected twice (4 at a time) after
the CIViC, literature and FDA caches were filled at the new versions: **identical** reports for
all 10 (apart from timestamps, call IDs and cache blocks), every report valid under schema
1.2.0, every CIViC and FDA line with a `match_level` (CIViC: exact 91, codon 10, exon 18; FDA:
exact 9, gene 20). No call computed outside the caches in either run; median 9.2 s and 9.3 s,
max 26.7 s and 24.9 s.

## PubMed text match when LitVar2 has no entry (2026-11-23)

`litvar_lookup/5`: when LitVar2 has no concept for the change, neither exact nor a merged
same-residue concept, the tool searches PubMed titles and abstracts for the gene AND any
spelling of the change (above), exact or same position, cDNA included:
`("ARID1A"[tiab]) AND ("S617Qfs*2"[tiab] OR "S617QfsX2"[tiab] OR ... OR "S617fs"[tiab])`.
Each record is then checked locally: the gene symbol as a whole token (case-sensitive, so MET or
KIT do not match ordinary words) and a spelling (as above). Records are kept newest first, at
most 10 (`top_pmids`), with the same as_of filter as LitVar2 PMIDs (PubMed dates). The outputs'
`pubmed_text_match` block holds the query, the hit count, how many records were checked,
dropped and kept, and the spellings; each item keeps `matched_terms` and `term_match`. Lines from
these records read "Literature, PubMed text match (no LitVar2 entry): PMID:... a verified
sentence ... mentions the exact change (...)" or "... the same position (...)". Variants with
an exact or merged LitVar2 concept are handled as before (no PubMed search).

Before → after (dev slice, stability set, BRAF V600M): literature lines 36 → 36, 49 → 49, 4 → 4,
all exact and from LitVar2; none from a text match and none at the same position. The 15 dev
and stability variants with a protein change and no LitVar2 concept (ACKR3 E353G, ARID1A
S617Qfs*2, BRD7 R613*, FAT3 E4259K, FGD5 A130V, KAT7 A549V, KMT2B L796del, KMT2C K1752*, MYD88
A158T, NF1 F2544V, PREX2 L1323P, PRKAR1A R352*, PTEN S287*, SMAD4 G65E, ZNF521 G230_D239del)
had 0 PubMed hits each. The query form was checked on changes that are in PubMed: PTEN R130*
(30 hits) and a BRCA2 frameshift (S1982Rfs*22, 2 hits). STK11 D53Tfs*11 has a merged LitVar2
concept, so it does not use the text search (its one concept PMID names neither form).

Stability after the text-match change: the 10 stability variants collected twice, identical reports for all 10,
no uncached call in either run (median 9.0 s and 7.9 s, max 23.9 s and 27.6 s).
