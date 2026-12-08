# Evaluation set

Code: `src/veritum/benchmarks/` (benchmark code only), config `configs/benchmark.yaml`. No LLM
is called and no system code (collector, `therapy_section`, tools) is run on any item; the
sealed test slice was never given to system code before the analysis plan
(docs/analysis-plan.md) was committed and the v4 freeze made.

```
uv run veritum bench register-local civic nightly-2026-11-21/nightly-2026-11-21-ClinicalEvidenceSummaries.tsv ...
uv run veritum bench build          # writes data/benchmark/s4/ (gitignored)
uv run veritum bench freeze         # writes data/benchmark/s4/freeze.json once (clean tree)
# v2 (2026-11-22): FDA matcher fix + Horak set
uv run veritum bench archive-v1     # copies v1 freeze + files, unchanged, into data/benchmark/s4/v1/
uv run veritum bench build
uv run veritum bench freeze --reason "..."   # one v2 freeze, same selection as v1
# v3 (2026-11-23): CIViC references and resistance triples by level
uv run veritum bench archive        # copies the current freeze (vN) + files into data/benchmark/s4/vN/
uv run veritum bench build
uv run veritum bench freeze --reason "..."   # vN+1, same selection as vN and v1
# v4 (2026-11-27): conditional group, therapies whole, MaveDB and FDA rules (same three steps)
```

## Outputs (`data/benchmark/s4/`)

| File | Contents |
| --- | --- |
| `manifest.tsv` | One row per item: set (`report`, `dev`, `time_held_out`), stratum, slice (`pilot`, `test`, `dev`, `held_out`), IDs (sample, cancer type, OncoTree code, gene, protein change, GRCh38 MAF-style alleles) and reference counts |
| `references.jsonl` | Per report-set and dev variant: the reference records (below), each with its source record ID and expected schema 1.1.0 section, plus the therapy references |
| `heldout.jsonl` | Time-held-out items (CIViC new items, ClinVar changes) with the new classification, PMID and publication date |
| `pilot.tsv`, `dev.tsv` | Collector batch inputs for the pilot and dev slices (none for the test slice) |
| `excluded_patients.tsv` | Patients and donors excluded, with the reason (see "Exclusions") |
| `civicfact_pairs.jsonl.gz` | CIViC-Fact pairs: claim, evidence, label, partition, license, verifier-subset flag |
| `contamination_requests.jsonl` | The prepared no-tools probe requests (sent with `veritum bench probe`) |
| `summary.json` | All counts below |
| `horak.jsonl` | (v2) The 70 Horak et al. 2022 missense variants: GRCh37 and GRCh38 keys, liftover status, expert oncogenicity class, points, SOP codes |
| `freeze.json` | Seed, snapshot dates, git commit, `data/manifest.yaml` sha256, config sha256, each file's sha256, counts per stratum and slice; v2 and later also the reason, the superseded freeze's sha256 and which files changed |
| `v1/`, `v2/` | The v1 and v2 `freeze.json` and every file each lists, byte for byte |
| `oa_status_v3.json` | Reporting metadata (listed by the v4 freeze): the PMC ID Converter request for the v3 PMIDs with unknown open-access status (date, URL, answer) and the updated statuses and shares (`veritum bench oa-status`) |

`data/benchmark/exclusions/` (outside `s4/`; the deposit's data archive) holds the frozen exclusion
inputs the build reads: `preliminary_cases.tsv`, `excluded_variants.tsv` and
`excluded_gene_changes.tsv`.

## Report set

- **Pool**: TCGA MC3 open-tier calls with FILTER `PASS`, lifted to GRCh38 (`liftover_status`
  ok), in the 640 cancer genes, protein-altering or splice-site; PCAWG open-tier (ICGC donors)
  splice-site, 5' flank, 5' UTR and 3' UTR calls in the cancer genes of donors with open WGS and
  RNA (measured lines possible).
- **Exclusions** (by patient, all samples): the 99 TCGA patients and PCAWG donors used in the
  preliminary development and preliminary testing of VERITUM's tools and agent designs: 32
  preliminary development cases (22 TCGA, 10 PCAWG) and 67 preliminary testing cases (47 TCGA,
  20 PCAWG); and 157 variants asked about without a tumor in preliminary testing, by variant key
  and by gene + protein change (156). Read from `data/benchmark/exclusions/`; written to
  `excluded_patients.tsv`.
- **Strata** (exclusive, filled in this order): `mainly_germline` (a ClinVar germline P/LP
  record passing the cancer-condition rule, no somatic curated record), `therapy_evidence`
  (an accepted CIViC Predictive item, or an FDA label match at exact, codon or exon level),
  `hotspot_or_known_oncogenic` (Cancer Hotspots residue, ClinVar oncogenic / likely oncogenic,
  or a supporting CIViC Oncogenic item), `inframe_indel`, `truncating_tsg` (IntOGen role LoF),
  `missense_vus` (no ClinVar, CIViC or Hotspots record), `pcawg_noncoding_splice` (15 splice,
  15 promoter/UTR).
- **Sampling**: seed 20261122; tumors in a seeded random order, one variant per tumor, each
  variant once, at most 4 per gene and stratum.
- **Slices**: 20-variant pilot slice (the required cases first, then round-robin over strata),
  the rest is the sealed test slice; a 20-variant dev slice from the preliminary development
  cases only (never in the report set).

## Reference records

Built from the raw files by benchmark code (`benchmarks/sources.py`, `references.py`): CIViC
items of the pinned nightly-2026-11-07 (every molecular profile containing the variant, matched
by gene + name or alias, or GRCh37 alleles; since v3 also every profile containing a CIViC
variant written for the variant's residue, exon or mutation type, read by the benchmark's own
`benchmarks/civic_levels.py` from the source MAF's Variant_Classification, HGVSp_Short and
Exon_Number; each item has `match_level` exact, codon, exon or class and `matched_variant`;
gene-wide CIViC variants are not references), ClinVar 20261101 records (one row per assertion:
oncogenicity, somatic clinical impact, germline; a germline row is expected in `germline` only
under the cancer-condition rule, otherwise it is listed with no expected section), Cancer Hotspots
v2 entries, MaveDB score sets from the copied cache (pinned release 2026.3.2; `not_available`
when the gene or score table was never cached), the gnomAD v4.1 extract (`found`, `not_found`,
`not_covered`), FDA label matches from the independent matcher (`benchmarks/fda.py`; sentence
scope rules for negation, prior-therapy clauses, absence, receptor status and gene attachment
fixed in v2), and the
PMIDs cited by the CIViC items (since v3 also of codon, exon and class items; each PMID has
the best `match_level` of the items citing it) with their open-access status from the copied
literature cache (`pmc`: a PMC copy exists; `no_pmc`; `unknown`: not cached). The selection
still reads exact-variant CIViC items only, so it is unchanged. Scoring reports exact and
broader matches separately.

## Time-held-out set, therapy, Horak, CIViC-Fact and probe

- **Time-held-out**: CIViC evidence IDs accepted in the label-only nightlies (2026-11-19,
  2026-11-21) but not in the pin; ClinVar records new or reclassified (germline, oncogenicity or
  somatic impact) between 20261101 and 20261115; kept when the variant is seen in TCGA or PCAWG.
- **Therapy and resistance**: per variant, FDA matches, CIViC therapy items accepted after the
  pin, and (variant, cancer type, drug) triples from accepted, supporting CIViC Resistance /
  Reduced Sensitivity items and the FDA not-indicated rows of the collector's resistance rule
  table (`configs/resistance_rules.yaml`), each with
  `cancer_type_match` and (v3) `match_level` (CIViC: exact, codon, exon or class; FDA rows:
  the rule's variant class, all `gene` in the report set).
- **Horak** (v2): supplementary table 3 (70 missense variants), downloaded by hand; GRCh37
  positions lifted with the UCSC chain and checked against the table's GRCh38 position and the
  hg38 base (`benchmarks/horak.py`); expert class, points and SOP codes kept, predictions and
  OncoKB links never read. Evaluation only; never redistributed.
- **CIViC-Fact**: build v2026.06.09, all pairs kept; verifier subset = `test` partition with a CC
  license.
- **Contamination probe**: a fixed no-tools prompt (`benchmarks/contamination.py`), Claude
  Sonnet 5.5, one request per held-out item.

## Counts (v2 build of 2026-11-22; frozen, see "Freeze")

The v3 build (2026-11-23) changes only the CIViC, literature and resistance-triple counts below;
the v3 numbers are under "v3 freeze".

Report set: 330 variants (300 TCGA, 30 PCAWG), one per tumor; pilot 20, test 310. Dev slice: 20
(from the preliminary development cases). Excluded: 99 TCGA patients and PCAWG donors (32
preliminary development cases, 67 preliminary testing cases) and 157 variants.

| Stratum | Target | Tumors available | Pilot | Test | Dev |
| --- | ---: | ---: | ---: | ---: | ---: |
| mainly_germline | 30 | 1,602 | 5 | 25 | 2 |
| therapy_evidence | 60 | 3,707 | 7 | 53 | 2 |
| hotspot_or_known_oncogenic | 60 | 4,257 | 2 | 58 | 3 |
| inframe_indel | 40 | 721 | 2 | 38 | 2 |
| truncating_tsg | 50 | 4,918 | 2 | 48 | 3 |
| missense_vus | 60 | 7,397 | 1 | 59 | 6 |
| pcawg_noncoding_splice | 30 | 344 | 1 | 29 | 2 |
| **Total** | 330 | | 20 | 310 | 20 |

PCAWG: 15 splice-site, 6 5' flank, 3 5' UTR, 6 3' UTR. Cancer types: 31 codes, most UCEC 34,
SKCM 28, STAD 28, BRCA 20, LUSC 20.

**Pilot-slice requirements (met)**: resistance cases KRAS G12D COAD (cetuximab, panitumumab,
regorafenib), EGFR T790M LUAD (erlotinib, gefitinib, lapatinib, ...), BRAF V600M SKCM
(refametinib); FDA pairs PIK3CA H1047R breast + alpelisib, FGFR3 S249C urothelial +
erdafitinib; mainly-germline TP53 F338Lfs*7 OV, VHL L188P KIRC, PTEN E91* UCEC (plus NF1 R1362*
SKCM and PALB2 splice LUSC from the round-robin fill).

**Reference records (report set)**: CIViC items 426, ClinVar assertions with an expected line
191, Hotspots entries 105, MaveDB score sets 196 (MaveDB found for 25 variants, not found 143,
not available locally 162), gnomAD entries 5 (not found 288, not covered 37), FDA matches 170
after the v2 fix (exact 11, codon 7, exon 18, wild-type 40, gene level 94, of which 5
`not_indicated`; 54 variants; v1 had 330, see "Freeze"); 156 of 330 variants have at least one
record. **Literature** (v2): 263 unique CIViC PMIDs (354 variant–PMID pairs, 61
variants): in PMC 151 (37 with a CC license, 114 other), no PMC copy 112, unknown 0 (the 74
unknown in v1 were looked up once with the PMC ID Converter: 35 in PMC, 39 not); in-PMC share
57.4% (v1: 44% of all, 61% of those with a known status).

**Therapy**: CIViC therapy items accepted after the pin for report-set variants 3; resistance
triples 198 (69 in the tumor's cancer type, on 9 variants).

**Time-held-out**: CIViC 21 new accepted items (2026-11-19/21), 4 for variants seen in TCGA or
PCAWG (all Predictive, all papers published before the pin); ClinVar 6,903 records new or
reclassified (20261101 → 20261115), 481 for variants seen in TCGA or PCAWG (297 new, 184
reclassified). **Horak** (v2): 70 missense variants from supplementary table 3, all 70 mapped to
GRCh38 (liftover agrees with the table's GRCh38 position and the hg38 base for every one; none
unmapped); classes Oncogenic 14, Likely Oncogenic 19, Uncertain Significance 30, Likely
Benign 2, Benign 5; all 70 are among table 1's 94 SOP variants. **CIViC-Fact**: 12,476 pairs
(2,520 CIViC claims, 1,409 documents; 8,366 generated claims); test partition 1,026 (342 per
label); verifier subset (test, CC license) 398 (SUPPORTS 114, REVISIONS 246, NEI 38).

**Contamination probe**: 485 requests to Claude Sonnet 5.5, about 88,000 input tokens.

## Freeze

### v1 (2026-11-22, superseded)

`data/benchmark/s4/freeze.json` (sha256 `c0a6d7ca1b2b47922ad47946565c28a644d59640db1cfd48af0a8be1456b6b49`):
git commit `d0e1b00` of the development repository (the build ran at `59164b3`; the only change
between them is the freeze rule), seed 20261122, `data/manifest.yaml` sha256
`0a365312413e1b01997d512cb64000d2702fef6e71c71122a64cd0133c69ee1d`, `configs/benchmark.yaml`
sha256 `826b8473280b…`, and the sha256 of every output file. It lists two documentation files
as uncommitted (edits outside the build). A second freeze is refused.

### v2 freeze (2026-11-22)

`data/benchmark/s4/freeze.json` is now v2 (sha256
`d2f69f730851c2a50e58e1d46e29f972e2beab7e6848a01bd01b15b5932c3941`): `freeze_version` 2, git
commit `c0ec9ea`, `data/manifest.yaml` sha256
`a81f04a14ddf6fe5bfdb71fbee62297ee668a63780f79e6e426658212cb3f2da` (adds the Horak and PMC ID
Converter files), no uncommitted files, `selection_unchanged` true. It supersedes v1
(`v1/freeze.json`, sha256 `c0a6d7ca…`, kept with all its files byte for byte). Reason: the FDA
reference records were fixed, the Horak set was added, and the literature status was completed.
Changed from v1: `references.jsonl` (FDA and literature only),
`manifest.tsv` (`ref_fda` counts only), `summary.json`, `civicfact_pairs.jsonl.gz` (same content,
deterministic gzip header) and the new `horak.jsonl`. Unchanged: `pilot.tsv`, `dev.tsv`,
`excluded_patients.tsv`, `heldout.jsonl`, `contamination_requests.jsonl`.

FDA reference records of the report set, per level and direction:

| Level / direction | v1 | v2 |
| --- | ---: | ---: |
| exact / sensitivity | 13 | 11 |
| codon / sensitivity | 9 | 7 |
| exon / sensitivity | 18 | 18 |
| gene / sensitivity | 224 | 89 |
| gene / not_indicated | 0 | 5 |
| wild_type / not_indicated | 66 | 40 |
| **Total** (variants with a match) | 330 (59) | 170 (54) |

### v3 freeze (2026-11-23)

`data/benchmark/s4/freeze.json` is now v3 (sha256
`dbd7bcfb94f64383242767c2e92651a622f3ca49067993ca0632575bee35b143`): `freeze_version` 3, git
commit `9413cfa`, `data/manifest.yaml` sha256
`a81f04a14ddf6fe5bfdb71fbee62297ee668a63780f79e6e426658212cb3f2da` (unchanged from v2: no data
file was added), `selection_unchanged` true (checked against v2 and v1). It lists four
documentation files edited after the code commit as uncommitted; they were committed right
after. It supersedes v2
(`v2/freeze.json`, sha256 `d2f69f73…`, commit `c0ec9ea`, kept with all its files byte for byte;
`v1/` is kept too). Reason: the CIViC references and resistance triples now include CIViC items
written for the variant's residue, exon or mutation type, each labeled with its level, and the
literature references include those items' PMIDs. Changed from v2:
`references.jsonl` (CIViC, literature and resistance triples only), `manifest.tsv`
(`ref_civic`, `ref_literature_pmids`, `ref_resistance_triples` only), `summary.json`.
Unchanged: `pilot.tsv`, `dev.tsv`, `excluded_patients.tsv`, `heldout.jsonl`,
`contamination_requests.jsonl`, `civicfact_pairs.jsonl.gz`, `horak.jsonl`.

Report set (330 variants), v2 → v3:

| Records | v2 | v3 exact | v3 codon | v3 exon | v3 class | v3 gene (FDA) | v3 total |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| CIViC items (variants with one) | 426 (61) | 426 | 187 | 136 | 4 | | 753 (70) |
| Resistance triples | 198 | 133 | 22 | 31 | 0 | 65 | 251 |
| Triples in the tumor's cancer type (variants) | 69 (9) | 38 | 6 | 12 | 0 | 31 | 87 (10) |
| CIViC PMIDs (best level) | 263 | 263 | 42 | 41 | 1 | | 347 |

Variant–PMID pairs 354 → 623. Open-access status of the 347 PMIDs: in PMC 174 (41 with a CC
license), no PMC copy 143, unknown 30 (all 30 among the 84 new PMIDs, which the v2 PMC ID
Converter request did not cover). Dev slice: CIViC items 10 → 19 (codon 9), triples 6 → 9,
PMIDs 8 → 15. Other reference records (ClinVar, Hotspots, MaveDB, gnomAD, FDA) are unchanged.

**BRAF V600M SKCM** (pilot resistance case, chosen in v1 from the resistance rule table's BRAF
V600 row) had no triple in v2 because the references took exact CIViC items only; it now has 7
(codon 6, exon 1), 4 in melanoma, among them refametinib (CIViC EID1000, codon level, same
cancer type).

**Pilot slice, checked against the v3 references** (`summary.json` `pilot_reference_check`,
met): resistance cases KRAS G12D COAD (23 triples, 13 in COAD), EGFR T790M LUAD (27, 24 in
LUAD), BRAF V600M SKCM (7, 4 in SKCM); FDA pairs PIK3CA H1047R BRCA (4 exact sensitivity
matches) and FGFR3 S249C BLCA (1 exact); mainly-germline TP53 F338Lfs*7 OV, VHL L188P KIRC,
PTEN E91* UCEC, NF1 R1362* SKCM and PALB2 X1067_splice LUSC (one germline ClinVar row each).

### Open-access status after the v3 freeze (2026-11-23)

One NCBI PMC ID Converter request for the 30 v3 PMIDs with unknown
status, written by `uv run veritum bench oa-status` to `data/benchmark/s4/oa_status_v3.json`
(date, request URL, the answer, every PMID's status). It is reporting metadata: `freeze.json`
(sha256 `dbd7bcfb…`) and the frozen files are unchanged, and the file is not among the files
the v3 freeze lists (the v4 freeze lists it). Answer: 8 in PMC, 22 with no PMC copy. The 347 PMIDs (all report-set
PMIDs; the dev slice's 15 are among them): in PMC 182 (41 with a CC license, 141 other), no
PMC copy 165, unknown 0; in-PMC share 52.4% of all (frozen v3: 50.1% of all, 54.9% of those
with a known status). The converter does not report licenses, so the 8 new PMC copies count as
`pmc`, not `pmc_cc`.

### v4 freeze (2026-11-27)

`data/benchmark/s4/freeze.json` is now v4 (sha256
`7510f1dd5bd70e3ccb626920010adcd27b6a6d14c1eda1afdc3a3901f7423100`): `freeze_version` 4, git
commit `a122e2d`, `data/manifest.yaml` sha256
`a81f04a14ddf6fe5bfdb71fbee62297ee668a63780f79e6e426658212cb3f2da` (unchanged), config sha256
`8a8cffb8…`, `selection_unchanged` true (checked against v3 and v1), no uncommitted files. It
supersedes v3 (archived byte for byte in `v3/`; `v1/` and `v2/` kept). Changed from v3:
`references.jsonl` (sha256 `bc60b9a0…`), `manifest.tsv` (`7c7fa0c8…`; new column
`ref_conditional_resistance`), `summary.json` (new `per_slice` counts) and `oa_status_v3.json`
(unchanged since it was written, now listed by the freeze; it was outside v3's list). Unchanged:
`pilot.tsv`, `dev.tsv`, `excluded_patients.tsv`, `heldout.jsonl`, `contamination_requests.jsonl`,
`civicfact_pairs.jsonl.gz`, `horak.jsonl`. `freeze.json` records the v3 and v4 counts per slice
(`per_slice_v3`, `per_slice`). Reasons, each a rule applied to every variant:

- **Conditional group.** CIViC Resistance / Reduced Sensitivity items (Supports) on a complex
  molecular profile with " AND " ("EGFR T790M AND EGFR C797S", also "AND NOT") leave the
  resistance triples and form `therapy.conditional_resistance` (variant, cancer type, therapy,
  the profile, `other_alterations` as CIViC writes them, evidence ID, cancer-type match, match
  level). "A OR B" profiles are alternatives and stay triples. This is the collector's therapy
  rule (such items are `not_assessed` lines that say why).
- **Therapies whole.** Each triple carries `therapy`, the normalized therapy entry as the
  collector writes it (`tools.drugs.civic_therapies`: a CIViC combination or sequential regimen
  is one entry, substitutes are separate entries; FDA rule-table drugs normalized); `drug` holds
  the same value for readers of v3 records.
- **MaveDB.** Score rows match the protein change written bare or with the target gene as prefix
  ("KRAS:p.Gly12Asp"; another gene's prefix does not match), a row needs a numeric score, and only
  score sets whose target is the gene count. The tool (`mavedb_lookup` code version 2) applies the
  same matching rule; its version 1 missed every gene-prefixed table (KRAS G12D, EGFR T790M).
- **FDA.** One label per active drug (`tools.drugs.product_drugs`: salt forms and excipients such
  as hyaluronidase dropped; NDA/BLA first, newest, then the smaller set ID), the identity the tool's
  label index uses: TECENTRIQ HYBREZA and OPDIVO QVANTIG are the same drugs as TECENTRIQ and OPDIVO,
  RYBREVANT FASPRO as RYBREVANT, erlotinib hydrochloride as erlotinib. A gene-level mention after
  "non-resistant" does not cover EGFR T790M or C797S (`fda_qualifier_exclusions` in
  configs/benchmark.yaml; the tool's hand-reviewed rule in configs/fda_labels.yaml).

Counts v3 → v4 per slice (`per_slice_v3` → `per_slice`):

| Slice (variants) | Triples | Same cancer type | Conditional (same) | FDA records | MaveDB sets (variants found) |
| --- | ---: | ---: | ---: | ---: | ---: |
| dev (20) | 9 → 7 | 7 → 5 | 0 → 0 (0) | 5 → 5 | unchanged (3) |
| pilot (20) | 82 → 68 | 48 → 41 | 0 → 6 (4) | 24 → 21 | unchanged (5) |
| test (310) | 169 → 131 | 39 → 37 | 0 → 19 (2) | 146 → 138 | unchanged (20) |

FDA records removed: pilot 1 codon (TECENTRIQ HYBREZA, BRAF V600M), 1 wild-type (OPDIVO QVANTIG,
EGFR T790M), 1 gene-level (afatinib "non-resistant EGFR mutations", EGFR T790M); test 1 codon, 4
exon (RYBREVANT FASPRO and erlotinib hydrochloride copies, two variants each), 3 wild-type (OPDIVO
QVANTIG). The other triple changes come from combinations counted once (dev: cetuximab +
chemotherapy). CIViC items, ClinVar, Hotspots, gnomAD and literature records are unchanged; the
MaveDB reference was already right (it read the gene prefix) and the stricter rules changed no
record. Report set (pilot + test, 330 variants): triples 251 → 199, same cancer type 87 → 78,
conditional 25 (6 same cancer type), FDA 170 → 159.

