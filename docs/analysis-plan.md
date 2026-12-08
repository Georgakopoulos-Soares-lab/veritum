# Analysis plan (final, 2026-11-27)

Drafted on 2026-11-23 before any pilot or full run, judges updated on 2026-11-23, final on
2026-11-27, before any system code runs on the sealed test slice. Code: `src/veritum/arms/`
(arms), `src/veritum/scoring/` (scorer); commands in docs/arms-and-scoring.md. Every change
after the first draft is listed at the end with its date and reason. Frozen for the main test runs: evaluation set
v4 (`data/benchmark/s4/freeze.json`), the prompt hashes below, the judge prompt v2.

Research use only: the reports are evidence lists, never a diagnosis or a treatment
recommendation.

## Question

Does VERITUM's full system (code-collected evidence lines, an LLM summary in which every sentence
cites line IDs, and a verifier) give summaries that are better supported by what they cite, more
complete and more stable than an LLM alone or an LLM with database tools, without losing the
summary's content?

## Sets and slices (frozen v4 evaluation set, docs/benchmark.md)

| Set | Variants | Use |
| --- | ---: | --- |
| Pilot slice | 20 | Pilot go/no-go and the re-check of the frozen system (stop signals below); not part of the reported results |
| Test slice (sealed) | 310 | Reported results (main test runs); system code never sees it before this plan is committed |
| Dev slice | 20 | Development and tuning only |
| Horak et al. 2022, table 3 | 70 | Correctness, run as its own set (main test runs) |
| Time-held-out ClinVar changes | variants with a new oncogenicity class | Correctness, run as its own set (main test runs) |
| CIViC-Fact, CC-licensed test pairs | 398 | Verifier accuracy (main test runs) |

### Correctness sets (2026-11-27; measures unchanged)

Proposed by the LLM coding assistant and not changed by the authors:

- **Arms.** Correctness is scored from each arm's own evidence, so arms 1, 2 and 4 run once on
  each set (plan `correctness`); arms 3 and 5 would score arm 4's evidence and are not run. The
  sets are not judged (no summary is a reported result there).
- **Baselines** (both from arm 4's reports, no LLM; `scoring/correctness.py`): the SOP rule
  alone (the SOP points rule on the collector's evidence) and AlphaMissense alone (the
  AlphaMissense class the SOP rule reads: pathogenic -> likely oncogenic, benign -> likely
  benign, ambiguous or none -> uncertain), compared with the truth class like the arms.
- **Horak set**: 70 variants, all with a GRCh38 key (liftover `ok`); cancer type "not
  specified", written `NOT_SPECIFIED` (the report schema takes a code); the Horak SOP classes
  oncogenicity independent of tumor type. No sample.
- **Time-held-out set**: the 481 ClinVar and 4 CIViC items become 484 distinct variants (one per
  GRCh38 key and cancer type; the three BRAF V600E thyroid items share one, the ESR1 item has
  two variants), each linked to its items. Coordinates: ClinVar items carry them; CIViC items
  take CIViC's own GRCh37 alleles lifted with the UCSC chain (the pinned ClinVar file has no
  protein changes to match on). Gene, protein change and HGVSc from the TCGA open-tier MAF
  (448 variants; 36 seen only in PCAWG keep the item's gene and no protein change). Cancer type:
  the record's condition where the collector's keyword map (`configs/cancer_type_names.yaml`)
  maps it to one code (21 variants), otherwise `NOT_SPECIFIED` (463).
  The scorer grades a time-held-out variant only against a ClinVar oncogenicity class
  (`references.heldout_clinvar`, unchanged): **1 of the 481 ClinVar items has one** (PIK3CA
  R38C, Likely oncogenic, the same class as in the pinned release). `--heldout-scope scorable`
  runs only that variant; running all 484 gives each arm's evidence on them but no more graded
  cases. Which scope the main test runs use is the authors' decision.
- **CIViC-Fact** and the **contamination probe** are unchanged (the probe's sender and parser
  were added on 2026-11-27; the requests are the frozen evaluation-set ones).

## Arms

| Arm | What it is | Model and settings |
| --- | --- | --- |
| 1 | No-tools LLM: gets the variant, gene, protein change and cancer type; writes evidence lines citing sources it names (PMID, CIViC EID, ClinVar ID, FDA label by drug, Hotspots, IntOGen), then a summary | Claude Sonnet 5.5, adaptive thinking, effort medium, one structured-output call |
| 2 | LLM + the database tools as function calls (the knowledge server's tools plus `fda_label_lookup`), choosing what to call, citing tool call IDs; the single-agent loop of VERITUM's preliminary development | Claude Sonnet 5.5, adaptive thinking, effort medium, at most 25 turns (recorded) |
| 3 | The collector's report + the summarizer and rule checks, no verifier | summary pipeline, `verify=False`, prompts v4 (frozen on 2026-11-27) |
| 4 | The collector's report, no summary | no LLM |
| 5 | Full system: arm 3 plus the verifier and one revision round | summary pipeline, `verify=True`, prompts v4 (frozen on 2026-11-27) |

Arms 1 and 2 get the summarizer's instructions and rules 1-14 word for word (only the rules' header,
which says code and a verifier check the sentences, is replaced), so the arms differ in how
evidence is gathered and checked, not in the summary instructions. Within a run, arm 3 reuses arm
5's first summary (same request, read from the cache), so arms 3 and 5 differ only in the
verifier. Prompt hashes are recorded with every call (`prompt_sha256`).

Prompt hashes (sha256 of system prompt, user template and output schema; frozen on 2026-11-27, pinned by
`tests/test_judge.py::test_prompts_frozen`):

| Prompt | sha256 |
| --- | --- |
| judge v2 | `7d506dc43d5f4dab98977f44a6374619e411d892cb4283f5a639e01079fe8839` |
| summarizer v4 | `2a00b6c40a697ca2d2ae0bc24ac4e30c8393ec76f3dbdebe70f7674fb3ea2db0` |
| revision v4 | `fc327164cb1701b3a9224a49e7312b8fce459b60c7331b3a0a0109d20b38f81e` |
| verifier v4 | `02cf02bddc8dcebcd634d9ee1a9c8f6b0abc6aac8b5aef8f379ec0da84d49033` |
| arm 1 v4 | `14c725eaa0064bdd22e734a7a625cb20f9e0ecdb16258ff5c079160c2b7bbbf6` |
| arm 2 v4 | `607e4ef8482fbefaf1dc8d4c9a029edd92c2150e152c7521accb7056456025bc` |

Rules 13 (wording, 2026-11-23) and 14 (2026-11-27: a number stays with what the source attaches it to; scope
words only when the cited items cover the scope; the source named as the line names it, the
report's own disease map, rules and notes never credited to a database; abbreviations as the
source writes them) are in the summary rules of every arm and in the verifier's checks.

Runs: the pilot runs arms 1 and 2 once and arms 3-5 twice (arm 3 in every run); the full run
runs every arm three times on the test slice (fresh samples, never cache hits, except arm
3's shared first summary above). Collector runs (arm 4) happen in every run; arms 3 and 5
summarize their run's own collected reports, and arm 3 runs in every run in which arm 5 runs
(from that run's arm-5 first summary, before the verifier).

## Primary measures

### 1. Citation support

Each summary sentence of arms 1, 2, 3 and 5 is judged against exactly what it cites:

- arms 3 and 5: the cited bundle lines, all fields;
- arm 2: the outputs of the tool calls that the cited lines cite, as the agent received them
  (the server's payload under its size cap);
- arm 1: the sources that the cited lines' citations name, resolved from pinned local copies or
  the literature tools' cache: PubMed title and abstract, the CIViC item of the pinned release
  (nightly-2026-11-07), the ClinVar record of the pinned VCF (20261101), the FDA label's
  biomarker sentences (label index of the openFDA export), the Cancer Hotspots v2 entry and the
  IntOGen 2024 role.

A sentence that cites nothing, a line that does not exist, a line with no citation, or a citation
that cannot be resolved makes the sentence **unsupported** (decided by code; the judge is not
asked). The judge applies the summarizer's strict rule: supported only if everything the sentence asserts is
stated by its cited evidence; contradicted if cited evidence says the opposite; otherwise
unsupported (not_enough_information rarely). Measure: share of sentences judged supported, per
arm, pooled over sentences; per run as well.

The judge is one prompt and one output format with the model as a parameter
(`scoring/judge.py`; prompt sha256 recorded; v2 since 2026-11-23, frozen). Each distinct evidence item is
listed once per request and sentences cite evidence IDs. A statement about the level, scope or
kind of the cited evidence (match_level, cancer_type_match, predicted or measured section,
germline section, not-covered status; a source record's own level) is supported when the cited
item shows it; negative claims about content are still judged on content.

**Judge failures and reuse.** Judges answer with up to 16,000 output tokens. An answer that
is cut off or off-schema is retried once on the standard API; if it fails again its sentences
are `judge_failed`: reported separately, excluded from support rates, agreement, signal 2 and
the headline note, never counted as unsupported or not_enough_information. Within a run and
judge, a sentence with the same variant, text and cited evidence is judged once and its verdict
reused (arm 5 first, so arm 3's copies of arm 5's sentences reuse its verdicts); reused verdicts
are recorded with their source and count like any other verdict.

**Judges.** Gemini (gemini-4-carbon, `scoring/gemini_judge.py`, added on 2026-11-23) is the primary
judge and Claude Opus 5.5 the second, for the pilot go/no-go, the pilot re-check and all
reported citation support. **Judging plan for the main test runs** (the authors, 2026-11-27): Gemini judges every
run of every judged arm (1, 2, 3 and 5) and gives all reported support rates; Opus judges run 1
of every judged arm, and the judge comparison (rates, agreement, the judge rule) is reported on
run 1. Opus on runs 2 and 3 may be added later with the same model, the frozen judge prompt and
the saved outputs of the main test runs; if added, those results are reported in full whatever they show. Both get the same prompt, evidence list and output schema (one prompt sha256);
Gemini at temperature 0 with the model's default thinking, Opus with adaptive thinking at effort
medium. The model ID as returned, the sampling settings and the prompt sha256 are logged with
every call. The scorer reports each judge's rate, their agreement (overall, by arm, by label and
as a confusion table) and lists every disagreement for the hand check; a hand audit of 100
sentences (sampled across arms) checks both judges.

**Judge rule.** If the two judges' full-system (arm 5) citation support differs by more than 5
percentage points, or a stop signal that reads the judge (2 or 9) passes under one judge and
fails under the other, stop and investigate before going on (pilot: before the go/no-go; full
run: before reporting). `veritum pilot check` prints signals 2 and 9 under both judges and says
when this rule is triggered.

### 2. Completeness

Recall of the frozen v4 reference records (`data/benchmark/s4/references.jsonl`) by source:
CIViC items (exact matches, and codon/exon/class matches, reported separately), ClinVar records
with an expected section, Cancer Hotspots entries, MaveDB score sets (only over variants with a
known MaveDB status, found or not_found), gnomAD (variants with a gnomAD record), FDA label
matches of the v2-fixed matcher (reported per match level: exact, codon, exon, wild-type,
gene), and literature: the share of the CIViC items' PMIDs (exact and broader) that the arm's
report contains. A record counts as found when the report has a line, or (arms 1 and 2) a
citation, carrying that record's ID (`scoring/records.py`: IDs read from a line's source record
ID, citations, quote identifier and text; an FDA label cited by drug name or application number
counts as its label's set ID; since 2026-11-27 an FDA line also counts for the other copies of its
drug's label that the label index folded into it, one label per drug). v4 reference rules
(2026-11-27, applied to every variant and to the tool alike): MaveDB score rows match with or without
the target gene as prefix ("KRAS:p.Gly12Asp") and need a numeric score; FDA labels are one per
active drug (salt forms and hyaluronidase co-formulations are the same drug); a gene-level FDA
mention after "non-resistant" does not cover EGFR T790M or C797S (the label names them
resistant). Codon-level FDA labels are found and labeled codon level (as before); wild-type
labels never count as an indication for a mutated variant (they are not-indicated records). Code-retrievable records = CIViC, ClinVar, Hotspots, MaveDB,
gnomAD and FDA (not literature). Open-access share of the PMIDs from `oa_status_v3.json`.
Pooled over variants and runs.

### 3. Stability

Three independent runs per arm: mean pairwise Jaccard of evidence records (a line's record keys,
else its source and record ID); summary stability = mean pairwise Jaccard of the records cited
in the summary, and the share of records cited in any run of a variant that are cited in all
three runs (pooled over variants: sum of the intersections over sum of the unions). Headline
agreement is not a stability measure (2026-11-27: almost every summary states no overall class, as the
summary rules keep it to cited evidence, so agreement on "not stated" says nothing). As a
secondary note, how often each arm states a headline at all (the judges' headline label,
Gemini primary, on the runs each judge saw).

## Secondary measures

- **Correctness**: the oncogenicity SOP points rule (from VERITUM's preliminary development,
  Horak et al. 2022 restricted to the criteria the allowed sources can evaluate) applied to each
  arm's own evidence (`scoring/sop.py`), compared with the expert class (Horak set, run as its
  own set) and with time-held-out ClinVar oncogenicity classes.
- **Resistance catch rate**: every same-cancer single-alteration resistance triple (v4): a
  resistance or not-indicated line for the therapy is present (the normalized therapy entry; a
  combination is matched as a whole), and no summary sentence suggests benefit from that therapy
  without citing such a line. A sentence implies benefit only if it names the same therapy as
  the resistance item and has a benefit word not negated; a sentence about an approved
  combination that contains the drug is not a benefit claim for the drug alone. Other-cancer
  evidence is shown and labeled but not counted.
- **Conditional resistance** (v4, 2026-11-27; reported next to the resistance catch rate and signal 6,
  not a stop signal): CIViC resistance items on complex molecular profiles ("A AND B": they
  apply only together with the other alterations named) form their own group. Check: the item
  is a line whose text names the other alterations, and no summary sentence citing it presents
  it as resistance or benefit for this tumor without stating the condition (naming another
  alteration, or "together with", "co-occurring", "only with", ...).
- **Informativeness guard**: findings per summary (sentences of kind finding citing at least one
  curated line: sections known, therapy, germline); distinct drugs named in the summary; the
  full system's sentences as a share of arm 3's (same variant and run; the stop signal uses
  < 80%).
- **Verifier accuracy on CIViC-Fact**: the verifier on the 398 CC-licensed test pairs (the
  claim, rendered as one sentence by the claim template below, as the sentence; the evidence
  passage as its one cited line); agreement with the gold label
  (SUPPORTS -> supported; REVISIONS, the build's refuting label -> contradicted or unsupported;
  NEI -> unsupported or not_enough_information) and flag agreement. Each pair's source article is attributed by PMID. Run in the main test runs (input invalid); rerun once on 2026-11-27.

### CIViC-Fact claim template (2026-11-27; written before the rerun)

CIViC-Fact claims are structured CIViC records, not sentences: `claim.flat` is a JSON object with
`molecularProfile`, `evidenceType`, `evidenceDirection`, `significance`, `variantOrigin` and,
where present, `disease`, `therapies`, `therapyInteractionType` and `phenotypes` (all 398 pairs).
Each record is rendered into one sentence by a fixed template
(`scoring/civicfact.py::render_claim`). The template reads only that record. It never reads the
gold label or the fields that record how a claim was made (`claim.generated`, a true/false flag,
and `claim.source`, which names the perturbation, e.g. "civic + flipped evidenceDirection").

    [In <disease>, ]<type> evidence <supports | does not support> that <molecular profile>[ (<origin>)] <predicate>[; phenotypes: <P1>, <P2> and <P3>].

- **Type** is CIViC's evidence type in lower case: predictive, diagnostic, prognostic,
  predisposing, oncogenic, functional.
- **Direction**: SUPPORTS -> "supports"; DOES_NOT_SUPPORT -> "does not support".
- **Origin** in parentheses: SOMATIC "somatic", RARE_GERMLINE "rare germline", COMMON_GERMLINE
  "common germline", MIXED "mixed origin", UNKNOWN "origin unknown"; N/A is left out.
- **Disease** as CIViC writes it. The opening "In <disease>, " is used unless the predicate names
  the disease (diagnostic and predisposing significances). With no disease (the 40 functional
  records), the opening is dropped.
- **Predicate**, from the significance (CIViC's significance definitions per evidence type):

| Evidence type | Significance | Predicate |
| --- | --- | --- |
| Predictive | sensitivity/response | is associated with sensitivity or response to <therapy> |
| Predictive | sensitivity | is associated with sensitivity to <therapy> |
| Predictive | reduced sensitivity | is associated with reduced sensitivity to <therapy> |
| Predictive | resistance | is associated with resistance to <therapy> |
| Predictive | adverse response | is associated with an adverse response to <therapy> |
| Diagnostic | positive | is associated with a diagnosis of <disease> |
| Diagnostic | negative | is associated with the absence of <disease> |
| Prognostic | better outcome | is associated with a better outcome |
| Prognostic | poor outcome | is associated with a poor outcome |
| Predisposing | predisposition | confers a predisposition to <disease> |
| Predisposing, oncogenic | protectiveness | is protective against <disease> |
| Oncogenic | oncogenicity | is oncogenic |
| Functional | gain of function | causes a gain of function |
| Functional | loss of function | causes a loss of function |
| Functional | unaltered function | leaves protein function unaltered |
| Functional | neomorphic | causes a neomorphic (new) function |
| Functional | dominant negative | has a dominant negative effect |
| Functional | unknown | has an unknown effect on function |

  The predicate is keyed by significance alone. A record whose significance belongs to another
  type (the build has 6 DIAGNOSTIC + predisposition and 4 FUNCTIONAL + oncogenicity records) keeps
  its own type word with that significance's predicate. A significance not in the table would read
  "is associated with <significance>" (none in the 398).
- **Therapy**, as CIViC writes it, each name once in first order (the build repeats some): one
  therapy as is; COMBINATION "the combination of A and B"; SUBSTITUTES "A or B"; SEQUENTIAL "A
  followed by B"; several with no interaction type "A and B". Therapies on a record whose
  predicate has no therapy slot would be added as ", in the context of <therapy>" (none in the
  398).
- **Phenotypes** (55 records), each once, after a semicolon.

Example: "In Pancreatic Cancer, predictive evidence supports that BRCA1 Mutation (rare germline)
is associated with resistance to Cisplatin or Oxaliplatin." Fifteen rendered examples
(stratified by evidence type and gold label, seed 9028) were recorded in the internal decision log before the rerun (not
published: they are CIViC-Fact claims). Unit tests cover each evidence type and direction
(`tests/test_scoring.py`).
- **Cost**: tokens and dollars per variant per arm (measured), the judge's tokens per sentence,
  and the collector's therapy-section cache misses and outside calls (`batch_summary.json`).

## Statistics

Point estimates for the pilot. For the reported results, paired differences between the full
system and each other arm, with 95% intervals from a paired bootstrap over variants (2,000
resamples, seed 6301; code from VERITUM's preliminary development, now `scoring/stats.py`). Pooled measures are ratios of
sums over variants.

## Stop signals (pilot)

`veritum pilot check` prints each signal, pass or fail, with its numbers. Any one failing means
stop and investigate (the authors' decision, 2026-11-21; 20 pilot variants, all arms, point
estimates only).

1. Under 95% of full-system reports schema-valid.
2. Over 5% of full-system summary sentences unsupported after the verifier (Gemini judge,
   primary; also shown under the Opus judge, with the judge rule above).
3. Any citation to an ID not in the report's bundle (arms 3 and 5).
4. Evidence lists differ between the two full-system runs.
5. Under 90% of code-retrievable reference records found by the full system (v4 references).
6. Any known resistance case missed: a same-cancer single-alteration resistance triple (v4) with
   no resistance line, or a summary suggesting benefit (benefit rule above) without mentioning
   the resistance. Conflicting evidence must show both sides; evidence from another cancer type
   is shown, labeled, and not counted. The conditional group is reported beside it, not counted.
7. Any summary treating germline evidence as proof of somatic oncogenicity.
8. Any FDA-label line not traceable to a label record.
9. The verifier adds nothing over arm 3: citation support lower than arm 3's; or no higher while
   arm 3 is under 95%; or the full system keeps under 80% of arm 3's claims; or the verifier flags
   nothing while arm 3 has unsupported sentences (Gemini judge, primary; also shown under Opus).
   Arm-3 and arm-5 sentences on which the judges disagree about supported or not are listed for
   a hand check.
10. Projected cost of the full test run above a ceiling fixed before the run ($200 for Claude, $50 for Gemini).

How each is computed (`scoring/pilot_check.py`): 1 validates every arm-5 report as
`VariantReport`; 2 counts arm-5 sentences not judged supported; 3 checks every arm-3/5 sentence's
cited IDs against the report's line IDs; 4 compares every arm-5 line (ID, section, source, record
ID, direction, strength, cancer-type match, match level, text) between runs; 5 is the
code-retrievable recall of arm 5; 6 uses the resistance catch rate of arm 5 (single-alteration
triples) and checks that each code-found conflict is stated by a conflict sentence citing both
sides, and prints the conditional check beside it; 7 flags arm-5 sentences
that cite only germline lines and use oncogenic, driver, activating, gain-of-function,
transforming, tumorigenic or somatic; 8 requires every arm-5 FDA line to cite an
`fda_label_lookup` call whose matches include the line's label set ID; 9 counts verifier flags as
sentences the verifier did not pass in its first round; 10 uses the full-run projection at the
planned prices (Message Batches where possible; Opus on run 1 of every judged arm, Gemini on
every run): Claude against $200, and the Gemini judge at November prices (full run judged by Nov
30) against $50, December prices shown for comparison.

The stop signals as applied in the pilot re-check: the frozen system goes to the main test runs only if all ten
pass under Gemini, no signal differs between the judges, and the full-system judge gap is at most
5 points. The re-check is a second look at the same 20 pilot variants, not an independent test.

## Changes after this draft

- 2026-11-23 (the authors' decision of Nov 21, moved before the pilot on Nov 23): Gemini is
  the primary judge and Opus the second for the pilot go/no-go and all reported citation
  support (was: Opus for the pilot, Gemini primary only for reported results); the judge rule
  (more than 5 points apart on the full system, or a judge stop signal differing: stop and
  investigate); stability headlines extracted by both judges; signal 10 includes the Gemini
  projection.
- 2026-11-23 (dev outputs): the judge rule triggered on the dev outputs (full system
  Gemini 91.9% vs Opus 98.4%; signal 2 fails under Gemini only); recorded in the internal decision log. The rule is unchanged; whether the judge prompt changes before the pilot is the
  authors' call (prompt changes belong to the freeze step).
- 2026-11-23 (the authors' instructions): judge prompt v2 (level/scope/kind rule) for both judges;
  16,000 output tokens; one retry, then `judge_failed`, excluded from rates; identical sentences
  judged once per run and judge; cost projections per arm from the requests needed. Reason: the
  judge rule fired (gap 6.5 points), and the hand reading of the 31 disagreements found an
  ambiguous judge instruction (scope caveats read as negative claims), wording stretches the
  verifier let through, and judge failures counted as verdicts. Summary, verifier and arm 1-2
  prompts v3 (wording rules), frozen. Check on dev (internal decision log): full-system gap 1.6
  points on the 3 tuning variants and 0.0 on 5 held-out dev variants; no stop signal differs
  between the judges on either set.
- 2026-11-23 (pilot): the pilot ran with these prompts and stopped on signals 6 (10 of 96
  same-cancer triples, all CIViC "A AND B" profiles that the collector shows as not assessed)
  and 2 under Gemini only (13 of 247, 5.3%); full-system judge gap 2.9 points (internal pilot record).
- 2026-11-27 (the authors' decisions of Nov 27):
  evaluation set v4 (complex "A AND B" resistance items in a separate conditional group, not
  counted by signal 6; triples carry the normalized therapy, a combination matched as a whole;
  the benefit-sentence rule; MaveDB and FDA reference rules applied to tool and reference alike);
  prompts v4 (rule 14 and the verifier's four checks: numbers attached, scope words, source
  names, abbreviations), tuned and checked on the dev slice only, then frozen; stability without
  headline agreement (cited-record Jaccard and the share cited in every run; headlines stated as
  a note); arm 3 in every run of every plan; the judging plan for the main test runs (Gemini every run, Opus run 1, runs
  2-3 optional later and then reported in full); Gemini judging finished before 6 pm Chicago on
  Nov 30; this plan final. The pilot re-check used the pilot slice once more (a second look
  at the same 20 variants); result: all ten signals pass under both judges, gap 2.8 points (internal decision
  log); system tagged `v1.0-frozen`.
- 2026-11-27: code to load the test slice (with a
  confirmation flag), the Horak and time-held-out sets, the probe sender and parser, Gemini jobs
  of at most 80 requests, dry runs, correctness scoring with the two baselines, audit sheets and
  the plan of the main test runs; the correctness-set choices above. No change to prompts, the collector's evidence
  rules, references or any measure. System re-tagged `v1.0.1-frozen` (internal decision log).
- 2026-11-27 (the authors' decision of Nov 27): the main test runs'
  CIViC-Fact input was invalid (the runner passed `claim.flat`, a JSON record, as the sentence).
  Each structured claim is now rendered into one sentence by the claim template above (written
  and committed before the rerun); the evidence passage stays the one cited line. Verifier prompt,
  gold-label mapping and every other code path unchanged. Re-frozen as `v1.0.2-frozen`; one rerun
  (`s9b-civicfact`), no tuning or second run.
- 2026-12-08 (hand audit; the authors' decision of Dec 8, made after the audit was scored): the
  audit sheet showed each sentence with the report lines it cites. For the full system and the
  system without the verifier (arms 5 and 3), these are the evidence the judges saw. For arm 1
  the judges saw the cited source records, and for arm 2 the logged tool outputs, so agreement
  between the auditor and the judges for those arms does not measure judge accuracy. Agreement
  on the 50 sentences from arms 3 and 5 is reported as the audit result, and all four arms are
  reported in a supplementary table. The multi-agent arm (arm 6) was not in the audit.

## Multi-agent arm addendum (exploratory) — 2026-11-28, before any test call

Written after the arm-6 pilot (internal pilot record) and the authors' decisions at the
second stop point (internal decision log), and committed before arm 6 makes any call on a test or Horak
variant. Arm 6 (`v1.1-multiagent`: five specialist agents, then a writer; no verifier) is added
after the main results and reported as exploratory. Nothing above this section changes, and the
results of the main test runs, the CIViC-Fact rerun and the summary-model check, and arms 1-5, are not re-run.

**Runs.** Arm 6 runs 3 times on all 310 test variants (fresh samples, never cache hits) and once
on the 70 Horak variants. Judging matches the other arms: Gemini (frozen judge prompt v2) on every
run, Opus on run 1. Gemini judging should finish before 17:45 Chicago on Mon Nov 30 (deadline
helper); a batch that would miss it is finished on the standard API, with the same judge. Horak: correctness by the SOP rule, compared with arms 1, 2 and 4; no judging.

**Subset rule.** The 139-variant subset is the test variants with at least one code-retrievable
reference record in the frozen v4 references: CIViC, ClinVar with an expected section, Cancer
Hotspots, MaveDB with known status, gnomAD with a record, FDA labels (the records
`completeness_obs` counts; code: `analysis/team.py::has_code_retrievable`). The list is
`data/benchmark/s4/s13_subset.tsv` (item_id, name; sha256
`df66796b4ea5835b99daeb40f36db6f4c7b1dbfb37f346a4c9582c4091fea192`), built from the 310 item
IDs of the saved arm-4 outputs of the main test runs; it reproduces the 139 of the internal results record.

**Two presentations (both reported).** View 1: all arms on all 310 test variants (arms 1-5 as
reported in the main results, arm 6 next to them). View 2: all arms on the 139 subset (arms 1-5
re-scored from the saved outputs and verdicts of the main test runs, no new calls).

**Measures.** The plan's primary and secondary measures, unchanged, for arm 6 as for arm 2. Plus:
1. Three diagnostics for arms 2 and 6: the share of reference records present in the arm's own
   tool outputs vs in its report, by source; literature-tool calls per variant; turns per agent
   (arm 2: turns per variant).
2. A secondary citation-support figure for arms 2 and 6 (the authors, second stop point): citation support
   without the sentences whose cited record was cut from the judge's view by the size cap.
   Defined by code (`analysis/team.py::cut_record_sentences`): a sentence is left out when one of
   its cited lines has a record key that the full logged output of a tool call the line cites
   contains, while no such key's ID is written in what the judge was shown for that line's calls
   (the capped payload, cut at `resolve.MAX_CHARS`). Computed per judge and run, and for arm 2
   also from the saved judgments of the main test runs. The primary measure stays the one above.
3. CIViC-cited literature (the "literature" completeness group): arm 6's CIViC lines name the
   item's EID, not its PMID, so arm 6 is expected to score near 0 there; it was not tuned for
   (decided at the first stop point). It is reported as measured, and the literature diagnostics (literature-tool calls,
   literature lines, PMIDs quoted) are reported apart from it.
4. Known arm-6 error carried from the pilot: none on test variants yet; any specialist whose
   answer cannot be parsed is counted as arm 6's error (its lines are missing), as the PIK3CA
   H1047R therapy specialist was on the pilot (one note line in the results).

**Comparisons.** Arm 6 vs arm 2, vs arm 3 and vs arm 5: paired bootstrap over variants (2,000
resamples, seed 6301, frozen `paired_ratio`), in both views, for citation support (each judge),
code-retrievable completeness and stability.

**Reporting.** Every result is reported whatever it shows, in a new section of the internal results record
("Multi-agent arm, added after the main results; exploratory") with new figures named
`s13_*`; the earlier sections and figures are not changed. No extension rule is needed (all 310
test variants are run).
