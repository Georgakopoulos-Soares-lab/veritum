# Quick check of a selector arm (post hoc; added after the collector-line check)

The authors (2026-11-29): "lets try a Quick check, single-agent selector". Context: the manuscript's
Limitations say that a design in which agents choose the records and code writes the lines might
close the gap with VERITUM, and that it was not tested. This step tests it once, cheaply. It is
post hoc and exploratory: label it so everywhere, and change nothing in arms 1–8, the frozen code,
the scorer or earlier results.

## Design (arm 9, "agent selects, code writes")

1. **Selection (LLM agent).** Same model, settings, tool server, tool subset, turn cap (25) and
   size cap with paging as arm 2. The prompt keeps arm 2's tool-use rules but asks for no evidence
   lines and no summary: the agent returns the records it judges relevant for the variant, each as
   `(tool_call_id, source, source_record_id)` taken from its own logged tool outputs, in a JSON
   schema. Tell it to select every record that bears on the variant, not a short list.
2. **Writing (code).** Each selected record is rendered by the collector's existing line renderer
   from the record in that logged tool output, so the lines have exactly arm 4's form (section,
   source record ID, cited tool call, cancer-type match, match level). Code drops, and counts, any
   selection whose record is not in the cited call's output. Records whose renderer needs more
   than the agent's call returned (for example, collector post-processing that the tool server
   does not do) are a finding to report, not something to patch around: if this applies to a
   whole source, stop at the first stop point and say so.
3. **Summary and checks (frozen summary pipeline).** The rendered lines go through the frozen summary pipeline:
   summarizer, rule checks, verifier, one revision round (v4 prompts, Claude Sonnet 5.5). Keep
   the first summary as arm 9a (no verifier), the same way arm 3 relates to arm 5, so both can be
   compared on equal terms.

Build only what this needs (an arm-9 runner beside `arms/hybrids.py`, a selector prompt, the
render adapter, tests). Judge arm 9 and 9a like arms 3 and 5: each sentence against the lines it
cites.

## Parts and stop points

**Part A: dev (20 dev variants, run 1).** Build, test, run once. Report: records selected vs
records in the agent's tool outputs vs reference records; selections dropped and why; renderer
gaps by source; turns, tool calls and cap hits; cost per variant-run; one example report.
Prompt tuning on dev only, at most two rounds, each recorded.
**First stop point:** report to the authors with the projected cost of Part B. Then freeze the selector
prompt (sha256), commit an addendum to this specification that fixes Part B's runs, measures and
comparisons, and tag it before any test call.

**Part B: test (the 139 test variants with code-retrievable reference records, run 1).** Run
arm 9 (and 9a from its first summaries). Judge with both judges (frozen judge prompt; Gemini and
Opus). Report beside arms 2, 3, 5, 6 and 8 (C+W) on the same 139 variants, run 1:
- citation support under both judges (paired bootstrap, 2,000 resamples, seed 6301, as before);
- code-retrievable recall overall and by source, and CIViC-cited literature recall;
- records selected vs in tool outputs vs reported (the multi-agent diagnostic, for arm 9);
- cost per variant-run, turns, cap hits; size-cap-excluded support for completeness.
No stability measure (one run) and no Horak run.

Report it in a new section ("Selector arm, post hoc"). Stop and report.

## Timing and rules

- Run labels `s14-*` (data identifiers); batch API where possible.
- Finish all Gemini judging by 17:45 Chicago on Mon Nov 30 with the deadline helper; if a batch
  would miss it, stop and ask.
- No excluded data (COSMIC, OncoKB, GENIE, Hartwig, POG570, controlled-access TCGA data).

## Done when

- [ ] Part A report and first-stop-point decision
- [ ] Addendum and tag before any test call
- [ ] Part B results reported; tests pass
- [ ] Plain-language summary: does letting code write the lines close the gap when an agent
      chooses the records?

## Addendum: Part B fixed at the first stop point (2026-11-29, before any test call)

The authors' decision at the first stop point (Nov 29): "Freeze, run Part B". Part A was recorded
internally. This addendum is committed and tagged (`v1.2-selector`) before any test
call.

- **Frozen selector prompt.** Round 2, sha256
  `a0deae86c4f2a8529592d4ca5e11c41800a8437ad546fb60f42d28fdc1a42c32`, pinned by
  `tests/test_selector.py::test_selector_prompt_is_frozen`. The render adapter
  (`arms/selector.py`) and the summary pipeline are as in Part A.
- **Variants.** The 139 test variants of `data/benchmark/s4/s13_subset.tsv` (sha256
  `df66796b…a192`), run 1 only. No Horak run and no stability measure.
- **Runs.** One command:
  `veritum arms selector --slice test --confirm-test-slice --subset data/benchmark/s4/s13_subset.tsv
  --out runs/s14-test/arms --prefix s14-test --agent-batch --batch-api`. This runs the selector
  on lockstep batches and the summary pipeline on Message Batches, with labels `s14-test-arm9sel-r1`,
  `s14-test-arm9-r1` and `s14-test-arm9a-r1`. Arm 9a is stored as arm number 10.
- **Judging.** Arms 9 and 9a are judged as arms 3, 5 and 8: each sentence against the lines it
  cites, with all fields (`SUMMARY_ARMS` += 9, 10; `resolve.evidence_for` sends 9 and 10 to
  `bundle_evidence`; no other scorer line changes). Frozen judge prompt; both judges (Gemini,
  Opus); batch APIs.
  - Labels: `s14-test-judge-gemini` and `s14-test-judge-opus`.
  - Gemini runs in jobs of at most 25 requests, one at a time, with a deadline of
    2026-11-30 17:45 America/Chicago.
- **Measures, beside arms 2, 3, 5, 6 and 8 (C+W) on the same 139 variants, run 1** (saved results and judgments of the main test runs, the multi-agent runs and the hybrids;
  nothing is re-run):
  - citation support under both judges, with paired bootstrap differences (frozen
    `paired_ratio`: 2,000 resamples, seed 6301): 9 vs 5, 9 vs 6, 9 vs 8, 9a vs 3, 9 vs 9a;
  - code-retrievable recall, overall and by source, and CIViC-cited literature recall;
  - records in the agent's tool outputs vs selected vs reported (the multi-agent diagnostic,
    for arm 9);
  - cost per variant-run, turns and cap hits;
  - size-cap-excluded support, for completeness.

