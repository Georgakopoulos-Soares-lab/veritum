# Multi-agent selector check (post hoc; added after the single-agent selector)

The authors (2026-11-29): "is option 2 comparable with what we
just tested for single agent? if yes go with that option". Option 2 is a fresh multi-agent
selector built like arm 9. Then arm 9 against it isolates one agent against five specialists,
with everything else the same: agents select records, code writes the lines, the frozen summary pipeline writes
the summary.

Post hoc and exploratory: label it so everywhere. Change nothing in arms 1–9, the frozen code
(tags `v1.0.2-frozen`, `v1.1-multiagent`, `v1.2-selector`), the scorer or earlier results.

## Design (arm 11, "five specialists select, code writes")

1. **Selection (five LLM agents per variant).**
   - The agents are arm 6's specialists: knowledge, literature, predictions, therapy and tumor
     context (the last only with a sample ID).
   - Each keeps its frozen `v1.1-multiagent` system prompt up to its answer section, word for
     word, plus its own tool subset (with `tool_output_page`), model (Claude Sonnet 5.5),
     settings (16k max tokens, effort medium), 25-turn cap and size cap with paging.
   - The answer section is arm 9's frozen selector answer section (`v1.2-selector`, round-2
     text), adapted per specialist only as far as its tools require:
     - the knowledge_batch bullet becomes a paging bullet (no specialist has knowledge_batch);
     - the calibration bullet goes to the predictions specialist only, the literature bullet to
       the literature specialist only, and the gnomAD batch-citation sentence to predictions
       only;
     - "Do every step of the work plan, the literature tools included" becomes "Do every step
       of your task".
2. **Writing (code).** There is no writer.
   - The specialists' selections are pooled and deduplicated by record (first specialist in
     arm 6's role order wins; duplicates are counted).
   - They are rendered by arm 9's replay renderer (the collector's builders on the agents'
     logged calls, `arms/selector.render`, unchanged), with the same drop and gap rules.
3. **Summary and checks (frozen summary pipeline).** Arm 11 is the summary pipeline with the verifier (as arm 5). Arm 11a is the
   first summary (as arm 3), stored as arm number 12.

## Parts and stop points

**Part A: dev (20 dev variants, run 1, Messages API).** Build, test, run once. Up to two tuning
rounds, answer section only, each recorded. Report the same diagnostics as arm 9, next to arm 9
t2 and arm 4:
- records in tool outputs / selected / in lines, by source;
- drops, renderer gaps, lines per section;
- turns, tool calls and cap hits per agent;
- cost per variant-run.

**First stop point.** Report Part B's projected cost. Say whether Gemini judging can finish by
17:45 Chicago on Mon Nov 30. Wait for the authors' approval before any test call. Then freeze and
tag the prompts, as for the single-agent selector.

**Part B: test (only after approval).** The 139 test variants of `s13_subset.tsv`, run 1,
batch, both judges, the same measures as arm 9. Paired comparisons of arm 11 against arms 9, 6
and 5.

## Rules

- No judging on dev. Run label prefix `s14b-*` (data identifiers).
- No excluded data.

## Addendum: Part B fixed at the first stop point (2026-11-29, before any test call)

The authors' decision at the first stop point (Nov 29): "Approve all five".
Part A was recorded internally. This addendum is committed and tagged
(`v1.3-multiselector`) before any test call.

- **Frozen prompts.** The untuned arm-11 specialist prompts (no tuning round was used). Their
  sha256 hashes are pinned by
  `tests/test_multi_selector.py::test_arm11_prompts_are_frozen`:
  - knowledge `aa34c1dc…0c72`
  - literature `5608abc2…8a8c`
  - predictions `a7bc8f71…1e36`
  - therapy `8b444b85…28c8`
  - tumor context `f5b76868…b1a0`
- **Variants.** The 139 test variants of `data/benchmark/s4/s13_subset.tsv`, run 1 only.
- **Runs.**
  - Specialists: `veritum arms multi-selector --slice test --confirm-test-slice --subset
    data/benchmark/s4/s13_subset.tsv --out runs/s14b-test/arms --prefix s14b-test --agent-batch
    --chunk 30 --lines-only` (the original command also set a reservation ceiling). Label
    `s14b-test-arm11sel-r1`; chunks of 30 variants.
  - Summary pipeline: the same command with `--from-lines --batch-api` (labels
    `s14b-test-arm11-r1` and `s14b-test-arm11a-r1`). Arm 11a is stored as arm number 12.
- **Judging.**
  - Arms 11 and 11a are judged as arms 3, 5, 8, 9 and 10: each sentence against the lines it
    cites (`SUMMARY_ARMS` += 11, 12; `resolve.evidence_for` sends them to `bundle_evidence`).
  - Frozen judge prompt; both judges; batch APIs.
  - Opus is split by arm (`--split-labels`).
  - Gemini runs in jobs of at most 20 requests, one at a time, with a deadline of 23:30Z on
    Nov 30 (17:30 Chicago).
- **Measures, as for arm 9**, on the same 139 variants, run 1:
  - citation support under both judges, size-cap-excluded support, and paired bootstrap
    differences (frozen `paired_ratio`, 2,000 resamples, seed 6301): 11 vs 9, 11 vs 6, 11 vs 5,
    11a vs 9a, 11 vs 11a;
  - code-retrievable recall overall and by source, and CIViC-cited literature recall;
  - records in tool outputs vs selected vs reported;
  - lines per section, drops and gaps;
  - cost per variant-run, turns and cap hits.
- **Timing.**
  - Part B starts on Mon Nov 30, by about 13:00 Chicago.
  - If the start slips past about 13:30, or Gemini cannot finish by 23:30Z, stop and ask before
    any Gemini call.
