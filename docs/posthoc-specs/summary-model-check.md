# Summary-model robustness check with Gemini (post hoc; Gemini done by 17:45 Chicago, Mon Nov 30)

This check is added after the main
results and is reported as such. It must not change the frozen system's behavior with Claude.

## Why

Reviewers are likely to ask whether VERITUM's results depend on Claude. The authors (Nov 28,
the LLM coding assistant's recommendation): run the summarizer and verifier with Gemini on a subset of test
variants, judged by Opus (a model never grades its own family's writing here). Not in this check:
running VeriVar itself (needs an OpenAI key and adapter work; arm 3 follows VeriVar's design and
VeriVar's published Horak-70 numbers are already compared), and Opus judging of runs 2–3 of the main test runs
(decided during the write-up).

## Part A — model robustness (what to do)

1. **Model switch.** Let the summary pipeline (summarizer, verifier, revision round) run with a
   different model, chosen in config, with the frozen v4 prompts word for word. Only the API
   plumbing may differ (e.g. how structured output is requested); record any such difference.
   Claude remains the default. Regression: with Claude selected, a dev report's prompts and
   inputs are byte-identical to the frozen system's (no paid call needed for this). Tag
   `v1.0.3-robustness`.
2. **Subset.** 50 test variants drawn at random from the 310 (seed recorded), using the saved
   arm-4 reports of the main test runs, so the evidence is exactly what Claude summarized in run 1. No new collector
   run on test variants.
3. **Run once** with `gemini-4-carbon`: arm 3 (summary and rule checks, no verifier) and arm 5
   (summary, verifier, one revision round). Batches where possible. Run labels `s10b-gemini-*` (data identifiers).
4. **Judge with Opus** (frozen judge prompt v2), run 1 only. Compare on the same 50 variants with
   the Claude arms 3 and 5 of the main test runs, run 1, Opus verdicts (already saved; no new judging for Claude).
5. **Report** for Gemini vs Claude on the 50 variants: citation support (Opus) for arms 3 and 5
   with paired bootstrap intervals; rule-check pass rates; verifier flags and claims kept vs
   arm 3; sentences per summary; must-not-miss lines cited (same-cancer resistance, same-cancer
   FDA approval, conflicts, germline, as in the main results); cost; and every sentence Opus
   did not mark supported, with its cited lines. Label the whole section "added after the main
   results".

## Part B — release fixes (after the Gemini run; no paid calls)

The authors (Nov 28) approved these from the internal data-terms review and the report-viewer findings. Done only after
Part A's Gemini calls had finished, each answer recorded internally (question closed, with the date):
- **certifi:** add it as a dependency and use its certificate bundle for `veritum data setup`
  downloads (the UCSC certificate failure on macOS); update the README (drop the manual
  workaround) and uv.lock. Retest the UCSC download.
- **AlphaMissense:** full citation (Cheng et al. 2023, Science) and the CC BY 4.0 notice in the
  README and the viewer footer.
- **openFDA:** the openFDA credit line in the README and the viewer footer.
- **CIViC-Fact:** record the rule: results report aggregate numbers only, and no pair text
  goes into the paper or supplement without its article's attribution.
- **NOTICE:** add a NOTICE file with the Apache-2.0 attribution that `tools/avi.py` refers to.
The other data-terms questions stayed open at that point. Frozen evidence and prompt behavior must not change
(dev regression).

## Timing

All Gemini calls finished by 17:45 Chicago, Mon Nov 30 (standard-API sends only as the existing
fallback for a late batch).

## Done when (report each)

- [ ] Model switch with the frozen prompts; Claude default unchanged (regression); tagged.
- [ ] 50-variant subset (seed); Gemini arms 3 and 5 run once; Opus judged.
- [ ] Comparison table with intervals and the listed measures; every unsupported sentence listed;
      section labeled as added after the main results.
- [ ] Part B release fixes done after the Gemini run; the four data-terms questions closed;
      certifi added and the UCSC download retested.
- [ ] No test-slice collector run; tests pass.
