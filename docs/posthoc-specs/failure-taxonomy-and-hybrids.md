# Post hoc follow-ups to the multi-agent arm (added after the multi-agent addendum)

Written by the authors on 2026-11-29 (quoted exactly, with names and internal labels neutralized):

> "Decisions (the authors): (a) Keep the full unsupported-sentence list gitignored. After the
> failure taxonomy, add a stratified sample of about 50 entries (by failure category) to docs, with
> one quoted sentence at most per literature line. (b) Add a note to arm 6's Horak result in
> the multi-agent results: its score reflects that agent outputs have no "not found" channel, so OP4 is never
> credited; see (3) below. (c) Keep the pre-specified literature diagnostic unchanged. In this step, add
> a corrected version that reads CIViC's article-ID field, labeled post hoc.
>
> Next: post hoc follow-ups (added after the multi-agent addendum). Label everything as post hoc and change
> nothing in arms 1–6 or in earlier results.
> (1) Failure taxonomy of every arm-6 sentence the judges did not mark supported, on all test
> runs. Classify each by code plus the judges' reasons: cited record cut from the judge's view by
> the size cap / writer added words not in the cited evidence / wrong record cited / parse
> failure. Hand-check a random sample of 30 against the categories and report the agreement.
> (2) Two hybrid arms on the 139-variant subset, run 1. 6+V: arm 6's evidence lines put through
> the summary pipeline's verifier and one revision round (frozen v4 prompts). C+W: the collector's (arm 4's) saved
> lines put through arm 6's frozen writer. Build only the adapter they need, test it on dev
> first, and report the projected cost before any test call. Judge both with Gemini and Opus, using the frozen judge prompt.
> (3) No new calls: a "gathered evidence" correctness score for arms 2 and 6. It credits OP4
> whenever the arm's saved tool calls include a gnomad_lookup that returned not_found, whether or
> not a line cites it. Compute it on the Horak set (arm 2 from the main test runs, arm 6 from the multi-agent runs) and on the
> test-slice correctness reports. Keep the primary "reported evidence" score unchanged and show
> both side by side, with the number of variants whose class changes. Confirm that arms 1, 3, 4
> and 5 are unaffected.
> Report (1) and (2) next to arms 3, 5 and 6 on the same 139 variants: citation support under
> both judges, plus the size-cap-excluded figure. Report it after the multi-agent results."

Notes: Gemini judging finished by 17:45 Chicago on Mon Nov 30 with the deadline helper. The hand
check of 30 was done by the LLM coding assistant, not from the authors' hand-audit sheets. Run
labels `s13b-*` (data identifiers).

## How it is done (implementation notes by the LLM coding assistant)

- Arm numbers: 7 = 6+V, 8 = C+W (`src/veritum/arms/hybrids.py`, `veritum arms hybrid`).
  Arm 7 is judged like arm 6 (the tool outputs its lines cite) and arm 8 like arms 3 and 5 (the
  cited lines).
- Judging arms 6, 7 and 8 together on the 139 variants of run 1, so arm 6's saved answers are
  cache hits and arm 7's unchanged sentences reuse arm 6's verdicts (the judge's reuse rule).
- (1), (3) and the corrected literature diagnostic: `analysis/posthoc_team_failures.py`, from saved outputs only.
