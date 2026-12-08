# Comparison arms and scorer

Code: `src/veritum/arms/` (the five arms and their runner) and `src/veritum/scoring/` (judge,
measures, stop signals, projections). Measures and stop signals: docs/analysis-plan.md.

```
variants (a slice or set) -> arm 4 collector -> arm 5 (summarizer + verifier) -> arm 3 (summarizer, no verifier)
                              -> arm 1 (no tools) -> arm 2 (agent + tools)
saved ArmResults -> judges (Gemini primary, Opus second) -> measures -> scored.json, tables.md -> veritum pilot check
```

## Commands

| What | Command |
| --- | --- |
| Run arms (dev) | `veritum arms run --slice dev --ids A,B,C --plan dev --out runs/s6-dev/arms --prefix s6-dev [--batch-api] [--arm2-batch] [--max-usd X] [--max-total-usd X]` |
| Pilot | `veritum arms run --slice pilot --allow-pilot --plan pilot --batch-api --out runs/s7/arms --prefix s7-pilot` |
| Score | `veritum score run --arms-dir DIR --out OUT [--judges gemini,opus] --judge-label-prefix P [--split-labels] [--batch-api] [--gemini-deadline 12:00] [--max-usd X] [--reuse-from FILE] [--cost-prefix P --max-total-usd X]` |
| Re-score without LLM | `veritum score run ... --reuse-judgments` |
| Stop signals | `veritum pilot check --scored OUT [--judge gemini] [--second opus]` |
| CIViC-Fact | `veritum score civicfact --dry-run`, then `--run --run-label s9-civicfact --out ...` |
| CIViC-Fact rerun (claim template) | `veritum score civicfact --dry-run --run-label s9b-civicfact --examples 15`, then `--run --run-label s9b-civicfact --examples 15 --out runs/s9b-civicfact/results.json` |
| Test slice (main test runs only) | `veritum arms run --slice test --confirm-test-slice --plan full --batch-api --arm2-batch --out runs/s9-test/arms --prefix s9-test` |
| Correctness sets | `veritum arms run --slice horak --plan correctness --batch-api --arm2-batch --out runs/s9-horak/arms --prefix s9-horak` (and `--slice heldout [--heldout-scope all\|scorable]`) |
| Correctness scores | `veritum score correctness --arms-dir runs/s9-horak/arms --out runs/s9-horak/scored` (no judge, no LLM) |
| Gemini on every run | `veritum score run ... --judges gemini --split-labels --batch-api --gemini-batch-size 80 --gemini-parallel-batches 4 --parallel-runs --judge-label-prefix s9-test-judge --gemini-deadline ...` |
| Both judges on run 1 | `veritum score run ... --runs 1 --judges gemini,opus --reuse-from <gemini judgments.jsonl> --split-labels --batch-api` |
| Audit sheets | `veritum score audit-sheets --arms-dir DIR --judgments <run-1 judgments.jsonl> --out OUT [--seed 20261128]` |
| Contamination probe | `veritum bench probe --dry-run`, then `--run --run-label s9-probe --out runs/s9-probe [--chunk-size 100]`; `veritum bench probe-parse` re-parses |
| Dry runs | `veritum arms run ... --dry-run`, `veritum score run ... --dry-run [--run-date 2026-11-30]`: plan only, nothing sent or written |

Plans: `dev` and `full` run arms 1-5 in runs 1-3; `pilot` runs arms 1-5 in run 1 and arms 3-5 in
run 2; `heldout` (the held-out dev check, not the time-held-out set) runs arms 3-5 in runs 1 and
2; `correctness` runs arms 1, 2 and 4 once. Arm 3 is in every run in which arm 5 runs (from that
run's arm-5 first summary, before the verifier). `--arms`/`--runs` override.

Slices and sets (`arms/inputs.py`, `arms/sets.py`): `dev` and `pilot` read `dev.tsv` and
`pilot.tsv` (the pilot needs `--allow-pilot`); `test` (310) is built from the frozen
`manifest.tsv` by the evaluation-set build's batch-row rule (a test checks the rule gives `dev.tsv` and
`pilot.tsv` row for row) and loads only with `--confirm-test-slice`; `horak` (70) and `heldout`
(485 items, 484 distinct variants; `--heldout-scope scorable` keeps the 1 variant whose ClinVar
item has an oncogenicity class) are the correctness sets, with cancer type `NOT_SPECIFIED` where
none applies (docs/analysis-plan.md, "Correctness sets"). A real run writes `<out>/inputs.jsonl`:
one row per variant and, for the correctness sets, the items it came from.

**Gemini jobs.** `--gemini-batch-size N` splits each judge label into Gemini batch jobs of at
most N requests (the main test runs used 80); `--gemini-parallel-batches K` runs up to K of a
label's jobs at once. The request log reserves each job's worst case before submitting it; when
a per-run cost limit is set, a job that does not fit (charged cost + open reservations + its
worst case) waits until one of the label's running jobs is collected, and is refused when none
is running. Each job keeps the deadline rule below.

## Outputs

- `<out>/arm<n>/run<k>/<variant>.json`: one `ArmResult` (report, usage per LLM call, seconds,
  errors, extras such as arm 2's turns and tool uses, arm 5's verifier flags).
- `<out>/arm4/run<k>/batch_summary.json`: collector cache misses per tool, outside calls, the
  therapy section's cache misses.
- `<out>/run_summary.json`: per run and arm, ok/error counts and measured cost.
- `runs/<prefix>-arm<n>-r<k>/llm_calls.jsonl`: one row per LLM call (the summarizer's format for
  arms 3 and 5); arm 2's tool calls in `runs/<prefix>-arm2-r<k>-<variant>/tool_calls.jsonl` and its loop
  state in `runs/<prefix>-arm2-r<k>/arm2/run<k>/`.
- Scored folder: `judgments.jsonl` (every verdict with its reason, headline per summary, judge
  usage), `scored.json` (every table, projections, stop signals), `tables.md`.

## Run labels and cost logs

Request-log run labels are `<prefix>-arm<n>-r<k>` for the arms and `<judge-prefix>-<judge>` for
each judge (`--split-labels`: `<judge-prefix>-<judge>-arm<n>-r<k>`, one per judge, arm and run,
as the pilot and the main test runs use). Claude calls (arms and the Opus judge) are logged in
`runs/costs/claude.sqlite`, Gemini calls in `runs/costs/gemini.sqlite`, one row per request with
its reserved and charged cost (`llm/costs.py`). There is no cost limit by default: `--max-usd`
sets an optional limit per run label (or the environment variable `VERITUM_LLM_MAX_USD`), and
`--max-total-usd` stops the runner before an arm when the charged cost under `<prefix>-` reaches
it. API keys: `ANTHROPIC_API_KEY` and `GEMINI_API_KEY` (environment, else `.env`).

## Arms 1 and 2 output shape

`LLMReport` (`arms/schema.py`): lines with section, source, source record ID, citations,
direction, cancer-type match, match level, therapies and text; summary sentences citing line IDs;
arm 2 also carries every logged ToolCall. The LLM output is parsed, not validated against
VERITUM's rules (the scorer measures them).

## Judge

`scoring/judge.py`: `JUDGE_SYSTEM`, `JUDGE_USER`, `JUDGE_SCHEMA` and `judge_prompt_sha256()` are
the one prompt and format (version v2, frozen: a statement about the level, scope or kind of
the cited evidence is supported when a cited item's fields or record show it);
`JudgeBackend.run(requests)` is the interface; `ClaudeJudge` (default Claude Opus 5.5, effort
medium, adaptive thinking, max 16,000 output tokens, Message Batches with `--batch-api`) is the
second judge. `scoring/gemini_judge.py`: `GeminiJudge` (gemini-4-carbon, the primary judge) sends
the same system prompt, user text and schema through the Gemini client (`llm/gemini.py`, the same
reserve-send-charge request log as the Claude client), at temperature 0 with the model's default
thinking and 16,000 output tokens. The schema goes in
`response_schema` (without `additionalProperties`): the Batch API ignores
`response_json_schema`. Every answer is checked against the full schema; an off-schema or
cut-off answer is an error (never cached; from a batch, re-sent on the standard API). Identical
requests are sent once. Answers are cached in `cache/llm.sqlite`, and each call is a row in
`runs/<label>/llm_calls.jsonl` with the model ID as returned, temperature and prompt sha256. On
the standard API a transient error (429, 5xx) is retried after 15, 60 and 180 seconds.

**Batch deadline** (`--batch-api`): Gemini prices double on 2026-12-01 (UTC). The Gemini judge
submits one batch job and polls it; if the job is not finished at `--gemini-deadline` (default
12:00 America/Chicago today; an ISO time is accepted; `none` turns it off), it cancels the job,
keeps the answers it finished, and runs what is left on the standard API, which sends nothing
after 23:45 UTC so no request is priced on the next day's table. A deadline after that stop is
refused; a deadline already passed skips the batch. `run_batch_with_deadline` is the function.

**Failures.** An answer that is cut off, not JSON or off-schema is retried once on the
standard API (Opus: Messages, cache not read; Gemini: from a batch, the standard re-send is the
retry; on the standard API, one more request). If the retry fails too, the summary's sentences
are `judge_failed`: reported in their own column (`judge_failed`, and per arm in "Judge
requests, reuse and failures"), left out of the support rates, the judge agreement, stop signal 2
and the headline note, and never counted as unsupported or not_enough_information. A valid
answer that omits a sentence is `judge_failed` for that sentence.

**Reuse.** Within a run and judge, a sentence with the same variant, text and cited evidence
(the evidence items as the judge sees them) is judged once (`ReuseIndex`): arm 5 is judged
before arm 3 in each run, so arm 3's copies of arm 5's sentences take arm 5's verdict
(`Verdict.reused_from` names the source). A summary whose sentences are all reused and whose
whole text equals an already judged summary also reuses the headline and sends no request
(`JudgedSummary.requested` false). Repeats inside one summary are judged with it; failed
verdicts are not reused across groups. Projections price each judge per arm from the requests
that scoring needed divided by all of that arm's summaries (`*_all` fields of the judge cost
rows), so reused summaries cost nothing.

**Cost limits (optional).** `--cost-prefix P --max-total-usd X` stops before each judge label
when the cost under `P` in that judge's request log has reached `X`; `--max-gemini-usd Y` gives
Gemini its own limit; `--max-usd X` limits each judge label.

**Scoring with references v4** (docs/benchmark.md): signal 6 and the resistance catch rate count
single-alteration triples only, matched by the normalized therapy entry (a combination as a
whole; `measures.therapy_lines`); a sentence implies benefit only if it names that therapy as a
whole and not only inside a combination (`measures.names_therapy`: a combination of the report's
lines whose drugs are all named, or the drug joined by "+", "plus", "in combination with",
"combined with"). "A AND B" items are checked apart (`measures.conditional_rows`, printed beside
signal 6 and in tables.md, not a stop signal). Completeness counts an FDA line for the label
copies its drug's index entry folded in (`other_set_ids`). Stability (`stability_rows`): evidence
and cited-record Jaccard, the share of cited records cited in every run
(`cited_in_every_run_pct`), and as a note the share of summaries stating a headline
(`headline_stated_pct_<judge>`); no headline agreement. Projections: the full run with Gemini on
every summary and Opus on run 1 of every judged arm (`judge_opus_runs_2_3_usd` prices adding Opus
on runs 2-3 later).

