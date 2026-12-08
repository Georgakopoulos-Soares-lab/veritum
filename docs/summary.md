# Summarizer and verifier

Code: `src/veritum/summary/`.

```
collect -> summarize (LLM) -> rule checks (code) -> verifier (LLM) -> one revision round -> release
```

The LLM writes only the summary sentences and the verdicts. Code chooses the lines, gives the
sentence IDs, runs the rule checks, decides what is kept, revised or dropped, and validates the
released report (`VariantReport`, schema 1.2.0).

## Entry points

| What | How |
| --- | --- |
| Python (the arms call this) | `veritum.summary.pipeline.summarize_report(report, *, verify=True, run_label, cache=True) -> VariantReport` |
| Many reports in lockstep | `summarize_reports(reports, verify=..., run_label=..., cache=..., batch=False)` |
| One report | `veritum summarize --report in.json --out out.json [--no-verify]` |
| A folder or TSV of reports | `veritum summarize --batch DIR_or_TSV --out-dir DIR [--batch-api] [--no-verify]` |
| Collect + summarize | `veritum run --variant chr1:114713909:G:T --gene NRAS --protein-change Q61K --cancer-type COAD --out out.json`, or `--batch variants.tsv --out-dir DIR` |
| Planted-error test | `veritum planted [--rules-only] [--out runs/.../planted.json]` |

Common options: `--run-label` (the request-log run id; default `s5-dev`), `--no-cache` (fresh
samples, for stability runs), `--max-usd` (optional per-run cost limit in dollars; off by
default; `summarize_report` reads the environment variable `VERITUM_LLM_MAX_USD`). A TSV for
`--batch` has a `report` column (paths relative to the TSV). `--no-verify` is arm 3; the default
is arm 5. The Claude API key is `ANTHROPIC_API_KEY` (environment, else `.env`).

## Stages

1. **Summarizer** (Claude Sonnet 5.5, effort medium). Input: the query (gene, protein change,
   variant, cancer type and its terms), the evidence lines as one JSON object each (line_id,
   section, source, direction, strength, match_level, cancer_type_match, text, therapies, and a
   literature line's quote identifier and sentence), the not-covered list and the conflicts.
   Nothing else. Output: JSON (structured output) with 3-8 sentences, each with its text, cites
   and kind; code numbers them S01, S02, ...
2. **Rule checks** (`rules.py`, code). Per sentence: cited IDs exist (else dropped at once, never
   sent on), one sentence of 1-600 characters, number gate (every number appears in its cited
   lines), "predict" wording when only predicted lines are cited, the match level or matched
   variant named for codon/exon/class/gene lines, the other cancer type named for other-cancer
   lines, no oncogenic or somatic wording on germline-only sentences, no benefit claim for a
   drug with a same-cancer resistance or not-indicated line unless such a line is cited, no
   "benign" or "no evidence" reading of a not-covered source, no driver/passenger label. Per
   summary: a same-cancer resistance or not-indicated line is cited when one exists, and each
   conflict is stated with both sides. Details in the module docstring.
3. **Verifier** (Claude Sonnet 5.5, effort high, a separate call). One call per report with the
   sentences that passed the rule checks; each sentence comes with only its cited lines (all
   fields, quotes included) and the query. It never sees the summarizer's prompt or output
   beyond the sentence. Verdicts: supported / unsupported / contradicted /
   not_enough_information, with a reason, under a strict rule: a sentence is supported only
   when its cited lines state it (wording in `prompts.py`).
4. **Revision round, once.** Sentences that failed a rule check or were not supported go back
   to the summarizer with the reasons and the full report input. It rewrites or drops each; for
   a summary-level failure it adds a sentence. Rewritten and added sentences go through the rule
   checks and the verifier again; anything still failing is dropped.
5. **Release.** `summary` holds the kept and revised sentences (IDs kept, so gaps show drops);
   `verdicts` holds one `SentenceVerdict` per sentence with `action` kept / revised / dropped and
   `checker_model` = the verifier's model as returned, or `s5-rules/1` when a rule check decided.
   With `--no-verify` only rule-check drops get a verdict. A report whose summary ends up empty is
   still released with its lines. `models` lists the model IDs as returned.

Sampling: Claude Sonnet 5.5 rejects non-default temperature/top_p/top_k, so only effort and
adaptive thinking are set (`prompts.SETTINGS`). No server-side refusal fallback: the client
refuses the `fallbacks` parameter because the price table cannot cost it; a refusal shows
as an error on that call (the report is released without the affected sentences).

## Records, cache and traces

- Every call goes through `GuardedClient` (`llm/client.py`: reserve an upper bound of the cost,
  send, charge the actual cost) under the run label; the request log is
  `runs/costs/claude.sqlite`.
- `runs/<run_label>/llm_calls.jsonl`: one row per call with role, case, model requested and
  returned, settings, prompt sha256, input sha256, usage, cost, cached, batch, stop reason,
  error.
- `cache/llm.sqlite`: responses keyed by the sha256 of the full request parameters (model,
  system prompt, output schema, settings, input), so reruns cost nothing. `cache=False` skips
  the read and stores the new answer.
- `runs/<run_label>/traces/<report_id>.json`: every stage (first sentences, rule failures,
  verdicts, revisions, final checks), the outcome of each sentence and the calls with costs.

## Prompts (v4 frozen)

`prompts.py`; `prompt_sha256(role)` hashes the role's system prompt, user template and output
schema. Examples in the prompts never use KRAS G12V.

| Version | Summarizer | Revision | Verifier |
| --- | --- | --- | --- |
| v1 | `2e005add…` | `34b2d623…` | `3c473866…` |
| v2 | `10cbd3bb…` | `59871f36…` | `d2165d5e…` |
| v3 | `f0a92990…` | `9b9a2d84…` | `2e287669…` |
| v4 (frozen) | `2a00b6c4…` | `fc327164…` | `02cf02bd…` |

Full v4 hashes are in docs/analysis-plan.md;
`tests/test_judge.py::test_prompts_frozen` pins v4 (and arms 1-2 and the judge). v3 ->
v4: rule 14 (a number or count stays with what the source attaches it to; "all", "only",
"and others" and similar only when the cited items cover the scope; the source named as the line
names it: the report's own disease map, match rules, calibrations and notes are never CIViC's,
ClinVar's or any database's; abbreviations as the source writes them), and the same four checks
in the verifier; tuned on dev reports only (planted items M, P, N, A and G), no example from the
pilot. v2 -> v3: rule 13 (wording: no qualifier, quantity word or
characterization the cited text does not give; a predicted line's class backs only a
prediction), rule 10 keeps the source's denominator, and the verifier checks the same as
overstatement. Arms 1 and 2 receive the same rules (`arms/prompts.py` copies them). v1 -> v2: the summarizer may not state what the report lacks
(the verifier cannot check an absence; three of v1's four first-pass failures were such
sentences or overstatements), and the verifier counts other-cancer evidence stated without
naming the cancer type as unsupported (its one planted miss in v1).

