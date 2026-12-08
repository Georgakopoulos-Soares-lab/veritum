# Collector-line fidelity (post hoc)

## The authors' request (quoted exactly, 2026-11-29)

> Next, post hoc: collector-line fidelity. Draw a random sample of 300 arm-4 evidence lines from
> run 1 of the main test runs (seed recorded), stratified by section. Judge each line against the raw logged output
> of the tool call it cites, using the frozen judge prompt (the line as the "sentence"), with both
> Gemini and Opus. Report the share supported by section, and list every line not supported along
> with its tool output excerpt. No change to any arm or earlier result.

## Notes

- Finish all Gemini calls by 17:45 Chicago on Mon Nov 30 with the deadline helper; if a batch
  would miss that, stop and ask.
- If the frozen judge's size cap cuts a tool output, report how many lines that affects.
- Lines whose cited tool call has no logged output ("not covered", "refused"): report apart, do
  not judge.
- Run labels specific to this step (`s13c-*`, data identifiers).

## How it is done (implementation notes by the LLM coding assistant)

- Code: `analysis/posthoc_line_fidelity.py` (`sample`, `plan`, `judge`, `report`); tests
  `tests/test_posthoc_line_fidelity.py`. No file under `src/` changed.
- Population: every line of the 310 arm-4 reports of run 1 of the main test runs on the test slice (3,718 lines).
- Sample: 300 lines, seed 20261129. Each section gets min(10, its size) lines; the rest are
  allocated in proportion to section size (largest remainder). Pooled figures weight each
  section by its size.
- The judged "sentence" is the line's text; a literature line's verified quote is appended
  (`Quote (PMID:…): "…"`), because the quote is part of what the line states.
- The one evidence item is the cited ToolCall as logged (`tool_call_id`, `tool`, `inputs`,
  `outputs`), cut at the frozen judge's 12,000-character cap. Inputs are included because a
  literature line's quote is in `verify_citation`'s inputs; its outputs say whether it was found.
- One judge request per line (frozen prompt v2, both judges, batch APIs). Run labels
  `s13c-test-judge-gemini` and `s13c-test-judge-opus`.
