# Variant report schema v1.2 (`1.2.0`)

Code: `src/veritum/schemas/report.py`. JSON schema: `schemas/variant_report.schema.json`
(written by `veritum schema export`; a test checks the committed file is current). Validate
files with `veritum schema validate <files>`. Examples: `examples/`.

## Shape

A `VariantReport` is about one variant in one tumor (`cancer_type`, an OncoTree code; optional
`sample_id` and `as_of`). The variant is given twice: `query` is the input as given (MAF-style
alleles, `-` for an empty allele, with the gene and protein change as given), and `variant` is
the same variant written VCF-style (`Variant`, GRCh38; an indel gets its reference anchor base).
It holds:

| Field | Contents |
| --- | --- |
| `lines` | `EvidenceLine`s: every piece of evidence, one line each, written by code from a tool output |
| `not_covered` | `NotCovered`: sources that were asked and had nothing to say (`not_found`, `not_covered`, `refused`, `error`); never a direction |
| `conflicts` | `Conflict`: two or more line IDs that disagree, described by code (`oncogenicity` or `therapy`) |
| `summary` | `SummarySentence`s (`finding`, `conflict`, `uncertainty`), each citing one or more line IDs |
| `verdicts` | `SentenceVerdict`s: the verifier's check of each sentence (`supported`, `unsupported`, `contradicted`, `not_enough_information`) and what was done (`kept`, `revised`, `dropped`) |
| `tool_calls` | every `ToolCall` the lines and not-covered entries cite (`schemas/evidence.py`) |
| `models` | model IDs as returned by the API (empty when no LLM was used) |

`EvidenceLine` fields: `line_id` (`L01`, ...), `section` (known, germline, predicted, measured,
population, tumor_context, literature, therapy), `source`, `source_record_id`, `tool_call_id`,
optional `quote` (identifier, exact sentence, field, character offsets, verification),
`record_date`, `direction` (supports_oncogenic, against_oncogenic, neutral, sensitivity,
resistance, not_indicated, not_assessed), optional `strength` (none, supporting, moderate,
strong; from calibration), `cancer_type_match` (same, other, any, not_applicable), `text`, on
therapy lines only, optional `therapies` (therapy names; the therapy conflict rule reads them),
and optional `match_level` (exact, codon, exon, class, gene): how a curated record covers the
variant. The collector sets it on every CIViC line (exact, codon, exon or class) and on
every FDA label line (its label match level, which can be `gene`); other lines leave it empty.
A line's text names the level too ("CIViC item for BRAF V600 (codon level), not this exact
change").

## Validators

| Rule | Where |
| --- | --- |
| Line IDs are unique; summary sentence IDs are unique | `VariantReport` |
| Every line ID cited by a sentence or named by a conflict exists | `VariantReport` |
| Every line's `tool_call_id` is in `tool_calls`, or the line has no tool call and a quote with verification `verified` | `VariantReport` |
| Every not-covered entry's `tool_call_id` is in `tool_calls` | `VariantReport` |
| A not-covered entry carries no direction | `NotCovered` |
| No driver/passenger label on a variant in line texts, conflict descriptions, summary sentences or verdict reasons (`evidence_rules.banned_labels`; gene-level IntOGen wording and negations pass; verbatim quotes are not checked) | `VariantReport` |
| A `germline` line never has direction `supports_oncogenic` | `EvidenceLine` |
| `therapies` only on `therapy` lines, names not empty | `EvidenceLine` |
| `query` is required; its alleles are MAF-style | `VariantReport`, `Query` |
| Quote offsets: `end` after `start` | `Quote` |
| Unknown fields are rejected everywhere; enums, ID patterns and text lengths as in the code | all models |

Each validator has a failing case in `tests/test_report_schema.py`.

## Versions

| Version | Date | Changes |
| --- | --- | --- |
| 1.0.0 | 2026-11-21 | First version |
| 1.1.0 | 2026-11-22 | Section `population` (gnomAD lines, which were `known` lines in 1.0.0); the `query` block; optional `therapies` on therapy lines. Reports of 1.0.0 do not validate as 1.1.0 |
| 1.2.0 | 2026-11-23 | Optional `match_level` on lines (exact, codon, exon, class, gene), set on CIViC and FDA label lines. Reports of 1.1.0 do not validate as 1.2.0 (`schema_version` is a single literal) |
