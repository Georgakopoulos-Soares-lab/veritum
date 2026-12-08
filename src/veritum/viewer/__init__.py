"""Static report viewer.

`veritum viewer build <reports...> <out>` writes a self-contained static site from saved report
JSON files: one page per variant and an index with search by gene. Every page carries its own
CSS and JavaScript (no external script, font or network request) and opens from disk.

`veritum viewer audit` writes the hand-audit page: the audit sentences and extra literature
lines with clickable cited lines and a verdict and note per entry, saved as the same Markdown
sheets the hand-audit helper reads (`analysis/audit_helper.py`). It is blind: it shows only
what the paper sheets show (variant, sentence, cited line text and quote), never an arm, run,
report name or judge verdict.
"""
