"""The scorer: citation support (judge), completeness, stability, secondary measures and the
pilot stop-signal check. Benchmark code: it reads saved arm outputs and the frozen v3 references;
only the judge calls an LLM."""
