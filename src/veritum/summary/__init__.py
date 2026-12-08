"""Summarizer and verifier.

collect -> summarize (LLM) -> rule checks (code) -> verifier (LLM) -> one revision round -> release.
The entry point is `veritum.summary.pipeline.summarize_report`; docs/summary.md describes it.
"""
