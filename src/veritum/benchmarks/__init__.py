"""Evaluation set: benchmark code only (docs/benchmark.md).

Reference records are built from the pinned raw files in `data/raw` (and the copied MaveDB and
literature HTTP caches) by code in this package. It never calls the collector, `therapy_section`
or the tools they use, so recall measured against these references is not circular.
"""
