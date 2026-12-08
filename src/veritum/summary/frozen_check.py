"""Regression check for the model switch: with Claude selected, the pipeline's
prompts and inputs are byte-identical to the frozen system's, checked without a paid call.

The pipeline runs on saved reports with a caller that only reads `cache/llm.sqlite` and never
sends (`CacheOnlyClient`). The cache key is the sha256 of the whole request (model, system
prompt, user text, output schema, settings), so a request that hits the cache is byte for byte a
request the frozen system sent, and one that differs in any byte misses. Every stage is checked
(summarizer, verifier, revision, final verifier), following the cached answers. Summarizer
request keys are also compared with the keys logged by the frozen runs (`llm_calls.jsonl`).
"""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from veritum.schemas.report import VariantReport
from veritum.summary.llm import CallLog, LLMRequest, LLMResult, MessagesCaller, ResponseCache


class CacheMiss(RuntimeError):
    """A request that is not in the frozen cache."""


class CacheOnlyClient:
    """Never sends anything: a cache miss reaches this client and fails."""

    def create_message(self, params: dict[str, Any], **_: Any) -> Any:
        raise CacheMiss("not in the frozen cache")

    def submit_batch(self, *_: Any, **__: Any) -> str:
        raise CacheMiss("not in the frozen cache")


@dataclass
class Recorder:
    """A Caller that records every request and result of an inner caller."""

    inner: Any
    requests: list[LLMRequest] = field(default_factory=list)
    results: list[LLMResult] = field(default_factory=list)

    def call_many(self, requests: Sequence[LLMRequest]) -> dict[str, LLMResult]:
        out: dict[str, LLMResult] = self.inner.call_many(requests)
        self.requests += list(requests)
        self.results += [out[r.custom_id] for r in requests]
        return out


def load_reports(paths: Iterable[Path]) -> list[VariantReport]:
    """VariantReports from report files or saved ArmResults (their `report`)."""
    out = []
    for p in paths:
        data = json.loads(p.read_text(encoding="utf-8"))
        if "arm" in data and "report" in data:
            data = data["report"]
        out.append(VariantReport.model_validate(data))
    return out


def logged_keys(paths: Iterable[Path], role: str = "summarizer") -> set[str]:
    keys: set[str] = set()
    for p in paths:
        for row in p.read_text(encoding="utf-8").splitlines():
            d = json.loads(row)
            if d.get("role") == role:
                keys.add(str(d["request_key"]))
    return keys


def frozen_check(
    reports: Sequence[VariantReport],
    *,
    cache: ResponseCache | None = None,
    calls_logs: Sequence[Path] = (),
    verify: bool = True,
) -> dict[str, Any]:
    """Run the pipeline cache-only with the configured model (must be the frozen Claude model).
    Returns requests per role, cache hits and misses, and the summarizer keys found in the
    frozen logs."""
    from veritum.summary.pipeline import configured_model, run_pipeline
    from veritum.summary.prompts import MODEL

    model = configured_model()
    if model != MODEL:
        raise ValueError(f"configs/summary_model.yaml selects {model}, not the frozen {MODEL}")
    inner = MessagesCaller(
        CacheOnlyClient(), cache or ResponseCache(), CallLog(None), use_cache=True, parallel=1
    )
    rec = Recorder(inner)
    run_pipeline(reports, rec, verify=verify)
    by_role: Counter[str] = Counter(r.role for r in rec.requests)
    hits: Counter[str] = Counter(r.role for r in rec.results if r.cached)
    misses = [
        {"case_id": q.case_id, "role": q.role, "key": q.key}
        for q, r in zip(rec.requests, rec.results, strict=True)
        if not r.cached
    ]
    models = sorted({str(q.params["model"]) for q in rec.requests})
    out: dict[str, Any] = {
        "model": model,
        "models_in_requests": models,
        "reports": len(reports),
        "requests": dict(by_role),
        "cache_hits": dict(hits),
        "misses": misses,
        "identical": not misses and bool(rec.requests),
    }
    if calls_logs:
        keys = logged_keys(calls_logs)
        summ = [q.key for q in rec.requests if q.role == "summarizer"]
        out["summarizer_keys_in_frozen_logs"] = f"{sum(k in keys for k in summ)}/{len(summ)}"
    return out


# ---------------------------------------------------------------------- scripted comparison
# The cache-only check covers only requests the frozen system happened to send. The scripted
# comparison covers every stage on any report: the pipeline runs with fixed answers (summarizer:
# the cached frozen answer when there is one, else one sentence citing the first line; verifier:
# the first sentence unsupported, the rest supported; revision: each failed sentence rewritten
# as it was), and every request's full parameters are hashed. This module uses only names the
# frozen code has, so the same function runs under the frozen tag's source tree
# (`python frozen_check.py --scripted ...` with PYTHONPATH set to that tree) and the two lists
# of request hashes are compared.


@dataclass
class ScriptedCaller:
    cache: Any = None  # anything with get(key) -> entry or None (the frozen answers)
    seen: list[dict[str, str]] = field(default_factory=list)

    def _answer(self, request: LLMRequest) -> dict[str, Any]:
        user = str(request.params["messages"][0]["content"])
        if request.role == "summarizer":
            entry = self.cache.get(request.key) if self.cache is not None else None
            if entry is not None:
                data = json.loads(entry["content"])
                if isinstance(data, dict):
                    return data
            first = user.split('"line_id": "', 1)[-1].split('"', 1)[0] or "L01"
            return {"sentences": [{"text": "A sentence.", "cites": [first], "kind": "finding"}]}
        if request.role == "verifier":
            sids = [p.split('"', 1)[0] for p in user.split('"sentence_id": "')[1:]]
            return {
                "verdicts": [
                    {
                        "sentence_id": sid,
                        "reason": "scripted",
                        "verdict": "unsupported" if k == 0 else "supported",
                    }
                    for k, sid in enumerate(sids)
                ]
            }
        cites: dict[str, list[str]] = {}
        failed: list[str] = []
        for row in user.splitlines():
            row = row.strip()
            if row.startswith('{"sentence_id"'):
                d = json.loads(row)
                cites[str(d["sentence_id"])] = [str(c) for c in d.get("cites") or []]
            elif row.startswith("- S") and ":" in row:
                failed.append(row[2:].split(":", 1)[0])
        revisions = [
            {
                "sentence_id": sid,
                "action": "rewrite",
                "text": "A rewritten sentence.",
                "cites": cites.get(sid, []),
                "kind": "finding",
            }
            for sid in failed
        ]
        return {"revisions": revisions, "new_sentences": []}

    def call_many(self, requests: Sequence[LLMRequest]) -> dict[str, LLMResult]:
        out = {}
        for r in requests:
            self.seen.append({"case_id": r.case_id, "role": str(r.role), "key": r.key})
            out[r.custom_id] = LLMResult(
                r.custom_id, r.role, self._answer(r), str(r.params["model"]), {}, 0.0
            )
        return out


def scripted_request_keys(
    reports: Sequence[VariantReport], cache: Any = None
) -> list[dict[str, str]]:
    """Every request (role, case, sha256 of the full parameters) of the pipeline with the
    scripted answers, verify=True then verify=False."""
    from veritum.summary.pipeline import run_pipeline

    seen: list[dict[str, str]] = []
    for verify in (True, False):
        caller = ScriptedCaller(cache)
        run_pipeline(reports, caller, verify=verify)
        seen += [{**s, "verify": str(verify)} for s in caller.seen]
    return seen


class ReadOnlyCache:
    """Reads `cache/llm.sqlite` without opening it for writing."""

    def __init__(self, path: Path) -> None:
        self.path = path

    def get(self, key: str) -> dict[str, Any] | None:
        import sqlite3

        con = sqlite3.connect(f"file:{self.path}?mode=ro", uri=True)
        try:
            row = con.execute(
                "SELECT model, content, usage, stop_reason, message_id FROM responses "
                "WHERE key = ?",
                (key,),
            ).fetchone()
        finally:
            con.close()
        if row is None:
            return None
        keys = ("model", "content", "usage", "stop_reason", "message_id")
        entry = dict(zip(keys, row, strict=True))
        entry["usage"] = json.loads(entry["usage"] or "{}")
        return entry

    def put(self, key: str, entry: dict[str, Any]) -> None:
        raise RuntimeError("the frozen cache is read only here")


def _main(argv: Sequence[str]) -> int:
    import argparse

    ap = argparse.ArgumentParser(
        description="Scripted request hashes (model-switch regression check)"
    )
    ap.add_argument("--scripted", nargs="+", type=Path, required=True)
    ap.add_argument("--cache", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    cache = ReadOnlyCache(a.cache) if a.cache else None
    seen = scripted_request_keys(load_reports(a.scripted), cache)
    a.out.write_text(json.dumps(seen, indent=1) + "\n", encoding="utf-8")
    print(f"{len(seen)} requests -> {a.out}")
    return 0


if __name__ == "__main__":
    import sys

    raise SystemExit(_main(sys.argv[1:]))
