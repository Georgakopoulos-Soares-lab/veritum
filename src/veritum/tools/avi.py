"""AlphaGenome Variant Impact (AVI) scores from AlphaGenome Atlas (evidence type: predicted).

`avi_score` looks up the precomputed AVI score of one GRCh38 variant through the Atlas client in
the `alphagenome` package (`atlas.create(api_key)`, `query_variant`, scorer `AVI_SCORE`). AVI is
one score per variant combining AlphaGenome modalities, AlphaMissense and conservation
(Cheng et al. 2026). Outputs:

- `avi_raw`: the raw model score;
- `avi_quantile`: tail quantile, 1 - CDF over genome-wide SNVs (floored at 1e-7, as the Atlas
  website does), so small = rare = high impact;
- `avi_percentile` = 1 - avi_quantile: the share of genome-wide SNVs with a lower score
  (uniform for a random SNV, mean 0.5);
- `avi_phred` = -10 log10(avi_quantile);
- `top_modality`: the modality with the largest absolute attribution. It needs the AVI Score
  Feature Breakdown, which the AlphaGenome terms keep outside the AVI Score (and outside the
  permissive-use exception), so it is requested only when asked (`top_modality=True`) and
  only the modality name is stored, never the breakdown.

Status: `found` with a score; `not_covered` when the Atlas has no score (it scores SNVs on the
primary assembly; indels and multi-base changes are not served, chrM is not in the Atlas).
`not_covered` never means low impact. A reference-allele mismatch on an SNV is an error (only
liftover `ok` calls should reach this tool), not a status.

The modality display names and the CDF -> tail quantile / Phred conversion follow
`alphagenome_atlas_avi.py` in Google DeepMind's science-skills (Apache-2.0; see NOTICE).
AlphaGenome outputs stay under `cache/`, `runs/` and `data/processed/avi/` (gitignored).
"""

from __future__ import annotations

import importlib.metadata
import json
import math
import sqlite3
import threading
import time
from collections.abc import Callable, Iterable, Mapping, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

import numpy as np
import pandas as pd

from veritum.tools.alphagenome import _retryable, ag_alleles, load_api_key
from veritum.tools.base import (
    ToolContext,
    ToolError,
    ToolResult,
    evidence_draft,
    run_tool,
)
from veritum.tools.variants import VariantQuery

TOOL = "avi_score"
CODE_VERSION = "1"
BACKEND = "atlas_api"
AVI_SCORER = "AVI_SCORE"
FEATURE_SCORER = "AVI_SCORE_FEATURE_IMPORTANCE"
MIN_TAIL = 1e-7
MODEL_LABEL = "AlphaGenome Atlas AVI (Cheng et al. 2026)"
ATLAS_URL = "https://deepmind.google.com/science/alphagenome/atlas"
# AVI feature keys (Atlas `var['name']`) -> website display names (science-skills AviFeature).
MODALITY_NAMES = {
    "MERGED_SPLICING": "Splicing",
    "MAX_ABS_RNA_SEQ": "RNA-seq",
    "MAX_ABS_ATAC": "ATAC-seq",
    "MAX_ABS_DNASE": "DNASE-seq",
    "MAX_ABS_CHIP_TF": "ChIP-TF",
    "MAX_ABS_CHIP_HISTONE": "ChIP-Histone",
    "MAX_ABS_CAGE": "CAGE",
    "MAX_ABS_PROCAP": "PRO-cap",
    "MAX_ABS_POLYADENYLATION": "Polyadenylation",
    "MAX_ABS_CONTACT_MAPS": "3D Genome Contacts",
    "ALPHAMISSENSE": "AlphaMissense",
    "CACTUS_241_WAY": "Cactus",
    "PROTEIN_TERMINATION": "Protein Termination",
    "START_LOST": "Start Lost",
    "STOP_LOST": "Stop Lost",
    "PHASTCONS_470_WAY": "PhastCons 470",
    "IS_INSERTION": "Insertion",
    "IS_DELETION": "Deletion",
}
# Atlas errors (ValueError details) that mean "no score for this variant".
NOT_COVERED_MESSAGES = ("not found", "not yet supported")


def tool_version() -> str:
    return f"{TOOL}/{CODE_VERSION}+{BACKEND}"


def model_version() -> str:
    """The Atlas reports no model version; record the label and the client version."""
    try:
        client = importlib.metadata.version("alphagenome")
    except importlib.metadata.PackageNotFoundError:
        client = "not-installed"
    return f"{MODEL_LABEL}; alphagenome client {client}"


def atlas_label(variant: VariantQuery) -> str:
    """`chrom:pos:ref>alt` as the Atlas writes it (AlphaGenome alleles, `-` -> empty)."""
    pos, ref, alt = ag_alleles(variant)
    return f"{variant.chrom}:{pos}:{ref}>{alt}"


def atlas_link(variant: VariantQuery) -> str:
    from urllib.parse import urlencode

    return f"{ATLAS_URL}?{urlencode({'q': atlas_label(variant), 'm': 'variant'})}"


def tool_inputs(variant: VariantQuery, top_modality: bool) -> dict[str, Any]:
    return {
        "variant": {
            "chrom": variant.chrom,
            "pos": variant.pos,
            "ref": variant.ref,
            "alt": variant.alt,
        },
        "backend": BACKEND,
        "top_modality": top_modality,
    }


# --------------------------------------------------------------------------- scores -> outputs


def tail_and_phred(cdf: float) -> tuple[float, float]:
    """CDF quantile -> (tail quantile, Phred); the tail is floored at MIN_TAIL."""
    tail = max(MIN_TAIL, 1.0 - float(cdf))
    return tail, -10.0 * math.log10(tail)


def top_modality_name(values: Sequence[float] | np.ndarray, keys: Sequence[str]) -> str | None:
    """Display name of the feature with the largest absolute attribution."""
    if len(values) == 0 or len(values) != len(keys):
        return None
    key = str(keys[int(np.argmax(np.abs(np.asarray(values, dtype=float))))])
    return MODALITY_NAMES.get(key, key)


def found_outputs(
    variant: VariantQuery, raw: float, cdf: float, top_modality: str | None
) -> dict[str, Any]:
    tail, phred = tail_and_phred(cdf)
    label = atlas_label(variant)
    description = (
        f"AlphaGenome Variant Impact (AVI) score of {label}: Phred {phred:.1f}, top "
        f"{100 * tail:.3g}% of genome-wide SNVs (percentile {1 - tail:.4f})"
        + (f"; top modality {top_modality}" if top_modality else "")
        + "."
    )
    return {
        "status": "found",
        "variant": label,
        "avi_raw": float(raw),
        "avi_quantile": tail,
        "avi_percentile": 1.0 - tail,
        "avi_phred": phred,
        "top_modality": top_modality,
        "atlas_url": atlas_link(variant),
        "evidence": [
            evidence_draft(
                "AlphaGenome",
                label,
                "predicted",
                description,
                value=round(phred, 4),
                unit="AVI Phred",
                model_version=model_version(),
            )
        ],
    }


def not_covered_outputs(variant: VariantQuery, detail: str) -> dict[str, Any]:
    return {
        "status": "not_covered",
        "variant": atlas_label(variant),
        "reason": f"AlphaGenome Atlas has no AVI score for this variant ({detail})",
    }


def outputs_from_scores(
    variant: VariantQuery, scores: Mapping[str, Any], top_modality: bool
) -> dict[str, Any]:
    """Atlas `query_variant` result (scorer name -> AnnData) -> tool outputs."""
    avi = scores.get(AVI_SCORER)
    if avi is None or avi.X is None or np.size(avi.X) == 0 or "quantiles" not in avi.layers:
        return not_covered_outputs(variant, "empty AVI_SCORE response")
    raw = float(np.ravel(avi.X)[0])
    cdf = float(np.ravel(avi.layers["quantiles"])[0])
    name = None
    if top_modality:
        fi = scores.get(FEATURE_SCORER)
        if fi is not None and fi.X is not None and np.size(fi.X) > 0:
            keys = list(fi.var["name"]) if "name" in fi.var.columns else list(fi.var_names)
            name = top_modality_name(np.ravel(fi.X), keys)
    return found_outputs(variant, raw, cdf, name)


def classify_error(exc: Exception, is_snv: bool = True) -> str | None:
    """'not_covered' for Atlas errors meaning "no score for this variant", else None.

    The Atlas serves SNVs only: multi-base alleles are "not yet supported", empty-allele
    deletions are "not found" and empty-allele insertions fail its reference check. So for a
    non-SNV any Atlas ValueError is not_covered; for an SNV only "not found" (e.g. chrM) is, and
    a reference mismatch stays an error.
    """
    if isinstance(exc, ValueError):
        if not is_snv:
            return "not_covered"
        text = str(exc).lower()
        if any(m in text for m in NOT_COVERED_MESSAGES):
            return "not_covered"
    return None


# --------------------------------------------------------------------------- client


class AtlasLike(Protocol):
    """The part of `alphagenome.atlas.atlas.AtlasClient` we use (real client or test double)."""

    def query_variant(
        self, variant: Any, *, requested_scorers: Sequence[str]
    ) -> Mapping[str, Any]: ...


@dataclass
class RateLimiter:
    """Thread-safe spacing of calls: at most `per_second` starts per second (None = no cap)."""

    per_second: float | None = None
    clock: Callable[[], float] = time.monotonic
    sleep: Callable[[float], None] = time.sleep
    _next: float = 0.0
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def wait(self) -> None:
        if not self.per_second:
            return
        with self._lock:
            now = self.clock()
            start = max(now, self._next)
            self._next = start + 1.0 / self.per_second
        if start > now:
            self.sleep(start - now)


@dataclass
class AtlasBackend:
    """AlphaGenome Atlas API. Retryable gRPC errors (RESOURCE_EXHAUSTED, UNAVAILABLE, ...) back off
    exponentially (`initial_backoff` * 2**attempt s, capped at `max_backoff`)."""

    client: AtlasLike | None = None
    limiter: RateLimiter = field(default_factory=RateLimiter)
    max_attempts: int = 6
    initial_backoff: float = 2.0
    max_backoff: float = 120.0
    sleep: Callable[[float], None] = time.sleep
    retries: int = 0
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def _client(self) -> AtlasLike:
        with self._lock:
            if self.client is None:
                from alphagenome.atlas import atlas

                self.client = atlas.create(load_api_key())
            return self.client

    def outputs(self, variant: VariantQuery, top_modality: bool = False) -> dict[str, Any]:
        """Tool outputs for one variant (found / not_covered); other errors raise."""
        from alphagenome.data import genome

        client = self._client()
        pos, ref, alt = ag_alleles(variant)
        query = genome.Variant(variant.chrom, pos, ref, alt)
        scorers = [AVI_SCORER, FEATURE_SCORER] if top_modality else [AVI_SCORER]
        for attempt in range(self.max_attempts):
            self.limiter.wait()
            try:
                scores = client.query_variant(query, requested_scorers=scorers)
                return outputs_from_scores(variant, scores, top_modality)
            except Exception as exc:
                if classify_error(exc, variant.is_snv) == "not_covered":
                    return not_covered_outputs(variant, str(exc).strip().rstrip("."))
                if not _retryable(exc) or attempt == self.max_attempts - 1:
                    raise
                with self._lock:
                    self.retries += 1
                self.sleep(min(self.initial_backoff * 2**attempt, self.max_backoff))
        raise ToolError("unreachable")  # pragma: no cover


_BACKEND: AtlasBackend | None = None


def default_backend() -> AtlasBackend:
    global _BACKEND
    if _BACKEND is None:
        _BACKEND = AtlasBackend()
    return _BACKEND


def avi_score(
    ctx: ToolContext,
    variant: VariantQuery,
    top_modality: bool = False,
    backend: AtlasBackend | None = None,
    outputs: dict[str, Any] | None = None,
) -> ToolResult:
    """AVI score of one GRCh38 variant (MAF-style alleles), cached by input hash.

    `outputs` lets the batch pass outputs it already fetched; they are recorded exactly as a
    live call would be (same tool, version and inputs).
    """
    be = backend or default_backend()
    query = VariantQuery(chrom=variant.chrom, pos=variant.pos, ref=variant.ref, alt=variant.alt)

    def compute() -> dict[str, Any]:
        return outputs if outputs is not None else be.outputs(query, top_modality)

    return run_tool(
        ctx,
        TOOL,
        tool_version(),
        tool_inputs(query, top_modality),
        compute,
        model_version=model_version(),
    )


# --------------------------------------------------------------------------- batch

VARIANT_COLUMNS = {
    "lifted": ("chrom_38", "start_38", "ref_38", "alt_38"),
    "plain": ("chrom", "pos", "ref", "alt"),
}


def load_variants(path: Path) -> tuple[list[VariantQuery], dict[str, int]]:
    """Unique variants of a Parquet file with chrom/pos/ref/alt or chrom_38/start_38/ref_38/
    alt_38 columns (rows with a liftover_status other than `ok` are dropped)."""
    frame = pd.read_parquet(path)
    counts = {"rows": len(frame)}
    if "liftover_status" in frame.columns:
        frame = frame[frame["liftover_status"] == "ok"]
    counts["rows_ok"] = len(frame)
    for cols in VARIANT_COLUMNS.values():
        if all(c in frame.columns for c in cols):
            break
    else:
        raise ToolError(f"{path} needs columns chrom, pos, ref, alt (or the *_38 versions)")
    unique = frame.loc[:, list(cols)].drop_duplicates()
    variants, invalid = [], 0
    for chrom, pos, ref, alt in unique.itertuples(index=False):
        try:
            variants.append(VariantQuery(chrom=chrom, pos=int(pos), ref=ref, alt=alt))
        except ValueError:
            invalid += 1
    counts["unique"] = len(unique)
    counts["invalid"] = invalid
    return variants, counts


def cached_statuses(cache_path: Path | None, hashes: Iterable[str]) -> dict[str, str]:
    """inputs_hash -> status for the AVI calls already in the cache."""
    if cache_path is None or not cache_path.is_file():
        return {}
    wanted = set(hashes)
    out: dict[str, str] = {}
    with sqlite3.connect(cache_path) as con:
        rows = con.execute(
            "SELECT inputs_hash, outputs FROM tool_cache WHERE tool = ? AND tool_version = ?",
            (TOOL, tool_version()),
        )
        for inputs_hash, outputs in rows:
            if inputs_hash in wanted:
                out[inputs_hash] = json.loads(outputs)["status"]
    return out


def run_batch(
    ctx: ToolContext,
    input_path: Path,
    workers: int = 10,
    per_second: float | None = None,
    top_modality: bool = False,
    limit: int | None = None,
    backend: AtlasBackend | None = None,
    log: Callable[[str], None] = print,
    progress_every: int = 5000,
) -> dict[str, Any]:
    """Score every unique variant of `input_path` that is not cached yet (resumable: rerun to
    continue). API calls run in `workers` threads; results are recorded in this thread
    (cache + run log). Variants that fail with a non-retryable error are logged to
    `runs/<run_id>/avi_errors.jsonl`, not cached, and retried on the next run."""
    from veritum.schemas.evidence import ToolCall

    started = time.monotonic()
    variants, counts = load_variants(input_path)
    if limit is not None:
        variants = variants[:limit]
    hashes = [ToolCall.hash_inputs(tool_inputs(v, top_modality)) for v in variants]
    cached = cached_statuses(ctx.cache_path, hashes)
    todo = [v for v, h in zip(variants, hashes, strict=True) if h not in cached]
    log(f"{len(variants)} unique variants, {len(cached)} cached, {len(todo)} to query")

    be = backend or default_backend()
    if per_second is not None:
        be.limiter = RateLimiter(per_second)
    statuses = dict.fromkeys(("found", "not_covered"), 0)
    for status in cached.values():
        statuses[status] = statuses.get(status, 0) + 1
    errors = 0
    error_log = None if ctx.runs_dir is None else ctx.runs_dir / ctx.run_id / "avi_errors.jsonl"
    query_start = time.monotonic()
    done = 0
    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        futures: dict[Future[dict[str, Any]], VariantQuery] = {
            pool.submit(be.outputs, v, top_modality): v for v in todo
        }
        from concurrent.futures import as_completed

        for future in as_completed(futures):
            variant = futures[future]
            done += 1
            try:
                outputs = future.result()
            except Exception as exc:
                errors += 1
                if error_log is not None:
                    error_log.parent.mkdir(parents=True, exist_ok=True)
                    with error_log.open("a", encoding="utf-8") as fh:
                        record = {"variant": atlas_label(variant), "error": repr(exc)[:500]}
                        fh.write(json.dumps(record) + "\n")
                continue
            result = avi_score(ctx, variant, top_modality, be, outputs=outputs)
            statuses[result.status] = statuses.get(result.status, 0) + 1
            if done % progress_every == 0:
                rate = done / max(time.monotonic() - query_start, 1e-9)
                log(f"{done}/{len(todo)} queried ({rate:.1f} variants/s, {errors} errors)")
    query_seconds = time.monotonic() - query_start
    scored = statuses.get("found", 0) + statuses.get("not_covered", 0)
    summary = {
        "input": str(input_path),
        **counts,
        "variants": len(variants),
        "cached_before": len(cached),
        "queried": len(todo),
        "errors": errors,
        "retries": be.retries,
        "found": statuses.get("found", 0),
        "not_covered": statuses.get("not_covered", 0),
        "not_covered_share": (statuses.get("not_covered", 0) / scored) if scored else None,
        "workers": workers,
        "query_seconds": round(query_seconds, 1),
        "variants_per_second": round(len(todo) / query_seconds, 1) if todo else None,
        "total_seconds": round(time.monotonic() - started, 1),
        "tool_version": tool_version(),
        "model_version": model_version(),
        "run_id": ctx.run_id,
    }
    return summary


def scores_table(ctx: ToolContext, input_path: Path, top_modality: bool = False) -> pd.DataFrame:
    """One row per unique variant of `input_path` with its cached AVI outputs (no API calls;
    variants not in the cache get status None)."""
    from veritum.schemas.evidence import ToolCall

    variants, _ = load_variants(input_path)
    by_hash = {ToolCall.hash_inputs(tool_inputs(v, top_modality)): v for v in variants}
    rows: dict[str, dict[str, Any]] = {}
    if ctx.cache_path is not None and ctx.cache_path.is_file():
        with sqlite3.connect(ctx.cache_path) as con:
            for inputs_hash, outputs in con.execute(
                "SELECT inputs_hash, outputs FROM tool_cache WHERE tool = ? AND tool_version = ?",
                (TOOL, tool_version()),
            ):
                if inputs_hash in by_hash:
                    rows[inputs_hash] = json.loads(outputs)
    fields = ("avi_raw", "avi_quantile", "avi_percentile", "avi_phred", "top_modality")
    records = []
    for h, v in by_hash.items():
        out = rows.get(h, {})
        records.append(
            {
                "chrom": v.chrom,
                "pos": v.pos,
                "ref": v.ref,
                "alt": v.alt,
                "status": out.get("status"),
                **{f: out.get(f) for f in fields},
            }
        )
    return pd.DataFrame.from_records(records)
