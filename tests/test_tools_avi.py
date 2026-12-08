"""avi_score and the AVI batch, with a fake Atlas client (no network)."""

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from veritum.tools import avi
from veritum.tools.base import NEGATIVE_CLAIM_WORDS, ToolContext
from veritum.tools.variants import VariantQuery

FEATURES = list(avi.MODALITY_NAMES)


class FakeAnnData:
    def __init__(
        self, x: list[float], quantiles: list[float] | None = None, names: list[str] | None = None
    ) -> None:
        self.X = np.asarray([x], dtype=np.float32)
        self.layers = (
            {} if quantiles is None else {"quantiles": np.asarray([quantiles], np.float32)}
        )
        self.var = pd.DataFrame({"name": names or ["AVI_SCORE"]})
        self.var_names = self.var.index


class FakeClient:
    """Atlas double: SNVs in `scores` are found; other SNVs are 'not found'; indels behave as
    the real Atlas does (multi-base: not supported; empty ref: reference mismatch)."""

    def __init__(
        self, scores: dict[str, tuple[float, float]], errors: dict[str, Exception] | None = None
    ) -> None:
        self.scores = scores
        self.errors = errors or {}
        self.calls: list[tuple[str, list[str]]] = []

    def query_variant(self, variant: Any, *, requested_scorers: list[str]) -> dict[str, Any]:
        ref, alt = variant.reference_bases, variant.alternate_bases
        key = f"{variant.chromosome}:{variant.position}:{ref}>{alt}"
        self.calls.append((key, list(requested_scorers)))
        if key in self.errors:
            raise self.errors[key]
        if len(variant.reference_bases) > 1 or len(variant.alternate_bases) > 1:
            raise ValueError("Reference or alternate bases length > 1 not yet supported.")
        if variant.reference_bases == "":
            raise ValueError(
                f"Variant: {key} reference base does not match the expected reference base: A."
            )
        if key not in self.scores:
            raise ValueError("Requested entity was not found.")
        raw, cdf = self.scores[key]
        out = {"AVI_SCORE": FakeAnnData([raw], [cdf])}
        if "AVI_SCORE_FEATURE_IMPORTANCE" in requested_scorers:
            values = [0.01] * len(FEATURES)
            values[FEATURES.index("ALPHAMISSENSE")] = -0.9
            out["AVI_SCORE_FEATURE_IMPORTANCE"] = FakeAnnData(values, None, FEATURES)
        return out


class Retryable(Exception):
    class Code:
        name = "RESOURCE_EXHAUSTED"

    def code(self) -> Any:
        return Retryable.Code()


BRAF = VariantQuery(chrom="chr7", pos=140753336, ref="A", alt="T")
TP53 = VariantQuery(chrom="chr17", pos=7675088, ref="C", alt="T")
SCORES = {"chr7:140753336:A>T": (1.43, 0.998304), "chr17:7675088:C>T": (1.61, 0.99919736)}


@pytest.fixture
def ctx(tmp_path: Path) -> ToolContext:
    return ToolContext(
        data_dir=tmp_path / "data", cache_path=tmp_path / "c.sqlite", runs_dir=tmp_path / "runs"
    )


def backend(client: FakeClient) -> avi.AtlasBackend:
    return avi.AtlasBackend(client=client, sleep=lambda s: None)


def test_tail_and_phred() -> None:
    tail, phred = avi.tail_and_phred(0.998304)
    assert tail == pytest.approx(0.001696, abs=1e-6)
    assert phred == pytest.approx(27.706, abs=1e-3)
    assert avi.tail_and_phred(1.0) == (1e-7, pytest.approx(70.0))
    assert avi.tail_and_phred(0.0) == (1.0, 0.0)


def test_top_modality_name_uses_largest_absolute_value() -> None:
    assert (
        avi.top_modality_name([0.1, -0.5, 0.2], ["MERGED_SPLICING", "ALPHAMISSENSE", "X"])
        == "AlphaMissense"
    )
    assert avi.top_modality_name([0.1, 0.3], ["MERGED_SPLICING", "NEW_FEATURE"]) == "NEW_FEATURE"
    assert avi.top_modality_name([], []) is None
    assert avi.top_modality_name([0.1], ["A", "B"]) is None


def test_atlas_label_uses_empty_alleles() -> None:
    assert avi.atlas_label(BRAF) == "chr7:140753336:A>T"
    assert avi.atlas_label(VariantQuery(chrom="chr1", pos=10, ref="-", alt="G")) == "chr1:11:>G"
    assert avi.atlas_label(VariantQuery(chrom="chr1", pos=10, ref="AT", alt="-")) == "chr1:10:AT>"
    assert "q=chr7%3A140753336%3AA%3ET" in avi.atlas_link(BRAF)


def test_found_outputs_fields_and_evidence(ctx: ToolContext) -> None:
    client = FakeClient(SCORES)
    result = avi.avi_score(ctx, BRAF, backend=backend(client))
    out = result.outputs
    assert result.status == "found"
    assert out["avi_raw"] == pytest.approx(1.43, abs=1e-6)
    assert out["avi_quantile"] == pytest.approx(1 - 0.998304, abs=1e-6)
    assert out["avi_percentile"] == pytest.approx(1 - out["avi_quantile"])
    assert out["avi_phred"] == pytest.approx(27.706, abs=1e-2)
    assert out["top_modality"] is None
    assert client.calls == [("chr7:140753336:A>T", ["AVI_SCORE"])]  # no feature breakdown
    assert "feature" not in json.dumps(out).lower()
    [item] = result.evidence
    assert item.evidence_type == "predicted" and item.source == "AlphaGenome"
    assert item.model_version and item.model_version.startswith(avi.MODEL_LABEL)
    assert item.unit == "AVI Phred" and item.tool_call_id == result.call.id
    assert result.call.tool_version == "avi_score/1+atlas_api"


def test_top_modality_only_when_asked_and_breakdown_not_stored(ctx: ToolContext) -> None:
    client = FakeClient(SCORES)
    out = avi.avi_score(ctx, BRAF, top_modality=True, backend=backend(client)).outputs
    assert out["top_modality"] == "AlphaMissense"
    assert client.calls[-1][1] == ["AVI_SCORE", "AVI_SCORE_FEATURE_IMPORTANCE"]
    assert not any(k.startswith("fi_") for k in out) and "ALPHAMISSENSE" not in json.dumps(out)


def test_cache_hit_on_second_call(ctx: ToolContext) -> None:
    client = FakeClient(SCORES)
    first = avi.avi_score(ctx, BRAF, backend=backend(client))
    second = avi.avi_score(ctx, BRAF, backend=backend(client))
    assert not first.cached and second.cached
    assert len(client.calls) == 1
    assert second.outputs["avi_percentile"] == first.outputs["avi_percentile"]


@pytest.mark.parametrize(
    "variant",
    [
        VariantQuery(chrom="chr1", pos=100, ref="A", alt="-"),  # deletion
        VariantQuery(chrom="chr1", pos=100, ref="-", alt="T"),  # insertion
        VariantQuery(chrom="chr1", pos=100, ref="AC", alt="GT"),  # multi-base substitution
        VariantQuery(chrom="chrM", pos=3000, ref="T", alt="C"),  # not in the Atlas
    ],
)
def test_not_covered(ctx: ToolContext, variant: VariantQuery) -> None:
    result = avi.avi_score(ctx, variant, backend=backend(FakeClient(SCORES)))
    assert result.status == "not_covered"
    assert result.evidence == []
    text = json.dumps(result.outputs).lower()
    assert not any(word in text for word in NEGATIVE_CLAIM_WORDS)
    assert "avi_percentile" not in result.outputs


def test_snv_reference_mismatch_is_an_error_not_cached(ctx: ToolContext) -> None:
    key = "chr7:140753336:A>T"
    client = FakeClient(SCORES, {key: ValueError(f"Variant: {key} reference base does not match")})
    with pytest.raises(ValueError, match="reference base"):
        avi.avi_score(ctx, BRAF, backend=backend(client))
    client.errors.clear()
    assert not avi.avi_score(ctx, BRAF, backend=backend(client)).cached


def test_classify_error() -> None:
    assert avi.classify_error(ValueError("Requested entity was not found.")) == "not_covered"
    assert avi.classify_error(ValueError("Chromosome chrM not found.")) == "not_covered"
    assert avi.classify_error(ValueError("reference base does not match")) is None
    assert (
        avi.classify_error(ValueError("reference base does not match"), is_snv=False)
        == "not_covered"
    )
    assert avi.classify_error(RuntimeError("not found")) is None


def test_retries_retryable_errors() -> None:
    client = FakeClient(SCORES)
    calls = {"n": 0}
    inner = client.query_variant

    def flaky(variant: Any, *, requested_scorers: list[str]) -> dict[str, Any]:
        calls["n"] += 1
        if calls["n"] < 3:
            raise Retryable()
        return inner(variant, requested_scorers=requested_scorers)

    client.query_variant = flaky  # type: ignore[method-assign]
    sleeps: list[float] = []
    be = avi.AtlasBackend(client=client, sleep=sleeps.append, initial_backoff=1.0)
    assert be.outputs(BRAF)["status"] == "found"
    assert sleeps == [1.0, 2.0] and be.retries == 2


def test_rate_limiter_spaces_calls() -> None:
    now = {"t": 0.0}
    sleeps: list[float] = []

    def sleep(s: float) -> None:
        sleeps.append(round(s, 3))
        now["t"] += s

    limiter = avi.RateLimiter(per_second=4, clock=lambda: now["t"], sleep=sleep)
    for _ in range(3):
        limiter.wait()
    assert sleeps == [0.25, 0.25]
    avi.RateLimiter(per_second=None).wait()  # no cap: returns at once


def _input(tmp_path: Path, rows: list[tuple[str, int, str, str]], lifted: bool = True) -> Path:
    cols = (
        ["chrom_38", "start_38", "ref_38", "alt_38"] if lifted else ["chrom", "pos", "ref", "alt"]
    )
    frame = pd.DataFrame(rows, columns=cols)
    if lifted:
        frame["liftover_status"] = "ok"
    path = tmp_path / "in.parquet"
    frame.to_parquet(path, index=False)
    return path


def test_batch_counts_resumes_and_logs_errors(ctx: ToolContext, tmp_path: Path) -> None:
    rows = [
        ("chr7", 140753336, "A", "T"),
        ("chr7", 140753336, "A", "T"),  # duplicate row
        ("chr17", 7675088, "C", "T"),
        ("chr1", 100, "A", "-"),  # indel: not_covered
        ("chr2", 500, "G", "A"),  # error (reference mismatch)
    ]
    path = _input(tmp_path, rows)
    errors = {"chr2:500:G>A": ValueError("reference base does not match")}
    client = FakeClient(SCORES, errors)
    s = avi.run_batch(ctx, path, workers=3, backend=backend(client), log=lambda m: None)
    assert (s["rows"], s["unique"], s["variants"]) == (5, 4, 4)
    assert (s["queried"], s["found"], s["not_covered"], s["errors"]) == (4, 2, 1, 1)
    assert s["not_covered_share"] == pytest.approx(1 / 3)
    log = (ctx.runs_dir / ctx.run_id / "avi_errors.jsonl").read_text()  # type: ignore[operator]
    assert "chr2:500:G>A" in log
    # resume: only the failed variant is queried again
    client.errors.clear()
    client.scores["chr2:500:G>A"] = (0.1, 0.4)
    s2 = avi.run_batch(ctx, path, workers=2, backend=backend(client), log=lambda m: None)
    assert (s2["cached_before"], s2["queried"], s2["errors"], s2["found"]) == (3, 1, 0, 3)
    table = avi.scores_table(ctx, path)
    assert len(table) == 4 and set(table["status"]) == {"found", "not_covered"}
    assert table.loc[table["pos"] == 500, "avi_percentile"].iloc[0] == pytest.approx(0.4, abs=1e-6)


def test_batch_reads_plain_columns_and_drops_non_ok(ctx: ToolContext, tmp_path: Path) -> None:
    path = _input(tmp_path, [("chr7", 140753336, "A", "T")], lifted=False)
    s = avi.run_batch(ctx, path, backend=backend(FakeClient(SCORES)), log=lambda m: None)
    assert s["found"] == 1
    frame = pd.DataFrame(
        {
            "chrom_38": ["chr7", "chr7"],
            "start_38": [140753336, 1],
            "ref_38": ["A", "A"],
            "alt_38": ["T", "C"],
            "liftover_status": ["ok", "unmapped"],
        }
    )
    frame.to_parquet(path, index=False)
    variants, counts = avi.load_variants(path)
    assert counts["rows"] == 2 and counts["rows_ok"] == 1 and len(variants) == 1
    pd.DataFrame({"x": [1]}).to_parquet(path, index=False)
    with pytest.raises(Exception, match="needs columns"):
        avi.load_variants(path)
