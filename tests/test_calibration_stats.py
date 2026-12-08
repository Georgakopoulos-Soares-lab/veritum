"""Isotonic regression, likelihood ratios and metrics."""

from __future__ import annotations

import itertools
import math

import numpy as np
import pytest

from veritum.calibration import stats


def test_isotonic_pools_violators() -> None:
    fn = stats.isotonic_fit([0.1, 0.2, 0.3, 0.4], [0, 1, 0, 1])
    # 0.2 and 0.3 violate (1 then 0) and are pooled to 0.5.
    assert fn.x == (0.1, 0.2, 0.4)
    assert fn.y == (0.0, 0.5, 1.0)
    assert list(fn([0.1, 0.25, 0.3, 0.4])) == [0.0, 0.5, 0.5, 1.0]


def test_isotonic_ties_pooled_and_monotone() -> None:
    rng = np.random.default_rng(1)
    s = rng.integers(0, 20, 500) / 20
    y = (rng.random(500) < s).astype(int)
    fn = stats.isotonic_fit(s, y)
    assert len(set(fn.x)) == len(fn.x)
    assert all(a <= b for a, b in itertools.pairwise(fn.y))
    # Weighted mean of the fit equals the mean label (PAV preserves totals).
    assert np.isclose(fn(s).mean(), y.mean())


def test_step_function_out_of_range_is_nan() -> None:
    fn = stats.isotonic_fit([0.2, 0.8], [0, 1])
    out = fn([0.1, 0.2, 0.5, 0.8, 0.9, float("nan")])
    assert np.isnan(out[0]) and np.isnan(out[4]) and np.isnan(out[5])
    assert list(out[1:4]) == [0.0, 0.0, 1.0]


def test_isotonic_rejects_empty_and_nan() -> None:
    with pytest.raises(ValueError):
        stats.isotonic_fit([], [])
    with pytest.raises(ValueError):
        stats.isotonic_fit([0.1, float("nan")], [0, 1])


def test_likelihood_ratio_and_strength() -> None:
    assert float(stats.likelihood_ratio(0.5, 0.5)) == pytest.approx(1.0)
    assert float(stats.likelihood_ratio(0.2, 0.1)) == pytest.approx((0.2 / 0.8) / (0.1 / 0.9))
    assert math.isfinite(float(stats.likelihood_ratio(1.0, 0.01)))
    cuts = {"supporting": 2.08, "moderate": 4.33, "strong": 18.7}
    assert stats.strength_of(1.5, cuts) == "none"
    assert stats.strength_of(2.08, cuts) == "supporting"
    assert stats.strength_of(10, cuts) == "moderate"
    assert stats.strength_of(100, cuts) == "strong"


def _brute_auroc(s: np.ndarray, y: np.ndarray) -> float:
    pos, neg = s[y == 1], s[y == 0]
    wins = sum((p > n) + 0.5 * (p == n) for p in pos for n in neg)
    return float(wins / (len(pos) * len(neg)))


def test_auroc_matches_pairwise_count_with_ties() -> None:
    rng = np.random.default_rng(2)
    s = rng.integers(0, 5, 60).astype(float)
    y = rng.integers(0, 2, 60)
    assert stats.auroc(s, y) == pytest.approx(_brute_auroc(s, y))
    assert math.isnan(stats.auroc(s, np.ones(60, int)))


def test_auprc_known_values() -> None:
    # Ranking pos, neg, pos: precision 1 at recall 0.5, 2/3 at recall 1.
    assert stats.auprc(np.array([0.9, 0.8, 0.7]), np.array([1, 0, 1])) == pytest.approx(
        0.5 * 1 + 0.5 * (2 / 3)
    )
    assert stats.auprc(np.array([0.5, 0.5]), np.array([1, 0])) == pytest.approx(0.5)


def test_ece_and_brier() -> None:
    p = np.array([0.1, 0.1, 0.9, 0.9])
    y = np.array([0, 0, 1, 1])
    assert stats.ece(p, y, 10) == pytest.approx(0.1)
    assert stats.brier(p, y) == pytest.approx(0.01)
    assert stats.ece(np.array([0.5, 0.5]), np.array([0, 1]), 10) == pytest.approx(0.0)


def test_cluster_bootstrap_is_seeded_and_brackets_estimate() -> None:
    rng = np.random.default_rng(3)
    groups = np.repeat([f"g{i}" for i in range(30)], 10)
    values = rng.normal(size=300)

    def mean(idx: np.ndarray) -> float:
        return float(values[idx].mean())

    a = stats.cluster_bootstrap(groups, mean, 200, seed=5)
    b = stats.cluster_bootstrap(groups, mean, 200, seed=5)
    assert a == b
    assert a[0] < values.mean() < a[1]
    assert a[2] == 200


def test_reliability_bins_and_positive_bin_ece() -> None:
    p = np.array([0.01] * 90 + [0.55] * 10)
    y = np.array([0] * 90 + [1] * 2 + [0] * 8)
    bins = stats.reliability_bins(p, y, 10)
    assert [(b["lo"], b["n"], b["n_positives"]) for b in bins] == [(0.0, 90, 0), (0.5, 10, 2)]
    # Overall ECE is diluted by the 90 well-calibrated negatives; the positive-bin ECE is not.
    assert stats.ece(p, y, 10) == pytest.approx((90 * 0.01 + 10 * 0.35) / 100)
    assert stats.ece_positive_bins(p, y, 10) == pytest.approx(0.35)
    assert math.isnan(stats.ece_positive_bins(p, np.zeros(100), 10))


def test_top_fraction() -> None:
    s = np.arange(100, dtype=float)
    p = np.where(s >= 90, 0.5, 0.01)
    y = (s >= 95).astype(int)
    top = stats.top_fraction(s, p, y, 0.1)
    assert top["n"] == 10 and top["n_positives"] == 5
    assert top["mean_predicted"] == pytest.approx(0.5) and top["observed"] == pytest.approx(0.5)
    assert top["abs_gap"] == pytest.approx(0.0) and top["observed_over_expected"] == 1.0
    assert stats.top_fraction(np.array([]), np.array([]), np.array([]))["n"] == 0
