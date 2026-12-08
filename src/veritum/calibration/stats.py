"""Isotonic regression, likelihood ratios and evaluation metrics. numpy only."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np

FloatArray = np.ndarray


@dataclass(frozen=True)
class StepFunction:
    """A non-decreasing step function: value y[i] on [x[i], x[i+1]); defined on [x[0], x_max]."""

    x: tuple[float, ...]  # left edge of each step, increasing
    y: tuple[float, ...]
    x_max: float

    def __call__(self, scores: Sequence[float] | FloatArray) -> FloatArray:
        s = np.asarray(scores, dtype=float)
        idx = np.searchsorted(np.asarray(self.x), s, side="right") - 1
        out = np.asarray(self.y)[np.clip(idx, 0, len(self.y) - 1)].astype(float)
        out[(s < self.x[0]) | (s > self.x_max) | np.isnan(s)] = np.nan
        return out


def isotonic_fit(
    scores: Sequence[float] | FloatArray,
    labels: Sequence[int] | FloatArray,
    weights: Sequence[float] | FloatArray | None = None,
) -> StepFunction:
    """Pool-adjacent-violators fit of P(label = 1 | score), non-decreasing in score.

    Equal scores are pooled first, so the fit is a function of the score. Returns the steps
    with their left edges; the function is defined from the lowest to the highest score seen.
    """
    s = np.asarray(scores, dtype=float)
    y = np.asarray(labels, dtype=float)
    w = np.ones_like(s) if weights is None else np.asarray(weights, dtype=float)
    if s.size == 0:
        raise ValueError("isotonic_fit needs at least one point")
    if np.isnan(s).any():
        raise ValueError("scores contain NaN")
    order = np.argsort(s, kind="mergesort")
    s, y, w = s[order], y[order], w[order]
    uniq, start = np.unique(s, return_index=True)
    sw = np.add.reduceat(w, start)
    swy = np.add.reduceat(w * y, start)
    # PAV over the unique scores: blocks of (weight, weighted sum, left edge).
    bw: list[float] = []
    bs: list[float] = []
    bx: list[float] = []
    for xi, wi, si in zip(uniq.tolist(), sw.tolist(), swy.tolist(), strict=True):
        bw.append(wi)
        bs.append(si)
        bx.append(xi)
        while len(bw) > 1 and bs[-2] / bw[-2] >= bs[-1] / bw[-1]:
            wl, sl = bw.pop(), bs.pop()
            bx.pop()
            bw[-1] += wl
            bs[-1] += sl
    values = tuple(float(a / b) for a, b in zip(bs, bw, strict=True))
    return StepFunction(tuple(float(v) for v in bx), values, float(uniq[-1]))


def likelihood_ratio(p: FloatArray | float, prior: float, eps: float = 1e-6) -> FloatArray:
    """Positive likelihood ratio = posterior odds / prior odds (p clipped to [eps, 1 - eps])."""
    q = np.clip(np.asarray(p, dtype=float), eps, 1 - eps)
    return np.asarray((q / (1 - q)) / (prior / (1 - prior)))


def strength_of(lr: float, thresholds: dict[str, float]) -> str:
    """Highest strength whose LR threshold is met; "none" below the lowest."""
    best = "none"
    for name, cut in sorted(thresholds.items(), key=lambda kv: kv[1]):
        if lr >= cut:
            best = name
    return best


# --------------------------------------------------------------------------- metrics


def auroc(scores: FloatArray, labels: FloatArray) -> float:
    """Area under the ROC curve (Mann-Whitney; ties count one half). NaN if one class only."""
    s, y = np.asarray(scores, float), np.asarray(labels, int)
    n1, n0 = int(y.sum()), int((1 - y).sum())
    if n1 == 0 or n0 == 0:
        return float("nan")
    order = np.argsort(s, kind="mergesort")
    ranks = np.empty(len(s), dtype=float)
    sorted_s = s[order]
    uniq, start, counts = np.unique(sorted_s, return_index=True, return_counts=True)
    avg = start + (counts - 1) / 2.0 + 1.0  # average 1-based rank of each tie group
    ranks[order] = np.repeat(avg, counts)
    return float((ranks[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def auprc(scores: FloatArray, labels: FloatArray) -> float:
    """Average precision (step-wise area under precision-recall; tied scores enter together)."""
    s, y = np.asarray(scores, float), np.asarray(labels, int)
    n1 = int(y.sum())
    if n1 == 0:
        return float("nan")
    order = np.argsort(-s, kind="mergesort")
    s, y = s[order], y[order]
    # Evaluate only at the last index of each tie group.
    last = np.r_[np.nonzero(np.diff(s))[0], len(s) - 1]
    tp = np.cumsum(y)[last]
    fp = (last + 1) - tp
    precision = tp / (tp + fp)
    recall = tp / n1
    prev_recall = np.r_[0.0, recall[:-1]]
    return float(np.sum((recall - prev_recall) * precision))


def ece(probs: FloatArray, labels: FloatArray, bins: int = 10) -> float:
    """Expected calibration error with equal-width probability bins (weighted by bin size)."""
    p, y = np.asarray(probs, float), np.asarray(labels, float)
    if p.size == 0:
        return float("nan")
    idx = np.minimum((p * bins).astype(int), bins - 1)
    total = 0.0
    for b in range(bins):
        mask = idx == b
        if mask.any():
            total += mask.sum() * abs(p[mask].mean() - y[mask].mean())
    return float(total / p.size)


def brier(probs: FloatArray, labels: FloatArray) -> float:
    p, y = np.asarray(probs, float), np.asarray(labels, float)
    return float(np.mean((p - y) ** 2)) if p.size else float("nan")


def cluster_bootstrap(
    groups: Sequence[str] | FloatArray,
    statistic: Callable[[FloatArray], float],
    n_boot: int,
    seed: int,
    ci: float = 0.95,
) -> tuple[float, float, int]:
    """Percentile CI of `statistic(row_indices)` resampling whole groups (genes) with
    replacement. Returns (low, high, replicates with a finite value)."""
    g = np.asarray(groups)
    names, inverse = np.unique(g, return_inverse=True)
    members = [np.nonzero(inverse == i)[0] for i in range(len(names))]
    rng = np.random.default_rng(seed)
    values = []
    for _ in range(n_boot):
        pick = rng.integers(0, len(names), len(names))
        rows = np.concatenate([members[i] for i in pick]) if len(pick) else np.array([], int)
        v = statistic(rows)
        if np.isfinite(v):
            values.append(v)
    if not values:
        return float("nan"), float("nan"), 0
    alpha = (1 - ci) / 2
    lo, hi = np.quantile(values, [alpha, 1 - alpha])
    return float(lo), float(hi), len(values)


# --------------------------------------------------------------------------- reliability


def reliability_bins(
    probs: FloatArray, labels: FloatArray, bins: int = 10
) -> list[dict[str, float]]:
    """Non-empty equal-width bins of predicted probability: edges, n, positives, mean
    predicted and observed rate."""
    p, y = np.asarray(probs, float), np.asarray(labels, float)
    idx = np.minimum((p * bins).astype(int), bins - 1)
    out = []
    for b in range(bins):
        mask = idx == b
        if mask.any():
            out.append(
                {
                    "lo": b / bins,
                    "hi": (b + 1) / bins,
                    "n": int(mask.sum()),
                    "n_positives": int(y[mask].sum()),
                    "mean_predicted": float(p[mask].mean()),
                    "observed": float(y[mask].mean()),
                }
            )
    return out


def ece_positive_bins(probs: FloatArray, labels: FloatArray, bins: int = 10) -> float:
    """ECE over only the bins that hold at least one positive (weighted by their sizes), so the
    many all-negative low bins cannot hide miscalibration where positives sit."""
    rows = [b for b in reliability_bins(probs, labels, bins) if b["n_positives"] > 0]
    total = sum(b["n"] for b in rows)
    if not total:
        return float("nan")
    return float(sum(b["n"] * abs(b["mean_predicted"] - b["observed"]) for b in rows) / total)


def top_fraction(
    scores: FloatArray, probs: FloatArray, labels: FloatArray, fraction: float = 0.1
) -> dict[str, float]:
    """Calibration in the top `fraction` of raw scores (ties at the cut-off included): n,
    positives, mean predicted vs observed rate, their absolute gap and observed/expected."""
    s, p, y = np.asarray(scores, float), np.asarray(probs, float), np.asarray(labels, float)
    if s.size == 0:
        nan = float("nan")
        return {"threshold": nan, "n": 0, "n_positives": 0, "mean_predicted": nan,
                "observed": nan, "abs_gap": nan, "observed_over_expected": nan}  # fmt: skip
    cut = float(np.quantile(s, 1 - fraction))
    mask = s >= cut
    mean_p, obs = float(p[mask].mean()), float(y[mask].mean())
    return {
        "threshold": cut,
        "n": int(mask.sum()),
        "n_positives": int(y[mask].sum()),
        "mean_predicted": mean_p,
        "observed": obs,
        "abs_gap": abs(mean_p - obs),
        "observed_over_expected": obs / mean_p if mean_p > 0 else float("nan"),
    }
