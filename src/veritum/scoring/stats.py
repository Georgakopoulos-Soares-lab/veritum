"""Paired bootstrap intervals by variant (`ratio`, `paired_ratio`, `bootstrap_p`, `_interval`,
from VERITUM's preliminary development, with the seed and resample count as parameters). A pooled
measure is a ratio of sums over units (variants); a paired difference a - b uses the units both arms
have."""

from __future__ import annotations

from collections.abc import Hashable, Mapping, Sequence
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np

SEED = 6301
N_BOOT = 2000
Obs = Mapping[Hashable, tuple[float, float]]  # unit -> (numerator, denominator)


def bootstrap_p(boot: np.ndarray) -> float:
    """Two-sided bootstrap p-value of a difference: twice the smaller tail share at 0."""
    b = boot[~np.isnan(boot)]
    if not len(b):
        return float("nan")
    return float(min(1.0, 2 * min(np.mean(b <= 0), np.mean(b >= 0))))


def _interval(b: np.ndarray) -> tuple[float, float]:
    b = b[~np.isnan(b)]
    if not len(b):
        return float("nan"), float("nan")
    return float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))


@dataclass(frozen=True)
class Paired:
    measure: str
    a: str
    b: str
    value_a: float
    value_b: float
    diff: float  # a - b
    ci95: tuple[float, float]
    p: float
    n_units: int

    def row(self) -> dict[str, Any]:
        return asdict(self)


def ratio(obs: Obs, units: Sequence[Hashable]) -> float:
    num = sum(obs[u][0] for u in units if u in obs)
    den = sum(obs[u][1] for u in units if u in obs)
    return num / den if den else float("nan")


def paired_ratio(
    measure: str,
    a: Obs,
    b: Obs,
    names: tuple[str, str],
    n_boot: int = N_BOOT,
    seed: int = SEED,
) -> Paired:
    """a - b of a pooled ratio over the units both have, paired bootstrap over units."""
    units = sorted(set(a) & set(b), key=str)
    rng = np.random.default_rng(seed)
    boot = np.empty(n_boot)
    for k in range(n_boot):
        d = [units[j] for j in rng.integers(0, len(units), len(units))] if units else []
        boot[k] = ratio(a, d) - ratio(b, d)
    va, vb = ratio(a, units), ratio(b, units)
    return Paired(measure, *names, va, vb, va - vb, _interval(boot), bootstrap_p(boot), len(units))
