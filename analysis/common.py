"""Shared helpers for the analyses: pooled ratios and a one-arm bootstrap interval
(same seed and resample count as the plan's paired bootstrap)."""

from __future__ import annotations

from collections.abc import Hashable, Mapping, Sequence
from typing import Any

import numpy as np

from veritum.scoring.stats import N_BOOT, SEED, Obs, ratio

ARM_NAMES = {
    1: "1 LLM alone",
    2: "2 tools agent",
    3: "3 no verifier",
    4: "4 evidence only",
    5: "5 full system",
}


def pct(k: float, n: float) -> float | None:
    return round(100 * k / n, 1) if n else None


def pooled(obs: Obs) -> float:
    """Ratio of sums over every unit in `obs`."""
    return ratio(obs, list(obs))


def arm_interval(obs: Obs, n_boot: int = N_BOOT, seed: int = SEED) -> tuple[float, float]:
    """95% percentile interval of one arm's pooled ratio, bootstrap over units (variants)."""
    units: list[Hashable] = sorted(obs, key=str)
    if not units:
        return float("nan"), float("nan")
    num = np.array([obs[u][0] for u in units], dtype=float)
    den = np.array([obs[u][1] for u in units], dtype=float)
    rng = np.random.default_rng(seed)
    boot = np.empty(n_boot)
    for k in range(n_boot):
        idx = rng.integers(0, len(units), len(units))
        d = den[idx].sum()
        boot[k] = num[idx].sum() / d if d else np.nan
    b = boot[~np.isnan(boot)]
    if not len(b):
        return float("nan"), float("nan")
    return float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))


def md_table(rows: Sequence[Mapping[str, Any]], cols: Sequence[str] | None = None) -> str:
    """A Markdown table of `rows` (keys of the first row unless `cols` is given)."""
    if not rows:
        return "(none)\n"
    cols = list(cols or rows[0])

    def cell(v: Any) -> str:
        if isinstance(v, float):
            return f"{v:.4g}"
        return str(v if v is not None else "").replace("|", "/")

    out = ["| " + " | ".join(cols) + " |", "| " + " | ".join("---" for _ in cols) + " |"]
    out += ["| " + " | ".join(cell(r.get(c)) for c in cols) + " |" for r in rows]
    return "\n".join(out) + "\n"
