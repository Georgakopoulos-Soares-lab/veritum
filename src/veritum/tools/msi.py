"""Mutation-based MSI call: fit on MSK-CHORD, validate on the published TCGA calls.

Features per sample (coding territory: the MSK panel, or the exome): TMB (nonsynonymous per
Mb) and the share of coding indels that are 1-bp indels at a reference homopolymer of at least
`homopolymer_min` bases. Rule: MSI-H if TMB >= tmb_min and share >= hp_fraction_min. The two
thresholds are chosen on MSK-CHORD (msi_type Instable vs Stable; Indeterminate, Do not report
and missing left out) by the largest Youden J (sensitivity + specificity - 1); ties go to the
lower TMB threshold, then the lower share. The fitted values are written into
tools/selection.yaml by hand, with their provenance.

The shipped thresholds were fitted this way before any test-slice run and validated on the 808
TCGA samples with a published call. MSK-CHORD data are not shipped with VERITUM; to refit,
download msk_chord_2024 from cBioPortal (CC BY-NC-ND 4.0) and run `veritum context fit-msi`.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
import pandas as pd

from veritum.tools import reference
from veritum.tools.base import ToolContext
from veritum.tools.context import (
    COHORTS,
    homopolymer_flags,
    normalise_calls,
    settings,
    territory,
)

TMB_GRID = tuple(float(x) for x in range(1, 61))
HP_GRID = tuple(round(x * 0.05, 2) for x in range(0, 20))


def feature_table(ctx: ToolContext, cohort: str, samples: pd.DataFrame) -> pd.DataFrame:
    """Per sample: tmb_per_mb, n_coding_indels, n_hp, hp_fraction. `samples` has sample_id,
    tmb_per_mb and (MSK-CHORD) gene_panel."""
    table, column = COHORTS[cohort][:2]
    cols = [
        "Hugo_Symbol",
        "Variant_Classification",
        "Variant_Type",
        column,
        "chrom_38",
        "start_38",
        "end_38",
        "ref_38",
        "alt_38",
        "liftover_status",
    ]
    if cohort == "tcga":
        cols.append("FILTER")
    raw = pd.read_parquet(
        ctx.processed(f"{table}.parquet"),
        columns=cols,
        filters=[("Variant_Type", "in", ["INS", "DEL"])],
    )
    raw = raw[raw[column].isin(set(samples["sample_id"])) & (raw["liftover_status"] == "ok")]
    if cohort == "tcga":
        raw = raw[raw["FILTER"] == "PASS"]
    calls = normalise_calls(raw).assign(sample_id=raw[column].to_numpy())
    calls = calls[calls["kind"].isin(["INS", "DEL"])]
    ref = reference.load_reference(ctx)
    min_run = int(settings()["msi"]["homopolymer_min"])
    rows = []
    panel_of = dict(
        zip(samples["sample_id"], samples.get("gene_panel", pd.Series(dtype=str)), strict=False)
    )
    by_sample = dict(tuple(calls.groupby("sample_id")))
    for sid, tmb in zip(samples["sample_id"], samples["tmb_per_mb"], strict=True):
        terr = territory(ctx, f"panel:{panel_of[sid]}" if cohort == "msk_chord" else "exome")
        mine = by_sample.get(sid)
        if mine is None or mine.empty:
            n, hp = 0, 0
        else:
            mine = mine[terr.mask(mine.reset_index(drop=True))] if len(mine) else mine
            hp = int(homopolymer_flags(ref, mine, min_run).sum()) if len(mine) else 0
            n = len(mine)
        rows.append(
            {
                "sample_id": sid,
                "tmb_per_mb": float(tmb),
                "n_coding_indels": n,
                "n_hp": hp,
                "hp_fraction": hp / n if n else 0.0,
            }
        )
    return pd.DataFrame(rows)


def confusion(pred: np.ndarray, truth: np.ndarray) -> dict[str, Any]:
    tp = int((pred & truth).sum())
    fn = int((~pred & truth).sum())
    tn = int((~pred & ~truth).sum())
    fp = int((pred & ~truth).sum())
    sens = tp / (tp + fn) if tp + fn else None
    spec = tn / (tn + fp) if tn + fp else None
    return {
        "n": len(pred),
        "positives": tp + fn,
        "tp": tp,
        "fn": fn,
        "tn": tn,
        "fp": fp,
        "sensitivity": sens,
        "specificity": spec,
    }


def predict(features: pd.DataFrame, tmb_min: float, hp_min: float) -> np.ndarray:
    return np.asarray(
        (features["tmb_per_mb"] >= tmb_min) & (features["hp_fraction"] >= hp_min), dtype=bool
    )


def fit(
    features: pd.DataFrame,
    truth: np.ndarray,
    tmb_grid: Sequence[float] = TMB_GRID,
    hp_grid: Sequence[float] = HP_GRID,
) -> dict[str, Any]:
    best: tuple[float, float, float] | None = None
    for t in tmb_grid:
        for h in hp_grid:
            c = confusion(predict(features, t, h), truth)
            j = (c["sensitivity"] or 0) + (c["specificity"] or 0) - 1
            if best is None or j > best[0] + 1e-12:
                best = (j, t, h)
    assert best is not None
    j, t, h = best
    return {
        "tmb_min": t,
        "hp_fraction_min": h,
        "youden_j": j,
        **confusion(predict(features, t, h), truth),
    }
