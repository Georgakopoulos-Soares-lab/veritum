"""Calibration v0: isotonic P(oncogenic | score) per gene role, likelihood
ratios and evidence strength; held-out-gene metrics with bootstrap CIs.

For each score, negative set (with / without gnomAD) and stratum, an isotonic regression is
fitted on the training genes. Strata: AlphaMissense (missense SNVs) by gene role; AVI percentile
(coding SNVs) by gene role x consequence class (missense / truncating / other), so a nonsense
SNV is never scored by a curve fitted on missense labels or vice versa. The
evidence strength comes from the positive likelihood ratio LR = posterior odds / prior odds
(prior = share of positives in the role's training rows), with thresholds in calibration.yaml.
By default (`strength_from: lower`) the posterior used is the one-sided 95% lower bound over
bootstrap resamples of training genes, so a strength is never claimed on a lucky step.
A score outside the training range of its stratum, or a stratum without enough labels, has no
calibration (calibrated_strength None, never guessed).
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import pandas as pd

from veritum.calibration import stats
from veritum.calibration.consequence import CLASSES
from veritum.calibration.labels import ROLES, settings, settings_hash, with_labels

MODELS = {"alphamissense": "am", "avi": "avi"}
NEGATIVE_SETS = {"with_gnomad": True, "without_gnomad": False}
STRENGTHS = ("none", "supporting", "moderate", "strong")


def strata(model: str) -> list[str]:
    """Calibration strata of a score: roles (AlphaMissense) or role/class (AVI)."""
    if model == "avi":
        return [f"{role}/{cls}" for role in ROLES for cls in CLASSES]
    return list(ROLES)


def stratum_of(model: str, role: str, consequence: str | None) -> str | None:
    """Stratum key of a variant; AVI needs its consequence class (None if unknown)."""
    if model == "avi":
        return None if consequence is None else f"{role}/{consequence}"
    return role


def min_counts(model: str) -> tuple[int, int]:
    cfg = settings()["fit"]
    if model == "avi":
        return int(cfg["avi_strata"]["min_positives"]), int(cfg["avi_strata"]["min_negatives"])
    return int(cfg["min_positives"]), int(cfg["min_negatives"])


@dataclass
class RoleCalibration:
    role: str  # the stratum: a role, or role/consequence class for AVI
    n_positives: int
    n_negatives: int
    n_genes: int
    prior: float
    x: list[float]  # isotonic steps (left edges) and values (point estimate)
    y: list[float]
    x_min: float
    x_max: float
    grid_step: float
    lower: list[float]  # lower bound of P(oncogenic) on the grid from x_min (floored)
    grid_start: float
    n_bootstrap: int

    def point(self, score: float) -> float | None:
        if not self.in_range(score):
            return None
        return float(stats.StepFunction(tuple(self.x), tuple(self.y), self.x_max)([score])[0])

    def lower_bound(self, score: float) -> float | None:
        if not self.in_range(score):
            return None
        i = int(math.floor((score - self.grid_start) / self.grid_step + 1e-9))
        return float(self.lower[min(max(i, 0), len(self.lower) - 1)])

    def in_range(self, score: float) -> bool:
        return not math.isnan(score) and self.x_min <= score <= self.x_max


def strength_thresholds() -> dict[str, float]:
    return {k: float(v) for k, v in settings()["strength"].items()}


def apply(cal: RoleCalibration, score: float) -> dict[str, Any] | None:
    """P(oncogenic), its lower bound, LR and strength for one score (None: outside range)."""
    p = cal.point(score)
    lo = cal.lower_bound(score)
    if p is None or lo is None:
        return None
    lr_point = float(stats.likelihood_ratio(p, cal.prior))
    lr_lower = float(stats.likelihood_ratio(lo, cal.prior))
    use = lr_lower if settings()["fit"]["strength_from"] == "lower" else lr_point
    return {
        "probability": p,
        "probability_lower": lo,
        "likelihood_ratio": lr_point,
        "likelihood_ratio_lower": lr_lower,
        "strength": stats.strength_of(use, strength_thresholds()),
    }


def fit_role(
    rows: pd.DataFrame,
    score_col: str,
    role: str,
    seed: int,
    min_positives: int | None = None,
    min_negatives: int | None = None,
) -> RoleCalibration | None:
    """Fit one stratum on training rows (columns gene, label and the score); None if too few
    positives or negatives (defaults: the role minimums in calibration.yaml)."""
    cfg = settings()["fit"]
    r = rows[rows[score_col].notna()]
    n_pos, n_neg = int((r["label"] == 1).sum()), int((r["label"] == 0).sum())
    need_pos = int(cfg["min_positives"]) if min_positives is None else min_positives
    need_neg = int(cfg["min_negatives"]) if min_negatives is None else min_negatives
    if n_pos < need_pos or n_neg < need_neg:
        return None
    s, y = r[score_col].to_numpy(float), r["label"].to_numpy(int)
    fn = stats.isotonic_fit(s, y)
    step = float(cfg["grid_step"])
    start = math.floor(fn.x[0] / step) * step
    grid = start + step * np.arange(int(math.floor((fn.x_max - start) / step + 1e-9)) + 1)
    genes = r["gene"].to_numpy()
    names, inverse = np.unique(genes, return_inverse=True)
    members = [np.nonzero(inverse == i)[0] for i in range(len(names))]
    rng = np.random.default_rng(seed)
    curves = []
    for _ in range(int(cfg["bootstrap"])):
        pick = rng.integers(0, len(names), len(names))
        idx = np.concatenate([members[i] for i in pick])
        if y[idx].min() == y[idx].max():
            continue
        b = stats.isotonic_fit(s[idx], y[idx])
        curves.append(b(np.clip(grid, b.x[0], b.x_max)))
    lower = (
        np.quantile(np.vstack(curves), float(cfg["lower_quantile"]), axis=0) if curves else fn(grid)
    )
    return RoleCalibration(
        role=role,
        n_positives=n_pos,
        n_negatives=n_neg,
        n_genes=len(names),
        prior=n_pos / (n_pos + n_neg),
        x=list(fn.x),
        y=list(fn.y),
        x_min=float(fn.x[0]),
        x_max=fn.x_max,
        grid_step=step,
        lower=[float(v) for v in lower],
        grid_start=float(start),
        n_bootstrap=len(curves),
    )


def predict(
    rows: pd.DataFrame, score_col: str, cals: dict[str, RoleCalibration | None], model: str
) -> pd.DataFrame:
    """Add probability, probability_lower, likelihood_ratio(_lower), strength (NaN/None where
    the stratum has no calibration or the score is outside its range)."""
    out = []
    for r in rows.itertuples(index=False):
        key = stratum_of(model, str(r.role), getattr(r, "consequence", None))
        cal = None if key is None else cals.get(key)
        score = getattr(r, score_col)
        res = None if cal is None or score is None or pd.isna(score) else apply(cal, float(score))
        out.append(
            res
            or {
                "probability": np.nan,
                "probability_lower": np.nan,
                "likelihood_ratio": np.nan,
                "likelihood_ratio_lower": np.nan,
                "strength": None,
            }
        )
    return pd.concat([rows.reset_index(drop=True), pd.DataFrame(out)], axis=1)


def _metrics(pred: pd.DataFrame, score_col: str, seed: int) -> dict[str, Any]:
    cfg = settings()["evaluate"]
    p = pred[pred["probability"].notna()].reset_index(drop=True)
    y = p["label"].to_numpy(int)
    s = p[score_col].to_numpy(float)
    prob = p["probability"].to_numpy(float)
    genes = p["gene"].to_numpy()

    def ci(fn: Any) -> list[float]:
        lo, hi, _ = stats.cluster_bootstrap(
            genes, lambda idx: fn(idx), int(cfg["bootstrap"]), seed, float(cfg["ci"])
        )
        return [lo, hi]

    def m_auroc(idx: np.ndarray) -> float:
        return stats.auroc(s[idx], y[idx])

    def m_auprc(idx: np.ndarray) -> float:
        return stats.auprc(prob[idx], y[idx])

    def m_ece(idx: np.ndarray) -> float:
        return stats.ece(prob[idx], y[idx], int(cfg["ece_bins"]))

    def m_brier(idx: np.ndarray) -> float:
        return stats.brier(prob[idx], y[idx])

    bins = int(cfg["ece_bins"])
    frac = float(cfg["top_fraction"])

    def m_ece_pos(idx: np.ndarray) -> float:
        return stats.ece_positive_bins(prob[idx], y[idx], bins)

    def m_top_gap(idx: np.ndarray) -> float:
        return float(stats.top_fraction(s[idx], prob[idx], y[idx], frac)["abs_gap"])

    def m_top_oe(idx: np.ndarray) -> float:
        return float(stats.top_fraction(s[idx], prob[idx], y[idx], frac)["observed_over_expected"])

    strengths = {
        lab: {st: int(((p["strength"] == st) & (p["label"] == lab)).sum()) for st in STRENGTHS}
        for lab in (1, 0)
    }
    return {
        "n": len(p),
        "n_positives": int(y.sum()),
        "n_negatives": int(len(y) - y.sum()),
        "n_genes": int(len(set(genes))),
        "n_excluded": int(len(pred) - len(p)),
        "prevalence": float(y.mean()) if len(y) else float("nan"),
        "auroc": stats.auroc(s, y),
        "auroc_ci": ci(m_auroc),
        "auprc": stats.auprc(prob, y),
        "auprc_ci": ci(m_auprc),
        "ece": stats.ece(prob, y, int(cfg["ece_bins"])),
        "ece_ci": ci(m_ece),
        "brier": stats.brier(prob, y) if len(p) else float("nan"),
        "brier_ci": ci(m_brier),
        "ece_positive_bins": stats.ece_positive_bins(prob, y, bins),
        "ece_positive_bins_ci": ci(m_ece_pos),
        "top_decile": {
            **stats.top_fraction(s, prob, y, frac),
            "abs_gap_ci": ci(m_top_gap),
            "observed_over_expected_ci": ci(m_top_oe),
        },
        "reliability_bins": stats.reliability_bins(prob, y, bins),
        "strength_counts": {"positives": strengths[1], "negatives": strengths[0]},
    }


def run(table: pd.DataFrame, split: dict[str, str]) -> dict[str, Any]:
    """Fit and evaluate every (model, negative set, role); return the calibration artifact."""
    seed = int(settings()["split"]["seed"])
    result: dict[str, Any] = {
        "version": settings()["version"],
        "settings_hash": settings_hash(),
        "settings": settings(),
        "calibrations": {},
        "stratum_counts": {},
        "metrics": {},
    }
    gnomad_present = bool(table["neg_gnomad"].any())
    for neg_name, use_gnomad in NEGATIVE_SETS.items():
        if use_gnomad and not gnomad_present:
            continue
        labelled, conflicts = with_labels(table, use_gnomad)
        labelled["split"] = labelled["gene"].map(split)
        train = labelled[labelled["split"] == "train"]
        test = labelled[labelled["split"] == "test"]
        for model, col in MODELS.items():
            need_pos, need_neg = min_counts(model)
            cals: dict[str, RoleCalibration | None] = {}
            for key in strata(model):
                role, _, cls = key.partition("/")
                rows = train[train["role"] == role]
                if cls:
                    rows = rows[rows["consequence"] == cls]
                elif model == "alphamissense":
                    rows = rows[rows["consequence"] == "missense"]
                cals[key] = fit_role(rows, col, key, seed, need_pos, need_neg)
            name = f"{model}/{neg_name}"
            result["calibrations"][name] = {
                k: None if c is None else asdict(c) for k, c in cals.items()
            }
            result["stratum_counts"][name] = _stratum_counts(train, test, model, col)
            scored = test[test[col].notna()]
            if model == "alphamissense":
                scored = scored[scored["consequence"] == "missense"]
            pred = predict(scored, col, cals, model)
            m: dict[str, Any] = {
                "conflicts_dropped": conflicts,
                "pooled": _metrics(pred, col, seed),
            }
            for role in ROLES:
                m[role] = _metrics(pred[pred["role"] == role], col, seed)
            if model == "avi":
                for cls in CLASSES:
                    m[f"class:{cls}"] = _metrics(pred[pred["consequence"] == cls], col, seed)
            result["metrics"][name] = _clean(m)
    result["primary"] = "with_gnomad" if gnomad_present else "without_gnomad"
    cleaned: dict[str, Any] = _clean(result)
    return cleaned


def _stratum_counts(
    train: pd.DataFrame, test: pd.DataFrame, model: str, col: str
) -> dict[str, dict[str, int]]:
    """Training and held-out positives / negatives with the score, per stratum."""
    out = {}
    for key in strata(model):
        role, _, cls = key.partition("/")
        row: dict[str, int] = {}
        for part, frame in (("train", train), ("test", test)):
            f = frame[(frame["role"] == role) & frame[col].notna()]
            if cls:
                f = f[f["consequence"] == cls]
            row[f"{part}_positives"] = int((f["label"] == 1).sum())
            row[f"{part}_negatives"] = int((f["label"] == 0).sum())
        out[key] = row
    return out


def _clean(obj: Any) -> Any:
    """JSON-safe: NaN -> None, numpy scalars -> Python, private keys dropped."""
    if isinstance(obj, dict):
        return {k: _clean(v) for k, v in obj.items() if not str(k).startswith("_")}
    if isinstance(obj, list | tuple):
        return [_clean(v) for v in obj]
    if isinstance(obj, np.generic):
        obj = obj.item()
    if isinstance(obj, float) and not math.isfinite(obj):
        return None
    if hasattr(obj, "isoformat"):
        return obj.isoformat()
    return obj


def load_role(artefact: dict[str, Any], key: str, role: str) -> RoleCalibration | None:
    raw = artefact["calibrations"].get(key, {}).get(role)
    return None if raw is None else RoleCalibration(**raw)
