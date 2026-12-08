"""`score_calibration(model, score, gene, variant)`: likelihood ratio and evidence strength of an
AlphaMissense or AVI score as somatic oncogenicity evidence. Evidence type: predicted.

Reads the calibration artifact written by `veritum calibrate fit`
(data/processed/calibration/). Strata: AlphaMissense by gene role; AVI by gene role x
consequence class, which the tool computes from the variant (GENCODE v46 canonical CDS). The
strength is filled only where the stratum has a calibration and the score lies inside its
calibrated range; otherwise the call is `not_covered` and no strength is given (never guessed).

A gene without a canonical protein-coding CDS in GENCODE v46 (e.g. an older symbol such as
GPR133, or C17orf64) has no consequence class: AVI calls are `not_covered` with that reason;
AlphaMissense (stratified by gene role only) is calibrated as usual.

What a report may show: the likelihood ratio and the strength (`report_view`). The calibrated
probability is returned only inside `calibrated_probability`, next to the training prior it
depends on: it is P(oncogenic) at the share of positives in the training labels, not a
probability for this variant in this tumor, and reports must not show it as one.
"""

from __future__ import annotations

import hashlib
import json
from functools import lru_cache
from pathlib import Path
from typing import Any, Literal

from veritum.calibration.consequence import NoCanonicalCDSError, snv_consequence
from veritum.calibration.fit import apply, load_role, stratum_of
from veritum.calibration.labels import calibration_role, label_snapshots, settings_hash
from veritum.tools import intogen
from veritum.tools.base import ToolContext, ToolError, ToolResult, evidence_draft, run_tool
from veritum.tools.variants import VariantQuery

TOOL = "score_calibration"
CODE_VERSION = "3"
ScoreModel = Literal["alphamissense", "avi"]
SCOPE = {
    "alphamissense": "missense SNVs on the canonical transcript (AlphaMissense pathogenicity), "
    "by gene role",
    "avi": "SNVs in the canonical CDS (AlphaGenome AVI percentile), by gene role and consequence "
    "class (missense / truncating / other)",
}
SOURCE_OF = {"alphamissense": "alphamissense", "avi": "avi"}  # releases.yaml choices
# The only calibration outputs a report may display.
REPORT_FIELDS = ("likelihood_ratio", "likelihood_ratio_lower", "strength")
PROBABILITY_NOTE = (
    "P(oncogenic) at the training prior (share of positives among the training labels of this "
    "stratum); it is not the probability that this variant is oncogenic in this tumour and must "
    "not be shown as a probability in a report. Use the likelihood ratio and strength."
)


def artefact_path(ctx: ToolContext) -> Path:
    return ctx.processed(f"calibration/calibration_v0.{settings_hash()}.json")


@lru_cache(maxsize=4)
def _load(path: Path, mtime: float) -> tuple[dict[str, Any], str]:
    text = path.read_bytes()
    return json.loads(text), hashlib.sha256(text).hexdigest()


def load_artefact(ctx: ToolContext) -> tuple[dict[str, Any], str]:
    path = artefact_path(ctx)
    if not path.is_file():
        raise ToolError(f"missing {path}; run `veritum calibrate fit`")
    return _load(path, path.stat().st_mtime)


def report_view(outputs: dict[str, Any]) -> dict[str, Any]:
    """The fields a report may show: likelihood ratio, its lower bound and the strength (empty
    when the call is not `found`). Never the calibrated probability."""
    if outputs.get("status") != "found":
        return {}
    return {k: outputs[k] for k in REPORT_FIELDS}


def compute(
    ctx: ToolContext,
    model: ScoreModel,
    score: float,
    gene: str,
    variant: VariantQuery | None = None,
) -> dict[str, Any]:
    artefact, sha = load_artefact(ctx)
    primary = artefact["primary"]
    key = f"{model}/{primary}"
    roles = intogen.roles_by_gene(ctx)
    role = calibration_role(roles.get(gene))
    consequence = None
    no_cds: str | None = None
    if variant is not None and variant.is_snv:
        try:
            consequence = snv_consequence(ctx, gene, variant.pos, variant.ref, variant.alt)
        except NoCanonicalCDSError as exc:
            no_cds = str(exc)
    stratum = stratum_of(model, role, consequence)
    base: dict[str, Any] = {
        "model": model,
        "score": score,
        "gene": gene,
        "variant": None if variant is None else variant.label(),
        "role": role,
        "intogen_role": roles.get(gene),
        "consequence": consequence,
        "stratum": stratum,
        "calibration": {"key": key, "artefact_sha256": sha[:12], "scope": SCOPE[model]},
    }
    if stratum is None and no_cds is not None:
        return {
            **base,
            "status": "not_covered",
            "reason": (
                f"{no_cds}, so the variant has no consequence class; AVI is calibrated per "
                "consequence class for SNVs in the canonical CDS"
            ),
            "evidence": [],
        }
    if stratum is None:
        return {
            **base,
            "status": "not_covered",
            "reason": (
                f"AVI is calibrated per consequence class for SNVs in the canonical CDS of "
                f"{gene}; this variant is not one (or no variant was given)"
            ),
            "evidence": [],
        }
    cal = load_role(artefact, key, stratum)
    if cal is None:
        return {
            **base,
            "status": "not_covered",
            "reason": f"no {model} calibration for stratum {stratum} (too few training labels)",
            "evidence": [],
        }
    res = apply(cal, score)
    if res is None:
        return {
            **base,
            "status": "not_covered",
            "reason": (
                f"score {score} is outside the calibrated range [{cal.x_min}, {cal.x_max}] "
                f"for stratum {stratum}"
            ),
            "evidence": [],
        }
    label = "AlphaMissense" if model == "alphamissense" else "AVI percentile"
    description = (
        f"{label} {score:.4g} in {gene} ({stratum.replace('_', ' ')}): likelihood ratio for "
        f"oncogenic {res['likelihood_ratio']:.2f} (95% lower bound "
        f"{res['likelihood_ratio_lower']:.2f}); strength {res['strength']} [calibration v0, "
        f"labels as of {artefact['settings']['labels']['as_of']}]"
    )
    draft = evidence_draft(
        "computed",
        f"calibration_v0:{key}:{stratum}",
        "predicted",
        description,
        value=res["likelihood_ratio_lower"],
        unit="likelihood ratio for oncogenic, 95% lower bound",
        model_version=model_version(model, sha),
    )
    draft["calibrated_strength"] = res["strength"]
    return {
        **base,
        "status": "found",
        "likelihood_ratio": res["likelihood_ratio"],
        "likelihood_ratio_lower": res["likelihood_ratio_lower"],
        "strength": res["strength"],
        "calibrated_range": [cal.x_min, cal.x_max],
        "calibrated_probability": {
            "value": res["probability"],
            "lower": res["probability_lower"],
            "training_prior": cal.prior,
            "training_positives": cal.n_positives,
            "training_negatives": cal.n_negatives,
            "note": PROBABILITY_NOTE,
        },
        "evidence": [draft],
    }


def model_version(model: str, sha: str) -> str:
    snaps = label_snapshots()
    return (
        f"calibration v0 (isotonic by stratum; artefact sha256:{sha[:12]}; labels "
        f"{snaps['clinvar'].label}, {snaps['civic'].label}, gnomAD v4.1) on {model}"
    )


def score_calibration(
    ctx: ToolContext,
    model: ScoreModel,
    score: float,
    gene: str,
    variant: VariantQuery | None = None,
) -> ToolResult:
    if model not in SCOPE:
        raise ToolError(f"model must be one of {sorted(SCOPE)}, got {model!r}")
    _, sha = load_artefact(ctx)
    version = f"{TOOL}/{CODE_VERSION}+sha256:{sha[:12]}"
    inputs = {
        "model": model,
        "score": float(score),
        "gene": gene,
        "variant": None if variant is None else variant.model_dump(),
    }
    return run_tool(
        ctx,
        TOOL,
        version,
        inputs,
        lambda: compute(ctx, model, float(score), gene, variant),
        model_version=model_version(model, sha),
        snapshot_date=label_snapshots()["clinvar"].date,
        extra_sources=[SOURCE_OF[model]],
    )
