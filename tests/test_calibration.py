"""Calibration v0: labels, split, isotonic fit by role, the score_calibration tool.

Synthetic data only; the real run is recorded in docs/calibration.md.
"""

from __future__ import annotations

import datetime as dt
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from veritum.calibration import fit, labels, tool
from veritum.tools import civic
from veritum.tools.base import ToolContext
from veritum.tools.timefreeze import releases

CFG = labels.settings()["labels"]


def test_settings_and_snapshots() -> None:
    s = labels.settings()
    assert s["labels"]["as_of"] == dt.date(2025, 1, 6)
    snaps = labels.label_snapshots()
    assert snaps["clinvar"].release == "20250106"
    assert snaps["civic"].release == "01-Jan-2025"
    assert s["strength"] == {"supporting": 2.08, "moderate": 4.33, "strong": 18.7}
    assert labels.calibration_role("LoF") == "tumour_suppressor"
    assert labels.calibration_role("activating") == "oncogene"
    assert labels.calibration_role("ambiguous") == "other"
    assert labels.calibration_role(None) == "other"


def test_score_calibration_registered_for_time_freeze() -> None:
    reg = releases()
    assert reg.sources["gnomad"].date == dt.date(2024, 4, 19)
    assert reg.sources["gnomad"].kind == "static"
    assert reg.tools["score_calibration"].choices == ("alphamissense", "avi")


def test_clinvar_labels(tmp_path: Path) -> None:
    path = tmp_path / "cv.parquet"
    rows = {
        "chrom": ["chr1"] * 5,
        "pos": [10, 11, 12, 13, 14],
        "ref": ["A", "C", "G", "T", "AC"],
        "alt": ["G", "T", "A", "C", "A"],
        "variation_id": ["1", "2", "3", "4", "5"],
        "ONC": ["Oncogenic", None, "Uncertain_significance", "Likely_benign", "Oncogenic"],
        "CLNSIG": [None, "Benign", "Pathogenic", None, None],
    }
    pq.write_table(pa.table(rows), path)
    out = labels.clinvar_labels(path, CFG)
    assert list(out["pos"]) == [10, 11, 13]  # VUS/pathogenic-germline dropped; indel dropped
    assert list(out["pos_clinvar"]) == [True, False, False]
    assert list(out["neg_clinvar"]) == [False, True, True]


def _release() -> civic.CivicRelease:
    variants = pd.DataFrame(
        {
            "variant_id": ["1", "2", "3"],
            "chrom_38": ["chr7", "chr7", "chr12"],
            "start_38": pd.array([140753336, 140753337, 25245350], dtype="Int64"),
            "ref_38": ["A", "AC", "C"],
            "alt_38": ["T", "A", "A"],
            "coord_status": ["ok", "ok", "ok"],
        }
    )
    evidence = pd.DataFrame(
        {
            "molecular_profile_id": ["10", "11", "12", "10"],
            "evidence_type": ["Oncogenic", "Oncogenic", "Oncogenic", "Predictive"],
            "evidence_direction": ["Supports", "Supports", "Supports", "Supports"],
            "evidence_id": ["100", "101", "102", "103"],
        }
    )
    profiles = {"1": ["10"], "2": ["11"], "3": ["12", "13"]}
    sizes = {"10": 1, "11": 1, "12": 2, "13": 1}
    return civic.CivicRelease(variants, profiles, sizes, evidence)


def test_civic_positives_snvs_from_simple_profiles() -> None:
    out, counts = labels.civic_positives(_release(), CFG)
    assert out[["chrom", "pos", "ref", "alt"]].values.tolist() == [["chr7", 140753336, "A", "T"]]
    assert out["civic_eids"].tolist() == ["EID100"]
    assert counts["civic_items_complex_profile"] == 1  # EID102 (profile 12 has two variants)
    assert counts["civic_snvs"] == 1


def _segments() -> pd.DataFrame:
    cds = pd.DataFrame(
        {
            "gene_id": ["E1", "E1", "E2"],
            "gene_name": ["TSG1", "TSG1", "ONC1"],
            "transcript_id": ["T1", "T1", "T2"],
            "chrom": ["chr1", "chr1", "chr2"],
            "start": [100, 150, 500],
            "end": [120, 200, 600],
            "strand": ["+", "+", "-"],
        }
    )
    return labels.segments_table(cds)


def test_segments_and_assign_genes() -> None:
    seg = _segments()
    assert seg[["gene", "start", "end"]].values.tolist() == [
        ["TSG1", 100, 120],
        ["TSG1", 150, 200],
        ["ONC1", 500, 600],
    ]
    v = pd.DataFrame(
        {"chrom": ["chr1", "chr1", "chr2", "chr3"], "pos": [110, 130, 600, 5],
         "ref": ["A"] * 4, "alt": ["G"] * 4}
    )  # fmt: skip
    out = labels.assign_genes(v, seg)
    assert out[["pos", "gene"]].values.tolist() == [[110, "TSG1"], [600, "ONC1"]]


def test_assign_genes_overlaps_prefer_intogen_then_named() -> None:
    seg = pd.DataFrame(
        {
            "gene": ["KMT2D", "ENSG00000288710", "OTHER", "ENSG1", "LONG", "SHORT"],
            "gene_id": ["E1", "E2", "E3", "E4", "E5", "E6"],
            "chrom": ["chr12"] * 3 + ["chr1"] * 3,
            "start": [100, 150, 160, 10, 1000, 1500],
            "end": [300, 200, 170, 20, 5000, 1600],
        }
    )
    v = pd.DataFrame(
        {"chrom": ["chr12", "chr12", "chr12", "chr1", "chr1", "chr1"],
         "pos": [155, 165, 250, 15, 1550, 4000], "ref": ["A"] * 6, "alt": ["G"] * 6}
    )  # fmt: skip
    out = labels.assign_genes(v, seg, preferred={"KMT2D"})
    assert dict(zip(out["pos"], out["gene"], strict=True)) == {
        155: "KMT2D",  # IntOGen gene beats an Ensembl-ID-only gene
        165: "KMT2D",
        250: "KMT2D",  # covered only by the long segment (an earlier start)
        15: "ENSG1",  # an unnamed gene still gets labels where it is alone
        1550: "LONG",  # two named genes: name order
        4000: "LONG",
    }
    out2 = labels.assign_genes(v[v["pos"] == 165], seg)
    assert out2["gene"].tolist() == ["KMT2D"]  # named beats ENSG; KMT2D < OTHER


def _table(n_genes: int = 40, seed: int = 0) -> pd.DataFrame:
    """Synthetic label table: positives score high, negatives low, in two roles."""
    rng = np.random.default_rng(seed)
    rows: list[dict[str, Any]] = []
    for g in range(n_genes):
        role = "tumour_suppressor" if g % 2 else "oncogene"
        for i in range(60):
            is_pos = i < 6
            score = float(np.clip(rng.beta(6, 2) if is_pos else rng.beta(2, 6), 0, 1))
            rows.append(
                {
                    "gene": f"G{g}",
                    "role": role,
                    "chrom": "chr1",
                    "pos": g * 1000 + i,
                    "ref": "A",
                    "alt": "G",
                    "pos_clinvar": is_pos,
                    "pos_civic": False,
                    "neg_clinvar": not is_pos,
                    "neg_gnomad": (not is_pos) and i % 5 == 0,
                    "am": score,
                    "avi": score,
                    "consequence": "missense",
                }
            )
    return pd.DataFrame(rows)


def test_with_labels_drops_conflicts() -> None:
    t = _table(2)
    t.loc[0, "neg_gnomad"] = True  # a positive that is also common in gnomAD
    with_g, conflicts = labels.with_labels(t, use_gnomad=True)
    without_g, none = labels.with_labels(t, use_gnomad=False)
    assert conflicts == 1 and none == 0
    assert len(without_g) == len(with_g) + 1
    assert set(with_g["label"]) == {0, 1}


def test_split_genes_by_gene_and_stratum() -> None:
    t = _table(40)
    split = labels.split_genes(t, 0.2, seed=7)
    assert split == labels.split_genes(t, 0.2, seed=7)
    assert set(split) == set(t["gene"])
    test = [g for g, s in split.items() if s == "test"]
    assert len(test) == 8  # 20% of 20 genes in each of two roles
    for role in ("tumour_suppressor", "oncogene"):
        genes = set(t.loc[t["role"] == role, "gene"])
        assert sum(split[g] == "test" for g in genes) == 4


def test_label_counts() -> None:
    counts = labels.label_counts(_table(4), use_gnomad=True)
    ts = counts["by_role"]["tumour_suppressor"]
    assert ts["genes"] == 2 and ts["positives"] == 12 and ts["negatives"] == 108
    assert counts["total"]["positives"] == 24


def test_fit_role_and_apply() -> None:
    t, _ = labels.with_labels(_table(40), use_gnomad=False)
    rows = t[t["role"] == "oncogene"]
    cal = fit.fit_role(rows, "am", "oncogene", seed=1)
    assert cal is not None
    assert cal.prior == pytest.approx(0.1)
    assert cal.n_bootstrap > 150
    hi, lo = fit.apply(cal, cal.x_max), fit.apply(cal, cal.x_min)
    assert hi is not None and lo is not None
    assert hi["probability"] > 0.5 > lo["probability"]
    assert hi["probability_lower"] <= hi["probability"]
    assert hi["strength"] in ("moderate", "strong") and lo["strength"] == "none"
    assert fit.apply(cal, cal.x_max + 0.01) is None and fit.apply(cal, float("nan")) is None
    # Lower bound is non-decreasing (pointwise quantile of non-decreasing curves).
    assert all(a <= b + 1e-12 for a, b in zip(cal.lower, cal.lower[1:], strict=False))


def test_fit_role_needs_enough_labels() -> None:
    t, _ = labels.with_labels(_table(4), use_gnomad=False)
    assert fit.fit_role(t[t["role"] == "oncogene"], "am", "oncogene", seed=1) is None


def test_run_reports_metrics_for_both_negative_sets() -> None:
    t = _table(40)
    split = labels.split_genes(t, 0.2, seed=3)
    result = fit.run(t, split)
    assert result["primary"] == "with_gnomad"
    assert set(result["metrics"]) == {
        "alphamissense/with_gnomad",
        "alphamissense/without_gnomad",
        "avi/with_gnomad",
        "avi/without_gnomad",
    }
    pooled = result["metrics"]["alphamissense/without_gnomad"]["pooled"]
    assert pooled["auroc"] > 0.85
    assert pooled["auroc_ci"][0] <= pooled["auroc"] <= pooled["auroc_ci"][1]
    assert pooled["n_genes"] == 8
    assert result["calibrations"]["alphamissense/with_gnomad"]["other"] is None
    json.dumps(result, allow_nan=False)  # artifact is plain JSON


def test_run_without_gnomad_negatives() -> None:
    t = _table(40).assign(neg_gnomad=False)
    result = fit.run(t, labels.split_genes(t, 0.2, seed=3))
    assert result["primary"] == "without_gnomad"
    assert all(k.endswith("without_gnomad") for k in result["metrics"])


@pytest.fixture
def artefact_ctx(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> ToolContext:
    t = _table(40)
    result = fit.run(t, labels.split_genes(t, 0.2, seed=3))
    ctx = ToolContext(data_dir=tmp_path / "data", cache_path=None, runs_dir=None)
    path = tool.artefact_path(ctx)
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps(result), encoding="utf-8")
    roles = {"TSG1": "LoF", "ONC1": "activating", "AMB1": "ambiguous"}
    monkeypatch.setattr(tool.intogen, "roles_by_gene", lambda ctx: roles)
    return ctx


def test_tool_found_carries_calibrated_strength(artefact_ctx: ToolContext) -> None:
    res = tool.score_calibration(artefact_ctx, "alphamissense", 0.95, "TSG1")
    out = res.outputs
    assert res.status == "found" and out["role"] == "tumour_suppressor"
    assert out["calibration"]["key"] == "alphamissense/with_gnomad"
    item = res.evidence[0]
    assert item.evidence_type == "predicted" and item.source == "computed"
    assert item.calibrated_strength == out["strength"]
    assert item.model_version and "calibration v0" in item.model_version
    assert res.call.freezable == "model" and res.call.data_release_date == dt.date(2025, 1, 6)


def test_tool_not_covered_without_role_or_out_of_range(artefact_ctx: ToolContext) -> None:
    other = tool.score_calibration(artefact_ctx, "avi", 0.5, "AMB1")  # role "other": no fit
    assert other.status == "not_covered" and other.evidence == []
    unknown = tool.score_calibration(artefact_ctx, "avi", 0.5, "NOTAGENE")
    assert unknown.outputs["role"] == "other" and unknown.status == "not_covered"
    out = tool.score_calibration(artefact_ctx, "alphamissense", 1.5, "ONC1")
    assert out.status == "not_covered" and "outside the calibrated range" in out.outputs["reason"]


def test_tool_refuses_unknown_model(artefact_ctx: ToolContext) -> None:
    from veritum.tools.base import ToolError

    with pytest.raises(ToolError):
        tool.score_calibration(artefact_ctx, "cadd", 0.5, "TSG1")  # type: ignore[arg-type]


def _with_truncating(n_pos: int, role: str = "oncogene") -> pd.DataFrame:
    """_table plus truncating rows (n_pos positives, 30 negatives) in one role."""
    base = _table(40)
    genes = sorted(set(base.loc[base["role"] == role, "gene"]))
    rows = []
    for i in range(n_pos + 30):
        rows.append(
            {
                **base.iloc[0].to_dict(),
                "gene": genes[i % len(genes)],
                "role": role,
                "pos": 10**7 + i,
                "pos_clinvar": i < n_pos,
                "neg_clinvar": i >= n_pos,
                "neg_gnomad": False,
                "am": np.nan,
                "avi": 0.99 if i < n_pos else 0.5,
                "consequence": "truncating",
            }
        )
    return pd.concat([base, pd.DataFrame(rows)], ignore_index=True)


def test_avi_strata_by_consequence_need_ten_positives() -> None:
    assert fit.strata("avi")[:3] == [
        "tumour_suppressor/missense",
        "tumour_suppressor/truncating",
        "tumour_suppressor/other",
    ]
    assert fit.stratum_of("avi", "oncogene", None) is None
    assert fit.stratum_of("alphamissense", "oncogene", "truncating") == "oncogene"
    few = _with_truncating(9)
    result = fit.run(few, labels.split_genes(few, 0.2, seed=3))
    cals = result["calibrations"]["avi/with_gnomad"]
    assert cals["oncogene/missense"] is not None
    assert cals["oncogene/truncating"] is None  # < 10 training positives
    counts = result["stratum_counts"]["avi/with_gnomad"]["oncogene/truncating"]
    assert counts["train_positives"] + counts["test_positives"] == 9
    many = _with_truncating(40)
    result = fit.run(many, labels.split_genes(many, 0.2, seed=3))
    trunc = result["calibrations"]["avi/with_gnomad"]["oncogene/truncating"]
    assert trunc is not None and trunc["n_positives"] >= 10
    # Truncating rows never enter a missense curve, and AlphaMissense ignores them.
    assert (
        result["calibrations"]["avi/with_gnomad"]["oncogene/missense"]["n_positives"]
        == (result["stratum_counts"]["avi/with_gnomad"]["oncogene/missense"]["train_positives"])
    )
    assert "class:truncating" in result["metrics"]["avi/with_gnomad"]
    top = result["metrics"]["alphamissense/with_gnomad"]["pooled"]["top_decile"]
    assert top["n"] > 0 and top["observed_over_expected_ci"][0] is not None


def test_tool_reports_lr_and_strength_not_probability(artefact_ctx: ToolContext) -> None:
    res = tool.score_calibration(artefact_ctx, "alphamissense", 0.95, "TSG1")
    out = res.outputs
    assert "probability" not in out and "probability_lower" not in out
    prob = out["calibrated_probability"]
    assert set(prob) >= {"value", "lower", "training_prior", "note"}
    assert 0 < prob["training_prior"] < 1 and "must not be shown" in prob["note"]
    view = tool.report_view(out)
    assert set(view) == {"likelihood_ratio", "likelihood_ratio_lower", "strength"}
    item = res.evidence[0]
    assert item.value == out["likelihood_ratio_lower"]
    assert item.unit is not None and "likelihood ratio" in item.unit
    assert "P(oncogenic)" not in item.description and "probability" not in item.description
    nc = tool.score_calibration(artefact_ctx, "alphamissense", 1.5, "ONC1")
    assert tool.report_view(nc.outputs) == {}


def test_tool_avi_uses_consequence_stratum(
    artefact_ctx: ToolContext, monkeypatch: pytest.MonkeyPatch
) -> None:
    from veritum.tools.variants import VariantQuery

    v = VariantQuery(chrom="chr1", pos=100, ref="A", alt="G", gene="ONC1")
    monkeypatch.setattr(tool, "snv_consequence", lambda ctx, g, p, r, a: "missense")
    found = tool.score_calibration(artefact_ctx, "avi", 0.9, "ONC1", v)
    assert found.status == "found" and found.outputs["stratum"] == "oncogene/missense"
    monkeypatch.setattr(tool, "snv_consequence", lambda ctx, g, p, r, a: "truncating")
    trunc = tool.score_calibration(artefact_ctx, "avi", 0.99, "ONC1", v)
    assert trunc.status == "not_covered" and trunc.outputs["stratum"] == "oncogene/truncating"
    assert trunc.evidence == []
    monkeypatch.setattr(tool, "snv_consequence", lambda ctx, g, p, r, a: None)
    outside = tool.score_calibration(artefact_ctx, "avi", 0.99, "ONC1", v)
    assert outside.status == "not_covered" and outside.outputs["stratum"] is None


def test_tool_gene_without_canonical_cds_is_not_covered_not_refused(
    artefact_ctx: ToolContext, monkeypatch: pytest.MonkeyPatch
) -> None:
    """GPR133, C17orf64 (no canonical CDS in GENCODE v46): not covered, no longer refused."""
    from veritum.calibration.consequence import NoCanonicalCDSError
    from veritum.tools.variants import VariantQuery

    def no_cds(ctx: ToolContext, gene: str, pos: int, ref: str, alt: str) -> str | None:
        raise NoCanonicalCDSError(f"{gene} has no canonical protein-coding CDS in GENCODE v46")

    monkeypatch.setattr(tool, "snv_consequence", no_cds)
    v = VariantQuery(chrom="chr1", pos=100, ref="A", alt="G", gene="GPR133")
    avi = tool.score_calibration(artefact_ctx, "avi", 0.9, "GPR133", v)
    assert avi.status == "not_covered" and avi.evidence == []
    assert "no canonical protein-coding CDS in GENCODE v46" in avi.outputs["reason"]
    # AlphaMissense is calibrated by gene role only: it needs no consequence class.
    am = tool.score_calibration(artefact_ctx, "alphamissense", 0.95, "GPR133", v)
    assert am.status in ("found", "not_covered") and am.outputs["consequence"] is None
    assert "reason" not in am.outputs or "CDS" not in am.outputs["reason"]


def test_gene_consequences_raises_no_canonical_cds(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import pandas as pd

    from veritum.calibration import consequence
    from veritum.tools.base import ToolError

    cds = pd.DataFrame({"gene_name": ["TP53"], "gene_id": ["ENSG00000141510"]})
    monkeypatch.setattr(consequence.gencode, "cds_table", lambda ctx: cds)
    ctx = ToolContext(data_dir=tmp_path, cache_path=None, runs_dir=None)
    with pytest.raises(consequence.NoCanonicalCDSError, match="C17orf64") as info:
        consequence.gene_consequences(ctx, "C17orf64")
    assert isinstance(info.value, ToolError)


def test_labels_command_builds_the_snapshot_index_when_missing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from veritum.calibration import cli as CLI
    from veritum.tools import clinvar
    from veritum.tools.base import ToolContext

    built: list[str] = []
    monkeypatch.setattr(clinvar, "index_path", lambda ctx, snap: tmp_path / f"{snap.release}.pq")
    monkeypatch.setattr(clinvar, "build_index", lambda ctx, snap: built.append(snap.release))
    CLI._ensure_label_index(ToolContext(data_dir=tmp_path))
    assert built == ["20250106"]
    (tmp_path / "20250106.pq").write_text("x")
    CLI._ensure_label_index(ToolContext(data_dir=tmp_path))
    assert built == ["20250106"]  # present: not rebuilt
