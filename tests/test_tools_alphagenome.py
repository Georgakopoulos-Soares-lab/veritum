"""alphagenome_score with a mock model (no API, no GPU), API retries, tissue map."""

import re
from pathlib import Path
from typing import Any

import pandas as pd
import pytest

from veritum.tools import alphagenome as ag
from veritum.tools.alphagenome import (
    ApiBackend,
    LocalBackend,
    ag_alleles,
    alphagenome_score,
    check_tissue_map,
    score_with_model,
    tissue_for_cancer_type,
    tissue_map,
    weights_id,
)
from veritum.tools.alphagenome_mock import MockModel
from veritum.tools.base import ToolContext, ToolError
from veritum.tools.intogen import cancer_type_map
from veritum.tools.variants import VariantQuery

LIVER, BCELL = "UBERON:0002107", "CL:0000236"
SNV = VariantQuery(chrom="chr1", pos=1_000_000, ref="A", alt="G")


def ctx_for(tmp_path: Path) -> ToolContext:
    return ToolContext(
        data_dir=tmp_path / "data",
        cache_path=tmp_path / "cache/tools.sqlite",
        runs_dir=tmp_path / "runs",
        run_id="t",
    )


def mock_backend(name: str = "local") -> LocalBackend:
    return LocalBackend(model=MockModel(), weights="mock-weights", name=name)


@pytest.mark.parametrize(
    ("ref", "alt", "expected"),
    [("A", "G", (100, "A", "G")), ("-", "TT", (101, "", "TT")), ("AC", "-", (100, "AC", ""))],
)
def test_ag_alleles(ref: str, alt: str, expected: tuple[int, str, str]) -> None:
    assert ag_alleles(VariantQuery(chrom="chr1", pos=100, ref=ref, alt=alt)) == expected


def test_tidy_table_from_mock_model() -> None:
    table = score_with_model(MockModel(), SNV, 2**20)
    assert list(table.columns) == list(ag.SCORE_COLUMNS)
    assert set(table["output_type"]) == set(ag.SCORERS)
    assert table["variant_id"].iloc[0] == "chr1:1000000:A>G"
    assert table.loc[table["output_type"] == "SPLICE_JUNCTIONS", "junction_start"].notna().all()
    with pytest.raises(ToolError):
        score_with_model(MockModel(), SNV, 1000)


def test_score_found_for_tissue(tmp_path: Path) -> None:
    result = alphagenome_score(ctx_for(tmp_path), SNV, LIVER, gene="GENEB", backend=mock_backend())
    out = result.outputs
    assert out["status"] == "found" and out["tissue"] == LIVER
    assert out["expression"][0]["gene_name"] == "GENEB"  # the query gene comes first
    assert {t["track_name"].split()[0] for t in out["expression"][0]["tracks"]} == {LIVER}
    assert out["accessibility"]["tissue"] == LIVER
    assert set(out["splicing"]) == {"splice_sites", "splice_site_usage", "splice_junctions"}
    kinds = [e.source_record_id for e in result.evidence]
    assert kinds[0].startswith("ENSG00000000002:RNA_SEQ:")
    assert all(e.evidence_type == "predicted" and e.model_version for e in result.evidence)
    assert "local:AlphaGenome weights mock-weights" in result.call.tool_version


def test_accessibility_fallback_and_missing(tmp_path: Path) -> None:
    out = alphagenome_score(
        ctx_for(tmp_path), SNV, LIVER, backend=mock_backend(), accessibility_tissue=BCELL
    ).outputs
    assert out["accessibility"]["tissue"] == BCELL
    none = alphagenome_score(
        ctx_for(tmp_path), SNV, LIVER, backend=mock_backend(), accessibility_tissue="CL:0000999"
    ).outputs
    assert none["accessibility"] is None and none["notes"]


def test_not_covered(tmp_path: Path) -> None:
    ctx = ctx_for(tmp_path)
    lifted = alphagenome_score(ctx, SNV, LIVER, backend=mock_backend(), liftover_status="split")
    assert lifted.outputs["status"] == "not_covered" and not lifted.evidence
    unknown = alphagenome_score(ctx, SNV, "UBERON:0009999", backend=mock_backend())
    assert unknown.outputs["status"] == "not_covered"


def test_cache_separates_backends(tmp_path: Path) -> None:
    ctx = ctx_for(tmp_path)
    a = alphagenome_score(ctx, SNV, LIVER, backend=mock_backend("local"))
    b = alphagenome_score(ctx, SNV, LIVER, backend=mock_backend("local"))
    c = alphagenome_score(ctx, SNV, LIVER, backend=mock_backend("api"))
    assert b.cached and not c.cached
    assert a.call.tool_version != c.call.tool_version


class Flaky:
    """Fails with a retryable gRPC-like error `n` times, then delegates to a mock model."""

    class Code:
        name = "RESOURCE_EXHAUSTED"

    class Error(Exception):
        def code(self) -> Any:
            return Flaky.Code()

    def __init__(self, n: int) -> None:
        self.n = n
        self.inner = MockModel()

    def score_variant(self, *args: Any, **kwargs: Any) -> list[Any]:
        if self.n > 0:
            self.n -= 1
            raise Flaky.Error("quota")
        return self.inner.score_variant(*args, **kwargs)


class FakeClock:
    def __init__(self) -> None:
        self.now = 0.0
        self.sleeps: list[float] = []

    def __call__(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.sleeps.append(round(seconds, 3))
        self.now += seconds


def test_api_backend_retries_with_backoff() -> None:
    clock = FakeClock()
    api = ApiBackend(
        model=Flaky(2), requests_per_minute=0, initial_backoff=2.0, sleep=clock.sleep, clock=clock
    )
    table = api.score(SNV, 2**20)
    assert not table.empty and clock.sleeps == [2.0, 4.0]
    with pytest.raises(Flaky.Error):
        ApiBackend(
            model=Flaky(10), requests_per_minute=0, max_attempts=3, sleep=clock.sleep, clock=clock
        ).score(SNV, 2**20)


def test_api_backend_rate_limit() -> None:
    clock = FakeClock()
    api = ApiBackend(model=MockModel(), requests_per_minute=30, sleep=clock.sleep, clock=clock)
    for _ in range(3):
        api.score(SNV, 2**20)
    assert clock.sleeps == [2.0, 2.0]  # 30/min -> 2 s apart


def test_api_key_never_in_outputs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("ALPHAGENOME_API_KEY", raising=False)
    env = tmp_path / ".env"
    env.write_text('OTHER=1\nALPHAGENOME_API_KEY="secret-test-value"\n')
    assert ag.load_api_key(env) == "secret-test-value"
    with pytest.raises(ToolError):
        ag.load_api_key(tmp_path / "missing.env")
    assert "secret" not in ApiBackend(model=MockModel()).model_version()


def test_weights_id(tmp_path: Path) -> None:
    hf = tmp_path / "models--google--alphagenome-all-folds/snapshots/abc123"
    kg = tmp_path / "kagglehub/models/google/alphagenome/jax/all_folds/1"
    for p in (hf, kg):
        p.mkdir(parents=True)
    assert weights_id(hf) == "huggingface:google/alphagenome-all-folds@abc123"
    assert weights_id(kg) == "kaggle:google/alphagenome/jax/all_folds/1"
    assert weights_id(tmp_path) == f"checkpoint:{tmp_path.name}"
    with pytest.raises(ToolError):
        LocalBackend().score(SNV, 2**20)  # no checkpoint / reference directory


def test_tissue_map_shape() -> None:
    mapping = tissue_map()
    term = re.compile(r"^(UBERON|CL):\d{7}$")
    for types in mapping.values():
        for terms in types.values():
            assert all(term.match(t) for t in terms)
    # Same cancer types as the IntOGen map, so every cohort type has a tissue entry.
    for system in ("tcga", "pcawg"):
        assert set(mapping[system]) == set(cancer_type_map()[system])
    assert tissue_for_cancer_type("Lymph-CLL").tissue == BCELL
    assert tissue_for_cancer_type("SARC").tissue is None
    assert tissue_for_cancer_type("unknown").system is None


def test_check_tissue_map() -> None:
    meta = pd.DataFrame(
        {
            "output_type": ["RNA_SEQ", "SPLICE_SITE_USAGE", "SPLICE_JUNCTIONS", "DNASE"],
            "ontology_curie": [BCELL] * 4,
            "biosample_name": ["B cell"] * 4,
        }
    )
    rows = {(r["system"], r["cancer_type"]): r for r in check_tissue_map(meta)}
    cll = rows[("pcawg", "Lymph-CLL")]
    assert cll["missing_tracks"] == [] and cll["accessibility_tissue"] == BCELL
    assert rows[("pcawg", "Liver-HCC")]["missing_tracks"] == list(ag.TISSUE_OUTPUTS)


def test_splice_site_scores_protein_coding_only() -> None:
    table = score_with_model(MockModel(), SNV, 2**20)
    sites = table["output_type"].isin(["SPLICE_SITES", "SPLICE_SITE_USAGE"])
    table.loc[sites & (table["gene_name"] == "GENEB"), "gene_type"] = "lncRNA"
    rows = ag.filter_tissue(table, LIVER, LIVER)
    for out in ("SPLICE_SITES", "SPLICE_SITE_USAGE"):
        assert set(rows.loc[rows["output_type"] == out, "gene_name"]) == {"GENEA"}
    # RNA-seq and junctions keep every gene
    assert set(rows.loc[rows["output_type"] == "RNA_SEQ", "gene_name"]) == {"GENEA", "GENEB"}
    out = ag.summarise(table, LIVER, LIVER, None, "mock")
    assert [g["gene_name"] for g in out["splicing"]["splice_sites"]] == ["GENEA"]
