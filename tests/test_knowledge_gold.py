"""Gold set: the five lookups on 10 hand-checked variants, real data (skipped if absent)."""

from pathlib import Path
from typing import Any

import pytest
import yaml

from veritum.tools.alphamissense import alphamissense_score
from veritum.tools.alphamissense import index_path as am_index
from veritum.tools.base import ToolContext, ToolError
from veritum.tools.civic import civic_lookup
from veritum.tools.clinvar import clinvar_lookup
from veritum.tools.hotspots import hotspot_lookup
from veritum.tools.intogen import intogen_driver
from veritum.tools.variants import VariantQuery

REPO = Path(__file__).parents[1]
GOLD = yaml.safe_load((Path(__file__).parent / "gold" / "knowledge_gold.yaml").read_text())
CASES = GOLD["variants"]


def _real_ctx(tmp_path: Path) -> ToolContext | None:
    ctx = ToolContext(data_dir=REPO / "data", cache_path=None, runs_dir=tmp_path / "runs")
    try:
        if not am_index(ctx).is_file():
            return None
    except ToolError:
        return None
    return ctx


def _have_clinvar(ctx: ToolContext, release: str) -> bool:
    return ctx.manifest.get(f"data/raw/clinvar/archive/clinvar_{release}.vcf.gz") is not None


def _clinvar(out: dict[str, Any]) -> dict[str, Any]:
    got: dict[str, Any] = {"status": out["status"]}
    if out["status"] == "found":
        rec = out["records"][0]
        got["variation_id"] = rec["variation_id"]
        got["germline"] = rec["germline"]["classification"] if rec["germline"] else None
    return got


def test_gold_set_has_ten_variants() -> None:
    assert len(CASES) == 10
    assert sum("clinvar_older" in c["expect"] for c in CASES) >= 1


@pytest.mark.parametrize("case", CASES, ids=[c["name"] for c in CASES])
def test_gold_variant(case: dict[str, Any], tmp_path: Path) -> None:
    ctx = _real_ctx(tmp_path)
    if ctx is None:
        pytest.skip("real data and lookup indexes not present")
    variant = VariantQuery(**case["variant"])
    expect = case["expect"]

    am = alphamissense_score(ctx, variant).outputs
    assert {k: am.get(k) for k in expect["alphamissense"]} == expect["alphamissense"]

    assert _clinvar(clinvar_lookup(ctx, variant).outputs) == expect["clinvar"]
    # VERITUM keeps only the pinned and label-only ClinVar snapshots (docs/data.md): the
    # older-snapshot check runs only where that snapshot is in the data folder.
    if "clinvar_older" in expect and _have_clinvar(ctx, expect["clinvar_older"]["release"]):
        older = dict(expect["clinvar_older"])
        as_of, release = older.pop("as_of"), older.pop("release")
        out = clinvar_lookup(ctx, variant, as_of=as_of).outputs
        assert out["snapshot"]["release"] == release
        assert _clinvar(out) == older

    civic = civic_lookup(ctx, variant).outputs
    want = dict(expect["civic"])
    profile, n_items = want.pop("single_profile_id", None), want.pop("single_profile_items", None)
    assert {k: civic.get(k) for k in want} == want
    if profile is not None:
        items = [i for i in civic["items"] if i["molecular_profile_id"] == profile]
        assert len(items) == n_items

    hot = hotspot_lookup(ctx, variant.gene or "", variant.protein_change).outputs
    assert {k: hot.get(k) for k in expect["hotspot"]} == expect["hotspot"]

    driver = intogen_driver(ctx, variant.gene or "", case["cancer_type"]).outputs
    assert {k: driver.get(k) for k in expect["intogen"]} == expect["intogen"]
