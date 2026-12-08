"""Tumor context: spectra, reference access, MSI, background models and the selection mapping."""

import gzip
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from veritum.tools import selection as S
from veritum.tools.background import GeneRegion, background, high_impact, impact_of, poisson_sf
from veritum.tools.base import ToolContext, run_tool
from veritum.tools.context import classify, mutation_msi_call, settings
from veritum.tools.msi import confusion, fit, predict
from veritum.tools.reference import CODE, Reference, _records, write_fasta
from veritum.tools.spectrum import (
    CHANNELS,
    channel_index,
    indel_at_homopolymer,
    named_features,
    rates,
    site_channels,
    spectrum,
    trinuc_counts,
    trinuc_of_channel,
)
from veritum.tools.variants import VariantQuery


def codes(seq: str) -> np.ndarray:
    return CODE[np.frombuffer(seq.encode(), dtype=np.uint8)]


# --------------------------------------------------------------------------- spectra


def test_channels_fold_to_the_pyrimidine_strand() -> None:
    assert len(CHANNELS) == 96 and CHANNELS[0] == "A[C>A]A" and CHANNELS[-1] == "T[T>G]T"
    i = channel_index("A", "C", "G", "T")
    assert CHANNELS[i] == "A[C>T]G"
    # G>A at CGT is C>T at ACG on the other strand
    assert channel_index("C", "G", "T", "A") == i
    assert channel_index("A", "C", "N", "T") is None and channel_index("A", "C", "G", "C") is None


def test_trinucleotide_counts_and_site_channels_agree() -> None:
    seq = "ACGTTGCAAGCTTACGGATCN"
    c = codes(seq)
    counts = trinuc_counts(c)
    assert counts.sum() == sum(1 for i in range(1, len(seq) - 1) if "N" not in seq[i - 1 : i + 2])
    alts, chans = site_channels(c)
    for k in range(1, len(seq) - 1):
        for j in range(3):
            alt = "ACGT"[alts[k - 1, j]]
            expect = channel_index(seq[k - 1], seq[k], seq[k + 1], alt)
            assert (chans[k - 1, j] if chans[k - 1, j] >= 0 else None) == expect
            if expect is not None:
                assert counts[trinuc_of_channel(expect)] > 0


def test_rates_add_up_to_the_sample_snv_count() -> None:
    rng = np.random.default_rng(0)
    seq = "".join(rng.choice(list("ACGT"), 5000))
    c = codes(seq)
    opp = trinuc_counts(c)
    counts = rng.integers(0, 20, 96)
    r = rates(counts, opp, n_snvs=300, pseudocount=0.5)
    _, chans = site_channels(c)
    total = r[chans[chans >= 0]].sum()
    assert total == pytest.approx(300, rel=1e-9)  # every possible SNV of the territory


def test_named_features() -> None:
    counts = spectrum(
        [
            channel_index("A", "C", "G", "T"),
            channel_index("T", "C", "A", "G"),
            channel_index("A", "T", "A", "C"),
            None,
        ]
    )
    f = named_features(counts)
    assert f["ct_at_cpg_fraction"] == pytest.approx(1 / 3)
    assert f["apobec_tcw_fraction"] == pytest.approx(1 / 3)
    assert named_features(np.zeros(96, dtype=int)) == {
        "ct_at_cpg_fraction": None,
        "apobec_tcw_fraction": None,
    }


def test_homopolymer_indels() -> None:
    c = codes("GCAAAAAAGT")  # A run of 6 at indices 2..7
    assert indel_at_homopolymer("DEL", "A", c, 4, 5)
    assert not indel_at_homopolymer("DEL", "A", c, 4, 7)
    assert indel_at_homopolymer("INS", "A", c, 2, 5)  # insertion before index 2
    assert not indel_at_homopolymer("INS", "G", c, 2, 5)
    assert not indel_at_homopolymer("DEL", "AA", c, 4, 5)
    assert classify("-", "A") == "INS" and classify("A", "-") == "DEL"
    assert classify("A", "T") == "SNV" and classify("AT", "GC") == "OTHER"


# --------------------------------------------------------------------------- reference


def test_reference_fetch(tmp_path: Path) -> None:
    raw = tmp_path / "ref.fa.gz"
    seq1 = "ACGT" * 40 + "A"
    with gzip.open(raw, "wt") as fh:
        fh.write(f">chr1 test\n{seq1[:50].lower()}\n{seq1[50:]}\n>chrUn_x\nNNNN\n>chr2\nGGCC\n")
    out = tmp_path / "ref.fa"
    lengths = write_fasta(_records(raw), out)
    assert lengths == {"chr1": 161, "chr2": 4}  # chrUn_x dropped
    ref = Reference(out)
    assert ref.fetch("chr1", 1, 5) == "ACGTA"
    assert ref.fetch("chr1", 59, 63) == seq1[58:63]  # across a line break
    assert ref.fetch("chr1", 160, 163) == "TANN"
    assert ref.fetch("chr2", 0, 2) == "NGG"
    assert list(ref.codes("chr2")) == [2, 2, 1, 1]


# --------------------------------------------------------------------------- MSI


def test_msi_fit_and_rule() -> None:
    f = pd.DataFrame(
        {
            "tmb_per_mb": [50, 40, 30, 5, 3, 60, 2],
            "hp_fraction": [0.8, 0.7, 0.6, 0.0, 0.65, 0.1, 0.0],
        }
    )
    truth = np.array([True, True, True, False, False, False, False])
    res = fit(f, truth, tmb_grid=(1.0, 10.0, 20.0), hp_grid=(0.0, 0.3, 0.6))
    assert (res["tmb_min"], res["hp_fraction_min"]) == (10.0, 0.3)
    assert res["sensitivity"] == 1.0 and res["specificity"] == 1.0
    c = confusion(predict(f, 10.0, 0.3), truth)
    assert (c["tp"], c["fp"]) == (3, 0)
    cfg = settings()["msi"]
    call, _ = mutation_msi_call(
        {"tmb_per_mb": cfg["tmb_min"], "hp_fraction": cfg["hp_fraction_min"]}
    )
    assert call == "MSI-H"
    assert mutation_msi_call({"tmb_per_mb": 100.0, "hp_fraction": 0.0})[0] == "MSS"


def test_poisson_sf() -> None:
    assert poisson_sf(0, 2.0) == 1.0 and poisson_sf(3, 0.0) == 0.0
    direct = 1 - sum(math.exp(-2.0) * 2.0**i / math.factorial(i) for i in range(3))
    assert poisson_sf(3, 2.0) == pytest.approx(direct)
    assert 0 < poisson_sf(40, 1.0) < 1e-40


def toy() -> tuple[pd.DataFrame, GeneRegion]:
    rng = np.random.default_rng(1)
    seq = "".join(rng.choice(list("ACGT"), 302))
    c = codes(seq)
    alts, chans = site_channels(c)
    table = pd.DataFrame(
        {
            "pos": np.repeat(np.arange(1001, 1301), 3),
            "ref": np.repeat([seq[i] for i in range(1, 301)], 3),
            "alt": ["ACGT"[a] for a in alts.ravel()],
            "channel": chans.ravel(),
            "am": np.where(np.arange(900) % 2 == 0, 0.9, np.nan),
            "avi": np.where(np.arange(900) % 2 == 0, np.nan, 0.5),
        }
    )
    return table, GeneRegion("ENSG0", "GENE0", "chr1", [(1001, 1300)])


def sample_context(n_snvs: int) -> dict[str, Any]:
    counts = np.full(96, n_snvs // 96)
    counts[: n_snvs - counts.sum()] += 1
    return {"n_snvs": int(counts.sum()), "n_indels": 10, "spectrum": counts.tolist()}


def test_hypermutated_sample_has_larger_background_and_lower_level() -> None:
    table, region = toy()
    hit = table[(table["am"] == 0.9)].iloc[0]
    calls = pd.DataFrame(
        {
            "chrom": ["chr1"],
            "start": [int(hit["pos"])],
            "end": [int(hit["pos"])],
            "ref": [hit["ref"]],
            "alt": [hit["alt"]],
            "kind": ["SNV"],
        }
    )
    opp = np.full(32, 10_000)
    low = background(sample_context(60), 30_000_000, opp, table, calls, region)
    hyper = background(sample_context(6000), 30_000_000, opp, table, calls, region)
    assert low["observed"] == hyper["observed"] == 1
    assert hyper["model_b"]["expected"] > 50 * low["model_b"]["expected"]
    assert hyper["model_b"]["p"] > low["model_b"]["p"]
    assert hyper["model_a"]["expected"] == pytest.approx(100 * low["model_a"]["expected"])
    lv_low = S.level_from(low["model_b"]["p"], driver_here=True)
    lv_hyper = S.level_from(hyper["model_b"]["p"], driver_here=True)
    assert S.ORDER.index(lv_hyper) < S.ORDER.index(lv_low)
    # impact of the hit is the same table lookup whatever the sample
    assert impact_of(table, int(hit["pos"]), str(hit["alt"])) == {
        "source": "AlphaMissense",
        "score": 0.9,
        "high": True,
    }
    few = background(sample_context(3), 30_000_000, opp, table, calls, region)
    assert few["model_used"] is None and not few["model_a"]["available"]


def test_high_impact_uses_alphamissense_then_avi() -> None:
    table = pd.DataFrame(
        {"am": [0.9, 0.2, np.nan, np.nan, np.nan], "avi": [0.1, 0.999, 0.995, 0.5, np.nan]}
    )
    assert high_impact(table).tolist() == [True, False, True, False, False]


# --------------------------------------------------------------------------- selection levels


def test_level_mapping() -> None:
    assert S.level_from(None, True) is None
    assert S.level_from(0.0005, True) == "strong"
    assert S.level_from(0.0005, False) == "moderate"
    assert S.level_from(0.005, True) == "moderate"
    assert S.level_from(0.03, True) == "weak"
    assert S.level_from(0.2, True) == "none_beyond_background"
    assert (
        S.combine(["Cancer Hotspots hotspot"], False, False, "none_beyond_background") == "strong"
    )
    assert S.combine([], True, True, "weak") == "moderate"
    assert S.combine([], True, True, None) == "moderate"
    assert S.combine([], False, True, None) == "insufficient"
    assert S.combine([], False, False, "none_beyond_background") == "none_beyond_background"


class Fake:
    """Stand-ins for the tools selection_level calls, logged through run_tool."""

    def __init__(
        self, ctx: ToolContext, p: float, hotspot: bool, high: bool, intogen: dict[str, Any]
    ) -> None:
        self.ctx, self.p, self.hotspot, self.high, self.intogen = ctx, p, hotspot, high, intogen

    def tool(self, name: str, outputs: dict[str, Any]) -> Any:
        return run_tool(self.ctx, name, "test", {"n": name}, lambda: {"evidence": [], **outputs})

    def install(self, monkeypatch: pytest.MonkeyPatch) -> None:
        bg = {
            "status": "found",
            "observed": 2,
            "model_used": "b",
            "background_expected": 0.4,
            "model_a": {"available": True, "p": self.p},
            "model_b": {"available": True, "p": self.p},
            "indel": {"observed": 0, "expected": 0.1, "p": 1.0},
        }
        monkeypatch.setattr(S, "selection_background", lambda *a, **k: self.tool("bg", bg))
        monkeypatch.setattr(
            S,
            "hotspot_lookup",
            lambda *a, **k: self.tool("hs", {"status": "found" if self.hotspot else "not_found"}),
        )
        monkeypatch.setattr(
            S, "clinvar_lookup", lambda *a, **k: self.tool("cv", {"status": "not_found"})
        )
        monkeypatch.setattr(
            S, "civic_lookup", lambda *a, **k: self.tool("ci", {"status": "not_found"})
        )
        monkeypatch.setattr(
            S,
            "intogen_driver",
            lambda *a, **k: self.tool("ig", {"status": "found", "is_driver": True, **self.intogen}),
        )
        region = GeneRegion("ENSG0", "GENE0", "chr1", [(1, 100)])
        monkeypatch.setattr(S, "coding_region", lambda *a, **k: region)
        monkeypatch.setattr(S, "resolve_gene", lambda *a, **k: ("GENE0", "symbol"))
        monkeypatch.setattr(S, "gene_table", lambda *a, **k: None)
        monkeypatch.setattr(
            S,
            "impact_of",
            lambda *a, **k: {
                "source": "AlphaMissense",
                "score": 0.9 if self.high else 0.1,
                "high": self.high,
            },
        )
        monkeypatch.setattr(S, "cohort_of", lambda sid: "tcga")


HERE = {"driver_in_cancer_type": True, "cancer_type": {"intogen_types": ["COAD"]}}
ELSEWHERE = {"driver_in_cancer_type": False, "cancer_type": {"intogen_types": ["COAD"]}}
UNMAPPED = {"driver_in_cancer_type": None, "cancer_type": {"intogen_types": []}}


@pytest.mark.parametrize(
    ("p", "hotspot", "high", "intogen", "expected"),
    [
        (0.5, True, True, HERE, "strong"),  # hotspot, whatever the background
        (0.0001, False, True, HERE, "strong"),  # driver for this cancer type, p < 0.001
        (0.03, False, True, HERE, "moderate"),  # driver for this type with a high-impact hit
        (0.03, False, True, ELSEWHERE, "weak"),  # type maps; a driver only elsewhere
        (0.03, False, True, UNMAPPED, "moderate"),  # type not in IntOGen: any cancer type
        (0.0001, False, False, HERE, "none_beyond_background"),  # not one of the counted hits
    ],
)
def test_selection_level_tool(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    p: float,
    hotspot: bool,
    high: bool,
    intogen: dict[str, Any],
    expected: str,
) -> None:
    ctx = ToolContext(
        data_dir=tmp_path / "d", cache_path=None, runs_dir=tmp_path / "runs", run_id="t"
    )
    Fake(ctx, p, hotspot, high, intogen).install(monkeypatch)
    monkeypatch.setattr(S.reference, "data_version", lambda c: "ref")
    monkeypatch.setattr(S.gencode, "data_version", lambda c: "gc")
    monkeypatch.setattr(
        S,
        "run_tool",
        lambda c, tool, v, inputs, compute, **kw: run_tool(
            c, "dummy_selection", v, inputs, compute
        ),
    )
    v = VariantQuery(chrom="chr1", pos=10, ref="A", alt="G", gene="GENE0", protein_change="K4E")
    r = S.selection_level(ctx, "TCGA-XX-0000-01", v, "COAD")
    assert r.outputs["level"] == expected
    sel = S.to_selection(r)
    assert sel.level == expected and sel.tool_call_id == r.call.id
    assert sel.background_expected == pytest.approx(0.4)
    assert set(r.outputs["tool_call_ids"]) == {
        "selection_background",
        "hotspot_lookup",
        "clinvar_lookup",
        "civic_lookup",
        "intogen_driver",
    }
    basis = r.outputs["intogen_basis_for_moderate"]
    assert basis == (
        "this cancer type" if intogen is not UNMAPPED else "any cancer type (type not in IntOGen)"
    )


# --------------------------------------------------------------------------- MSK panels


def test_panel_definition_files_are_read(tmp_path: Path) -> None:
    import io
    import tarfile

    from veritum.tools.context import panel_definitions, parse_panel_file

    text = "stable_id: IMPACT341\ndescription: test\ngene_list:\tTP53\tKRAS\tAPC\n"
    assert parse_panel_file(text) == ("IMPACT341", {"TP53", "KRAS", "APC"})
    assert parse_panel_file("description: no id\n") is None
    archive = tmp_path / "study.tar.gz"
    with tarfile.open(archive, "w:gz") as tar:
        for name, body in [
            ("study/data_gene_panel_impact341.txt", text),
            ("study/data_gene_panel_matrix.txt", "SAMPLE_ID\tmutations\nS1\tIMPACT341\n"),
            ("study/gene_panels/impact410.txt", "stable_id: IMPACT410\ngene_list: EGFR BRAF\n"),
        ]:
            data = body.encode()
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
    defs = panel_definitions(archive)
    assert set(defs) == {"IMPACT341", "IMPACT410"}  # the sample matrix is not a definition
    assert defs["IMPACT410"] == ({"EGFR", "BRAF"}, "study/gene_panels/impact410.txt")
    assert panel_definitions(tmp_path / "missing.tar.gz") == {}


def test_outdated_maf_symbols_resolve_by_position(monkeypatch: pytest.MonkeyPatch) -> None:
    from veritum.tools import background as B

    cds = pd.DataFrame(
        {
            "gene_id": ["ENSG1", "ENSG1", "ENSG2", "ENSG3"],
            "gene_name": ["ADGRV1", "ADGRV1", "OVL1", "OVL2"],
            "chrom": ["chr5", "chr5", "chr6", "chr6"],
            "start": [100, 300, 1000, 1005],
            "end": [200, 400, 1010, 1020],
        }
    )
    monkeypatch.setattr(B.gencode, "cds_table", lambda ctx: cds)
    ctx = ToolContext(cache_path=None, runs_dir=None)
    # the MAF symbol wins even when the position would point elsewhere
    assert B.resolve_gene(ctx, "ADGRV1", "chr6", 1007) == ("ADGRV1", "symbol")
    assert B.resolve_gene(ctx, "GPR98", "chr5", 350) == ("ENSG1", "position")  # old symbol
    assert B.resolve_gene(ctx, "GPR98", "chr5", 202) == ("ENSG1", "position")  # splice site
    assert B.resolve_gene(ctx, "GPR98", "chr5", 250) == (None, None)  # intron
    assert B.resolve_gene(ctx, "OLD", "chr6", 1007) == (None, None)  # overlap: ambiguous


def test_unresolved_gene_is_not_covered(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    ctx = ToolContext(
        data_dir=tmp_path / "d", cache_path=None, runs_dir=tmp_path / "runs", run_id="t"
    )
    monkeypatch.setattr(S, "resolve_gene", lambda *a, **k: (None, None))
    monkeypatch.setattr(S, "cohort_of", lambda sid: "tcga")
    monkeypatch.setattr(S.reference, "data_version", lambda c: "ref")
    monkeypatch.setattr(S.gencode, "data_version", lambda c: "gc")
    monkeypatch.setattr(
        S,
        "run_tool",
        lambda c, tool, v, inputs, compute, **kw: run_tool(
            c, "dummy_selection", v, inputs, compute
        ),
    )
    v = VariantQuery(chrom="chr6", pos=1007, ref="A", alt="G", gene="RP11-1.1")
    r = S.selection_level(ctx, "TCGA-XX-0000-01", v, "COAD")
    assert r.status == "not_covered" and r.outputs["gene_basis"] is None
    sel = S.to_selection(r)
    assert sel.level == "insufficient" and sel.tool_call_id == r.call.id


def test_missing_table_values_become_none() -> None:
    from veritum.tools.context import present

    assert present(float("nan")) is None and present(None) is None and present(pd.NA) is None
    assert present("Stable") == "Stable" and present(0.0) == 0.0
