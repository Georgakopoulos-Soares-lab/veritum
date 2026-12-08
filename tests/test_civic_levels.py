"""CIViC items for a residue, an exon or a mutation type (codon / exon / class)."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from veritum.collector import templates
from veritum.tools import civic
from veritum.tools.base import ToolContext, ToolError
from veritum.tools.civic_scope import best, covers, scope_of, variant_class
from veritum.tools.snapshots import select_snapshot
from veritum.tools.variants import VariantQuery

REPO = Path(__file__).parents[1]


@pytest.mark.parametrize(
    ("name", "types", "level", "rule"),
    [
        ("V600", None, "codon", "missense substitutions of this residue"),
        ("G12", "protein_altering_variant", "codon", "missense substitutions of this residue"),
        ("E13fs", None, "codon", "frameshifts starting at this residue"),
        ("P968FS", None, "codon", "frameshifts starting at this residue"),
        ("Exon 19 Deletion", "inframe_deletion", "exon", "in-frame deletion"),
        ("Exon 20 Insertion", None, "exon", "in-frame insertion"),
        ("EXON 11 MUTATION", "exon_variant", "exon", "any protein-altering change"),
        ("EXON 1-2 MUTATION", "exon_variant", "exon", "any protein-altering change"),
        ("EXON 9 FRAMESHIFT", "exon_variant", "exon", "frameshift"),
        ("Truncating Mutation", None, "class", "mutation type: frameshift, nonsense"),
        ("FRAMESHIFT TRUNCATION", None, "class", "mutation type: frameshift"),
        ("ITD", "inframe_insertion", "class", "mutation type: duplication"),
    ],
)
def test_broader_names(name: str, types: str | None, level: str, rule: str) -> None:
    scope = scope_of(name, types)
    assert scope is not None and scope.level == level and scope.rule == rule


@pytest.mark.parametrize(
    ("name", "types"),
    [
        ("V600E", None),  # exact
        ("Mutation", None),  # gene-wide: a later release
        ("Loss-of-function", None),
        ("Wildtype", None),
        ("Overexpression", None),
        ("Amplification", None),
        ("Exon 1 Deletion", "exon_loss_variant"),  # a whole-exon loss, not a small deletion
        ("Exon 3 Deletion", None),  # untyped: not mapped
        ("Exon 2-18 Deletion", None),  # multi-exon deletion
        ("Exon 4-11 Deletion", "inframe_deletion"),
        ("Exon 14 Skipping Mutation", "exon_loss_variant"),
        ("Rare Exon 18-21 Mutation", "exon_variant"),
        ("Exon 18 Overexpression", None),
        ("Truncation", None),
        ("N-TERMINAL FRAME SHIFT", None),
    ],
)
def test_names_without_scope(name: str, types: str | None) -> None:
    assert scope_of(name, types) is None


def test_variant_class_is_shared_with_the_rule_table() -> None:
    from veritum.collector import resistance

    assert resistance.variant_class is variant_class
    assert variant_class("V600") == "codon" and variant_class("Exon 19 Deletion") == "exon"


def test_codon_scope() -> None:
    v600 = scope_of("V600")
    assert v600 is not None
    assert covers(v600, "V600M", 15) and covers(v600, "p.Val600Glu", None)
    assert not covers(v600, "V600*", 15)  # a stop is not a missense change of the residue
    assert not covers(v600, "A600M", 15)  # other reference residue
    assert not covers(v600, "V601E", 15) and not covers(v600, "V600=", 15)
    fs = scope_of("D53fs")
    assert fs is not None and covers(fs, "D53Tfs*11", 1) and not covers(fs, "D54Tfs*10", 1)


def test_exon_scope() -> None:
    del19 = scope_of("Exon 19 Deletion", "inframe_deletion")
    ins20 = scope_of("Exon 20 Insertion")
    any11 = scope_of("Exon 11 Mutation")
    assert del19 is not None and ins20 is not None and any11 is not None
    assert covers(del19, "E746_A750del", 19)
    assert covers(del19, "E746_S752delinsV", 19)  # removes six residues
    assert not covers(del19, "E746_A750del", 20)  # wrong exon
    assert not covers(del19, "L747P", 19) and not covers(del19, "D770_N771insSVD", 19)
    assert not covers(del19, "E746_A750del", None)  # exon not known
    assert covers(ins20, "D770_N771insSVD", 20) and covers(ins20, "V769_D770dup", 20)
    assert covers(ins20, "N771delinsGY", 20)  # adds a residue
    assert not covers(ins20, "E746_A750del", 20)
    assert covers(any11, "W557R", 11) and covers(any11, "K558*", 11)
    assert covers(any11, "W288Cfs*12", 11) and not covers(any11, "W557=", 11)


def test_class_scope() -> None:
    trunc = scope_of("Truncating Mutation")
    itd = scope_of("ITD")
    assert trunc is not None and itd is not None
    assert covers(trunc, "Q245*", None) and covers(trunc, "D53Tfs*11", None)
    assert not covers(trunc, "V600E", None) and not covers(trunc, "E746_A750del", None)
    assert covers(itd, "D600_E611dup", 14) and not covers(itd, "D835Y", 20)
    assert best(["class", "exon", "codon"]) == "codon" and best(["exon", "exact"]) == "exact"


# --------------------------------------------------------------------------- the lookup


def _release() -> civic.CivicRelease:
    names = [
        ("1", "BRAF", "V600E", "chr7", 140753336, "A", "T", "missense_variant"),
        ("2", "BRAF", "V600", None, None, None, None, "protein_altering_variant"),
        ("3", "BRAF", "Exon 15 Mutation", None, None, None, None, "exon_variant"),
        ("4", "BRAF", "Mutation", None, None, None, None, None),
        ("5", "TP53", "Truncating Mutation", None, None, None, None, None),
    ]
    variants = pd.DataFrame(
        [
            {
                "variant_id": vid,
                "feature_type": "Gene",
                "gene": gene,
                "variant": name,
                "chrom_38": chrom,
                "start_38": start,
                "ref_38": ref,
                "alt_38": alt,
                "variant_types": types,
                "protein_change": name if name[-1].isalpha() and name[1].isdigit() else None,
            }
            for vid, gene, name, chrom, start, ref, alt, types in names
        ]
    )
    variants["start_38"] = variants["start_38"].astype("Int64")
    profiles = {"1": ["1", "9"], "2": ["2"], "3": ["3", "9"], "4": ["4"], "5": ["5"]}
    sizes = {"1": 1, "2": 1, "3": 1, "4": 1, "5": 1, "9": 2}
    rows = []
    for eid, mp, name in [
        ("10", "1", "BRAF V600E"),
        ("11", "2", "BRAF V600"),
        ("12", "3", "BRAF Exon 15 Mutation"),
        ("13", "4", "BRAF Mutation"),
        ("14", "5", "TP53 Truncating Mutation"),
        ("15", "9", "BRAF V600E AND BRAF Exon 15 Mutation"),
    ]:
        rows.append(
            {
                "evidence_id": eid,
                "molecular_profile_id": mp,
                "molecular_profile": name,
                "evidence_level": "B",
                "evidence_type": "Predictive",
                "evidence_direction": "Supports",
                "significance": "Resistance",
                "disease": "Melanoma",
                "therapies": "Refametinib",
                "evidence_status": "accepted",
            }
        )
    evidence = pd.DataFrame(rows)
    return civic.CivicRelease(variants, profiles, sizes, evidence, civic.broader_variants(variants))


@pytest.fixture
def fake(monkeypatch: pytest.MonkeyPatch) -> ToolContext:
    monkeypatch.setattr(civic, "load_release", lambda _ctx, _snap: _release())
    monkeypatch.setattr(civic, "query_exon", lambda _ctx, _v: 15)
    return ToolContext(cache_path=None, runs_dir=None)


def test_lookup_levels(fake: ToolContext) -> None:
    snap = select_snapshot("civic", None)
    v600m = VariantQuery(chrom="chr7", pos=140753337, ref="C", alt="T", gene="BRAF",
                         protein_change="V600M")  # fmt: skip
    out = civic.lookup(fake, v600m, snap)
    assert out["status"] == "found" and out["match"] == "broader"
    assert out["civic_variant_ids"] == []  # no exact variant
    assert [(m["name"], m["level"]) for m in out["matched_variants"]] == [
        ("BRAF V600", "codon"),
        ("BRAF Exon 15 Mutation", "exon"),
    ]  # "BRAF Mutation" (gene-wide) is not matched
    levels = {i["evidence_id"]: (i["match_level"], i["matched_variant"]) for i in out["items"]}
    assert levels == {
        "11": ("codon", "BRAF V600"),
        "12": ("exon", "BRAF Exon 15 Mutation"),
        "15": ("exon", "BRAF Exon 15 Mutation"),  # complex profile, flagged as before
    }
    item = next(i for i in out["items"] if i["evidence_id"] == "11")
    text = templates.civic_therapy(item, out["snapshot"], ["refametinib"])
    assert text.startswith(
        "CIViC EID11 (BRAF V600; CIViC item for BRAF V600 (codon level), not this exact change)"
    )
    assert "(codon level)" in out["evidence"][0]["description"]


def test_lookup_exact_wins(fake: ToolContext) -> None:
    snap = select_snapshot("civic", None)
    v600e = VariantQuery(chrom="chr7", pos=140753336, ref="A", alt="T", gene="BRAF",
                         protein_change="V600E")  # fmt: skip
    out = civic.lookup(fake, v600e, snap)
    assert out["match"] == "coordinates" and out["civic_variant_ids"] == ["1"]
    levels = {i["evidence_id"]: i["match_level"] for i in out["items"]}
    assert levels == {"10": "exact", "11": "codon", "12": "exon", "15": "exact"}
    item = next(i for i in out["items"] if i["evidence_id"] == "10")
    assert "CIViC item for this exact variant" in templates.civic_item(item, out["snapshot"])


def test_lookup_class_and_none(fake: ToolContext) -> None:
    snap = select_snapshot("civic", None)
    q245 = VariantQuery(chrom="chr17", pos=7673776, ref="G", alt="A", gene="TP53",
                        protein_change="Q245*")  # fmt: skip
    out = civic.lookup(fake, q245, snap)
    assert [(i["evidence_id"], i["match_level"]) for i in out["items"]] == [("14", "class")]
    missense = q245.model_copy(update={"protein_change": "R248Q"})
    assert civic.lookup(fake, missense, snap)["status"] == "not_found"


def _real_ctx(tmp_path: Path) -> ToolContext | None:
    ctx = ToolContext(data_dir=REPO / "data", cache_path=None, runs_dir=tmp_path / "runs")
    try:
        snap = select_snapshot("civic", None)
        civic.load_release(ctx, snap)
    except (ToolError, FileNotFoundError, KeyError):
        return None
    return ctx


def test_real_release_braf_v600m_and_egfr_exon19(tmp_path: Path) -> None:
    ctx = _real_ctx(tmp_path)
    if ctx is None:
        pytest.skip("CIViC release not available")
    snap = select_snapshot("civic", None)
    braf = VariantQuery(chrom="chr7", pos=140753337, ref="C", alt="T", gene="BRAF",
                        protein_change="V600M")  # fmt: skip
    items = {i["evidence_id"]: i for i in civic.lookup(ctx, braf, snap)["items"]}
    assert items["1000"]["match_level"] == "codon"  # refametinib resistance, BRAF V600
    assert "Refametinib" in items["1000"]["therapies"]
    egfr = VariantQuery(chrom="chr7", pos=55174772, ref="GGAATTAAGAGAAGC", alt="-", gene="EGFR",
                        protein_change="E746_A750del")  # fmt: skip
    out = civic.lookup(ctx, egfr, snap)
    assert out["query_exon"] == 19
    assert {"name": "EGFR Exon 19 Deletion", "variant_id": "133", "level": "exon"} in out[
        "matched_variants"
    ]
