"""Literature spellings of indels and stop codons, cDNA of indels, and which
term matched (exact change or same position)."""

from __future__ import annotations

import datetime as dt
from typing import Any

import numpy as np
import pandas as pd
import pytest

from veritum.calibration import consequence
from veritum.collector import sections, templates
from veritum.tools.base import ToolContext
from veritum.tools.literature import records as R
from veritum.tools.literature import tools
from veritum.tools.literature.text import (
    cdna_forms,
    change_terms,
    expand_terms,
    find_passages,
    match_kind,
    protein_aliases,
    term_kinds,
)
from veritum.tools.variants import VariantQuery


def _forms(change: str, kind: str) -> list[str]:
    return [t for t, k in change_terms(change) if k == kind and not t.startswith("p.")]


def test_frameshift_stk11_d53tfs11() -> None:
    assert _forms("D53Tfs*11", "exact") == [
        "D53Tfs*11", "D53TfsX11", "Asp53Thrfs*11", "Asp53ThrfsTer11"
    ]  # fmt: skip
    assert _forms("D53Tfs*11", "same_position") == [
        "D53Tfs", "Asp53Thrfs", "D53fs*11", "D53fs", "Asp53fs"
    ]  # fmt: skip
    assert "p.D53Tfs*11" in protein_aliases("D53Tfs*11")
    assert protein_aliases("p.Asp53Thrfs*11") == protein_aliases("D53Tfs*11")


def test_stop_pten_q245() -> None:
    assert _forms("Q245*", "exact") == ["Q245*", "Q245X", "Gln245Ter", "Gln245*"]
    assert _forms("Q245*", "same_position") == []
    assert protein_aliases("Gln245Ter") == protein_aliases("Q245*")


def test_inframe_egfr_exon19_deletion() -> None:
    assert _forms("E746_A750del", "exact") == ["E746_A750del", "Glu746_Ala750del"]
    assert _forms("A767_V769insASV", "exact") == [
        "A767_V769insASV", "Ala767_Val769insAlaSerVal"
    ]  # fmt: skip
    assert _forms("E746_S752delinsV", "exact") == ["E746_S752delinsV", "Glu746_Ser752delinsVal"]
    assert _forms("T123dup", "exact") == ["T123dup", "Thr123dup"]


def test_braf_v600e_unchanged() -> None:
    assert protein_aliases("V600E") == ["V600E", "p.V600E", "Val600Glu", "p.Val600Glu"]
    assert expand_terms(["BRAF", "V600E"]) == ["BRAF", "V600E", "p.V600E", "Val600Glu",
                                               "p.Val600Glu"]  # fmt: skip
    assert tools.exact_terms("V600E", "c.1799T>A") == ["V600E", "Val600Glu", "c.1799T>A"]
    assert tools.position_terms("V600E") == []


def test_cdna_forms() -> None:
    assert cdna_forms("c.2235_2249delGGAATTAAGAGAAGC") == [
        "c.2235_2249delGGAATTAAGAGAAGC", "c.2235_2249del", "c.2235_2249del15"
    ]  # fmt: skip
    assert cdna_forms("c.157delG") == ["c.157delG", "c.157del"]
    assert cdna_forms("1882dupT") == ["c.1882dupT", "c.1882dup"]
    assert cdna_forms("c.2252_2276delCATCTinsA") == ["c.2252_2276delCATCTinsA",
                                                     "c.2252_2276delinsA"]  # fmt: skip
    assert cdna_forms("c.35G>T") == ["c.35G>T"]
    assert tools.exact_terms("D53Tfs*11", "c.157delG")[-2:] == ["c.157delG", "c.157del"]


def test_match_kinds_on_sentences() -> None:
    kinds = term_kinds(["D53Tfs*11", "c.157delG"])
    text = [
        ("abstract", "STK11 p.D53Tfs*11 was found. Another tumor had D53fs. The c.157del allele.")
    ]
    found = find_passages(text, list(kinds))
    assert [match_kind(p.terms, kinds) for p in found] == ["exact", "same_position", "exact"]
    assert match_kind([], kinds) is None
    other = find_passages([("title", "STK11 D53fs*20 in lung cancer")], list(kinds))
    assert [match_kind(p.terms, kinds) for p in other] == ["same_position"]  # D53fs only


def test_passages_mark_the_match(monkeypatch: pytest.MonkeyPatch) -> None:
    rec = R.Record(
        id="PMID:1", source="PubMed", title="STK11 D53fs in lung cancer",
        abstract="We saw STK11 p.Asp53ThrfsTer11 in one patient.", date="2020-01-01",
        date_basis="pubdate", link="https://pubmed.ncbi.nlm.nih.gov/1/",
    )  # fmt: skip
    monkeypatch.setattr(tools, "load_document", lambda _c, _d, _a: (rec, None, None))
    out = tools.passages(None, "PMID:1", ["D53Tfs*11"], None, 10)  # type: ignore[arg-type]
    assert [(i["quote_at"]["field"], i["term_match"]) for i in out["items"]] == [
        ("title", "same_position"),
        ("abstract", "exact"),
    ]
    text = templates.literature(out["items"][0], "title")
    assert "mentions the same position ('D53fs'), not the full change" in text
    text = templates.literature(out["items"][1], "abstract")
    assert "mentions the exact change ('Asp53ThrfsTer11')" in text


def test_litvar_items_are_marked() -> None:
    recs = [
        R.Record("PMID:1", "PubMed", "PTEN Q245X", None, "2020", None, "l"),
        R.Record("PMID:2", "PubMed", "PTEN Gln245Ter and others", None, "2020", None, "l"),
        R.Record("PMID:3", "PubMed", "PTEN in cancer", None, "2020", None, "l"),
    ]
    items: list[dict[str, Any]] = [{"id": r.id} for r in recs]
    tools.mark_items(items, recs, tools.variant_term_kinds("Q245*", "c.733C>T"))
    assert [(i["term_match"], i["matched_terms"]) for i in items] == [
        ("exact", ["Q245X"]),
        ("exact", ["Gln245Ter"]),
        (None, []),
    ]


def test_versions_bumped() -> None:
    assert tools._version("litvar_lookup", "x") == "litvar_lookup/5+x"
    assert tools._version("extract_passages", "x") == "extract_passages/3+x"


# --------------------------------------------------------------------------- indel cDNA


def test_hgvs_deletion_and_insertion() -> None:
    coding = "ATGAAAGCTTTTC"
    assert consequence.hgvs_deletion(coding, 3, 3, set()) == "c.6delA"  # shifted 3'
    assert consequence.hgvs_deletion(coding, 6, 7, set()) == "c.7_8delGC"
    assert consequence.hgvs_deletion(coding, 3, 3, {3}) == "c.4delA"  # not across a junction
    assert consequence.hgvs_insertion(coding, 3, "A", set()) == "c.6dupA"
    assert consequence.hgvs_insertion(coding, 7, "GG", set()) == "c.8_9insGG"
    assert consequence.hgvs_insertion(coding, 8, "TT", set()) == "c.11_12dupTT"  # 3'-most


def _cds(monkeypatch: pytest.MonkeyPatch, strand: str) -> ToolContext:
    cds = pd.DataFrame(
        {"chrom": ["chr1", "chr1"], "start": [100, 200], "end": [105, 205], "strand": [strand] * 2,
         "gene_name": ["G"] * 2, "gene_id": ["E1"] * 2}
    )  # fmt: skip
    genome = {p: b for p, b in zip(range(100, 106), "ATGAAA", strict=True)}
    genome |= {p: b for p, b in zip(range(200, 206), "GCTTTC", strict=True)}

    def coding(_ctx: ToolContext, _chrom: str, st: str, positions: np.ndarray) -> str:
        bases = "".join(genome[int(p)] for p in positions)
        return "".join(consequence.COMPLEMENT[b] for b in bases) if st == "-" else bases

    monkeypatch.setattr(consequence.gencode, "cds_table", lambda _ctx: cds)
    monkeypatch.setattr(consequence, "coding_sequence", coding)
    return ToolContext(cache_path=None, runs_dir=None)


def test_indel_cdna_change_plus_strand(monkeypatch: pytest.MonkeyPatch) -> None:
    ctx = _cds(monkeypatch, "+")
    assert consequence.indel_cdna_change(ctx, "G", "chr1", 103, "A", "-") == "c.6delA"
    assert consequence.indel_cdna_change(ctx, "G", "chr1", 200, "GC", "-") == "c.7_8delGC"
    assert consequence.indel_cdna_change(ctx, "G", "chr1", 105, "-", "AA") is None  # junction
    assert consequence.indel_cdna_change(ctx, "G", "chr1", 201, "-", "C") == "c.8dupC"
    assert consequence.indel_cdna_change(ctx, "G", "chr1", 103, "C", "-") is None  # ref differs
    assert consequence.indel_cdna_change(ctx, "G", "chr1", 150, "A", "-") is None  # intron
    assert consequence.indel_cdna_change(ctx, "G", "chr1", 103, "A", "T") is None  # SNV


def test_indel_cdna_change_minus_strand(monkeypatch: pytest.MonkeyPatch) -> None:
    ctx = _cds(monkeypatch, "-")
    # Transcript order 205..200 then 105..100: coding strand GAAAGC TTTCAT.
    assert consequence.indel_cdna_change(ctx, "G", "chr1", 204, "T", "-") == "c.4delA"


def test_variant_cdna_prefers_the_maf_hgvsc() -> None:
    rec: Any = type("Rec", (), {"ctx": None})()
    v = VariantQuery(chrom="chr19", pos=1207066, ref="G", alt="-", gene="STK11",
                     protein_change="D53Tfs*11")  # fmt: skip
    assert sections.variant_cdna(rec, v, "ENST00000326873.12:c.157delG") == "c.157delG"
    assert (
        sections.variant_cdna(rec, v.model_copy(update={"protein_change": None}), "c.1A>G") is None
    )


def test_inputs_carry_hgvsc() -> None:
    v = VariantQuery(chrom="chr1", pos=1, ref="A", alt="G")
    assert sections.Inputs(v, "LUAD", None, dt.date(2025, 1, 1), "c.1A>G").hgvsc == "c.1A>G"
