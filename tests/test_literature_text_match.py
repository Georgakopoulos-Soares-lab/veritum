"""A PubMed title/abstract search when LitVar2 has no concept for the change."""

from __future__ import annotations

import datetime as dt
from typing import Any

import pytest

from veritum.collector import templates
from veritum.tools.literature import records as R
from veritum.tools.literature import tools


def _rec(pmid: str, title: str, abstract: str = "", date: str = "2024-01-01") -> R.Record:
    return R.Record(f"PMID:{pmid}", "PubMed", title, abstract, date, "pubdate", f"l{pmid}")


RECORDS = {
    "500": _rec("500", "ARID1A S617Qfs*2 in breast cancer", "A truncating ARID1A variant."),
    "400": _rec("400", "ARID1A loss", "S617fs in one ARID1A tumor.", "2022-05-01"),
    "300": _rec("300", "SWI/SNF genes", "S617Qfs*2 was seen in another gene."),  # no ARID1A
    "200": _rec("200", "Arid1a mouse", "Arid1a S617Qfs*2 in mice."),  # gene not as symbol
    "100": _rec("100", "KMT2B L796del", "KMT2B p.Leu796del in glioma."),
}  # fmt: skip


class Fake:
    def __init__(self, concepts: bool = False) -> None:
        self.queries: list[str] = []
        self.concepts = concepts

    def install(self, monkeypatch: pytest.MonkeyPatch) -> None:
        concept = [{"_id": "litvar@rs1##", "rsid": "rs1", "name": "p.V600E"}]
        monkeypatch.setattr(
            R, "litvar_candidates", lambda _c, _g, _p: concept if self.concepts else []
        )
        monkeypatch.setattr(R, "litvar_residue_candidates", lambda _c, _g, _p: [])
        monkeypatch.setattr(R, "litvar_pmids", lambda _c, _i: ["500"])
        monkeypatch.setattr(R, "esearch", self.esearch)
        monkeypatch.setattr(
            R, "efetch", lambda _c, ids: {p: RECORDS[p] for p in ids if p in RECORDS}
        )
        monkeypatch.setattr(
            R,
            "esummary",
            lambda _c, ids: {p: {"pubdate": RECORDS[p].date} for p in ids if p in RECORDS},
        )
        monkeypatch.setattr(
            R, "pubmed_dates", lambda s: (dt.date.fromisoformat(s["pubdate"]), "pubdate", [])
        )

    def esearch(self, _c: Any, query: str, _n: int, _a: Any) -> tuple[int, list[str]]:
        self.queries.append(query)
        if "ARID1A" in query:
            return 4, ["200", "300", "400", "500"]
        if "KMT2B" in query:
            return 1, ["100"]
        return 0, []


def test_arid1a_frameshift_text_match(monkeypatch: pytest.MonkeyPatch) -> None:
    fake = Fake()
    fake.install(monkeypatch)
    out = tools.litvar(None, "ARID1A", "S617Qfs*2", None, 10, "c.1848delC")  # type: ignore[arg-type]
    tm = out["pubmed_text_match"]
    assert fake.queries == [tm["pubmed_query"]]
    assert tm["pubmed_query"].startswith('("ARID1A"[tiab]) AND ("S617Qfs*2"[tiab] OR ')
    assert '"S617fs"[tiab]' in tm["pubmed_query"] and '"c.1848delC"[tiab]' in tm["pubmed_query"]
    assert tm["label"] == "PubMed text match (no LitVar2 entry)"
    assert (tm["pubmed_hits"], tm["n_checked"], tm["dropped_after_text_check"], tm["n_kept"]) == (
        4, 4, 2, 2
    )  # fmt: skip
    assert out["status"] == "found" and out["litvar_ids"] == []
    marks = [(i["id"], i["term_match"]) for i in out["items"]]
    assert marks == [("PMID:500", "exact"), ("PMID:400", "same_position")]  # newest first
    text = templates.literature(
        {
            "id": "PMID:400",
            "date": "2022-05-01",
            "terms": ["S617fs"],
            "term_match": "same_position",
        },
        "abstract",
        tm["label"],
    )
    assert text.startswith("Literature, PubMed text match (no LitVar2 entry): PMID:400")
    assert "mentions the same position ('S617fs'), not the full change" in text


def test_text_match_respects_as_of(monkeypatch: pytest.MonkeyPatch) -> None:
    Fake().install(monkeypatch)
    out = tools.litvar(None, "ARID1A", "S617Qfs*2", dt.date(2023, 1, 1), 10)  # type: ignore[arg-type]
    assert [i["id"] for i in out["items"]] == ["PMID:400"]
    assert out["pubmed_text_match"]["n_dated"] == 1


def test_kmt2b_inframe_deletion(monkeypatch: pytest.MonkeyPatch) -> None:
    Fake().install(monkeypatch)
    out = tools.litvar(None, "KMT2B", "L796del", None, 10, "c.2386_2388delCTC")  # type: ignore[arg-type]
    assert '"Leu796del"[tiab]' in out["pubmed_text_match"]["pubmed_query"]
    assert [(i["id"], i["term_match"], i["matched_terms"]) for i in out["items"]] == [
        ("PMID:100", "exact", ["L796del", "Leu796del", "p.Leu796del"])
    ]


def test_no_text_match_is_not_found(monkeypatch: pytest.MonkeyPatch) -> None:
    Fake().install(monkeypatch)
    out = tools.litvar(None, "SMAD4", "G65E", None, 10)  # type: ignore[arg-type]
    assert out["status"] == "not_found" and out["pubmed_text_match"]["pubmed_hits"] == 0
    assert out["reason"].startswith("LitVar2 has no matching variant, and no PubMed title")


def test_exact_concept_is_unchanged(monkeypatch: pytest.MonkeyPatch) -> None:
    fake = Fake(concepts=True)
    fake.install(monkeypatch)
    out = tools.litvar(None, "BRAF", "V600E", None, 10)  # type: ignore[arg-type]
    assert fake.queries == [] and "pubmed_text_match" not in out  # no PubMed search
    assert out["litvar_ids"][0]["litvar_id"] == "litvar@rs1##"


def test_gene_symbol_is_case_sensitive() -> None:
    assert tools.gene_mentioned(_rec("1", "KIT D816V in mastocytosis"), "KIT")
    assert not tools.gene_mentioned(_rec("1", "A kit for D816V testing"), "KIT")
    assert not tools.gene_mentioned(_rec("1", "anti-KIT2 antibody"), "KIT")


def test_version_bumped() -> None:
    assert tools._version("litvar_lookup", "x") == "litvar_lookup/5+x"
