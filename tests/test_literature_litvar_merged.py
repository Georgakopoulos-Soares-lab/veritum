"""LitVar2 merged multi-allelic concepts: KRAS G12V has no exact LitVar2 concept,
only rs121913529 named p.G12D; its PMIDs are kept only where the PubMed title or abstract
mention the exact change. An exact-match lookup (BRAF V600E) is unchanged."""

from __future__ import annotations

import json
import urllib.parse
from pathlib import Path

import pytest
from test_literature import FakeAPI, _ctx, article

from veritum.tools.literature import http, tools
from veritum.tools.literature import records as R
from veritum.tools.literature.http import LiteratureClient

G12 = {
    "_id": "litvar@rs121913529##",
    "rsid": "rs121913529",
    "gene": ["KRAS"],
    "name": "p.G12D",
    "hgvs": "p.G12D",
}
OTHER_RESIDUE = {"_id": "litvar@rs1##", "rsid": "rs1", "gene": ["KRAS"], "name": "p.G13D"}
KRAS_ARTICLES = {
    "201": article("201", "KRAS G12V in lung cancer.", "We studied G12V tumors."),
    "202": article("202", "KRAS G12D only.", "Nothing about the other allele."),
    "203": article("203", "A KRAS study.", "The p.Gly12Val change was seen in 3 tumors."),
    "204": article("204", "KRAS G12 variants.", "Codon 12 changes (G12Vx is not a variant)."),
    "205": article("205", "KRAS c.35G>T in colorectal cancer.", "Mutation c.35G>T."),
}


class KrasAPI(FakeAPI):
    """FakeAPI plus a KRAS G12 concept and PubMed records for the mention filter."""

    def __call__(self, url: str, body: bytes | None) -> bytes:
        parsed = urllib.parse.urlparse(url)
        q = {k: v[0] for k, v in urllib.parse.parse_qs(parsed.query).items()}
        if body:
            q |= {k: v[0] for k, v in urllib.parse.parse_qs(body.decode()).items()}
        path = parsed.path
        if path.endswith("/variant/autocomplete/") and q["query"].startswith("KRAS"):
            self.calls.append(url)
            return json.dumps([G12, OTHER_RESIDUE]).encode()
        if "/variant/get/" in path and "rs121913529" in urllib.parse.unquote(path):
            self.calls.append(url)
            return json.dumps({"pmids": [201, 202, 203, 204, 205]}).encode()
        if path.endswith("/esearch.fcgi") and "G12V" in q["term"]:
            self.calls.append(url)
            self.term = q["term"]
            ids = ["201", "203", "204", "205", "999"]  # 999: not in the concept; 204: loose hit
            return json.dumps({"esearchresult": {"count": "5", "idlist": ids}}).encode()
        if path.endswith("/efetch.fcgi") and any(p in KRAS_ARTICLES for p in q["id"].split(",")):
            self.calls.append(url)
            arts = "".join(KRAS_ARTICLES[p] for p in q["id"].split(",") if p in KRAS_ARTICLES)
            return f"<PubmedArticleSet>{arts}</PubmedArticleSet>".encode()
        return super().__call__(url, body)


@pytest.fixture
def api(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> KrasAPI:
    fake = KrasAPI()
    client = LiteratureClient(
        tmp_path / "literature", fetch=fake, intervals=dict.fromkeys(http.SERVICES, 0.0)
    )
    monkeypatch.setattr(tools, "client_for", lambda _ctx: client)
    return fake


def test_kras_g12v_uses_the_merged_concept_and_filters_pmids(api: KrasAPI, tmp_path: Path) -> None:
    r = tools.litvar_lookup(_ctx(tmp_path), "KRAS", "G12V", cdna_change="c.35G>T")
    out = r.outputs
    assert out["status"] == "found"
    assert [i["litvar_id"] for i in out["litvar_ids"]] == ["litvar@rs121913529##"]  # not G13D
    merged = out["merged_concept"]
    assert merged["exact_terms"] == ["G12V", "Gly12Val", "c.35G>T"]
    assert '"c.35G>T"[tiab]' in merged["pubmed_query"]
    assert (merged["n_concept_pmids"], merged["n_mentioning"]) == (5, 4)  # 202 and 999 out
    assert merged["dropped_after_text_check"] == 1  # 204 only matched loosely
    assert "merges all alleles" in merged["note"]
    assert [i["id"] for i in out["items"]] == ["PMID:205", "PMID:203", "PMID:201"]
    assert out["n_total"] == 4
    assert r.call.tool_version == "litvar_lookup/5+litvar2+eutils"
    assert r.call.inputs["cdna_change"] == "c.35G>T"


def test_no_mentioning_pmid_is_not_found(api: KrasAPI, tmp_path: Path) -> None:
    out = tools.litvar_lookup(_ctx(tmp_path), "KRAS", "G12S").outputs  # no esearch hit
    assert out["status"] == "not_found"
    assert out["reason"].startswith("no publication of LitVar2's merged concept")
    assert out["merged_concept"]["n_mentioning"] == 0


def test_exact_match_is_unchanged(api: KrasAPI, tmp_path: Path) -> None:
    r = tools.litvar_lookup(_ctx(tmp_path), "BRAF", "V600E", max_items=2)
    out = r.outputs
    assert "merged_concept" not in out and "cdna_change" not in r.call.inputs
    assert out["n_total"] == 4 and [i["id"] for i in out["items"]] == ["PMID:104", "PMID:103"]
    assert not any("/esearch.fcgi" in c for c in api.calls)  # no mention filter here


def test_residue_helpers() -> None:
    assert R.residue("G12V") == ("G", 12) and R.residue("p.G12D") == ("G", 12)
    assert R.residue("D53Tfs*11") == ("D", 53) and R.residue(None) is None
    assert tools.exact_terms("G12V", None) == ["G12V", "Gly12Val"]
    assert tools.exact_terms("Q245*", "35G>T") == [
        "Q245*", "Q245X", "Gln245Ter", "Gln245*", "c.35G>T"
    ]  # fmt: skip


def test_other_literature_tools_keep_their_version() -> None:
    assert tools._version("extract_passages", "x") == "extract_passages/3+x"
    assert tools._version("litvar_lookup", "x") == "litvar_lookup/5+x"
    assert tools._version("verify_citation", "x") == "verify_citation/2+x"
