"""release/leak_check.py: exhaustive sentence search in deposit files."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

from veritum.release import leak_check as L

ABSTRACT = (
    "BACKGROUND: KRAS mutations drive many cancers in the pancreas and colon of adult patients. "
    "We studied forty patients with a rare KRAS variant in a single center over ten years. "
    "Short one."
)
PREFIXED = (
    "Prefix text: background kras mutations drive many cancers in the pancreas and colon "
    "of adult patients, then more."
)
QUOTE = "We studied forty patients with a rare KRAS variant in a single center over ten years."


def test_sentences_and_words() -> None:
    assert L.sentences(ABSTRACT)[1] == QUOTE
    assert L.words("KRAS-G12D, in (vivo)!") == ["kras", "g12d", "in", "vivo"]


def test_passages_from_caches(tmp_path: Path) -> None:
    lit = tmp_path / "literature" / "ncbi"
    lit.mkdir(parents=True)
    xml = (
        "<PubmedArticle><ArticleTitle>A title</ArticleTitle>"
        f"<AbstractText>{ABSTRACT}</AbstractText></PubmedArticle>"
    )
    (lit / "a.json").write_text(json.dumps({"request": "x", "body": xml}))
    epmc = {"resultList": {"result": [{"title": "T", "abstractText": "Europe PMC abstract text."}]}}
    (lit / "b.json").write_text(json.dumps({"request": "y", "body": json.dumps(epmc)}))
    got = list(L.http_cache_passages(tmp_path / "literature"))
    assert any(QUOTE in g for g in got) and "Europe PMC abstract text." in got
    assert not any("A title" in g for g in got)
    db = tmp_path / "tools.sqlite"
    con = sqlite3.connect(db)
    con.execute(
        "CREATE TABLE tool_cache"
        " (tool, tool_version, inputs_hash, outputs, model_version, call_id, stored_at)"
    )
    con.execute(
        "INSERT INTO tool_cache VALUES ('t','1','h',?,NULL,'c','s')",
        (json.dumps({"documents": [{"abstract": ABSTRACT, "body": "Body text."}]}),),
    )
    con.commit()
    con.close()
    assert sorted(L.tool_cache_passages(db)) == sorted(["Body text.", ABSTRACT])


def test_scan_finds_reports_and_removes(tmp_path: Path) -> None:
    index = L.SentenceIndex(min_words=10)
    index.add_text(ABSTRACT)
    assert len(index.sentences) == 2  # "Short one." is too short
    dep = tmp_path / "dep"
    dep.mkdir()
    (dep / "a.json").write_text(json.dumps({"x": PREFIXED}))
    (dep / "b.md").write_text("nothing here at all, really nothing of note in this markdown file\n")
    hits = L.scan(index, [dep])
    assert [Path(h.file).name for h in hits] == ["a.json"]
    assert L.remove_hits(index, [dep / "a.json"]) == 1
    assert L.scan(index, [dep]) == []
    assert L.MARKER in (dep / "a.json").read_text()


def test_verified_quotes_are_allowed(tmp_path: Path) -> None:
    index = L.SentenceIndex(min_words=10, allowed=L.allowed_quotes([QUOTE]))
    index.add_text(ABSTRACT)
    (tmp_path / "r.json").write_text(json.dumps({"quote": QUOTE}))
    assert L.scan(index, [tmp_path]) == []


def test_passages_of_xml_json_and_text() -> None:
    xml = (
        "<A><ArticleTitle>Journal of Something Official Journal</ArticleTitle>"
        "<AbstractText>Abs.</AbstractText></A>"
    )
    assert L.passages_of(xml) == ["Abs."]
    assert L.passages_of(json.dumps({"abstractText": "From JSON.", "title": "T"})) == ["From JSON."]
    assert L.passages_of("Plain text.") == ["Plain text."]
    assert "TCGA Research Network" in L.ALLOWED_STATEMENTS[0]


def test_metadata_fields_are_not_passages(tmp_path: Path) -> None:
    index = L.SentenceIndex(min_words=10)
    index.add_text(ABSTRACT)
    item = {"quote": QUOTE, "quote_at": {"field": "title"}}
    (tmp_path / "m.json").write_text(json.dumps({"title": QUOTE, "journal": QUOTE, "i": item}))
    assert L.scan(index, [tmp_path]) == []
