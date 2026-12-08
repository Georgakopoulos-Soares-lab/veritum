"""Static report viewer and blind hand-audit page (no data folder, no model)."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import pytest
from typer.testing import CliRunner

from analysis import audit_helper
from veritum.cli import app
from veritum.schemas.report import EvidenceLine, Quote, VariantReport
from veritum.scoring import audit as A
from veritum.scoring.judge import JudgedSummary, Verdict
from veritum.viewer import audit as V
from veritum.viewer import site

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


def _example(n: int) -> dict[str, Any]:
    path = sorted(EXAMPLES.glob(f"example_{n}_*.json"))[0]
    data: dict[str, Any] = json.loads(path.read_text("utf-8"))
    return data


def _with_verdicts() -> dict[str, Any]:
    """Example 1 with a kept and a dropped verdict (as the verifier writes them)."""
    d = _example(1)
    d["verdicts"] = [
        {"sentence_id": "S01", "verdict": "supported", "checker_model": "m", "reason": "ok",
         "action": "revised"},
        {"sentence_id": "S02", "verdict": "unsupported", "checker_model": "m",
         "reason": "dose not in L03", "action": "dropped"},
    ]  # fmt: skip
    return d


def _no_external_requests(page: str) -> None:
    assert "<script src" not in page and "<link" not in page and "<img" not in page
    assert "@import" not in page and "url(" not in page
    assert not re.search(r"\bsrc=", page)


# ---- report pages and index ----


def test_load_reports_reads_bare_and_arm_reports(tmp_path: Path) -> None:
    (tmp_path / "bare.json").write_text(json.dumps(_example(1)), "utf-8")
    arm5 = {"arm": 5, "run": 1, "item_id": "i", "name": "n", "report": _example(2)}
    arm1 = {"arm": 1, "run": 1, "item_id": "i", "name": "n", "report": {"report_id": "x"}}
    (tmp_path / "a5.json").write_text(json.dumps(arm5), "utf-8")
    (tmp_path / "a1.json").write_text(json.dumps(arm1), "utf-8")
    (tmp_path / "batch_summary.json").write_text("{}", "utf-8")
    bad = _example(3)
    bad["lines"][0]["section"] = "nonsense"
    (tmp_path / "bad.json").write_text(json.dumps(bad), "utf-8")
    loaded = site.load_reports([tmp_path])
    assert sorted(r.query.gene or "" for _, r in loaded.reports) == ["KRAS", "NOTCH2"]
    why = {p.name: w for p, w in loaded.skipped}
    assert why["a1.json"].startswith("arm 1 output")
    assert why["batch_summary.json"] == "not a variant report"
    assert why["bad.json"].startswith("invalid report")


def test_links_for_each_source() -> None:
    base: dict[str, Any] = {
        "line_id": "L01",
        "section": "known",
        "record_date": "2026-11-01",
        "direction": "neutral",
        "cancer_type_match": "same",
        "text": "t",
    }
    civic = EvidenceLine(**base, source="CIViC", source_record_id="EID391", tool_call_id="c")
    assert site.links_for(civic) == [("CIViC EID391", "https://civicdb.org/links/evidence/391")]
    cv = EvidenceLine(**base, source="ClinVar germline", source_record_id="VCV000012356")
    assert site.links_for(cv)[0][1] == "https://www.ncbi.nlm.nih.gov/clinvar/variation/12356/"
    cv1 = EvidenceLine(**base, source="ClinVar", source_record_id="VariationID:12582")
    assert site.links_for(cv1)[0][1].endswith("/variation/12582/")
    quote = Quote(identifier="PMID:41799568", sentence="s", field="body", start=0, end=1,
                  verification="verified")  # fmt: skip
    pm = EvidenceLine(**base, source="PubMed", source_record_id="PMID:41799568:body:60974",
                      quote=quote)  # fmt: skip
    assert site.links_for(pm) == [("PubMed 41799568", "https://pubmed.ncbi.nlm.nih.gov/41799568/")]
    fda = EvidenceLine(
        **base,
        source="FDA label (openFDA)",
        source_record_id="2950227c-6230-4ca4-a135-46e44d9424a0:v18",
    )
    assert site.links_for(fda)[0][1].endswith("setid=2950227c-6230-4ca4-a135-46e44d9424a0")
    mave = EvidenceLine(**base, source="MaveDB", source_record_id="urn:mavedb:00000068-b-1#2783")
    assert site.links_for(mave)[0][1] == "https://www.mavedb.org/score-sets/urn:mavedb:00000068-b-1"
    none = EvidenceLine(**base, source="IntOGen 2024", source_record_id="IntOGen:KRAS")
    assert site.links_for(none) == []


def test_line_tags() -> None:
    line = EvidenceLine(line_id="L01", section="germline", source="ClinVar germline",
                        source_record_id="VCV1", record_date="2026-11-01", direction="neutral",
                        cancer_type_match="other", text="t", match_level="codon")  # fmt: skip
    tags = [t for t, _ in site.line_tags(line)]
    assert tags[:4] == ["germline", "codon level", "other cancer", "germline"]
    assert ("germline", "germline") in site.line_tags(line)


def test_report_page_links_citations_verdicts_and_tags() -> None:
    report = VariantReport.model_validate(_with_verdicts())
    page = site.render_report(report)
    _no_external_requests(page)
    assert page.index("<h2>Summary</h2>") < page.index("<h2>Evidence lines")
    assert 'data-cites="L03"' in page and '<a class="cite" href="#L03">L03</a>' in page
    assert 'class="card line" id="L03"' in page
    assert "verifier: supported" in page and ">revised<" in page
    assert "Sentences dropped by the verifier" in page and "dose not in L03" in page
    assert "Cited by" in page and "same cancer" in page and "exact variant" in page
    assert "https://civicdb.org/links/evidence/2207" in page
    assert "Research use only" in page
    assert "AlphaGenome Output Terms" not in page  # example 1 shows no AlphaGenome output


def test_alphagenome_notice_and_not_covered() -> None:
    plain = site.render_report(VariantReport.model_validate(_example(2)))
    assert "AlphaGenome Output Terms of Use" not in plain  # examples carry no AlphaGenome
    assert "<h2>Not covered (3)</h2>" in plain and "never evidence that the variant" in plain
    d = _example(2)
    synthetic = dict(d["lines"][0])  # a made-up AVI line (synthetic numbers, not an output)
    synthetic |= {"line_id": "L02", "source": "AlphaGenome AVI", "source_record_id": "AVI:x",
                  "direction": "not_assessed", "strength": None,
                  "text": "AlphaGenome Variant Impact (AVI): Phred 12.3 (synthetic)."}  # fmt: skip
    d["lines"].append(synthetic)
    page = site.render_report(VariantReport.model_validate(d))
    assert "AlphaGenome Output Terms of Use" in page


def test_escaping() -> None:
    d = _example(1)
    d["lines"][0]["text"] = "<script>alert(1)</script>"
    page = site.render_report(VariantReport.model_validate(d))
    assert "<script>alert(1)</script>" not in page and "&lt;script&gt;" in page


def test_build_site_and_cli(tmp_path: Path) -> None:
    out = tmp_path / "site"
    result = CliRunner().invoke(app, ["viewer", "build", str(EXAMPLES), str(out)])
    assert result.exit_code == 0, result.output
    assert "wrote 3 report pages" in result.output
    index = (out / "index.html").read_text("utf-8")
    _no_external_requests(index)
    assert 'id="q"' in index and index.count('<tr data-gene="') == 3
    hrefs = re.findall(r'href="(reports/[^"]+)"', index)
    assert len(hrefs) == 3 and all((out / h).is_file() for h in hrefs)
    assert "AlphaGenome Output Terms of Use" not in index  # no AlphaGenome in examples/
    bad = CliRunner().invoke(app, ["viewer", "build", str(tmp_path / "nope"), str(out)])
    assert bad.exit_code != 0


def test_page_names_are_unique() -> None:
    report = VariantReport.model_validate(_example(1))
    taken: set[str] = set()
    a, b = site.page_name(report, taken), site.page_name(report, taken)
    assert a != b and a.endswith(".html") and "/" not in a


# ---- audit page ----

S_ROWS = [
    {"sheet_id": "A001", "variant": "KRAS G12D", "sentence": "KRAS G12D is common <here>.",
     "cited": [{"line_id": "L01", "text": "Hotspot.", "quote": ""},
               {"line_id": "L02", "text": "Paper.", "quote": "A quoted sentence."}]},
    {"sheet_id": "A002", "variant": "TP53 R175H", "sentence": "s2",
     "cited": [{"line_id": "L03", "text": "t3", "quote": ""}]},
    {"sheet_id": "A003", "variant": "BRAF V600E", "sentence": "s3", "cited": []},
]  # fmt: skip
L_ROWS = [
    {"sheet_id": "L001", "variant": "KRAS G12D", "pmid": "1", "quote": "q1", "text": "t1"},
    {"sheet_id": "L002", "variant": "TP53 R175H", "pmid": "2", "quote": "q2", "text": "t2"},
]


def test_blank_sheets_equal_the_s9_sheet_writer(tmp_path: Path) -> None:
    A.write_sheets(tmp_path, (S_ROWS, [], {}), (L_ROWS, [], {}))
    parts = V.sheet_parts(S_ROWS, L_ROWS)
    assert V.filled_sheet(parts["sentences"], {}) == (tmp_path / "audit_sentences.md").read_text(
        "utf-8"
    )
    assert V.filled_sheet(parts["literature"], {}) == (tmp_path / "audit_literature.md").read_text(
        "utf-8"
    )
    empty = V.sheet_parts([], [])
    A.write_sheets(tmp_path / "e", ([], [], {}), ([], [], {}))
    assert V.filled_sheet(empty["sentences"], {}) == (
        tmp_path / "e" / "audit_sentences.md"
    ).read_text("utf-8")


def test_filled_sheets_are_read_by_the_audit_helper() -> None:
    parts = V.sheet_parts(S_ROWS, L_ROWS)
    s_text = V.filled_sheet(
        parts["sentences"],
        {"A001": {"label": "unsupported", "note": "dose not\nin the line, supported? no"},
         "A002": {"label": "contradicted", "note": ""}},
    )  # fmt: skip
    assert "Verdict: unsupported   Note: dose not in the line, supported? no\n" in s_text
    assert audit_helper.parse_sentence_sheet(s_text) == {
        "A001": "unsupported", "A002": "contradicted", "A003": None}  # fmt: skip
    l_text = V.filled_sheet(parts["literature"], {"L002": {"label": "no", "note": "other gene"}})
    assert audit_helper.parse_literature_sheet(l_text) == {"L001": None, "L002": "no"}


def test_audit_helper_reads_sheets_from_another_folder(tmp_path: Path) -> None:
    keys, sheets = tmp_path / "keys", tmp_path / "sheets"
    keys.mkdir()
    sheets.mkdir()
    (keys / "audit_sentences_key.tsv").write_text(
        "sheet_id\tarm\trun\tname\titem_id\tsentence_id\tverdict_gemini\tverdict_opus\n"
        "A001\t5\t1\tn\ti\tS01\tsupported\tsupported\n",
        "utf-8",
    )
    (keys / "audit_literature_key.tsv").write_text(
        "sheet_id\trun\tname\titem_id\tline_id\tpmid\nL001\t1\tn\ti\tL01\t1\n", "utf-8"
    )
    parts = V.sheet_parts(S_ROWS[:1], L_ROWS[:1])
    (sheets / "audit_sentences.md").write_text(
        V.filled_sheet(parts["sentences"], {"A001": {"label": "supported"}}), "utf-8"
    )
    (sheets / "audit_literature.md").write_text(
        V.filled_sheet(parts["literature"], {"L001": {"label": "yes"}}), "utf-8"
    )
    report = audit_helper.run(keys, sheets)
    assert report["sentences"]["filled"] == 1 and report["literature"]["relevant"] == 1


def test_audit_page_is_blind_and_self_contained() -> None:
    page = V.render_audit_page(S_ROWS, L_ROWS)
    _no_external_requests(page)
    assert "KRAS G12D is common &lt;here&gt;." in page
    assert 'id="A001-L02"' in page and 'href="#A001-L02"' in page
    data = json.loads(re.search(r'id="audit-data">(.*?)</script>', page, re.S).group(1))  # type: ignore[union-attr]
    assert set(data) == {"sentences", "literature", "fingerprint"}
    for part in ("sentences", "literature"):
        for e in data[part]["entries"]:
            assert set(e) == {"sheet_id", "block", "blank_tail", "after"}
    # The entries and the data block (the instructions mention what the page never shows).
    shown = page[page.index('<section class="card entry"') :].lower()
    for word in (r"\barm\b", "verdict_", "item_id", "judge", "gemini", "opus", r"\brun\b"):
        assert not re.search(word, shown), word


@pytest.mark.parametrize("extra", ["arm", "run", "name", "verdict_gemini"])
def test_audit_entries_refuse_key_fields(extra: str) -> None:
    with pytest.raises(ValueError, match="does not show"):
        V.render_audit_page([{**S_ROWS[0], extra: "x"}], [])
    with pytest.raises(ValueError, match="does not show"):
        V.render_audit_page([], [{**L_ROWS[0], extra: "x"}])
    cited = {**S_ROWS[0], "cited": [{"line_id": "L01", "text": "t", "quote": "", extra: "x"}]}
    with pytest.raises(ValueError, match="does not show"):
        V.render_audit_page([cited], [])


def test_key_matches(tmp_path: Path) -> None:
    f = tmp_path / "k.tsv"
    f.write_text("sheet_id\tarm\tname\nA001\t5\tn1\nA002\t1\tn2\n", "utf-8")
    rows = [{"sheet_id": "A001", "name": "n1"}, {"sheet_id": "A002", "name": "n2"}]
    assert V.key_matches(rows, f, ["sheet_id", "name"])
    assert not V.key_matches(rows[::-1], f, ["sheet_id", "name"])


def _arm_result(arm: int, name: str, report: dict[str, Any]) -> dict[str, Any]:
    return {"arm": arm, "run": 1, "item_id": f"I:{name}", "name": name, "report": report}


def test_audit_cli_end_to_end(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Synthetic test-run-like folder: the page is rebuilt from the seeds, checked against the keys,
    and shows no arm, run, name or verdict."""
    arms = tmp_path / "arms"
    reports = {"r5": _example(1), "r3": _example(3)}
    lit = _example(1)
    lit["lines"].append(
        {"line_id": "L09", "section": "literature", "source": "PubMed",
         "source_record_id": "PMID:777:abstract:0", "record_date": "2026-01-01",
         "direction": "neutral", "cancer_type_match": "same", "text": "A paper line.",
         "quote": {"identifier": "PMID:777", "sentence": "Quoted.", "field": "abstract",
                   "start": 0, "end": 7, "verification": "verified"}}
    )  # fmt: skip
    for arm, name, rep in ((5, "SECRETNAME5", reports["r5"]), (3, "SECRETNAME3", reports["r3"]),
                           (4, "SECRETNAME4", lit)):  # fmt: skip
        folder = arms / f"arm{arm}" / "run1"
        folder.mkdir(parents=True)
        (folder / f"{name}.json").write_text(json.dumps(_arm_result(arm, name, rep)), "utf-8")
    judged = []
    for arm, name, rep in ((5, "SECRETNAME5", reports["r5"]), (3, "SECRETNAME3", reports["r3"])):
        vs = [
            Verdict(arm=arm, run=1, name=name, sentence_id=s["sentence_id"], text=s["text"],
                    verdict="supported", reason="r", judge=j)
            for s in rep["summary"] for j in ("gemini", "opus")
        ]  # fmt: skip
        judged.append(
            JudgedSummary(
                arm=arm,
                run=1,
                name=name,
                item_id=f"I:{name}",
                judge="gemini",
                model=None,
                verdicts=vs,
                headline="",
                headline_reason="",
                usage={},
                cost_usd=0.0,
                sentences_sent=0,
            )  # fmt: skip
        )
    jpath = tmp_path / "judgments.jsonl"
    jpath.write_text(
        "".join(
            json.dumps({**j.__dict__, "verdicts": [v.__dict__ for v in j.verdicts]}) + "\n"
            for j in judged
        ),  # fmt: skip
        "utf-8",
    )
    bench = tmp_path / "bench"
    bench.mkdir()
    (bench / "references.jsonl").write_text("", "utf-8")
    monkeypatch.setattr("veritum.arms.inputs.benchmark_dir", lambda: bench)
    audit = tmp_path / "audit"
    from veritum.arms.schema import load_results
    from veritum.scoring.cli import load_judgments

    results = load_results(arms)
    counts = A.write_sheets(
        audit,
        A.sentence_sheet(results, load_judgments(jpath), ("gemini", "opus"), n=4, seed=7),
        A.literature_sheet(results, bench, n=1, seed=8),
    )
    assert counts["sentences"]["picked"] == 2 and counts["literature"]["picked"] == 1
    out = tmp_path / "page"
    args = ["viewer", "audit", "--arms-dir", str(arms), "--judgments", str(jpath),
            "--audit-dir", str(audit), "--out", str(out)]  # fmt: skip
    result = CliRunner().invoke(app, args)
    assert result.exit_code == 0, result.output
    page = (out / "audit.html").read_text("utf-8")
    assert "SECRETNAME" not in page and "I:SECRET" not in page
    assert page.count('class="card entry"') == 3
    parts = json.loads(re.search(r'id="audit-data">(.*?)</script>', page, re.S).group(1))  # type: ignore[union-attr]
    assert V.filled_sheet(parts["sentences"], {}) == (audit / "audit_sentences.md").read_text(
        "utf-8"
    )
    # A key that does not match stops the build.
    key = audit / "audit_sentences_key.tsv"
    key.write_text(key.read_text("utf-8").replace("A001", "A999"), "utf-8")
    result = CliRunner().invoke(app, args)
    assert result.exit_code == 1


def test_footer_credits_alphamissense_and_openfda() -> None:
    """Every page and the index carry both credit lines."""
    report = VariantReport.model_validate(_with_verdicts())
    for page in (site.render_report(report), site.render_index([("a.html", report)], "t")):
        _no_external_requests(page)
        footer = page[page.index("<footer>") :]
        assert "doi:10.1126/science.adg7492" in footer and "CC BY 4.0" in footer
        assert (
            "Data provided by the U.S. Food and Drug Administration (https://open.fda.gov)"
            in footer
        )


def test_footer_credits_tcga_pcawg_gtex_hotspots_gnomad_mavedb_literature() -> None:
    """The other source attributions in every footer."""
    report = VariantReport.model_validate(_with_verdicts())
    for page in (site.render_report(report), site.render_index([("a.html", report)], "t")):
        footer = page[page.index("<footer>") :]
        for text in (
            "generated by the TCGA Research Network: https://www.cancer.gov/tcga",
            "doi:10.1038/s41586-020-1969-6",  # PCAWG, Nature 2020
            "doi:10.1038/ng.2653",  # GTEx
            "doi:10.1038/nbt.3391",  # Cancer Hotspots 2016
            "doi:10.1158/2159-8290.CD-17-0321",  # Cancer Hotspots 2018
            "doi:10.1038/s41586-023-06045-0",  # gnomAD
            "each MaveDB line names its score set, the set&#x27;s license",
            "quotes one sentence from an open-access article",
        ):
            assert text in footer, text


def test_mavedb_line_shows_its_score_set_license_and_publication() -> None:
    d = _example(1)
    call = dict(d["tool_calls"][0])
    call |= {
        "id": "tc-mave",
        "tool": "mavedb_lookup",
        "outputs": {
            "status": "found",
            "matches": [
                {"urn": "urn:mavedb:00000068-0-1", "accession": "urn:mavedb:00000068-0-1#5188",
                 "license": "CC0", "publication": {"db": "PubMed", "identifier": "30224644",
                                                   "journal": "Nat Genet", "year": 2018}},
            ],
        },
    }  # fmt: skip
    d["tool_calls"].append(call)
    line = dict(d["lines"][0])
    line |= {
        "line_id": "L99",
        "section": "measured",
        "source": "MaveDB",
        "source_record_id": "urn:mavedb:00000068-0-1#5188",
        "tool_call_id": "tc-mave",
        "direction": "not_assessed",
        "strength": None,
        "cancer_type_match": "not_applicable",
        "text": "Measured in a functional assay (MaveDB): score 0.812.",
    }
    d["lines"].append(line)
    report = VariantReport.model_validate(d)
    calls = {c.id: c for c in report.tool_calls}
    text = site.mavedb_attribution(report.lines[-1], calls)
    assert text == (
        "Score set urn:mavedb:00000068-0-1, license CC0; primary publication PubMed 30224644 "
        "(Nat Genet, 2018)."
    )
    assert text in site.render_report(report)
    assert site.mavedb_attribution(report.lines[0], calls) == ""  # not a MaveDB line
