"""analysis/evidence_beyond_references.py: Section 4.9 counts from saved reports."""

from __future__ import annotations

import json
from pathlib import Path

from analysis import evidence_beyond_references as E


def _line(section: str, source: str, rid: str = "x") -> dict[str, object]:
    return {"section": section, "source": source, "source_record_id": rid}


def _write(d: Path, item: str, lines: list[dict[str, object]], status: str = "ok") -> None:
    d.mkdir(parents=True, exist_ok=True)
    body = {"item_id": item, "status": status, "report": {"lines": lines}}
    (d / f"{item.replace(':', '_')}.json").write_text(json.dumps(body))


def test_counts_literature_beyond_civic_per_variant(tmp_path: Path) -> None:
    run = tmp_path / "s9-test" / "arms" / "arm5" / "run1"
    _write(
        run,
        "A",
        [
            _line("literature", "PubMed", "PMID:1:body:5"),  # in A's CIViC refs
            _line("literature", "PubMed", "PMID:2:abstract:0"),
            _line("predicted", "AlphaGenome"),
            _line("predicted", "AlphaGenome AVI"),
            _line("measured", "MaveDB"),
        ],
    )
    _write(
        run,
        "B",
        [
            _line("literature", "PubMed", "PMID:1:body:9"),  # not in B's refs
            _line("measured", "PCAWG RNA-seq"),
        ],
    )
    _write(run, "C", [_line("known", "CIViC")])
    (run / "batch_summary.json").write_text(json.dumps({"n": 3}))  # not a report
    refs = [
        {"item_id": "A", "references": {"civic": [{"pmid": "1"}, {"pmid": None}]}},
        {"item_id": "B", "references": {"civic": []}},
    ]
    reports = E.report_lines(run)
    got = E.count(reports, E.civic_pmids(refs))
    assert got["variants"] == 3
    assert got["lines"] == 8
    assert got["literature_lines"] == 3
    assert got["variants_with_literature"] == 2
    assert got["literature_pmids"] == 2
    assert got["literature_lines_pmid_not_in_civic_references"] == 2
    assert got["distinct_pmids_not_in_civic_references"] == 2
    assert (got["alphagenome_lines"], got["avi_lines"], got["mavedb_lines"], got["rna_lines"]) == (
        1,
        1,
        1,
        1,
    )


def test_line_pmid_falls_back_to_quote() -> None:
    assert E.line_pmid({"source_record_id": "PMID:42:body:1"}) == "42"
    assert E.line_pmid({"source_record_id": "", "quote": {"identifier": "PMID:7"}}) == "7"
    assert E.line_pmid({"source_record_id": "EID1"}) is None


def test_slice_summary(tmp_path: Path) -> None:
    m = tmp_path / "manifest.tsv"
    m.write_text(
        "item_id\tslice\tcohort\tcancer_type\n"
        "a\ttest\tTCGA\tCOAD\nb\ttest\tPCAWG\tLIRI\nc\tdev\tTCGA\tCOAD\nd\ttest\tTCGA\tCOAD\n"
    )
    got = E.slice_summary(m)
    assert got == {
        "slice": "test",
        "variants": 3,
        "by_cohort": {"PCAWG": 1, "TCGA": 2},
        "cancer_types": 2,
    }


def test_main_writes_json(tmp_path: Path) -> None:
    runs = tmp_path / "runs"
    _write(
        runs / "s9-test" / "arms" / "arm5" / "run1", "A", [_line("literature", "PubMed", "PMID:3")]
    )
    bench = tmp_path / "bench"
    bench.mkdir()
    (bench / "references.jsonl").write_text(json.dumps({"item_id": "A", "references": {}}) + "\n")
    out = tmp_path / "out"
    assert E.main(["--runs", str(runs), "--benchmark", str(bench), "--out", str(out)]) == 0
    data = json.loads((out / "evidence-beyond-references.json").read_text())
    assert data["distinct_pmids_not_in_civic_references"] == 1
    assert "test_slice" not in data
