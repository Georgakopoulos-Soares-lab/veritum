"""release/deposit_runs.py: scrubs for the run-output deposit (synthetic files only)."""

from __future__ import annotations

import json
from pathlib import Path

from veritum.release import deposit_runs as D

ABSTRACT = "Background. " + "A long abstract sentence about KRAS G12V in lung cancer. " * 10
VERIFIED = "TCRs with high sensitivity for KRAS G12V also recognize the wild-type epitope."


def report(tmp: Path) -> Path:
    runs = tmp / "runs"
    arm = runs / "s9-test" / "arms" / "arm5" / "run1"
    arm.mkdir(parents=True)
    body = {
        "arm": 5,
        "status": "ok",
        "item_id": "X",
        "report": {
            "lines": [
                {
                    "source": "PubMed",
                    "text": f"PMID:1: {VERIFIED}",
                    "quote": {"sentence": VERIFIED, "verification": "verified"},
                },
                {"source": "MaveDB", "source_record_id": "urn:mavedb:9-a-1#3", "text": "score 0.4"},
            ],
            "tool_calls": [
                {
                    "tool": "extract_passages",
                    "outputs": {
                        "documents": [{"id": "PMID:1", "abstract": ABSTRACT, "body": "full text"}],
                        "items": [
                            {"id": "PMID:1", "quote": VERIFIED, "quote_at": {"field": "abstract"}},
                            {
                                "id": "PMID:1",
                                "quote": "Another passage.",
                                "quote_at": {"field": "abstract"},
                            },
                            {"id": "PMID:1", "quote": "A title", "quote_at": {"field": "title"}},
                        ],
                        "evidence": [
                            {
                                "source": "PubMed",
                                "description": '"Not a verified sentence at all here." (J, 2026)',
                            }
                        ],
                    },
                },
                {"tool": "agent", "outputs": {"raw": json.dumps({"abstract": ABSTRACT})[:150]}},
            ],
            "log": "/Users/someone/x/runs/y sk-ant-api03-abcdefghijklmnop",
        },
    }
    (arm / "X.json").write_text(json.dumps(body))
    audit = runs / "s9-test" / "audit"
    audit.mkdir()
    (audit / "audit_key.tsv").write_text("secret")
    horak = runs / "s9-horak" / "scored"
    horak.mkdir(parents=True)
    (horak / "correctness.json").write_text(
        json.dumps(
            {
                "correctness": [
                    {
                        "arm": 1,
                        "agree_pct": 50,
                        "cases": [{"name": "HORAK_1", "truth": "oncogenic", "class": "uncertain"}],
                    }
                ]
            }
        )
    )
    cf = runs / "s9b-civicfact"
    cf.mkdir()
    (cf / "results.json").write_text(json.dumps({"pairs": 2, "agree": 1, "rows": [{"claim": "x"}]}))
    (cf / "llm_calls.jsonl").write_text("{}\n")
    s10 = runs / "s10"
    s10.mkdir()
    (s10 / "s10.json").write_text(json.dumps({"budget": {"total": 1}, "paired": []}))
    return runs


def test_build_scrubs_everything(tmp_path: Path) -> None:
    runs = report(tmp_path)
    lic = tmp_path / "lic.md"
    lic.write_text(
        "| [urn:mavedb:9-a-1](u) | t | CC BY-SA | x | no |\n"
        "| [urn:mavedb:9-b-1](u) | t | CC0 | x | yes |\n"
    )
    out = tmp_path / "out"
    rep = D.build(runs, out, lic, ("/Users/someone",), ("someone",), log=lambda _: None)
    assert rep["literature_leaks_found"] == 0
    files = sorted(
        p.relative_to(out / "runs").as_posix() for p in (out / "runs").rglob("*") if p.is_file()
    )
    assert files == [
        "s10/s10.json",
        "s9-horak/scored/correctness.json",
        "s9-test/arms/arm5/run1/X.json",
        "s9b-civicfact/results.json",
    ]
    text = (out / "runs/s9-test/arms/arm5/run1/X.json").read_text()
    assert "long abstract" not in text and "full text" not in text and "Another passage" not in text
    assert VERIFIED in text and "A title" in text and "Not a verified sentence" not in text
    assert "sk-ant" not in text and "/Users/someone" not in text and "someone" not in text
    assert "score 0.4" not in text and D.REMOVED_MAVEDB in text
    horak = json.loads((out / "runs/s9-horak/scored/correctness.json").read_text())
    case = horak["correctness"][0]["cases"][0]
    assert case["truth"] == D.REMOVED_HORAK and case["class"] == "uncertain"
    assert json.loads((out / "runs/s9b-civicfact/results.json").read_text()) == {
        "pairs": 2,
        "agree": 1,
    }
    assert "budget" not in json.loads((out / "runs/s10/s10.json").read_text())
    rows = D.write_manifest(out)
    assert any(r[0] == "SCRUB_REPORT.json" for r in rows)
    assert (out / "MANIFEST.tsv").read_text().startswith("path\tbytes\tsha256\n")


def test_blocked_mavedb_sets(tmp_path: Path) -> None:
    lic = tmp_path / "l.md"
    lic.write_text(
        "| [urn:mavedb:1-a-1](x) | T | [CC BY-SA 4.0](y) | PubMed 1 | no |\n"
        "| [urn:mavedb:2-a-1](x) | T | CC0 | none | yes |\n"
    )
    assert D.blocked_mavedb_sets(lic) == {"urn:mavedb:1-a-1"}


def test_leak_check_finds_a_left_over_passage(tmp_path: Path) -> None:
    text = "".join(f"Sentence number {i} of a long abstract about tumors. " for i in range(20))
    (tmp_path / "a.json").write_text(json.dumps({"x": text[150:300]}))
    assert D.leak_check(tmp_path, [text], set()) == 1
    assert D.leak_check(tmp_path, [text], {text}) == 0  # all of it is a verified sentence


def test_agent_quotes_verified_by_the_tool_count_as_verified(tmp_path: Path) -> None:
    quote = "An agent quoted this exact sentence and the tool found it in the article."
    call = {
        "tool": "verify_citation",
        "inputs": {"identifier": "PMID:5", "quote": quote},
        "outputs": {"verification": "verified"},
    }
    unverified = dict(call, inputs={"quote": "Not found by the tool."}, outputs={})
    f = tmp_path / "r.json"
    f.write_text(json.dumps({"report": {"tool_calls": [call, unverified]}}))
    verified, _ = D.verified_sentences([f])
    assert verified == {quote}


def test_audit_files_are_copied_byte_for_byte(tmp_path: Path) -> None:
    runs = tmp_path / "runs"
    filled = runs / "s9-test" / "audit" / "filled"
    filled.mkdir(parents=True)
    (runs / "s9-test" / "audit" / "audit_sentences.md").write_text("blank sheet")
    (runs / "s9-test" / "audit" / "audit_seed.json").write_text('{"a":  1}')
    (filled / "audit_sentences.md").write_text("/Users/someone filled sheet")
    copied = D.copy_audit(runs, tmp_path / "out")
    assert copied == ["s9-test/audit/audit_seed.json", "s9-test/audit/filled/audit_sentences.md"]
    assert (tmp_path / "out/s9-test/audit/audit_seed.json").read_text() == '{"a":  1}'
    assert (
        "/Users/someone" in (tmp_path / "out/s9-test/audit/filled/audit_sentences.md").read_text()
    )
    assert not (tmp_path / "out/s9-test/audit/audit_sentences.md").exists()  # blank sheet


def test_copy_notices_puts_the_record_files_at_the_top(tmp_path: Path) -> None:
    from veritum.release.deposit import DEPOSIT_NOTICES

    repo = tmp_path / "repo"
    for src in DEPOSIT_NOTICES.values():
        (repo / src).parent.mkdir(parents=True, exist_ok=True)
        (repo / src).write_bytes(f"text of {src}".encode())
    names = D.copy_notices(tmp_path / "out", repo)
    assert names == ["README.md", "LICENSES.md", "ALPHAGENOME_OUTPUT_NOTICE.txt"]
    assert (tmp_path / "out/README.md").read_bytes() == b"text of docs/deposit-README.md"
