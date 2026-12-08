"""Test-slice loading, the correctness-set loaders, the contamination probe sender and
parser, Gemini jobs of at most N requests, dry runs and the test-run plan (synthetic data; no
tool or LLM call). The data checks at the end run only when the frozen evaluation set is present."""

from __future__ import annotations

import csv
import datetime as dt
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from test_gemini_judge import ANSWER, T0, Clock, FakeClient, reqs
from test_scoring import ITEM, bench, result

from veritum import paths
from veritum.arms import inputs as I
from veritum.arms import sets as S
from veritum.arms.cli import PLANS
from veritum.arms.runner import plan_summary
from veritum.benchmarks import probe as P
from veritum.llm.costs import CostLimitExceeded
from veritum.scoring import correctness as C
from veritum.scoring import gemini_judge as GJ
from veritum.scoring.judge import ReuseIndex, SentenceItem, SummaryItem, judge_summaries
from veritum.scoring.judge_plan import PlanJudge, label_plan
from veritum.scoring.resolve import Evidence
from veritum.summary.llm import ResponseCache

MANIFEST_COLUMNS = [
    "set",
    "slice",
    "item_id",
    "sample_id",
    "cancer_type",
    "gene",
    "protein_change",
    "chrom",
    "start",
    "ref",
    "alt",
    "hgvsc",
]
TSV_COLUMNS = [
    "id",
    "chrom",
    "pos",
    "ref",
    "alt",
    "cancer_type",
    "gene",
    "protein_change",
    "sample_id",
]


def _write_tsv(path: Path, rows: list[dict[str, str]], columns: list[str]) -> None:
    with path.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=columns, delimiter="\t", lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def manifest_row(slice_name: str, k: int, protein: str = "G12D") -> dict[str, str]:
    item = f"TCGA:S{k}:chr1:{100 + k}:G:T"
    return {
        "set": "dev" if slice_name == "dev" else "report",
        "slice": slice_name,
        "item_id": item,
        "sample_id": f"S{k}",
        "cancer_type": "COAD",
        "gene": "KRAS",
        "protein_change": protein,
        "chrom": "chr1",
        "start": str(100 + k),
        "ref": "G",
        "alt": "T",
        "hgvsc": "c.35G>A",
    }


def folder(tmp_path: Path) -> Path:
    rows = [manifest_row("dev", 1), manifest_row("test", 2), manifest_row("test", 3, "X12_splice")]
    _write_tsv(tmp_path / "manifest.tsv", rows, MANIFEST_COLUMNS)
    _write_tsv(tmp_path / "dev.tsv", [I.batch_row(rows[0])], TSV_COLUMNS)
    return tmp_path


# ---------------------------------------------------------------------- test slice


def test_test_slice_needs_the_confirmation_flag(tmp_path: Path) -> None:
    base = folder(tmp_path)
    with pytest.raises(I.SliceRefusedError, match="confirm_test"):
        I.load_slice("test", folder=base)
    got = I.load_slice("test", folder=base, confirm_test=True)
    assert [v.item_id for v in got] == ["TCGA:S2:chr1:102:G:T", "TCGA:S3:chr1:103:G:T"]
    assert got[0].name == "TCGA_S2_chr1_102_G_T" and got[0].slice == "test"
    assert got[0].hgvsc == "c.35G>A" and got[0].sample_id == "S2"
    assert got[1].protein_change is None  # a MAF splice placeholder is no protein change
    assert (
        I.load_slice("test", ["TCGA_S3_chr1_103_G_T"], folder=base, confirm_test=True)[0].pos == 103
    )
    with pytest.raises(I.SliceRefusedError):
        I.load_slice("holdout", folder=base)


def test_manifest_rule_gives_the_dev_tsv(tmp_path: Path) -> None:
    base = folder(tmp_path)
    with (base / "dev.tsv").open() as fh:
        tsv = list(csv.DictReader(fh, delimiter="\t"))
    assert I.manifest_batch_rows(base / "manifest.tsv", "dev") == tsv
    assert I.load_slice("dev", folder=base)[0].item_id == "TCGA:S1:chr1:101:G:T"


# ---------------------------------------------------------------------- Horak


def test_horak_loader(tmp_path: Path) -> None:
    def row(item: str, status: str, start: int | None, cls: str) -> dict[str, Any]:
        ok = start is not None
        return {
            "item_id": item,
            "liftover_status": status,
            "chrom": "chr13" if ok else None,
            "start": start,
            "ref": "C" if ok else None,
            "alt": "A" if ok else None,
            "gene": item.split(":")[1],
            "protein_change": item.split(":")[2],
            "oncogenicity": cls,
        }

    rows = [
        row("HORAK:FLT3:D835Y", "ok", 28018505, "Oncogenic"),
        row("HORAK:X:A1B", "lift_disagrees", None, "Benign"),
        row("HORAK:FLT3:D835Y2", "ok", 28018505, "Oncogenic"),
    ]
    (tmp_path / "horak.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    got = S.load_horak(tmp_path)
    assert len(got.variants) == 1
    v = got.variants[0]
    assert v.cancer_type == S.NOT_SPECIFIED and v.sample_id is None and v.hgvsc is None
    assert v.name == "HORAK_chr13_28018505_C_A" and v.slice == "horak"
    assert got.items[v.item_id][0].truth == "Oncogenic"
    reasons = {s["item_id"]: s["reason"] for s in got.skipped}
    assert reasons == {
        "HORAK:X:A1B": "liftover lift_disagrees",
        "HORAK:FLT3:D835Y2": "same GRCh38 key as HORAK:FLT3:D835Y",
    }
    assert got.counts["variants"] == 1 and got.counts["not_run"] == 2
    assert got.input_rows()[0]["items"][0]["source"] == "horak2022"


# ---------------------------------------------------------------------- cancer type


@pytest.mark.parametrize(
    ("conditions", "expected"),
    [
        (["Colorectal_cancer"], ("COADREAD", "mapped")),
        (["Carcinoma of colon"], ("COAD", "mapped")),
        (["Hereditary nonpolyposis colorectal neoplasms"], ("COADREAD", "mapped")),
        (["Lung cancer"], ("NSCLC", "mapped")),
        (["Lung adenocarcinoma", "not provided"], ("LUAD", "mapped")),
        (["Melanoma"], ("SKCM", "mapped")),
        (["Papillary Thyroid Carcinoma"], ("THCA", "mapped")),
        (["not_provided", "not_specified"], (S.NOT_SPECIFIED, "no cancer condition")),
        (["Lynch syndrome"], (S.NOT_SPECIFIED, "no cancer-type term")),
        (["Kidney disease"], (S.NOT_SPECIFIED, "no cancer condition")),
    ],
)
def test_condition_cancer_type(conditions: list[str], expected: tuple[str, str]) -> None:
    assert S.condition_cancer_type(conditions) == expected


def test_condition_cancer_type_ambiguous() -> None:
    code, why = S.condition_cancer_type(["Hereditary breast ovarian cancer syndrome"])
    assert code == S.NOT_SPECIFIED and why.startswith("ambiguous: BRCA, OV")


# ---------------------------------------------------------------------- time-held-out


def heldout_folder(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    rows = [
        {"source": "ClinVar", "item_id": "ClinVar:1", "key": "chr3:179198937:C:T", "gene": "PIK3CA",
         "conditions": "Cowden_syndrome|not_provided", "new_onc": "Likely_oncogenic"},
        {"source": "ClinVar", "item_id": "ClinVar:2", "key": "chr1:500:A:-", "gene": "G2",
         "conditions": "Colorectal_cancer", "new_onc": ""},
        {"source": "CIViC", "item_id": "CIViC:EID10", "disease": "Papillary Thyroid Carcinoma",
         "first_release": "nightly"},
        {"source": "CIViC", "item_id": "CIViC:EID11", "disease": "Anaplastic Thyroid Carcinoma",
         "first_release": "nightly"},
        {"source": "CIViC", "item_id": "CIViC:EID12", "disease": "Breast Cancer",
         "first_release": "nightly"},
    ]  # fmt: skip
    (tmp_path / "heldout.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    civic = {
        "CIViC:EID10": [("chr7:140753336:A:T", "BRAF", "V600E", "ok")],
        "CIViC:EID11": [("chr7:140753336:A:T", "BRAF", "V600E", "ok")],
        "CIViC:EID12": [("", "ESR1", "D538G", "liftover unmapped")],
    }
    monkeypatch.setattr(S, "civic_keys", lambda data, item: civic[item["item_id"]])
    monkeypatch.setattr(
        S,
        "tcga_annotations",
        lambda data, keys: {
            "chr3:179198937:C:T": S._Annotation("PIK3CA", "R38C", "c.112C>T", "tcga_maf"),
            "chr7:140753336:A:T": S._Annotation("BRAF", "V600E", "c.1799T>A", "tcga_maf"),
        },
    )
    monkeypatch.setattr(S, "clinvar_pinned_keys", lambda data, keys: {"chr3:179198937:C:T"})
    return tmp_path


def test_heldout_loader(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    base = heldout_folder(tmp_path, monkeypatch)
    got = S.load_heldout(base, tmp_path)
    by = {v.item_id: v for v in got.variants}
    assert set(by) == {
        "HELDOUT:chr3:179198937:C:T:NOT_SPECIFIED",
        "HELDOUT:chr1:500:A:-:COADREAD",
        "HELDOUT:chr7:140753336:A:T:THCA",
    }
    braf = by["HELDOUT:chr7:140753336:A:T:THCA"]
    assert braf.protein_change == "V600E" and braf.hgvsc == "c.1799T>A"
    assert [i.item_id for i in got.items[braf.item_id]] == ["CIViC:EID10", "CIViC:EID11"]
    g2 = by["HELDOUT:chr1:500:A:-:COADREAD"]
    assert g2.gene == "G2" and g2.protein_change is None  # not in the TCGA MAF
    assert got.skipped == [{"item_id": "CIViC:EID12", "reason": "ESR1 D538G: liftover unmapped"}]
    c = got.counts
    assert c["items"] == 5 and c["distinct_variants"] == 3 and c["unmappable_items"] == 1
    assert c["items_with_truth_class"] == 1 and c["in_pinned_clinvar"] == 1
    assert c["annotation"] == {"tcga_maf": 2, "item": 1}
    scorable = S.load_heldout(base, tmp_path, scope="scorable")
    assert [v.gene for v in scorable.variants] == ["PIK3CA"]
    with pytest.raises(I.SliceRefusedError):
        S.load_heldout(base, tmp_path, scope="some")
    with pytest.raises(I.SliceRefusedError):
        S.load_set("other")


# ---------------------------------------------------------------------- plans


def test_correctness_plan_and_dry_run_summary() -> None:
    assert PLANS["correctness"] == {1: (1, 2, 4)}
    v = I.ArmVariant("X:1", "X_1", "horak", "chr1", 1, "A", "G", S.NOT_SPECIFIED, "G", "A1G", None)
    plan = plan_summary([v, v], "s9-horak", {1: (1, 2, 4)}, batch=True, arm2_batch=True)
    steps = plan["runs"]["1"]
    assert [s["arm"] for s in steps] == [4, 1, 2]
    assert steps[1] == {
        "arm": 1,
        "label": "s9-horak-arm1-r1",
        "requests": 2,
        "mode": "message_batches",
    }
    assert steps[2]["mode"] == "lockstep_batches" and plan["calls_made"] == 0
    full = plan_summary([v], "s9-test", PLANS["full"])
    assert [s["arm"] for s in full["runs"]["2"]] == [4, 5, 3, 1, 2]
    assert full["runs"]["3"][2]["first_summary"].startswith("arm 5's")


# ---------------------------------------------------------------------- probe


def probe_rows() -> list[dict[str, Any]]:
    clinvar = {
        "model": "claude-sonnet-5-5",
        "max_tokens": 16000,
        "messages": [{"role": "user", "content": "Without looking anything up ..."}],
    }
    civic = {
        "model": "claude-sonnet-5-5",
        "max_tokens": 16000,
        "messages": [
            {
                "role": "user",
                "content": "Molecular profile: BRAF V600E\nEvidence type: Predictive\nTherapy: x",
            }
        ],
    }
    return [
        {"item_id": "ClinVar:1", "request": clinvar},
        {"item_id": "ClinVar:2", "request": clinvar},
        {"item_id": "ClinVar:3", "request": clinvar},
        {"item_id": "CIViC:EID9", "request": civic},
    ]  # fmt: skip


def test_parse_answer() -> None:
    ok = P.parse_answer("classification: oncogenic\nrecorded_classification_known: yes", "ClinVar")
    assert ok == {"answer": "oncogenic", "known": "yes", "parsed": True}
    bold = P.parse_answer(
        "**classification:** benign\nrecorded_classification_known: No", "ClinVar"
    )
    assert bold["answer"] == "benign" and bold["known"] == "no"
    half = P.parse_answer("classification: uncertain", "ClinVar")
    assert half == {"answer": "uncertain", "known": "unparsed", "parsed": False}
    assert P.parse_answer("I cannot say.", "ClinVar")["answer"] == "unparsed"
    civic = "significance: resistance\nrecorded_evidence_known: yes"
    assert P.parse_answer(civic, "CIViC", "Predictive")["parsed"] is True
    wrong = "significance: poor outcome\nrecorded_evidence_known: yes"
    assert P.parse_answer(wrong, "CIViC", "Predictive")["answer"] == "unparsed"
    assert P.evidence_type_of(probe_rows()[3]) == "Predictive"


class FakeMessage:
    def __init__(self, text: str) -> None:
        self.content = [SimpleNamespace(type="text", text=text)]
        self.usage = SimpleNamespace(input_tokens=100, output_tokens=20)
        self.model = "claude-sonnet-5-5"
        self.stop_reason = "end_turn"


class FakeProbeClient:
    """GuardedClient's batch surface; answers come from `answers` by item ID."""

    def __init__(self, answers: dict[str, Any]) -> None:
        self.answers = answers
        self.batches: dict[str, list[str]] = {}
        self.items: dict[str, str] = {}  # custom_id -> item ID
        self.collected: list[str] = []

    def submit_batch(self, requests: Any, *, step: str, case_ids: Any = None) -> str:
        assert step == "s9-probe"
        name = f"b{len(self.batches)}"
        self.items.update(case_ids)
        self.batches[name] = [case_ids[r["custom_id"]] for r in requests]
        return name

    def batch_status(self, batch_id: str) -> Any:
        return SimpleNamespace(processing_status="ended")

    def collect_batch(self, batch_id: str) -> Any:
        self.collected.append(batch_id)

    def batch_messages(self, batch_id: str) -> dict[str, Any]:
        out: dict[str, Any] = {}
        ids = {item: cid for cid, item in self.items.items()}
        for item in self.batches[batch_id]:
            a = self.answers.get(item, "errored")
            out[ids[item]] = FakeMessage(a) if a != "errored" else a
        return out


def test_probe_sender_parser_and_resend(tmp_path: Path) -> None:
    rows = probe_rows()
    answers = {
        "ClinVar:1": "classification: oncogenic\nrecorded_classification_known: yes",
        "ClinVar:2": "I would rather not guess.",
        "CIViC:EID9": "significance: sensitivity/response\nrecorded_evidence_known: no",
    }  # ClinVar:3 errors
    client = FakeProbeClient(answers)
    opts = P.ProbeRun(out_dir=tmp_path, chunk_size=3, sleep=lambda s: None, progress=lambda s: None)
    summary = P.run_probe(rows, client, opts)
    assert list(client.batches) == ["b0", "b1"] and client.collected == ["b0", "b1"]
    assert summary["items"] == 4 and summary["errors"] == 1 and summary["unparsed"] == 2
    assert summary["by_source"]["ClinVar"]["answers"] == {"unparsed": 2, "oncogenic": 1}
    table = (tmp_path / "probe.tsv").read_text().splitlines()
    assert table[0].split("\t")[:6] == [
        "item_id",
        "source",
        "evidence_type",
        "answer",
        "known",
        "parsed",
    ]
    assert len(table) == 5
    # A rerun resends only the errored request (logged in batches.json), then it is answered.
    client.answers["ClinVar:3"] = "classification: benign\nrecorded_classification_known: no"
    summary = P.run_probe(rows, client, opts)
    assert client.batches["b2"] == ["ClinVar:3"]
    assert summary["errors"] == 0 and summary["unparsed"] == 1
    assert len(json.loads((tmp_path / "batches.json").read_text())) == 3
    assert P.write_table(rows, tmp_path) == summary  # re-parse without sending


def test_probe_plan_counts_without_calls() -> None:
    plan = P.plan(probe_rows(), chunk_size=2)
    assert plan["requests"] == 4 and plan["by_source"] == {"ClinVar": 3, "CIViC": 1}
    assert plan["chunks"] == 2 and plan["calls_made"] == 0
    assert 0 < plan["batch_usd_800_output"] < plan["batch_usd_2500_output"]
    assert plan["largest_chunk_reservation_usd"] == pytest.approx(0.16, abs=0.01)


# ---------------------------------------------------------------------- Gemini jobs


class ChunkClient(FakeClient):
    """Every job ends at once; `room` jobs fit the cost limit at a time."""

    def __init__(self, room: int) -> None:
        super().__init__()
        self.room = room
        self.open: set[str] = set()
        self.jobs: list[list[str]] = []
        self.refused = 0

    def submit_batch(self, items: Any, **kw: Any) -> str:
        if len(self.open) >= self.room:
            self.refused += 1
            raise CostLimitExceeded("no room")
        name = f"batches/{len(self.jobs)}"
        self.jobs.append([i["custom_id"] for i in items])
        self.open.add(name)
        return name

    def batch_state(self, name: str) -> str:
        return "JOB_STATE_SUCCEEDED"

    def collect_batch(self, name: str) -> tuple[Any, dict[str, Any]]:
        self.open.discard(name)
        response = {
            "candidates": [
                {"content": {"parts": [{"text": json.dumps(ANSWER)}]}, "finish_reason": "STOP"}
            ],
            "usage_metadata": {"prompt_token_count": 1000, "candidates_token_count": 200},
            "model_version": "gemini-4-carbon",
        }
        idx = int(name.split("/")[1])
        return None, {cid: response for cid in self.jobs[idx]}


def chunk_judge(tmp_path: Path, client: FakeClient, **kw: Any) -> GJ.GeminiJudge:
    clock = Clock(T0)
    return GJ.GeminiJudge(
        run_label="t",
        client=client,
        response_cache=ResponseCache(tmp_path / "c.sqlite"),
        clock=clock,
        sleep=lambda s: None,
        progress=lambda s: None,
        batch=True,
        **kw,
    )


def test_gemini_jobs_of_at_most_n_requests(tmp_path: Path) -> None:
    client = ChunkClient(room=5)
    j = chunk_judge(tmp_path, client, batch_size=2, max_parallel_batches=2)
    out = j.run(reqs(5))
    assert sorted(len(x) for x in client.jobs) == [1, 2, 2]
    assert len(out) == 5 and all(r.error is None and r.batch for r in out.values())
    assert len(j.report["chunks"]) == 3 and client.generated == []
    one = ChunkClient(room=5)
    chunk_judge(tmp_path / "b", one).run(reqs(5))
    assert [len(x) for x in one.jobs] == [5]  # no batch_size: one job per label, as before


def test_gemini_job_waits_for_room_then_runs(tmp_path: Path) -> None:
    client = ChunkClient(room=1)
    j = chunk_judge(tmp_path, client, batch_size=1, max_parallel_batches=3)
    out = j.run(reqs(3))
    assert len(out) == 3 and len(client.jobs) == 3 and client.generated == []
    alone = ChunkClient(room=0)
    with pytest.raises(CostLimitExceeded):  # nothing of this judge running: refused, not waiting
        chunk_judge(tmp_path / "b", alone, batch_size=1).run(reqs(1))


# ---------------------------------------------------------------------- judging dry run


def items_for_plan() -> list[SummaryItem]:
    def item(arm: int, run: int, texts: list[str]) -> SummaryItem:
        return SummaryItem(
            arm,
            run,
            "V1",
            ITEM,
            "q",
            [
                SentenceItem(f"S{k:02d}", t, ["L01"], Evidence(items=[{"id": "L01"}]))
                for k, t in enumerate(texts, 1)
            ],
        )

    return [
        item(5, 1, ["a", "b"]),
        item(3, 1, ["a", "b"]),
        item(3, 2, ["a", "c"]),
        item(1, 1, ["x"]),
    ]


def test_plan_judge_counts_requests_with_reuse() -> None:
    index = ReuseIndex()
    judges = []
    for arm in (5, 3, 1):
        group = [i for i in items_for_plan() if i.arm == arm]
        judges.append(PlanJudge("gemini", "gemini-4-carbon", f"p-gemini-arm{arm}"))
        judge_summaries(group, judges[-1], index)
    rows = label_plan(judges, batch_size=1, run_date=dt.date(2026, 11, 30))
    by = {r["label"]: r for r in rows}
    assert by["p-gemini-arm5"]["requests"] == 1
    assert by["p-gemini-arm3"]["requests"] == 1  # run 1 reuses arm 5; run 2 is new
    assert by["p-gemini-arm1"]["jobs"] == 1
    assert 0 < by["p-gemini-arm5"]["largest_job_reservation_usd"] < 0.2


# ---------------------------------------------------------------------- correctness baselines


def am_report(am_class: str | None) -> dict[str, Any]:
    calls = [
        {
            "id": "c1",
            "tool": "alphamissense_score",
            "outputs": {"status": "found", "class": am_class},
        }
    ]
    query = {"chrom": "chr1", "pos": 114713909, "ref": "G", "alt": "T", "protein_change": "Q61K"}
    line = {"line_id": "L01", "section": "predicted", "source": "AlphaMissense"}
    return {"query": query, "lines": [{**line, "tool_call_id": "c1"}], "tool_calls": calls}


def test_correctness_baselines(tmp_path: Path) -> None:
    folder = bench(tmp_path)  # Horak truth "Oncogenic" for chr1:114713909:G:T
    table = C.correctness_table([result(4, report=am_report("pathogenic"))], folder)
    base = {r["baseline"]: r for r in table["baselines"]}
    assert base["alphamissense_alone"]["classes"] == {"likely_oncogenic": 1}
    assert base["alphamissense_alone"]["with_truth"] == 1
    assert base["alphamissense_alone"]["class_agrees"] == 0
    assert base["sop_rule_alone"]["classes"] == {"uncertain": 1}  # OP1 only: 1 point
    assert table["correctness"][0]["arm"] == 4
    assert C.alphamissense_alone(am_report(None)) == "uncertain"
    assert C.alphamissense_alone(am_report("benign")) == "likely_benign"
    assert "## Baselines" in C.render(table)


# ---------------------------------------------------------------------- test-run plan


# ---------------------------------------------------------------------- frozen data (optional)

REAL = paths.data_dir() / "benchmark" / "s4"
needs_data = pytest.mark.skipif(
    not (REAL / "manifest.tsv").is_file(), reason="frozen evaluation set not present"
)


@needs_data
def test_real_manifest_rule_gives_dev_and_pilot_tsvs() -> None:
    for name in ("dev", "pilot"):
        with (REAL / f"{name}.tsv").open() as fh:
            tsv = list(csv.DictReader(fh, delimiter="\t"))
        assert I.manifest_batch_rows(REAL / "manifest.tsv", name) == tsv
    assert len(I.manifest_batch_rows(REAL / "manifest.tsv", "test")) == 310


@needs_data
def test_real_set_counts() -> None:
    assert len(S.load_horak().variants) == 70
    held = S.load_heldout()
    assert held.counts["items"] == 485 and held.counts["distinct_variants"] == 484
    assert held.counts["unmappable_items"] == 0
    assert len(S.load_heldout(scope="scorable").variants) == 1


# ---------------------------------------------------------------------- audit sheets


def audit_report(arm: int) -> dict[str, Any]:
    lines = [
        {"line_id": "L01", "section": "known", "text": f"line one of arm {arm}", "quote": None},
        {
            "line_id": "L02",
            "section": "literature",
            "source_record_id": "PMID:20619739:abstract:1",
            "text": "curated paper",
            "quote": {"sentence": "q curated"},
        },
        {
            "line_id": "L03",
            "section": "literature",
            "source_record_id": "PMID:999:abstract:5",
            "text": "extra paper",
            "quote": {"sentence": "q extra"},
        },
    ]
    summary = [
        {"sentence_id": "S01", "text": f"arm {arm} first", "cites": ["L01"]},
        {"sentence_id": "S02", "text": f"arm {arm} second", "cites": ["L01", "L03"]},
    ]
    query = {"gene": "NRAS", "protein_change": "Q61K"}
    return {"query": query, "lines": lines, "summary": summary}


def audit_judged(arm: int, judge: str, verdict: str = "supported") -> Any:
    from veritum.scoring.judge import JudgedSummary, Verdict

    return JudgedSummary(
        arm=arm,
        run=1,
        name="V1",
        item_id=ITEM,
        judge=judge,
        model=judge,
        verdicts=[Verdict(arm, 1, "V1", sid, "t", verdict, "r", judge) for sid in ("S01", "S02")],
        headline="not_stated",
        headline_reason="",
        usage={},
        cost_usd=0.0,
        sentences_sent=2,
    )


def test_audit_sheets(tmp_path: Path) -> None:
    from veritum.scoring import audit as A

    results = [result(a, report=audit_report(a)) for a in (1, 4, 5)]
    judged = [audit_judged(a, j) for a in (1, 5) for j in ("gemini", "opus")]
    judged.append(audit_judged(3, "gemini"))  # one judge only: not eligible
    sheet, key, counts = A.sentence_sheet(
        results, judged, ("gemini", "opus"), n=4, arms=(1, 3, 5), seed=7
    )
    assert counts["eligible"] == {"1": 2, "3": 0, "5": 2} and counts["picked"] == 2
    assert {k["arm"] for k in key} <= {1, 5}
    assert all("arm" not in row and "verdict" not in json.dumps(row) for row in sheet)
    assert key[0]["verdict_gemini"] == "supported" and key[0]["verdict_opus"] == "supported"
    again = A.sentence_sheet(results, judged, ("gemini", "opus"), n=4, arms=(1, 3, 5), seed=7)
    assert again[1] == key  # the recorded seed reproduces the sample
    (tmp_path / "b").mkdir()
    lit = A.literature_sheet(results, bench(tmp_path / "b"), n=5, seed=8)
    assert lit[2] == {"seed": 8, "run": 1, "eligible": 1, "picked": 1}
    assert lit[0][0]["pmid"] == "999" and lit[0][0]["quote"] == "q extra"
    seeds = A.write_sheets(tmp_path / "out", (sheet, key, counts), lit)
    assert seeds["sentences"]["seed"] == 7
    text = (tmp_path / "out" / "audit_sentences.md").read_text()
    assert "arm 1" in text or "arm 5" in text  # sentence text only; no arm column
    assert "verdict_gemini" in (tmp_path / "out" / "audit_sentences_key.tsv").read_text()
