"""Evaluation set v3: CIViC references and resistance triples by level (benchmark's own matcher),
the pilot reference check, and the v3 freeze."""

from __future__ import annotations

import datetime as dt
import json
from pathlib import Path
from typing import Any

import pandas as pd
import pytest
from test_benchmarks_v2 import _frozen_v1

from veritum.benchmarks import build as build_mod
from veritum.benchmarks.civic_levels import best_level, covered, name_scope, query_kinds
from veritum.benchmarks.heldout import resistance_triples
from veritum.benchmarks.references import VariantRow
from veritum.benchmarks.selection import Item
from veritum.benchmarks.sources import Civic
from veritum.benchmarks.variants import Key


def test_name_scopes() -> None:
    v600 = name_scope("V600")
    assert v600 is not None and v600.level == "codon" and v600.residue == ("V", 600)
    assert covered(v600, "Missense_Mutation", "V600M", 15)
    assert not covered(v600, "Nonsense_Mutation", "V600*", 15)
    assert not covered(v600, "Missense_Mutation", "A600M", 15)
    del19 = name_scope("Exon 19 Deletion", "inframe_deletion")
    assert del19 is not None and covered(del19, "In_Frame_Del", "E746_A750del", 19)
    assert not covered(del19, "In_Frame_Del", "E746_A750del", 20)
    assert name_scope("Exon 19 Deletion", "exon_loss_variant") is None
    assert name_scope("Exon 2-14 Deletion", "inframe_deletion") is None
    ins20 = name_scope("Exon 20 Insertion")
    assert ins20 is not None and covered(ins20, "In_Frame_Ins", "V769_D770dup", 20)
    trunc = name_scope("TRUNCATING MUTATION")
    assert trunc is not None and covered(trunc, "Frame_Shift_Del", "D53Tfs*11", 1)
    assert covered(trunc, "Nonsense_Mutation", "Q245*", 7)
    assert not covered(trunc, "Splice_Site", "X100_splice", 7)
    itd = name_scope("ITD")
    assert itd is not None and covered(itd, "In_Frame_Ins", "D600_E611dup", 14)
    assert not covered(itd, "In_Frame_Ins", "D600_E601insA", 14)
    for gene_wide in (
        "Mutation",
        "Loss",
        "Wildtype",
        "Overexpression",
        "Exon 14 Skipping Mutation",
    ):
        assert name_scope(gene_wide) is None
    assert query_kinds("Missense_Mutation", "") == set()
    assert best_level(["class", "codon"]) == "codon"


def _civic() -> Civic:
    variants = pd.DataFrame(
        [
            {"variant_id": "1", "feature_type": "Gene", "feature_name": "BRAF", "variant": "V600M",
             "variant_aliases": "", "variant_types": "", "chromosome": "7", "start": "140453137",
             "reference_bases": "C", "variant_bases": "T"},
            {"variant_id": "2", "feature_type": "Gene", "feature_name": "BRAF", "variant": "V600",
             "variant_aliases": "", "variant_types": "", "chromosome": "", "start": "",
             "reference_bases": "", "variant_bases": ""},
            {"variant_id": "3", "feature_type": "Gene", "feature_name": "BRAF",
             "variant": "Mutation", "variant_aliases": "", "variant_types": "", "chromosome": "",
             "start": "", "reference_bases": "", "variant_bases": ""},
        ]
    )  # fmt: skip
    profiles = pd.DataFrame(
        {"molecular_profile_id": ["1", "2", "3"], "variant_ids": ["1", "2", "3"]}
    )
    evidence = pd.DataFrame(
        [
            {"evidence_id": eid, "molecular_profile_id": mp, "evidence_type": "Predictive",
             "significance": "Resistance", "evidence_direction": "Supports",
             "therapies": "Refametinib", "doid": "1909", "disease": "Melanoma",
             "evidence_level": "B", "molecular_profile": name, "variant_origin": "Somatic",
             "source_type": "PubMed", "citation_id": pmid}
            for eid, mp, name, pmid in [
                ("10", "1", "BRAF V600M", "100"), ("1000", "2", "BRAF V600", "200"),
                ("30", "3", "BRAF Mutation", "300"),
            ]
        ]
    )  # fmt: skip
    return Civic("test", evidence, variants, profiles)


def _row(**kw: Any) -> VariantRow:
    base: dict[str, Any] = dict(
        item_id="TCGA:S:chr7:140753337:C:T", cohort="TCGA", sample_id="S", cancer_type="SKCM",
        oncotree="SKCM", gene="BRAF", protein_change="V600M", variant_class="Missense_Mutation",
        exon=15, key=Key("chr7", 140753337, "C", "T"), grch37=("chr7", 140453137, "C", "T"),
    )  # fmt: skip
    return VariantRow(**(base | kw))


def test_leveled_items_and_triples() -> None:
    civic = _civic()
    row = _row()
    exact = civic.variant_ids(row.gene, row.protein_change, row.grch37)
    broader = civic.broader_ids(row.gene, row.protein_change, row.variant_class, row.exon)
    assert exact == {"1"} and broader == {"2": ("BRAF V600", "codon")}
    items = civic.leveled_items(exact, broader)
    got = dict(zip(items["evidence_id"], items["match_level"], strict=True))
    assert got == {"10": "exact", "1000": "codon"}  # the gene-wide item is no reference
    triples = resistance_triples(row, items)
    civic_triples = [t for t in triples if t["source"] == "CIViC"]
    assert {(t["source_record_id"], t["match_level"]) for t in civic_triples} == {
        ("CIViC:EID10", "exact"),
        ("CIViC:EID1000", "codon"),
    }
    # a different residue gets neither
    other = _row(protein_change="K601E", grch37=None)
    assert civic.broader_ids("BRAF", "K601E", "Missense_Mutation", 15) == {}
    assert civic.variant_ids(other.gene, other.protein_change, None) == set()


def test_by_level_and_pilot_check() -> None:
    assert build_mod.by_level([{"match_level": "codon"}, {}, {"match_level": "gene"}]) == {
        "exact": 1,
        "codon": 1,
        "gene": 1,
    }
    row = _row()
    refs = {
        row.item_id: {
            "therapy": {
                "resistance_triples": [
                    {"drug": "Refametinib", "cancer_type_match": "same", "match_level": "codon"}
                ],
                "fda": [],
            },
            "clinvar": [],
        }
    }
    item = Item(row, "therapy_evidence", "pilot", ["resistance case: BRAF V600M SKCM"])
    check = build_mod.pilot_reference_check([item], refs)
    assert check["resistance_cases"] == [
        {
            "case": "BRAF V600M SKCM",
            "triples": 1,
            "same_cancer_type": 1,
            "by_level": {"codon": 1},
            "drugs": ["refametinib"],
        }
    ]
    assert check["met"] is False  # one case only; three are required


def test_literature_summary_by_level() -> None:
    refs = [
        {"literature": [{"pmid": "1", "open_access": "pmc", "match_level": "exact"}]},
        {"literature": [{"pmid": "1", "open_access": "pmc", "match_level": "codon"},
                        {"pmid": "2", "open_access": "unknown", "match_level": "exon"}]},
    ]  # fmt: skip
    out = build_mod.literature_summary(refs)
    assert out["pmids_by_best_level"] == {"exact": 1, "exon": 1}
    assert out["pmid_variant_pairs_by_level"] == {"exact": 1, "codon": 1, "exon": 1}


def test_v3_freeze_supersedes_v2(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    data, out = _frozen_v1(tmp_path, monkeypatch)
    build_mod.archive(data)
    (out / "horak.jsonl").write_text("{}\n")
    monkeypatch.setattr(build_mod, "git_state", lambda: ("v2commit", [], []))
    build_mod.freeze(data, today=dt.date(2026, 11, 22), reason="FDA matcher fix")
    v2_sha = build_mod.sha256(out / "freeze.json")
    with pytest.raises(build_mod.FreezeError, match="archive v2"):
        build_mod.check_not_frozen(out)
    assert set(build_mod.archive(data)) == {
        "summary.json", "manifest.tsv", "references.jsonl", "horak.jsonl", "freeze.json"
    }  # fmt: skip
    build_mod.check_not_frozen(out)  # v3 rebuild allowed
    summary = json.loads((out / "summary.json").read_text())
    summary["civic_by_level_report_set"] = {"exact": 1, "codon": 2}
    (out / "summary.json").write_text(json.dumps(summary))
    monkeypatch.setattr(build_mod, "git_state", lambda: ("v3commit", [], []))
    record = build_mod.freeze(data, today=dt.date(2026, 11, 23), reason="CIViC levels")
    assert record["freeze_version"] == 3 and record["supersedes"]["version"] == 2
    assert record["supersedes"]["sha256"] == v2_sha
    assert record["supersedes"]["path"] == "v2/freeze.json"
    assert record["changed_from_v2"] == ["summary.json"]
    assert record["civic_by_level_report_set"] == {"exact": 1, "codon": 2}
    assert record["counts_v2"]["civic_by_level_report_set"] is None
    assert not {"v1", "v2"} & set(record["files"])
    assert build_mod.sha256(out / "v2" / "freeze.json") == v2_sha


def test_v3_freeze_refuses_a_changed_selection(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    data, out = _frozen_v1(tmp_path, monkeypatch)
    build_mod.archive(data)
    build_mod.freeze(data, reason="v2")
    build_mod.archive(data)
    (out / "manifest.tsv").write_text(
        "set\tstratum\tslice\titem_id\tref_fda\nreport\ts\tpilot\tA\t1\n"
    )
    with pytest.raises(build_mod.FreezeError, match="selection differs from v1"):
        build_mod.freeze(data, reason="v3")
