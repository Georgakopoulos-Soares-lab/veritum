"""Benchmark code on small raw files: CIViC, ClinVar, gnomAD, MaveDB and literature caches,
exclusions, strata, pilot helpers, time-held-out, local registration and freeze."""

from __future__ import annotations

import datetime as dt
import gzip
import json
import random
from pathlib import Path

import pandas as pd
import pytest
import yaml

from veritum.benchmarks import build as build_mod
from veritum.benchmarks import heldout, register, selection, sources
from veritum.benchmarks.references import VariantRow, clinvar_entry, summary_counts
from veritum.benchmarks.variants import Key
from veritum.ingest.manifest import CopiedEntry, Manifest, load_manifest, save_manifest, sha256_file

EVIDENCE_COLS = [
    "molecular_profile",
    "molecular_profile_id",
    "disease",
    "doid",
    "phenotypes",
    "therapies",
    "therapy_interaction_type",
    "evidence_type",
    "evidence_direction",
    "evidence_level",
    "significance",
    "evidence_statement",
    "citation_id",
    "source_type",
    "asco_abstract_id",
    "citation",
    "nct_ids",
    "rating",
    "evidence_status",
    "evidence_id",
    "variant_origin",
    "last_review_date",
    "evidence_civic_url",
    "molecular_profile_civic_url",
    "is_flagged",
]


def evidence_row(
    eid: str, mp: str, etype: str = "Predictive", sig: str = "Resistance", pmid: str = "123"
) -> dict[str, str]:
    row = dict.fromkeys(EVIDENCE_COLS, "")
    row.update(
        {
            "molecular_profile": "KRAS G12D",
            "molecular_profile_id": mp,
            "disease": "Colorectal Cancer",
            "doid": "9256",
            "therapies": "Cetuximab",
            "evidence_type": etype,
            "evidence_direction": "Supports",
            "evidence_level": "B",
            "significance": sig,
            "citation_id": pmid,
            "source_type": "PubMed",
            "citation": "Doe et al., 2020",
            "evidence_status": "accepted",
            "evidence_id": eid,
            "variant_origin": "Somatic",
        }
    )
    return row


def write_civic(data_dir: Path, release: str, items: list[dict[str, str]]) -> None:
    folder = data_dir / "raw" / "civic" / ("" if release == "nightly" else release)
    folder.mkdir(parents=True, exist_ok=True)
    prefix = "nightly" if release == "nightly" else release
    pd.DataFrame(items, columns=EVIDENCE_COLS).to_csv(
        folder / f"{prefix}-ClinicalEvidenceSummaries.tsv", sep="\t", index=False
    )
    pd.DataFrame(
        [
            {
                "variant_id": "79",
                "feature_name": "KRAS",
                "variant": "G12D",
                "variant_aliases": "GLY12ASP,RS1",
                "chromosome": "12",
                "start": "25398284",
                "reference_bases": "C",
                "variant_bases": "T",
            }
        ]
    ).to_csv(folder / f"{prefix}-VariantSummaries.tsv", sep="\t", index=False)
    pd.DataFrame(
        [
            {"molecular_profile_id": "79", "variant_ids": "79"},
            {"molecular_profile_id": "500", "variant_ids": "79, 80"},
        ]
    ).to_csv(folder / f"{prefix}-MolecularProfileSummaries.tsv", sep="\t", index=False)


def row(**kw: object) -> VariantRow:
    base: dict[str, object] = {
        "item_id": "TCGA:S1:chr12:25245350:C:T",
        "cohort": "TCGA",
        "sample_id": "TCGA-AA-0001-01",
        "cancer_type": "COAD",
        "oncotree": "COAD",
        "gene": "KRAS",
        "protein_change": "G12D",
        "variant_class": "Missense_Mutation",
        "exon": 2,
        "key": Key("chr12", 25245350, "C", "T"),
        "grch37": ("chr12", 25398284, "C", "T"),
    }
    base.update(kw)
    return VariantRow(**base)  # type: ignore[arg-type]


# ---------------------------------------------------------------------------------- CIViC


def test_civic_matches_by_name_alias_coordinates_and_profiles(tmp_path: Path) -> None:
    write_civic(
        tmp_path,
        "nightly-2026-11-07",
        [evidence_row("1", "79"), evidence_row("2", "500"), evidence_row("3", "999")],
    )
    civic = sources.load_civic(tmp_path, "nightly-2026-11-07")
    assert civic.variant_ids("KRAS", "G12D") == {"79"}
    assert civic.variant_ids("KRAS", "gly12asp") == {"79"}
    assert civic.variant_ids("KRAS", "", ("chr12", 25398284, "C", "T")) == {"79"}
    assert sorted(civic.items({"79"})["evidence_id"]) == [
        "1",
        "2",
    ]  # both profiles with the variant


# -------------------------------------------------------------------------------- ClinVar


def write_vcf(path: Path, lines: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wt") as fh:
        fh.write("##fileformat=VCFv4.1\n#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\n")
        fh.write("\n".join(lines) + "\n")


def test_scan_clinvar_keys_and_entry(tmp_path: Path) -> None:
    path = tmp_path / "c.vcf.gz"
    write_vcf(
        path,
        [
            "17\t7675088\t12\tC\tT\t.\t.\tGENEINFO=TP53:7157;CLNSIG=Pathogenic;CLNDN=Li-Fraumeni_syndrome;ORIGIN=1",
            "17\t7675100\t13\tCA\tC\t.\t.\tGENEINFO=TP53:7157;ONC=Oncogenic;ORIGIN=2",
            "17\t7675200\t14\tC\t.\t.\t.\tGENEINFO=TP53:7157",
        ],
    )
    recs = list(sources.scan_clinvar(path, {Key("chr17", 7675101, "A", "-")}))
    assert [r.variation_id for r in recs] == ["13"]
    all_recs = list(sources.scan_clinvar(path))
    assert len(all_recs) == 2
    entry = clinvar_entry(all_recs[0], frozenset({"TP53"}))
    assert entry["source_record_id"] == "ClinVar:VCV000000012"
    assert entry["assertions"] == [
        {"assertion": "germline", "value": "Pathogenic", "expected_section": "germline"}
    ]
    other = clinvar_entry(all_recs[0], frozenset())
    assert other["assertions"][0]["expected_section"] is None


# ------------------------------------------------------------------- gnomAD, MaveDB, literature


def test_gnomad_found_not_found_not_covered(tmp_path: Path) -> None:
    folder = tmp_path / "raw" / "gnomad" / "extracts"
    folder.mkdir(parents=True)
    pd.DataFrame(
        [
            {
                "chrom": "chr12",
                "pos": 100,
                "ref": "C",
                "alt": "T",
                "filter": "PASS",
                "AC": 1,
                "AN": 10,
                "AF": 0.1,
                "AF_grpmax": 0.2,
                "grpmax": "afr",
                "fafmax_faf95_max": 0.1,
            }
        ]
    ).to_csv(folder / "gnomad.exomes.v4.1.af.chr12.tsv.gz", sep="\t", index=False)
    pd.DataFrame([{"gene": "KRAS", "chrom": "chr12", "start": 50, "end": 150}]).to_csv(
        folder / "gnomad.exomes.v4.1.af.chr12.regions.tsv", sep="\t", index=False
    )
    assert sources.gnomad_lookup(tmp_path, Key("chr12", 100, "C", "T"))[0] == "found"
    assert sources.gnomad_lookup(tmp_path, Key("chr12", 120, "C", "T")) == ("not_found", None)
    assert sources.gnomad_lookup(tmp_path, Key("chr12", 900, "C", "T")) == ("not_covered", None)
    assert sources.gnomad_lookup(tmp_path, Key("chr3", 1, "C", "T")) == ("not_covered", None)


def test_mavedb_from_cache(tmp_path: Path) -> None:
    api = sources.MAVEDB_API
    kras = [{"name": "KRAS", "mappedHgncName": "KRAS"}]
    entries = {
        f"{api}/genes/KRAS?limit=100&offset=0": json.dumps(
            {
                "scoreSets": [
                    {"urn": "urn:mavedb:1-a-1", "targetGenes": kras},
                    {"urn": "urn:mavedb:3-a-1", "targetGenes": kras},
                    {"urn": "urn:mavedb:4-a-1", "targetGenes": [{"name": "RAF1"}]},
                ]
            }
        ),
        f"{api}/score-sets/urn%3Amavedb%3A1-a-1/scores": (
            "accession,hgvs_nt,hgvs_splice,hgvs_pro,score\nx,NA,NA,KRAS:p.Gly12Asp,0.5\n"
            "y,NA,NA,RAF1:p.Gly13Asp,0.5\n"
        ),
        # v4: a row without a numeric score is not a score
        f"{api}/score-sets/urn%3Amavedb%3A3-a-1/scores": (
            "accession,hgvs_nt,hgvs_splice,hgvs_pro,score\nx,NA,NA,p.Gly12Asp,NA\n"
            "y,NA,NA,p.Gly12Cys,1.0\n"
        ),
        f"{api}/genes/TP53?limit=100&offset=0": json.dumps(
            {"scoreSets": [{"urn": "urn:mavedb:2-a-1", "targetGenes": [{"name": "TP53"}]}]}
        ),
    }
    for i, (url, body) in enumerate(entries.items()):
        (tmp_path / f"{i}.json").write_text(json.dumps({"url": url, "body": body}))
    assert sources.mavedb_score_sets(tmp_path, "KRAS", "p.Gly12Asp")["sets"] == ["urn:mavedb:1-a-1"]
    assert sources.mavedb_score_sets(tmp_path, "KRAS", "p.Gly12Cys")["sets"] == ["urn:mavedb:3-a-1"]
    # another target's prefix does not match; the RAF1-only set is not a KRAS set
    assert sources.mavedb_score_sets(tmp_path, "KRAS", "p.Gly13Asp")["status"] == "not_found"
    assert sources.mavedb_score_sets(tmp_path, "TP53", "p.Arg175His")["status"] == "not_available"
    assert sources.mavedb_score_sets(tmp_path, "BRAF", "p.Val600Glu")["status"] == "not_available"


def test_mavedb_row_rule() -> None:
    assert sources.mavedb_row_matches("KRAS:p.Gly12Asp", "KRAS", "p.Gly12Asp")
    assert sources.mavedb_row_matches("p.Gly12Asp", "KRAS", "p.Gly12Asp")
    assert not sources.mavedb_row_matches("EGFR:p.Gly12Asp", "KRAS", "p.Gly12Asp")


def test_literature_index(tmp_path: Path) -> None:
    (tmp_path / "ncbi").mkdir()
    (tmp_path / "litvar").mkdir()
    xml = (
        '<PubmedArticle><PMID Version="1">111</PMID><PubDate><Year>2019</Year><Month>Mar</Month>'
        '<Day>4</Day></PubDate><ArticleId IdType="pmc">PMC9</ArticleId></PubmedArticle>'
        '<PubmedArticle><PMID Version="1">222</PMID><PubDate><Year>2021</Year></PubDate>'
        "</PubmedArticle>"
    )
    (tmp_path / "ncbi" / "a.json").write_text(json.dumps({"body": xml}))
    (tmp_path / "litvar" / "b.json").write_text(
        json.dumps({"body": json.dumps({"pmids": [333], "pmcids": ["PMC7"]})})
    )
    idx = sources.literature_index(tmp_path)
    assert (idx["111"].pmcid, idx["111"].date) == ("PMC9", "2019-03-04")
    assert (idx["222"].pmcid, idx["222"].year, idx["222"].seen) == ("", "2021", True)
    assert idx["333"].pmcid == "PMC7" and not idx["333"].seen


def test_summary_counts_expected_lines_only() -> None:
    refs = {
        "civic": [1, 2],
        "clinvar": [{"assertions": [{"expected_section": None}, {"expected_section": "known"}]}],
        "hotspots": [],
        "mavedb": {"sets": ["a"]},
        "gnomad": {"status": "found"},
        "fda": [1],
        "literature": [1, 2, 3],
    }
    assert summary_counts(refs) == {
        "civic": 2,
        "clinvar": 1,
        "hotspots": 0,
        "mavedb": 1,
        "gnomad": 1,
        "fda": 1,
        "literature_pmids": 3,
    }


# ------------------------------------------------------------------------- selection helpers


def test_exclusions_from_the_frozen_input_files(tmp_path: Path) -> None:
    folder = tmp_path / "benchmark" / "exclusions"
    folder.mkdir(parents=True)
    (folder / "preliminary_cases.tsv").write_text(
        "patient_or_donor\tcohort\treason\n"
        "TCGA-AA-3984\tTCGA\tpreliminary development case\n"
        "DO1\tPCAWG\tpreliminary development case\n"
        "TCGA-49-AAR9\tTCGA\tpreliminary testing case\n"
    )
    (folder / "excluded_variants.tsv").write_text("chrom\tpos\tref\talt\nchr7\t5\tA\tG\n")
    (folder / "excluded_gene_changes.tsv").write_text("gene\tprotein_change\nMET\tK599R\n")
    ex = selection.load_exclusions(tmp_path)
    assert ex.patients == {
        "TCGA-AA-3984": selection.DEV_REASON,
        "DO1": selection.DEV_REASON,
        "TCGA-49-AAR9": selection.TEST_REASON,
    }
    assert ex.variants == {Key("chr7", 5, "A", "G")} and ex.gene_changes == {("MET", "K599R")}
    assert ex.rows()[0] == {"patient_or_donor": "DO1", "reason": "preliminary development case"}
    assert selection.patient_of("TCGA-49-AAR9-01") == "TCGA-49-AAR9"
    assert selection.exon_number("19/28") == 19 and selection.exon_number("") is None
    (folder / "preliminary_cases.tsv").write_text(
        "patient_or_donor\tcohort\treason\nX\tTCGA\tsomething else\n"
    )
    with pytest.raises(ValueError):
        selection.load_exclusions(tmp_path)


def test_picker_one_per_tumor_and_gene_cap() -> None:
    p = selection.Picker(random.Random(1), max_gene=1)
    rows = [
        row(sample_id="T1", item_id="a", key=Key("chr1", 1, "A", "G")),
        row(sample_id="T1", item_id="b", key=Key("chr1", 2, "A", "G")),
        row(sample_id="T2", item_id="c", key=Key("chr1", 3, "A", "G")),
        row(sample_id="T3", item_id="d", gene="TP53", key=Key("chr1", 4, "A", "G")),
    ]
    picked = p.fill(rows, "s", 5)
    assert len({r.sample_id for r in picked}) == len(picked)
    assert sum(r.gene == "KRAS" for r in picked) == 1 and any(r.gene == "TP53" for r in picked)


def test_stratum_order() -> None:
    cfg = sources.config()
    roles = {"TP53": "LoF"}
    f = selection.Flags
    assert selection.stratum_of(row(), f(germline_plp=True), roles, cfg) == "mainly_germline"
    assert (
        selection.stratum_of(
            row(), f(germline_plp=True, somatic_curated=True, therapy=True), roles, cfg
        )
        == "therapy_evidence"
    )
    assert (
        selection.stratum_of(row(), f(known_oncogenic=True), roles, cfg)
        == "hotspot_or_known_oncogenic"
    )
    assert (
        selection.stratum_of(row(variant_class="In_Frame_Del"), f(), roles, cfg) == "inframe_indel"
    )
    assert (
        selection.stratum_of(row(gene="TP53", variant_class="Nonsense_Mutation"), f(), roles, cfg)
        == "truncating_tsg"
    )
    assert selection.stratum_of(row(), f(), roles, cfg) == "missense_vus"
    assert selection.stratum_of(row(), f(any_curated=True), roles, cfg) is None


def test_resistance_and_gold_matches() -> None:
    rules = [
        {
            "gene": "KRAS",
            "variant": "G12D",
            "variant_class": "exact",
            "cancer_type": "colorectal",
            "status": "resistance",
            "drug": "cetuximab",
        },
        {
            "gene": "KRAS",
            "variant": "G12",
            "variant_class": "codon",
            "cancer_type": "colorectal",
            "status": "resistance",
            "drug": "panitumumab",
        },
        {
            "gene": "KRAS",
            "variant": "G12D",
            "variant_class": "exact",
            "cancer_type": "nsclc",
            "status": "resistance",
            "drug": "x",
        },
    ]
    groups = {"colorectal": {"COAD", "READ"}, "nsclc": {"LUAD"}}
    assert [r["drug"] for r in selection.resistance_matches(row(), rules, groups)] == [
        "cetuximab",
        "panitumumab",
    ]
    pairs = [{"gene": "KRAS", "protein_change": "G12D", "cancer_type": "COADREAD", "name": "p"}]
    assert selection.gold_matches(row(cancer_type="READ"), pairs) == pairs
    assert selection.gold_matches(row(cancer_type="LUAD"), pairs) == []


# ------------------------------------------------------------------------------ held-out


def test_published_before_and_citation_year() -> None:
    assert heldout.published_before("2019", "2026-11-07") == "yes"
    assert heldout.published_before("2026", "2026-11-07") == "unknown"
    assert heldout.published_before("2026-11-10", "2026-11-07") == "no"
    assert heldout.published_before("", "2026-11-07") == "unknown"
    assert heldout.citation_year("Doe et al., 2024") == "2024"


def test_new_civic_items_and_therapy_refs(tmp_path: Path) -> None:
    write_civic(tmp_path, "nightly-2026-11-07", [evidence_row("1", "79")])
    write_civic(tmp_path, "nightly", [evidence_row("1", "79"), evidence_row("2", "79")])
    write_civic(
        tmp_path,
        "nightly-2026-11-21",
        [evidence_row("1", "79"), evidence_row("2", "79"), evidence_row("3", "500")],
    )
    new = heldout.new_civic_items(tmp_path)
    assert list(zip(new["evidence_id"], new["first_release"], strict=True)) == [
        ("2", "nightly"),
        ("3", "nightly-2026-11-21"),
    ]
    items = heldout.civic_heldout(tmp_path, {("KRAS", "G12D")}, set(), set(), {})
    assert [i["item_id"] for i in items] == ["CIViC:EID2", "CIViC:EID3"]
    assert items[0]["pub_date"] == "2020" and items[0]["published_before_pin"] == "yes"
    therapy = heldout.new_therapy_items(row(), new, tmp_path)
    assert [t["source_record_id"] for t in therapy] == ["CIViC:EID2", "CIViC:EID3"]
    pinned = sources.load_civic(tmp_path, "nightly-2026-11-07")
    triples = heldout.resistance_triples(row(gene="NOGENE"), pinned.items({"79"}))
    assert triples == [
        {
            "item_id": row().item_id,
            "cancer_type": "COAD",
            "drug": "cetuximab",  # v4: the normalized therapy entry
            "therapy": "cetuximab",
            "source": "CIViC",
            "source_record_id": "CIViC:EID1",
            "disease": "Colorectal Cancer",
            "cancer_type_match": "same",
            "match_level": "exact",  # items without a level column count as exact
        }
    ]


def test_clinvar_changes(tmp_path: Path) -> None:
    base = tmp_path / "raw" / "clinvar"
    write_vcf(
        base / "archive" / "clinvar_20261101.vcf.gz",
        [
            "1\t10\t1\tA\tG\t.\t.\tGENEINFO=G1:1;CLNSIG=Uncertain_significance",
            "1\t20\t2\tA\tG\t.\t.\tGENEINFO=G1:1;CLNSIG=Benign",
        ],
    )
    write_vcf(
        base / "clinvar.vcf.gz",
        [
            "1\t10\t1\tA\tG\t.\t.\tGENEINFO=G1:1;CLNSIG=Pathogenic",
            "1\t20\t2\tA\tG\t.\t.\tGENEINFO=G1:1;CLNSIG=Benign",
            "1\t30\t3\tA\tG\t.\t.\tGENEINFO=G1:1;ONC=Oncogenic",
        ],
    )
    changes = heldout.clinvar_changes(tmp_path)
    assert [
        (c["variation_id"], c["change"], c["old_clnsig"], c["new_clnsig"]) for c in changes
    ] == [
        ("1", "reclassified", "Uncertain_significance", "Pathogenic"),
        ("3", "new_record", "", ""),
    ]


# ----------------------------------------------------------------------- register and freeze


def test_register_local_moves_a_copied_entry(tmp_path: Path) -> None:
    data = tmp_path / "data"
    rel = "nightly-2026-11-21/nightly-2026-11-21-VariantSummaries.tsv"
    path = data / "raw" / "civic" / rel
    path.parent.mkdir(parents=True)
    path.write_text("variant_id\n1\n")
    when = dt.datetime(2026, 11, 21, 13, 19, tzinfo=dt.UTC)
    manifest = Manifest(
        copied=[
            CopiedEntry(
                local_path=f"data/raw/civic/{rel}",
                bytes=path.stat().st_size,
                sha256=sha256_file(path),
                copied_from="other-project/x",
                source_modified_at=when,
                copied_at=when,
            )
        ]
    )
    save_manifest(manifest, data / "manifest.yaml")
    out = register.register_local(data, "civic", [rel], "copied", today=dt.date(2026, 11, 22))
    assert out[0].was_copied
    after = load_manifest(data / "manifest.yaml")
    assert after.copied == [] and after.files[0].downloaded_at == when
    assert (
        after.files[0].url.endswith("nightly-VariantSummaries.tsv")
        and after.files[0].licence == "CC0"
    )
    with pytest.raises(register.RegisterError, match="already has a download entry"):
        register.register_local(data, "civic", [rel], "again")
    with pytest.raises(register.RegisterError, match="not a registered remote file"):
        register.register_local(data, "civic", ["nope.tsv"], "x")


def test_register_local_refuses_changed_bytes(tmp_path: Path) -> None:
    data = tmp_path / "data"
    rel = "archive/clinvar_20261101.vcf.gz.md5"
    path = data / "raw" / "clinvar" / rel
    path.parent.mkdir(parents=True)
    path.write_text("abc\n")
    when = dt.datetime(2026, 11, 6, tzinfo=dt.UTC)
    save_manifest(
        Manifest(
            copied=[
                CopiedEntry(
                    local_path=f"data/raw/clinvar/{rel}",
                    bytes=4,
                    sha256="0" * 64,
                    copied_from="x",
                    source_modified_at=when,
                    copied_at=when,
                )
            ]
        ),
        data / "manifest.yaml",
    )
    with pytest.raises(register.RegisterError, match="differ"):
        register.register_local(data, "clinvar", [rel], "x")


def test_freeze_refuses_dirty_tree_and_second_freeze(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    data = tmp_path / "data"
    out = data / build_mod.OUT
    out.mkdir(parents=True)
    (data / "manifest.yaml").write_text(yaml.safe_dump({"files": []}))
    summary = {
        "counts_per_stratum_and_slice": {"s": {"test": 1}},
        "report_set": 1,
        "dev_slice": 0,
        "time_held_out": {},
        "civicfact": {"build": "b", "pairs": 1, "verifier_subset": 0},
        "horak": {},
        "sources": {},
    }
    (out / "summary.json").write_text(json.dumps(summary))
    (out / "manifest.tsv").write_text("set\n")
    monkeypatch.setattr(build_mod, "git_state", lambda: ("abc", ["src/x.py"], []))
    with pytest.raises(build_mod.FreezeError, match="uncommitted changes in src/x.py"):
        build_mod.freeze(data)
    monkeypatch.setattr(build_mod, "git_state", lambda: ("abc", [], ["README.md"]))
    record = build_mod.freeze(data, today=dt.date(2026, 11, 22))
    assert record["git_commit"] == "abc" and set(record["files"]) == {
        "summary.json",
        "manifest.tsv",
    }
    assert record["data_manifest_sha256"] == sha256_file(data / "manifest.yaml")
    with pytest.raises(build_mod.FreezeError, match="already frozen"):
        build_mod.freeze(data)


def test_literature_summary() -> None:
    refs = [
        {
            "literature": [
                {"pmid": "1", "open_access": "pmc"},
                {"pmid": "2", "open_access": "no_pmc"},
            ]
        },
        {
            "literature": [
                {"pmid": "1", "open_access": "pmc"},
                {"pmid": "3", "open_access": "unknown"},
            ]
        },
        {"literature": []},
    ]
    s = build_mod.literature_summary(refs)
    assert s["unique_pmids"] == 3 and s["pmid_variant_pairs"] == 4 and s["variants_with_pmids"] == 2
    assert s["in_pmc_share_known"] == 0.5 and s["in_pmc_share_all"] == round(1 / 3, 3)
    assert s["cc_license_share_all"] == 0.0


def test_batch_row_drops_splice_placeholder() -> None:
    r = build_mod.batch_row(row(protein_change="X1067_splice", variant_class="Splice_Site"))
    assert r["protein_change"] == "" and r["id"] == "TCGA_S1_chr12_25245350_C_T"
    assert build_mod.batch_row(row())["protein_change"] == "G12D"


def test_git_state_splits_code_from_other_files(tmp_path: Path) -> None:
    import subprocess

    def git(*args: str) -> None:
        subprocess.run(["git", *args], cwd=tmp_path, check=True, capture_output=True)

    git("init", "-q")
    git("config", "user.email", "t@example.org")
    git("config", "user.name", "t")
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "a.py").write_text("x = 1\n")
    (tmp_path / "README.md").write_text("r\n")
    git("add", ".")
    git("commit", "-q", "-m", "init")
    (tmp_path / "README.md").write_text("r2\n")
    (tmp_path / "new.txt").write_text("untracked\n")
    commit, code, other = build_mod.git_state(tmp_path)
    assert len(commit) == 40 and code == [] and other == ["README.md"]
    (tmp_path / "src" / "a.py").write_text("x = 2\n")
    assert build_mod.git_state(tmp_path)[1] == ["src/a.py"]
