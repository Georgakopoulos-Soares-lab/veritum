import asyncio
from typing import Any

import pytest
from knowledge_data import make_knowledge_ctx, synthetic_hotspots
from mcp import Client

from veritum.tools import hotspots, literature
from veritum.tools.alphamissense import alphamissense_score
from veritum.tools.base import NEGATIVE_CLAIM_WORDS, ToolContext, ToolResult
from veritum.tools.civic import civic_lookup
from veritum.tools.clinvar import clinvar_lookup
from veritum.tools.hotspots import hotspot_lookup
from veritum.tools.intogen import intogen_driver, resolve_cancer_type, unmapped_types
from veritum.tools.protein import with_protein_change
from veritum.tools.server import build_server
from veritum.tools.variants import VariantQuery

V1 = VariantQuery(chrom="chr11", pos=101, ref="A", alt="G", gene="GENEA", protein_change="M1V")


@pytest.fixture(scope="module")
def ctx(tmp_path_factory: pytest.TempPathFactory) -> ToolContext:
    return make_knowledge_ctx(tmp_path_factory.mktemp("knowledge"))


@pytest.fixture(autouse=True)
def _hotspots(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(hotspots, "load", lambda ctx: synthetic_hotspots())


def test_alphamissense(ctx: ToolContext) -> None:
    r = alphamissense_score(ctx, V1)
    assert r.status == "found"
    assert (r.outputs["score"], r.outputs["class"], r.outputs["uniprot_id"]) == (
        0.1,
        "benign",
        "P00001",
    )
    assert r.evidence[0].evidence_type == "predicted"
    assert r.evidence[0].model_version and "AlphaMissense" in r.evidence[0].model_version
    assert r.call.model_version == r.evidence[0].model_version
    minus = VariantQuery(chrom="chr12", pos=900, ref="T", alt="G")
    assert alphamissense_score(ctx, minus).outputs["protein_variant"] == "L5R"
    for variant, reason in (
        (VariantQuery(chrom="chr11", pos=110, ref="AG", alt="-"), "single-nucleotide"),
        (VariantQuery(chrom="chr11", pos=500, ref="A", alt="G"), "no AlphaMissense score"),
        (VariantQuery(chrom="chr11", pos=102, ref="C", alt="A"), "reference G"),
        (VariantQuery(chrom="chr11", pos=101, ref="A", alt="C"), "not a missense"),
    ):
        out = alphamissense_score(ctx, variant).outputs
        assert out["status"] == "not_covered" and reason in out["reason"]


def test_with_protein_change(ctx: ToolContext) -> None:
    bare = VariantQuery(chrom="chr11", pos=101, ref="A", alt="G")
    assert with_protein_change(ctx, bare).protein_change == "M1V"
    assert with_protein_change(ctx, V1) is V1
    deletion = VariantQuery(chrom="chr11", pos=110, ref="AG", alt="-")
    assert with_protein_change(ctx, deletion).protein_change is None


def test_clinvar(ctx: ToolContext) -> None:
    r = clinvar_lookup(ctx, V1)
    # normal mode serves the pinned release (amendment 2026-11-20), never the label-only `current`
    assert r.status == "found" and r.outputs["snapshot"]["release"] == "20261101"
    rec = r.outputs["records"][0]
    assert rec["variation_id"] == "1001"
    assert rec["germline"] == {
        "classification": "Pathogenic",
        "review_status": "criteria provided, multiple submitters, no conflicts",
        "stars": 2,
        "conditions": ["Disease A", "not provided"],
    }
    assert rec["last_evaluated"] is None and "variant_summary" in rec["last_evaluated_note"]
    assert r.evidence[0].source_record_id == "1001" and r.evidence[0].evidence_type == "known"

    old = clinvar_lookup(ctx, V1, as_of="2024-06-30")
    assert old.outputs["snapshot"]["release"] == "20240107"
    assert old.outputs["records"][0]["germline"]["classification"] == "Uncertain significance"
    assert old.call.tool_version != r.call.tool_version

    deletion = clinvar_lookup(ctx, VariantQuery(chrom="chr11", pos=111, ref="AG", alt="-"))
    assert deletion.outputs["records"][0]["vcf"] == "chr11:110 CAG>C"
    insertion = clinvar_lookup(ctx, VariantQuery(chrom="chr11", pos=120, ref="-", alt="CC"))
    assert insertion.outputs["records"][0]["germline"]["stars"] == 3
    somatic = clinvar_lookup(ctx, VariantQuery(chrom="chr12", pos=900, ref="T", alt="G"))
    rec = somatic.outputs["records"][0]
    assert rec["germline"] is None and rec["oncogenicity"]["classification"] == "Oncogenic"
    assert rec["somatic_clinical_impact"]["conditions"] == ["Cancer X"]

    other_alt = clinvar_lookup(ctx, VariantQuery(chrom="chr11", pos=101, ref="A", alt="T"))
    assert other_alt.status == "not_found"
    with pytest.raises(ValueError, match="before the earliest"):
        clinvar_lookup(ctx, V1, as_of="2020-01-01")


def test_civic(ctx: ToolContext) -> None:
    r = civic_lookup(ctx, V1)
    assert r.status == "found" and r.outputs["match"] == "coordinates"
    assert r.outputs["civic_variant_ids"] == ["1"]
    items = {i["evidence_id"]: i for i in r.outputs["items"]}
    assert set(items) == {"10", "11"}  # EID12 is not accepted
    assert items["10"]["therapies"] == ["DrugA", "DrugB"] and items["10"]["rating"] == 4
    assert items["10"]["evidence_level"] == "A" and not items["10"]["complex_profile"]
    assert items["11"]["complex_profile"]
    assert [e.source_record_id for e in r.evidence] == ["EID10", "EID11"]

    old = civic_lookup(ctx, V1, as_of="2024-03-01")
    assert old.outputs["snapshot"]["release"] == "01-Jan-2024"
    assert [i["evidence_level"] for i in old.outputs["items"]] == ["B"]

    # No coordinates in CIViC: falls back to gene + protein change.
    g5r = VariantQuery(chrom="chr11", pos=150, ref="G", alt="A", gene="GENEA", protein_change="G5R")
    fallback = civic_lookup(ctx, g5r)
    assert fallback.outputs["match"] == "gene_protein_change"
    assert {i["evidence_id"] for i in fallback.outputs["items"]} == {"11", "13"}

    # GENEB X9Y has coordinates that do not lift; its profile has no evidence.
    x9y = VariantQuery(chrom="chr2", pos=5, ref="A", alt="T", gene="GENEB", protein_change="X9Y")
    assert civic_lookup(ctx, x9y).outputs["reason"].startswith("CIViC has this variant")
    absent = VariantQuery(chrom="chr5", pos=5, ref="A", alt="T", gene="GENEZ", protein_change="A1T")
    assert civic_lookup(ctx, absent).status == "not_found"


def test_hotspots(ctx: ToolContext) -> None:
    r = hotspot_lookup(ctx, "GENEA", "p.Gly12Asp")
    assert r.status == "found" and r.outputs["residue"] == "G12"
    assert r.outputs["alt_alleles"] == {"D": 30, "V": 20} and r.outputs["query_alt_count"] == 30
    assert r.outputs["residue_mutation_count"] == 50 and r.outputs["qvalue"] == 0.0001
    assert r.evidence[0].source_record_id == "GENEA:G12"
    unseen = hotspot_lookup(ctx, "GENEA", "G12C").outputs
    assert unseen["status"] == "found" and unseen["query_alt_count"] == 0
    indel = hotspot_lookup(ctx, "GENEA", "E41_K42del").outputs
    assert indel["hotspot_type"] == "in-frame indel"
    assert indel["indel_hotspots"][0]["variants"] == {"E40_A44del": 12, "E40_A44delinsK": 3}
    assert hotspot_lookup(ctx, "GENEA", "G13D").status == "not_found"
    assert hotspot_lookup(ctx, "GENEA", "E50_K52del").status == "not_found"
    for change in (None, "K30fs", "X125_splice", "G12G"):
        assert hotspot_lookup(ctx, "GENEA", change).status == "not_covered"


def test_intogen(ctx: ToolContext) -> None:
    r = intogen_driver(ctx, "GENEA", "LUAD")
    out = r.outputs
    assert out["status"] == "found" and out["is_driver"] and out["role"] == "activating"
    assert out["role_counts"] == {"activating": 2, "LoF": 1}
    assert out["driver_cancer_types"] == ["BRCA", "COADREAD", "LUAD"]
    assert out["cancer_type"] == {"query": "LUAD", "system": "tcga", "intogen_types": ["LUAD"]}
    assert out["driver_in_cancer_type"] is True
    assert out["cohorts"][0]["methods"] == ["dndscv", "hotmaps"]
    assert intogen_driver(ctx, "GENEB", "Liver-HCC").outputs["driver_in_cancer_type"] is False
    assert intogen_driver(ctx, "GENEA", "IDC").outputs["cancer_type"]["system"] == "oncotree"
    unmapped = intogen_driver(ctx, "GENEA", "Bone-Benign").outputs
    assert (
        unmapped["cancer_type"]["intogen_types"] == [] and unmapped["driver_in_cancer_type"] is None
    )
    assert intogen_driver(ctx, "GENEA", "COADREAD").outputs["cancer_type"]["system"] == "oncotree"
    assert resolve_cancer_type("MEL", {"MEL"}).system == "intogen"
    assert resolve_cancer_type("XYZ", {"MEL"}).intogen_types == []
    assert intogen_driver(ctx, "GENEZ").status == "not_found"
    assert unmapped_types({"pcawg": {"Liver-HCC", "Bone-Benign", "New-Type"}}) == {
        "pcawg": ["Bone-Benign", "New-Type"]
    }


def _absent_results(ctx: ToolContext) -> list[ToolResult]:
    absent = VariantQuery(chrom="chr5", pos=5, ref="A", alt="T", gene="GENEZ", protein_change="A1T")
    indel = VariantQuery(chrom="chr5", pos=5, ref="AT", alt="-", gene="GENEZ")
    return [
        alphamissense_score(ctx, absent),
        alphamissense_score(ctx, indel),
        clinvar_lookup(ctx, absent),
        civic_lookup(ctx, absent),
        hotspot_lookup(ctx, "GENEZ", "A1T"),
        hotspot_lookup(ctx, "GENEZ", None),
        intogen_driver(ctx, "GENEZ", "LUAD"),
    ]


def test_not_found_and_not_covered_are_never_negative_claims(ctx: ToolContext) -> None:
    results = _absent_results(ctx)
    assert {r.status for r in results} == {"not_found", "not_covered"}
    for r in results:
        assert r.evidence == [] and r.outputs["evidence"] == []
        text = str(r.outputs).lower()
        assert not any(word in text for word in NEGATIVE_CLAIM_WORDS), r.call.tool
        # No classification-like field is filled in for an absent record.
        for key in ("class", "score", "is_driver", "role", "records", "items", "qvalue"):
            assert key not in r.outputs, (r.call.tool, key)


def test_mcp_server_lists_and_calls_all_tools(ctx: ToolContext) -> None:
    variant: dict[str, Any] = V1.model_dump()
    calls = {
        "alphamissense_score": {"variant": variant},
        "clinvar_lookup": {"variant": variant, "as_of": "2024-06-30"},
        "civic_lookup": {"variant": variant},
        "hotspot_lookup": {"gene": "GENEA", "protein_change": "G12D"},
        "intogen_driver": {"gene": "GENEA", "cancer_type": "BRCA"},
    }

    async def run() -> tuple[list[str], dict[str, Any], Any]:
        async with Client(build_server(ctx)) as client:
            names = [t.name for t in (await client.list_tools()).tools]
            results = {name: await client.call_tool(name, args) for name, args in calls.items()}
            error = await client.call_tool(
                "clinvar_lookup", {"variant": variant, "as_of": "2020-01-01"}
            )
            return names, results, error

    names, results, error = asyncio.run(run())
    # The AlphaGenome API, MaveDB API, prefilter and AVI tools are tested on their own.
    extra = ["alphagenome_score", "mavedb_lookup", "noncoding_shortlist", "avi_score"]
    extra += list(literature.TOOLS)  # tested in test_literature.py
    extra += ["tumour_context", "selection_background", "selection_level"]
    extra += ["gene_burden"]
    extra += ["score_calibration"]
    extra += ["tool_output_page"]
    extra += ["knowledge_batch"]
    extra += ["gnomad_lookup"]  # tested in test_tools_population.py
    assert sorted(names) == sorted([*calls, *extra])
    for name, result in results.items():
        assert not result.is_error, name
        payload = result.structured_content
        assert payload["tool"] == name and payload["outputs"]["status"] == "found"
        assert payload["evidence"][0]["tool_call_id"] == payload["tool_call_id"]
    assert error.is_error and "before the earliest clinvar snapshot" in str(error.content)


def test_pcawg_protein_changes_and_coverage(ctx: ToolContext) -> None:
    import pandas as pd

    from veritum.tools.protein import coverage, pcawg_protein_changes

    base = {"liftover_status": "ok", "Tumor_Sample_Barcode": "S1", "Hugo_Symbol": "GENEA"}
    pcawg = pd.DataFrame(
        [
            {
                **base,
                "Variant_Classification": "Missense_Mutation",
                "Variant_Type": "SNP",
                "chrom_38": "chr11",
                "start_38": 101,
                "ref_38": "A",
                "alt_38": "G",
            },
            {
                **base,
                "Variant_Classification": "Missense_Mutation",
                "Variant_Type": "SNP",
                "chrom_38": "chr11",
                "start_38": 500,
                "ref_38": "A",
                "alt_38": "G",
            },  # no AM row
            {
                **base,
                "Variant_Classification": "Missense_Mutation",
                "Variant_Type": "SNP",
                "chrom_38": "chr7_KI270803v1_alt",
                "start_38": 5,
                "ref_38": "A",
                "alt_38": "G",
            },
            {
                **base,
                "Variant_Classification": "Frame_Shift_Del",
                "Variant_Type": "DEL",
                "chrom_38": "chr11",
                "start_38": 110,
                "ref_38": "AG",
                "alt_38": "-",
            },
            {
                **base,
                "Variant_Classification": "Intron",
                "Variant_Type": "SNP",
                "chrom_38": "chr11",
                "start_38": 700,
                "ref_38": "A",
                "alt_38": "C",
            },
        ]
    )
    pcawg["start_38"] = pcawg["start_38"].astype("Int64")
    pcawg.to_parquet(ctx.processed("pcawg_mutations.parquet"), index=False)
    hgvsp = pd.DataFrame(
        {
            "Variant_Classification": ["Missense_Mutation", "Silent", "Splice_Site", "Intron"],
            "HGVSp_Short": ["p.V600E", "p.V600=", None, None],
        }
    )
    for table in ("tcga_mutations", "msk_chord_mutations"):
        hgvsp.to_parquet(ctx.processed(f"{table}.parquet"), index=False)

    out = ctx.processed("knowledge/pcawg_protein_changes.parquet")
    found = pcawg_protein_changes(ctx, out)
    assert list(found["protein_change"]) == ["M1V"] and out.is_file()
    rows = {r["table"]: r for r in coverage(ctx, len(found))}
    assert rows["pcawg_mutations"]["coding_calls"] == 4
    assert rows["pcawg_mutations"]["missense_calls"] == 3
    assert rows["pcawg_mutations"]["with_protein_change"] == 1
    assert rows["tcga_mutations"]["coding_calls"] == 3
    assert rows["tcga_mutations"]["with_protein_change"] == 2  # p.V600E and p.V600= (synonymous)
