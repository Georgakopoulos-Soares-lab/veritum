"""Benchmark code: variant keys, FDA matcher, CIViC-Fact, contamination probe."""

from __future__ import annotations

from veritum.benchmarks import civicfact, contamination
from veritum.benchmarks.fda import (
    VariantInfo,
    assess_sentence,
    match_labels,
    match_sentence,
    one_label_per_drug,
    sentences,
)
from veritum.benchmarks.sources import Label
from veritum.benchmarks.variants import (
    Key,
    chrom_name,
    hgvs_pro_three,
    maf_key,
    residue,
    short_protein,
    vcf_to_maf,
)

ALIASES = {"RAS": ["KRAS", "NRAS"], "HER2": ["ERBB2"], "BRCA": ["BRCA1", "BRCA2"]}


# ------------------------------------------------------------------------------- variants


def test_vcf_to_maf_snv_deletion_insertion() -> None:
    assert vcf_to_maf("12", 25245350, "C", "T") == Key("chr12", 25245350, "C", "T")
    assert vcf_to_maf("chr7", 100, "ACGT", "A") == Key("chr7", 101, "CGT", "-")
    assert vcf_to_maf("7", 100, "A", "AGG") == Key("chr7", 100, "-", "GG")
    assert vcf_to_maf("MT", 5, "AC", "AT") == Key("chrM", 6, "C", "T")


def test_maf_key_and_names() -> None:
    assert maf_key("chr1", "10", "A", "") == Key("chr1", 10, "A", "-")
    assert chrom_name("X") == "chrX"
    assert Key("chr1", 10, "A", "-").text() == "chr1:10:A:-"


def test_protein_spelling() -> None:
    assert short_protein("p.G12D") == "G12D"
    assert short_protein(None) == ""
    assert short_protein("nan") == ""
    assert hgvs_pro_three("G12D") == "p.Gly12Asp"
    assert hgvs_pro_three("Q245*") == "p.Gln245Ter"
    assert hgvs_pro_three("E746_A750del") is None
    assert residue("E746_A750del") == ("E", 746)
    assert residue("") is None


# ------------------------------------------------------------------------------ FDA matcher


def v(gene: str, pc: str, cls: str = "Missense_Mutation", exon: int | None = None) -> VariantInfo:
    return VariantInfo(gene, pc, cls, exon)


def test_exact_codon_and_exon_levels() -> None:
    s = "unresectable or metastatic melanoma with BRAF V600E or V600K mutation"
    assert match_sentence(s, v("BRAF", "V600E"), ALIASES) == "exact"
    assert (
        match_sentence("melanoma with a BRAF V600 mutation", v("BRAF", "V600K"), ALIASES) == "codon"
    )
    s19 = "NSCLC whose tumors have EGFR exon 19 deletions or exon 21 L858R mutations"
    assert match_sentence(s19, v("EGFR", "E746_A750del", "In_Frame_Del", 19), ALIASES) == "exon"
    assert match_sentence(s19, v("EGFR", "L858R", exon=21), ALIASES) == "exact"
    assert match_sentence(s19, v("EGFR", "G719S", exon=18), ALIASES) is None


def test_wild_type_and_alias() -> None:
    s = "K-Ras wild-type, EGFR-expressing metastatic colorectal cancer; RAS wild-type mCRC"
    assert match_sentence(s, v("KRAS", "G12D"), ALIASES) == "wild_type"
    assert match_sentence(s, v("NRAS", "Q61K"), ALIASES) == "wild_type"


def test_gene_level_needs_no_other_specific_change() -> None:
    assert (
        match_sentence(
            "HR+, HER2-negative, PIK3CA-mutated advanced breast cancer",
            v("PIK3CA", "E545K"),
            ALIASES,
        )
        == "gene"
    )
    # the sentence names a specific change of the gene, not this one
    assert match_sentence("NSCLC with KRAS G12C-mutated tumors", v("KRAS", "G12D"), ALIASES) is None
    # fusions and expression are not mutations
    assert match_sentence("NSCLC with RET gene fusions", v("RET", "M918T"), ALIASES) is None
    # a noncoding variant never matches at gene level
    assert match_sentence("PIK3CA-mutated breast cancer", v("PIK3CA", "", "3'UTR"), ALIASES) is None


def label(
    ind: str,
    lim: str = "",
    name: str = "drugx",
    app: str = "NDA000001",
    eff: str = "20250101",
    set_id: str = "s1",
) -> Label:
    return Label(set_id, "3", eff, name, name.upper(), app, ind, lim)


def test_match_labels_directions_and_best_level() -> None:
    labs = [
        label("melanoma with BRAF V600E mutation. Treatment of BRAF-mutated tumors."),
        label("colorectal cancer that is RAS wild-type.", name="panitumumab", set_id="s2"),
        label(
            "NSCLC.",
            lim="not indicated for patients with KRAS G12D mutation",
            name="drugy",
            set_id="s3",
        ),
    ]
    braf = match_labels(labs, v("BRAF", "V600E"), ALIASES)
    assert [(m.level, m.direction) for m in braf] == [("exact", "sensitivity")]
    kras = match_labels(labs, v("KRAS", "G12D"), ALIASES)
    assert {(m.drug, m.direction, m.level) for m in kras} == {
        ("panitumumab", "not_indicated", "wild_type"),
        ("drugy", "not_indicated", "exact"),
    }
    assert kras[0].record_id.startswith("FDA:")


CETUXIMAB_LIMIT = (
    "( 1.2 , 5.7 , 12.1 , 14.2 ) Limitations of Use: ERBITUX is not indicated for treatment of "
    "Ras-mutant colorectal cancer or when the results of the Ras mutation tests are unknown."
)
VECTIBIX_UNKNOWN = (
    "Vectibix is not indicated for the treatment of patients with mCRC for whom RAS mutation "
    "status is unknown ( 1 , 2.1 , 5.2 , 12.1 , 14.3 )."
)
VECTIBIX_UNLESS = (
    "( 1 ) *Limitations of Use: Vectibix is not indicated for the treatment of patients with "
    "RAS -mutant mCRC unless used in combination with sotorasib in KRAS G12C-mutated mCRC."
)
REGORAFENIB = (
    "Metastatic colorectal cancer (CRC) who have been previously treated with fluoropyrimidine-, "
    "oxaliplatin- and irinotecan-based chemotherapy, an anti-VEGF therapy, and, if RAS "
    "wild-type, an anti-EGFR therapy."
)
LIFILEUCEL = (
    "indicated for the treatment of adult patients with unresectable or metastatic melanoma "
    "previously treated with a PD-1 blocking antibody, and if BRAF V600 mutation positive, a "
    "BRAF inhibitor with or without a MEK inhibitor."
)


def test_negated_sentences_are_not_indicated_or_dropped() -> None:
    kras = v("KRAS", "G12D")
    assert assess_sentence(CETUXIMAB_LIMIT, kras, ALIASES, "indications") == (
        "gene",
        "not_indicated",
    )
    # only about unknown status: no line
    assert assess_sentence(VECTIBIX_UNKNOWN, kras, ALIASES, "indications") is None
    # an exception after "unless" is a positive clause
    assert assess_sentence(VECTIBIX_UNLESS, kras, ALIASES, "indications") == (
        "gene",
        "not_indicated",
    )
    assert assess_sentence(VECTIBIX_UNLESS, v("KRAS", "G12C"), ALIASES, "indications") == (
        "exact",
        "sensitivity",
    )
    # a negated wild-type says nothing about one mutation
    braf_wt = (
        "TAFINLAR is not indicated for treatment of patients with wild-type BRAF solid tumors."
    )
    assert assess_sentence(braf_wt, v("BRAF", "V600E"), ALIASES, "indications") is None
    assert assess_sentence(braf_wt, v("BRAF", "G469A"), ALIASES, "indications") is None
    # no information is not a direction
    no_data = "There are no data available regarding women with inherited mutations (BRCA1, BRCA2)."
    assert assess_sentence(no_data, v("BRCA2", "R3052W"), ALIASES, "indications") is None
    erlotinib = (
        "Safety and efficacy of erlotinib tablets have not been established in patients with "
        "NSCLC whose tumors have other EGFR mutations."
    )
    assert assess_sentence(erlotinib, v("EGFR", "G719S"), ALIASES, "limitations") is None


def test_match_labels_negation_end_to_end() -> None:
    labs = [label(CETUXIMAB_LIMIT, name="cetuximab"), label(VECTIBIX_UNKNOWN, name="panitumumab")]
    found = match_labels(labs, v("KRAS", "G12D"), ALIASES)
    assert [(m.drug, m.level, m.direction) for m in found] == [
        ("cetuximab", "gene", "not_indicated")
    ]


def test_prior_therapy_clause_is_not_the_drugs_requirement() -> None:
    assert assess_sentence(REGORAFENIB, v("KRAS", "G12D"), ALIASES, "indications") is None
    assert assess_sentence(LIFILEUCEL, v("BRAF", "V600E"), ALIASES, "indications") is None
    # a wild-type requirement in the drug's own indication still counts
    tucatinib = (
        "in combination with trastuzumab for the treatment of adult patients with RAS wild-type "
        "HER2-positive unresectable or metastatic colorectal cancer that has progressed following "
        "treatment with fluoropyrimidine-, oxaliplatin-, and irinotecan-based chemotherapy."
    )
    assert assess_sentence(tucatinib, v("NRAS", "Q61K"), ALIASES, "indications") == (
        "wild_type",
        "not_indicated",
    )
    # ... for RAS only: HER2-positive is a receptor status, and the wild-type is RAS's
    assert assess_sentence(tucatinib, v("ERBB2", "S310F"), ALIASES, "indications") is None
    vectibix = (
        "Adult patients with wild-type RAS (defined as wild-type in both KRAS and NRAS as "
        "determined by an FDA-approved test) Metastatic Colorectal Cancer"
    )
    assert assess_sentence(vectibix, v("KRAS", "G12D"), ALIASES, "indications") == (
        "wild_type",
        "not_indicated",
    )


def test_receptor_status_absence_and_gene_clause() -> None:
    breast = (
        "for adults with hormone receptor (HR)-positive, human epidermal growth factor receptor "
        "2 (HER2)-negative, PIK3CA-mutated, advanced or metastatic breast cancer"
    )
    assert assess_sentence(breast, v("PIK3CA", "H1047R"), ALIASES, "indications") == (
        "gene",
        "sensitivity",
    )
    assert assess_sentence(breast, v("ERBB2", "S310F"), ALIASES, "indications") is None
    kit = "Patients with Kit (CD117) positive unresectable and/or metastatic malignant GIST."
    assert assess_sentence(kit, v("KIT", "W557R"), {"KIT": ["KIT"]}, "indications") is None
    durva = (
        "adult patients with resectable non-small cell lung cancer (NSCLC) and no known epidermal "
        "growth factor receptor (EGFR) mutations or anaplastic lymphoma kinase (ALK) rearrangement"
    )
    assert assess_sentence(durva, v("EGFR", "L858R"), ALIASES, "indications") == (
        "wild_type",
        "not_indicated",
    )
    treme = (
        "metastatic NSCLC with no sensitizing epidermal growth factor receptor (EGFR) mutation or "
        "anaplastic lymphoma kinase (ALK) genomic tumor aberrations."
    )
    assert assess_sentence(treme, v("EGFR", "L858R"), ALIASES, "indications") is None


def test_change_and_mutation_word_belong_to_the_gene() -> None:
    lumakras = (
        "LUMAKRAS is an inhibitor of the RAS GTPase family indicated for: KRAS G12C-mutated "
        "Locally Advanced or Metastatic Non-Small Cell Lung Cancer (NSCLC)"
    )
    assert assess_sentence(lumakras, v("KRAS", "G12C"), ALIASES, "indications") == (
        "exact",
        "sensitivity",
    )
    assert assess_sentence(lumakras, v("NRAS", "G12C"), ALIASES, "indications") is None
    # V600K after "BRAF V600E or": the nearest gene symbol is still BRAF
    s = "melanoma with a BRAF V600E or V600K mutation"
    assert assess_sentence(s, v("BRAF", "V600K"), ALIASES, "indications") == (
        "exact",
        "sensitivity",
    )
    lynparza = (
        "Adjuvant Treatment of Germline BRCA -mutated HER2-negative High Risk Early Breast Cancer"
    )
    assert assess_sentence(lynparza, v("ERBB2", "V842I"), ALIASES, "indications") is None
    assert assess_sentence(lynparza, v("BRCA2", "R3052W"), ALIASES, "indications") == (
        "gene",
        "sensitivity",
    )
    revtorpyk = (
        "for adult patients with HR-positive, HER2-negative locally advanced or metastatic breast "
        "cancer without a PIK3CA mutation detected following progression"
    )
    assert assess_sentence(revtorpyk, v("PIK3CA", "E542K"), ALIASES, "indications") == (
        "wild_type",
        "not_indicated",
    )


def test_sentences_split_at_section_headings() -> None:
    text = (
        "( 1.2 , 2.1 ) Limitation of Use: ZELBORAF is not indicated for wild-type BRAF melanoma "
        "( 2.1 , 5.2 ) 1.1 Unresectable Melanoma ZELBORAF is indicated for BRAF V600E melanoma"
    )
    assert len(sentences(text)) == 2


def test_one_label_per_drug_prefers_nda_then_newest() -> None:
    a = label("x", app="ANDA1", eff="20260101", set_id="generic")
    b = label("x", app="NDA2", eff="20240101", set_id="brand-old")
    c = label("x", app="NDA2", eff="20250101", set_id="brand-new")
    assert [lab.set_id for lab in one_label_per_drug([a, b, c])] == ["brand-new"]


def test_sentences_split_on_bullets_and_periods() -> None:
    assert sentences("A. B; C • D") == ["A.", "B;", "C", "D"]


# ------------------------------------------------------------------------------- CIViC-Fact


def test_civicfact_slim_and_counts() -> None:
    pairs = [
        {
            "id": 1,
            "civic.id": "10",
            "partition": "test",
            "gold_label_name": "SUPPORTS",
            "document.license": "CC BY",
            "claim.generated": False,
            "document.pmid": "1",
        },
        {
            "id": 2,
            "civic.id": "10",
            "partition": "test",
            "gold_label_name": "NEI",
            "document.license": None,
            "claim.generated": True,
            "document.pmid": "1",
        },
        {
            "id": 3,
            "civic.id": "11",
            "partition": "train",
            "gold_label_name": "REVISIONS",
            "document.license": "CC0",
            "claim.generated": True,
            "document.pmid": "2",
        },
    ]
    rows = civicfact.slim(pairs)
    assert [r["verifier_subset"] for r in rows] == [True, False, False]
    c = civicfact.counts(rows)
    assert c["pairs"] == 3 and c["civic_claims"] == 2 and c["documents"] == 2
    assert c["by_license"] == {"CC BY": 1, "none": 1, "CC0": 1}
    assert c["verifier_subset_by_label"] == {"SUPPORTS": 1}
    assert civicfact.license_group("none") == "none"


# --------------------------------------------------------------------------- contamination


def test_contamination_prompts_never_carry_the_label() -> None:
    civic_item = {
        "source": "CIViC",
        "item_id": "CIViC:EID1",
        "molecular_profile": "KRAS G12D",
        "disease": "Colorectal Cancer",
        "evidence_type": "Predictive",
        "therapies": "Cetuximab",
        "significance": "Resistance",
        "direction": "Supports",
    }
    text = contamination.prompt(civic_item)
    assert "KRAS G12D" in text and "Cetuximab" in text
    assert "Supports" not in text and "significance: sensitivity/response | resistance" in text
    clinvar_item = {
        "source": "ClinVar",
        "item_id": "ClinVar:1",
        "gene": "TP53",
        "chrom": "chr17",
        "vcf_pos": "7675088",
        "vcf_ref": "C",
        "vcf_alt": "T",
    }
    assert "TP53" in contamination.prompt(clinvar_item)
    req = contamination.request("claude-sonnet-5-5", 16000, civic_item)
    assert req["model"] == "claude-sonnet-5-5" and "tools" not in req and "temperature" not in req


def test_contamination_parse_and_estimate() -> None:
    assert (
        contamination.parse(
            "classification: Oncogenic\nrecorded_classification_known: yes", "ClinVar"
        )
        == "oncogenic"
    )
    assert (
        contamination.parse("significance: resistance\nrecorded_evidence_known: no", "CIViC")
        == "resistance"
    )
    assert contamination.parse("no idea", "CIViC") == "unparsed"
    reqs = [{"messages": [{"content": "x" * 350}]}] * 2
    est = contamination.estimate(reqs, lambda i, o: (i * 2 + o * 10) / 1e6, 3.5, 800, 2500)
    assert est.requests == 2 and est.input_tokens == 220
    assert est.usd == round(2 * (110 * 2 + 8000) / 1e6, 4)
    assert est.usd_upper > est.usd
