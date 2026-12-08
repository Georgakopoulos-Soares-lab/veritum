"""Collector rules: line templates, conflict rules (configs/conflicts.yaml), cancer-type match
and the germline condition rule."""

from __future__ import annotations

import datetime as dt
from typing import Any

import pytest

from veritum import paths
from veritum.collector import cancer_match, templates
from veritum.collector.conditions import (
    cancer_condition,
    cancer_genes,
    germline_counts,
    has_cancer_condition,
)
from veritum.collector.conflicts import find_conflicts, matches, therapies
from veritum.collector.sections import Draft
from veritum.collector.settings import conflict_config
from veritum.evidence_rules import banned_labels

# --------------------------------------------------------------------------- templates

HOT = {
    "gene": "KRAS",
    "residue": "G12",
    "hotspot_type": "single residue",
    "qvalue": 0.0,
    "residue_mutation_count": 2175,
    "cohort_samples": 24592,
    "query_alt_count": 757,
    "protein_change": "G12D",
    "reference_matches": True,
}
RECORD = {
    "variation_id": "12582",
    "oncogenicity": {
        "classification": "Oncogenic",
        "stars": 1,
        "review_status": "criteria provided, single submitter",
        "conditions": ["Neoplasm"],
    },
    "germline": {
        "classification": "Pathogenic",
        "stars": 2,
        "review_status": "criteria provided, multiple submitters, no conflicts",
        "conditions": ["Lynch syndrome"],
    },
    "last_evaluated": "2025-04-02",
}
SNAP = {"release": "20261101", "date": "2026-11-01"}
CAL = {
    "status": "found",
    "model": "alphamissense",
    "role": "tumour_suppressor",
    "stratum": "tumour_suppressor",
    "likelihood_ratio": 8.123,
    "likelihood_ratio_lower": 2.5,
    "strength": "moderate",
}


def test_hotspot_text() -> None:
    assert templates.hotspot(HOT) == (
        "Cancer Hotspots v2: KRAS G12 is a single residue hotspot (q = 0; 2175 mutations at the "
        "residue in 24592 samples, 757 of them G12D)."
    )
    assert "reference amino acid differs" in templates.hotspot(HOT | {"reference_matches": False})


def test_clinvar_texts() -> None:
    assert templates.clinvar_assertion("oncogenicity", RECORD, SNAP) == (
        "ClinVar oncogenicity: Oncogenic (1★, criteria provided, single submitter), conditions: "
        "Neoplasm; VCV000012582, snapshot 20261101, last evaluated 2025-04-02."
    )
    germ = templates.clinvar_assertion("germline", RECORD, SNAP)
    assert germ.endswith("germline evidence, not somatic oncogenicity evidence.")


def test_civic_text_names_therapies_and_pmid() -> None:
    item = {
        "evidence_id": "2207", "molecular_profile": "KRAS G12D", "evidence_level": "B",
        "evidence_type": "Predictive", "evidence_direction": "Supports",
        "significance": "Resistance", "disease": "Colorectal Cancer", "therapies": ["Cetuximab"],
        "variant_origin": "Somatic", "rating": 4, "citation": "X et al., 2010",
        "citation_id": "20619739", "source_type": "PubMed",
    }  # fmt: skip
    text = templates.civic_item(item, {"release": "nightly-2026-11-07"})
    assert text.startswith(
        "CIViC EID2207 (KRAS G12D; CIViC item for this exact variant): level B Predictive, "
        "Supports Resistance"
    )
    assert "therapies: Cetuximab" in text and "(PMID 20619739)" in text


def test_intogen_text_is_gene_level() -> None:
    o = {"gene": "KRAS", "role": "Act", "n_cohorts": 84, "driver_cancer_types": ["COADREAD"],
         "driver_in_cancer_type": True}  # fmt: skip
    text = templates.intogen(o, "COADREAD")
    assert "lists KRAS as a driver gene" in text and "listed in COADREAD" in text
    assert banned_labels(text) == []  # gene-level wording passes the label rule


def test_prediction_texts_say_predicted_and_calibration() -> None:
    am = {"score": 0.998, "class": "pathogenic", "protein_variant": "G12D", "transcript_id": "T1"}
    text = templates.alphamissense(am, "AM v1", templates.calibration_phrase(CAL))
    assert text.startswith("Predicted by AlphaMissense (AM v1): pathogenicity 0.998")
    assert "gene role tumor suppressor" in text and "strength moderate" in text
    uncal = templates.alphamissense(am, "AM v1", templates.calibration_phrase(None, "no gene"))
    assert "not calibrated for oncogenicity (no gene)" in uncal
    avi = templates.avi(
        {"avi_phred": 31.5, "avi_percentile": 0.9993, "avi_quantile": 0.0007}, "AVI", "x"
    )
    assert avi.startswith("Predicted by AlphaGenome Variant Impact") and "top 0.07%" in avi
    ag = templates.alphagenome(
        {"description": "Splice score 0.9.", "tissue": "UBERON:1"}, "AG", "colon"
    )
    assert ag.startswith("Predicted by AlphaGenome (AG) in colon (UBERON:1)")
    assert ag.endswith("Not calibrated for oncogenicity.")


def test_measured_texts_say_measured() -> None:
    e = {"gene_name": "CCDC50", "zscore": -3.366, "pair_type": "outlier", "fpkm_uq": 2.77,
         "fpkm_decile": 8, "copy_number": 1.0, "tss_distance": -51432}  # fmt: skip
    assert templates.rna_expression(e, "DO1") == (
        "Measured in DO1 (PCAWG RNA-seq): expression of CCDC50 z = -3.37 (outlier), FPKM-UQ 2.77 "
        "(decile 8), copy number 1; the variant is 51,432 bp from its TSS."
    )
    a = {"gene_name": "LAMB3", "variant_classification": "Nonsense_Mutation", "ase_phased": 0.066,
         "ht1_count": 16, "ht2_count": 227, "mean_cn_ratio": 0.5, "padj_cc": 5.3e-48}  # fmt: skip
    assert templates.rna_ase(a, "DO2").startswith(
        "Measured in DO2 (PCAWG RNA-seq): allele-specific"
    )
    s = {"gene_name": "CCDC50", "boundary_distance": 2, "psi_deviation": 2.74,
         "histology": "Panc-AdenoCA", "p95_histology": 7.95, "n_histology_values": 57,
         "outcome": "not_outlier"}  # fmt: skip
    assert templates.rna_splicing(s, "DO1").endswith("over 57 tumors: not a splicing outlier.")
    mismatch = {"mavedb_release_mismatch": True, "mavedb_release_served": "2026.4.0",
                "mavedb_release_pinned": "2026.3.2"}  # fmt: skip
    text = templates.mavedb("MaveDB urn:1 (scan): score 0.1.", mismatch)
    assert (
        text.startswith("Measured in a functional assay (MaveDB)")
        and "not the pinned 2026.3.2" in text
    )


def test_population_and_context_texts() -> None:
    g = {"release": "4.1", "af_grpmax": 0.0004, "grpmax": "sas", "af": 0.00017, "ac": 255,
         "an": 1460106, "filter": "PASS", "sop_af_grpmax_thresholds": {"SBS1": 0.01}}  # fmt: skip
    text = templates.gnomad(g)
    assert text.startswith("Population frequency, gnomAD v4.1 exomes: AF_grpmax 0.0004 (sas)")
    assert "stated as data, not a verdict" in text
    ctx = {"sample_id": "DO1", "cohort": "pcawg", "cancer_type": "Panc-AdenoCA", "n_calls": 4295,
           "tmb_per_mb": 1.1, "tmb_definition": "PCAWG nonsynonymous calls / 30 Mb",
           "msi": {"status": "MSS", "source": "mutation_based"},
           "features": {"apobec_tcw_fraction": 0.108, "ct_at_cpg_fraction": 0.226,
                        "indel_hp_fraction": 0.0, "pole_exo_mutation": None}}  # fmt: skip
    assert templates.tumor_context(ctx).startswith("Tumor context of DO1 (PCAWG, Panc-AdenoCA)")
    sel = templates.selection({"sample_id": "DO1", "level": "moderate", "reason": "observed 1"})
    assert "kept separate from impact" in sel


def test_texts_are_cut_to_the_schema_limit() -> None:
    long = templates.fit("x" * 700)
    assert len(long) == 600 and long.endswith("…")


# --------------------------------------------------------------------------- conflicts


def _d(direction: str, section: str = "known", source: str = "S", **kw: Any) -> Draft:
    group = "known" if section == "known" else section
    return Draft(
        group, source, "R", None, dt.date(2026, 1, 1), direction,  # type: ignore[arg-type]
        kw.pop("match", "any"), kw.pop("text", "t"), **kw,
    )  # fmt: skip


def test_conflict_rules_are_configured() -> None:
    ids = [r["id"] for r in conflict_config()["rules"]]
    assert ids == [
        "oncogenicity_opposed",
        "calibrated_prediction_vs_normal_assay",
        "therapy_opposed",
    ]


def test_oncogenicity_opposed() -> None:
    lines = [("L01", _d("supports_oncogenic", source="Cancer Hotspots v2")),
             ("L02", _d("against_oncogenic", source="ClinVar oncogenicity")),
             ("L03", _d("not_assessed"))]  # fmt: skip
    (conflict,) = find_conflicts(lines)
    assert conflict.kind == "oncogenicity" and conflict.line_ids == ["L01", "L02"]
    assert "oncogenicity_opposed" in conflict.description
    assert find_conflicts(lines[:1] + lines[2:]) == []


def test_calibrated_prediction_vs_normal_assay() -> None:
    pred = _d("supports_oncogenic", section="predicted", strength="moderate")
    weak = _d("supports_oncogenic", section="predicted", strength="supporting")
    normal = _d(
        "not_assessed", section="measured", source="MaveDB", tags={"mavedb_class": "normal"}
    )
    abnormal = _d(
        "not_assessed", section="measured", source="MaveDB", tags={"mavedb_class": "abnormal"}
    )
    (c,) = find_conflicts([("L01", pred), ("L02", normal)])
    assert c.line_ids == ["L01", "L02"]
    assert find_conflicts([("L01", weak), ("L02", normal)]) == []  # below moderate
    assert find_conflicts([("L01", pred), ("L02", abnormal)]) == []


def test_therapy_opposed_needs_the_same_therapy_and_cancer_type() -> None:
    """The rule reads each line's `therapies` field (schema 1.1.0), never the text."""
    sens = _d(
        "sensitivity", section="therapy", match="same", therapies=["Cetuximab", "Panitumumab"]
    )
    res = _d("resistance", section="therapy", match="same", therapies=["cetuximab"])
    other = _d("resistance", section="therapy", match="same", therapies=["Sotorasib"])
    elsewhere = _d("resistance", section="therapy", match="other", therapies=["Cetuximab"])
    (c,) = find_conflicts([("L01", sens), ("L02", res), ("L03", other)])
    assert c.kind == "therapy" and c.line_ids == ["L01", "L02"] and "(cetuximab)" in c.description
    assert find_conflicts([("L01", sens), ("L02", other)]) == []
    assert find_conflicts([("L01", sens), ("L02", elsewhere)]) == []


def test_therapy_names_in_the_text_are_not_read() -> None:
    sens = _d("sensitivity", section="therapy", match="same", text="therapies: Cetuximab.")
    res = _d("resistance", section="therapy", match="same", text="therapies: Cetuximab.")
    assert find_conflicts([("L01", sens), ("L02", res)]) == []  # no `therapies` field


def test_therapies_and_matches() -> None:
    line = _d("sensitivity", section="therapy", therapies=[" Dabrafenib", "TRAMETINIB", ""])
    assert therapies(line) == {"dabrafenib", "trametinib"}
    assert therapies(_d("sensitivity", section="therapy")) == set()
    assert matches(_d("supports_oncogenic"), {"direction": "supports_oncogenic"})
    assert not matches(_d("supports_oncogenic"), {"min_strength": "moderate"})


# --------------------------------------------------------------------------- cancer-type match


@pytest.mark.parametrize(
    ("code", "names", "expected"),
    [
        ("COADREAD", ["Colorectal Cancer"], "same"),
        ("COAD", ["Colon Adenocarcinoma"], "same"),
        ("LUAD", ["Lung Non-small Cell Carcinoma"], "same"),
        ("COADREAD", ["Breast Cancer"], "other"),
        ("COADREAD", ["Cancer"], "any"),
        ("COADREAD", ["Neoplasm"], "any"),
        ("COADREAD", [], "not_applicable"),
        ("XYZ", ["Breast Cancer"], "not_applicable"),
        ("PAAD", ["Pancreatic Ductal Carcinoma"], "same"),
    ],
)
def test_cancer_type_match(code: str, names: list[str], expected: str) -> None:
    assert cancer_match.match(code, names) == expected


# --------------------------------------------------------------------------- condition rule


@pytest.mark.parametrize(
    ("condition", "accepted"),
    [
        ("Hereditary cancer-predisposing syndrome", True),
        ("Lynch syndrome", True),
        ("Li-Fraumeni syndrome 1", True),
        ("Familial adenomatous polyposis 1", True),
        ("Fanconi anemia complementation group A", True),
        ("Neurofibromatosis, type 1", True),
        ("Tumor necrosis factor receptor-associated periodic fever syndrome", False),
        ("NF1-related disorder", False),
        ("Aldosterone-producing adenoma with seizures and neurological abnormalities", False),
        ("not provided", False),
        ("not specified", False),
        ("Noonan syndrome", False),
        ("Cardiomyopathy", False),
    ],
)
def test_cancer_condition_strings(condition: str, accepted: bool) -> None:
    assert cancer_condition(condition) is accepted


def test_germline_counts() -> None:
    genes = frozenset({"MLH1"})
    assert germline_counts("MLH1", "Pathogenic", ["Lynch syndrome"], genes)
    assert not germline_counts("MLH1", "Pathogenic", ["not provided"], genes)
    assert not germline_counts("TTN", "Pathogenic", ["Lynch syndrome"], genes)
    assert not germline_counts("MLH1", "Uncertain significance", ["Lynch syndrome"], genes)
    assert has_cancer_condition(["Cardiomyopathy", "Lynch_syndrome"])


def test_cancer_genes_are_the_640_expected() -> None:
    data = paths.REPO_ROOT / "data"
    if not (data / "processed" / "calibration" / "labels_v0.2d42426e90.parquet").is_file():
        pytest.skip("local data not present")
    genes = cancer_genes(data)
    assert len(genes) == 640
    assert {"ERCC4", "IRF8", "MLH1", "MRE11", "MSH2", "MSH6", "RIT1"} <= genes  # outside IntOGen
    assert {"KRAS", "TP53", "PTEN"} <= genes
