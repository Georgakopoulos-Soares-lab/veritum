"""Line texts, written by code from tool outputs (templates in one module, tested).

Wording rules (decided 2026-11-22): a line says what kind of evidence it is.
Predicted lines start with "Predicted" and name the model, its version, the score and the
tissue where there is one, and say "not calibrated for oncogenicity" where that is true;
measured lines start with "Measured". Texts never put a driver/passenger label on a variant
(`evidence_rules.banned_labels`) and never call missing data benign. Every text is cut to the
schema's 600 characters.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Any

MAX_CHARS = 600
ROLE_NAMES = {"tumour_suppressor": "tumor suppressor", "oncogene": "oncogene", "other": "other"}


def fit(text: str) -> str:
    """One line of at most MAX_CHARS characters."""
    text = " ".join(text.split())
    return text if len(text) <= MAX_CHARS else text[: MAX_CHARS - 1].rstrip() + "…"


def _num(value: Any, digits: int = 3) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, int | float):
        return f"{value:.{digits}g}"
    return str(value)


def _names(values: Iterable[Any] | None, limit: int = 4) -> str:
    items = [str(v) for v in values or [] if v]
    more = len(items) - limit
    return ", ".join(items[:limit]) + (f" and {more} more" if more > 0 else "")


def _role(value: Any) -> str:
    return ROLE_NAMES.get(str(value), str(value).replace("_", " "))


# --------------------------------------------------------------------------- known


def hotspot(o: Mapping[str, Any]) -> str:
    alt = o.get("protein_change") or ""
    count = o.get("query_alt_count")
    text = (
        f"Cancer Hotspots v2: {o.get('gene')} {o.get('residue')} is a {o.get('hotspot_type')} "
        f"hotspot (q = {_num(o.get('qvalue'), 2)}; {o.get('residue_mutation_count')} mutations at "
        f"the residue in {o.get('cohort_samples', 'n/a')} samples"
    )
    if count is not None and alt:
        text += f", {count} of them {alt}"
    text += ")"
    if o.get("reference_matches") is False:
        text += "; the queried reference amino acid differs from the hotspot residue"
    return fit(text + ".")


def clinvar_assertion(kind: str, record: Mapping[str, Any], snapshot: Mapping[str, Any]) -> str:
    """kind: oncogenicity, somatic clinical impact or germline."""
    a = record.get(_FIELD[kind]) or {}
    conditions = _names(a.get("conditions"))
    text = (
        f"ClinVar {kind}: {a.get('classification')} ({a.get('stars', 0)}★, "
        f"{a.get('review_status')})"
        + (f", conditions: {conditions}" if conditions else "")
        + f"; VCV{int(record['variation_id']):09d}, snapshot {snapshot.get('release')}"
    )
    if record.get("last_evaluated"):
        text += f", last evaluated {record['last_evaluated']}"
    if kind == "germline":
        text += "; germline evidence, not somatic oncogenicity evidence"
    return fit(text + ".")


_FIELD = {
    "oncogenicity": "oncogenicity",
    "somatic clinical impact": "somatic_clinical_impact",
    "germline": "germline",
}


def civic_match(item: Mapping[str, Any]) -> str:
    """How a CIViC item was matched: the exact variant, or the CIViC variant it is
    written for and its level ("CIViC item for BRAF V600 (codon level), not this exact
    change")."""
    level = item.get("match_level") or "exact"
    if level == "exact":
        return "CIViC item for this exact variant"
    return f"CIViC item for {item.get('matched_variant')} ({level} level), not this exact change"


def civic_item(item: Mapping[str, Any], snapshot: Mapping[str, Any]) -> str:
    therapies = _names(item.get("therapies"))
    text = (
        f"CIViC EID{item.get('evidence_id')} ({item.get('molecular_profile')}; "
        f"{civic_match(item)}): level "
        f"{item.get('evidence_level')} {item.get('evidence_type')}, "
        f"{item.get('evidence_direction')} {item.get('significance')} in {item.get('disease')}"
        + (f", therapies: {therapies}" if therapies else "")
        + f"; origin {item.get('variant_origin')}, rating {item.get('rating')}; "
        f"{item.get('citation')}"
        + (
            f" (PMID {item['citation_id']})"
            if item.get("source_type") == "PubMed" and item.get("citation_id")
            else ""
        )
        + f"; release {snapshot.get('release')}"
    )
    return fit(text + ".")


def intogen(o: Mapping[str, Any], cancer_type: str) -> str:
    here = o.get("driver_in_cancer_type")
    where = (
        f"listed in {cancer_type}"
        if here is True
        else f"not listed in {cancer_type}"
        if here is False
        else f"{cancer_type} has no IntOGen cohort"
    )
    return fit(
        f"IntOGen 2024 lists {o.get('gene')} as a driver gene (role {o.get('role')}) in "
        f"{o.get('n_cohorts')} cohort(s) of {len(o.get('driver_cancer_types') or [])} cancer "
        f"type(s) ({_names(o.get('driver_cancer_types'), 6)}); {where}. A gene-level record, "
        "not an assessment of this variant."
    )


# --------------------------------------------------------------------------- predicted


def calibration_phrase(cal: Mapping[str, Any] | None, why_not: str | None = None) -> str:
    """The calibration part of a prediction line."""
    if cal is None or cal.get("status") != "found":
        reason = why_not or (cal or {}).get("reason") or "no calibration for this score"
        return f"not calibrated for oncogenicity ({reason})"
    return (
        f"calibrated for oncogenicity ({cal.get('model')} calibration, gene role "
        f"{_role(cal.get('role'))}, stratum {_role(cal.get('stratum'))}): likelihood ratio "
        f"{_num(cal.get('likelihood_ratio'))} (95% lower bound "
        f"{_num(cal.get('likelihood_ratio_lower'))}), strength {cal.get('strength')}"
    )


def alphamissense(o: Mapping[str, Any], model_version: str | None, calibration: str) -> str:
    return fit(
        f"Predicted by AlphaMissense ({model_version}): pathogenicity {_num(o.get('score'))} "
        f"(class {o.get('class')}) for {o.get('protein_variant')} on {o.get('transcript_id')}; "
        f"{calibration}."
    )


def avi(o: Mapping[str, Any], model_version: str | None, calibration: str) -> str:
    quantile = o.get("avi_quantile")
    top = f", top {100 * quantile:.3g}% of genome-wide SNVs" if quantile is not None else ""
    return fit(
        f"Predicted by AlphaGenome Variant Impact (AVI; {model_version}): Phred "
        f"{_num(o.get('avi_phred'))}, percentile {_num(o.get('avi_percentile'), 4)}{top}"
        + (f", top modality {o['top_modality']}" if o.get("top_modality") else "")
        + f"; {calibration}."
    )


def alphagenome(item: Mapping[str, Any], model_version: str | None, tissue_name: str | None) -> str:
    tissue = f" in {tissue_name} ({item['tissue']})" if item.get("tissue") else ""
    return fit(
        f"Predicted by AlphaGenome ({model_version}){tissue}: {item.get('description')} "
        "Not calibrated for oncogenicity."
    )


# --------------------------------------------------------------------------- measured


def mavedb(description: str, outputs: Mapping[str, Any]) -> str:
    text = f"Measured in a functional assay (MaveDB): {description}"
    if outputs.get("mavedb_release_mismatch"):
        text += (
            f" Served by MaveDB release {outputs.get('mavedb_release_served')}, not the pinned "
            f"{outputs.get('mavedb_release_pinned')}."
        )
    return fit(text + " Not calibrated for oncogenicity.")


def rna_expression(e: Mapping[str, Any], donor: str) -> str:
    fpkm = (
        f", FPKM-UQ {_num(e.get('fpkm_uq'))} (decile {e.get('fpkm_decile')})"
        if e.get("fpkm_uq") is not None
        else ""
    )
    return fit(
        f"Measured in {donor} (PCAWG RNA-seq): expression of {e.get('gene_name')} z = "
        f"{e.get('zscore'):+.2f} ({str(e.get('pair_type')).replace('_', ' ')}){fpkm}, copy number "
        f"{_num(e.get('copy_number'))}; the variant is {abs(int(e.get('tss_distance', 0))):,} bp "
        "from its TSS."
    )


def rna_ase(a: Mapping[str, Any], donor: str) -> str:
    return fit(
        f"Measured in {donor} (PCAWG RNA-seq): allele-specific expression of "
        f"{a.get('gene_name')} at this {str(a.get('variant_classification')).replace('_', ' ')}: "
        f"phased allele share {_num(a.get('ase_phased'))} ({a.get('ht1_count')} vs "
        f"{a.get('ht2_count')} reads), copy-number ratio {_num(a.get('mean_cn_ratio'))}, "
        f"copy-number-corrected adjusted p {_num(a.get('padj_cc'), 2)}."
    )


def rna_splicing(s: Mapping[str, Any], donor: str) -> str:
    outcome = "a splicing outlier" if s.get("outcome") == "outlier" else "not a splicing outlier"
    return fit(
        f"Measured in {donor} (PCAWG RNA-seq): splicing of {s.get('gene_name')} (variant "
        f"{s.get('boundary_distance')} bp from an exon boundary): PSI deviation "
        f"{_num(s.get('psi_deviation'))} vs the {s.get('histology')} 95th percentile "
        f"{_num(s.get('p95_histology'))} over {s.get('n_histology_values')} tumors: {outcome}."
    )


# --------------------------------------------------------------------------- other sections


def gnomad(o: Mapping[str, Any]) -> str:
    thresholds = o.get("sop_af_grpmax_thresholds") or {}
    given = "; ".join(f"{k} {v}" for k, v in sorted(thresholds.items()))
    return fit(
        f"Population frequency, gnomAD v{o.get('release')} exomes: AF_grpmax "
        f"{_num(o.get('af_grpmax'))} ({o.get('grpmax')}), AF {_num(o.get('af'))} "
        f"(AC {o.get('ac')} / AN {o.get('an')}), FILTER {o.get('filter')}"
        + (f". Reference AF_grpmax thresholds in the tool output: {given}" if given else "")
        + " (stated as data, not a verdict)."
    )


def tumor_context(o: Mapping[str, Any]) -> str:
    f = o.get("features") or {}
    msi = o.get("msi") or {}
    pole = f.get("pole_exo_mutation")
    return fit(
        f"Tumor context of {o.get('sample_id')} ({str(o.get('cohort')).upper()}, "
        f"{o.get('cancer_type')}): {o.get('n_calls'):,} calls; TMB {_num(o.get('tmb_per_mb'))}/Mb "
        f"({o.get('tmb_definition')}); MSI {msi.get('status')} ({msi.get('source')}); APOBEC "
        f"TCW fraction {_num(f.get('apobec_tcw_fraction'), 2)}, C>T at CpG "
        f"{_num(f.get('ct_at_cpg_fraction'), 2)}, homopolymer indel fraction "
        f"{_num(f.get('indel_hp_fraction'), 2)}; POLE exonuclease-domain mutation: "
        f"{pole or 'none listed'}."
    )


def selection(o: Mapping[str, Any]) -> str:
    return fit(
        f"Selection in {o.get('sample_id')}: level {o.get('level')} ({o.get('reason')}); a "
        "comparison with the sample's mutational background, kept separate from impact."
    )


def literature(item: Mapping[str, Any], field: str, via: str | None = None) -> str:
    """A verified sentence; it says how it names the variant: the full change (`exact`),
    or only a shortened form naming its position (`same_position`, e.g. D53fs for D53Tfs*11).
    `via` labels how the paper was found when LitVar2 did not list it ("PubMed text match (no
    LitVar2 entry)")."""
    kind = item.get("type") or "article"
    hits = list(item.get("terms") or [])
    terms = ", ".join(f"'{t}'" for t in hits if not (t.startswith("p.") and t[2:] in hits))
    how = (
        f"mentions the same position ({terms}), not the full change"
        if item.get("term_match") == "same_position"
        else f"mentions the exact change ({terms})"
        if terms
        else "mentions the variant"
    )
    head = f"Literature, {via}" if via else "Literature"
    return fit(
        f"{head}: {item.get('id')} ({kind}, {item.get('date')}): a verified sentence from the "
        f"{field} {how} (quoted; the collector does not judge papers)."
    )


# --------------------------------------------------------------------------- therapy

FDA_LEVEL_WORDS = {
    "exact": "the label names this exact change",
    "codon": "the label names this residue",
    "exon": "the label names this exon class",
    "class": "the label names this variant class",
    "gene": "the label names the gene at gene level; it does not list which variants qualify",
}


def therapy_names(therapies: Iterable[str] | None) -> str:
    return ", ".join(therapies or []) or "none named"


def civic_therapy(
    item: Mapping[str, Any],
    snapshot: Mapping[str, Any],
    therapies: Iterable[str],
    note: str | None = None,
) -> str:
    """A CIViC Predictive item as a therapy line ("therapies:" lists the normalized names)."""
    text = (
        f"CIViC EID{item.get('evidence_id')} ({item.get('molecular_profile')}; "
        f"{civic_match(item)}): level "
        f"{item.get('evidence_level')} Predictive, {item.get('evidence_direction')} "
        f"{item.get('significance')} in {item.get('disease')}; therapies: "
        f"{therapy_names(therapies)}"
        + (
            f" ({str(item['therapy_interaction_type']).lower()})"
            if item.get("therapy_interaction_type")
            else ""
        )
        + (f"; {note}" if note else "")
        + f"; origin {item.get('variant_origin')}, rating {item.get('rating')}"
        + (
            f"; PMID {item['citation_id']}"
            if item.get("source_type") == "PubMed" and item.get("citation_id")
            else f"; {item.get('citation')}"
        )
        + f"; release {snapshot.get('release')}"
    )
    return fit(text + ".")


def fda_label(match: Mapping[str, Any], released_after_cutoff: bool = False) -> str:
    """An FDA label indication (or limitation) as a therapy line."""
    name = match.get("brand_name") or match.get("generic_name")
    head = (
        f"FDA label (openFDA): {name} ({match.get('generic_name')}), set ID {match.get('set_id')} "
        f"v{match.get('version')}, effective {match.get('effective_date')}"
    )
    biomarker = match.get("biomarker")
    if match.get("direction") == "sensitivity":
        what = f"indicated for '{biomarker}'; {FDA_LEVEL_WORDS[str(match.get('match_level'))]}"
    elif match.get("mention_kind") in ("wildtype", "absence"):
        what = (
            f"not indicated: the indication requires '{biomarker}' (no mutation in the gene) and "
            "this variant changes the protein"
        )
    else:
        what = f"not indicated (Limitations of Use) for '{biomarker}'"
    text = f"{head}: {what}; therapies: {therapy_names(match.get('therapies'))}"
    if released_after_cutoff:
        text += "; label served after the as_of date (openFDA keeps current labels only)"
    sentence = " ".join(str(match.get("sentence") or "").split())
    return fit(f'{text}. Label text: "{sentence}"')
