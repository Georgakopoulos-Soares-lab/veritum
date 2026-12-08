"""Section builders: each calls its tools in a fixed order and turns every answer into evidence
line drafts (code-written, typed, cited) or not-covered entries.

Order: known, germline, predicted, measured, population, tumor_context, literature,
therapy. Directions follow the 2026-11-22 rules: `supports_oncogenic` / `against_oncogenic` only
from a curated source (CIViC, ClinVar somatic/oncogenicity, Cancer Hotspots) or a calibrated
prediction with strength above `none` (AlphaMissense, AVI); everything else is `not_assessed`.
Every prediction is listed as a line whatever its direction.
"""

from __future__ import annotations

import datetime as dt
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from veritum.calibration import consequence
from veritum.calibration import tool as calibration
from veritum.collector import cancer_match, templates
from veritum.collector.conditions import cancer_genes, germline_counts
from veritum.collector.recorder import Recorder
from veritum.collector.settings import collector
from veritum.schemas.evidence import ToolCall
from veritum.schemas.report import (
    CancerTypeMatch,
    Direction,
    MatchLevel,
    NotCoveredReason,
    Quote,
    Section,
    Strength,
)
from veritum.tools import (
    alphagenome,
    alphamissense,
    avi,
    civic,
    clinvar,
    context,
    gencode,
    hotspots,
    intogen,
    mavedb,
    population,
    rna,
    selection,
)
from veritum.tools.base import ToolResult
from veritum.tools.literature import tools as literature
from veritum.tools.variants import VariantQuery

GROUPS = (
    "known",
    "germline",
    "predicted",
    "measured",
    "population",
    "tumor_context",
    "literature",
    "therapy",
)
# Report section of each collector group (one section per group since schema 1.1.0).
SECTION_OF: dict[str, Section] = {
    "known": "known",
    "germline": "germline",
    "predicted": "predicted",
    "measured": "measured",
    "population": "population",
    "tumor_context": "tumor_context",
    "literature": "literature",
    "therapy": "therapy",
}
STRENGTH_ORDER = ("none", "supporting", "moderate", "strong")


@dataclass(frozen=True)
class Inputs:
    variant: VariantQuery
    cancer_type: str
    sample_id: str | None = None
    as_of: dt.date | None = None
    hgvsc: str | None = None  # MAF HGVSc when given (the literature tools' cDNA form)


@dataclass
class Draft:
    """An evidence line before its ID is assigned (tags feed the conflict rules only)."""

    group: str
    source: str
    source_record_id: str
    call: ToolCall | None
    record_date: dt.date
    direction: Direction
    cancer_type_match: CancerTypeMatch
    text: str
    strength: Strength | None = None
    quote: Quote | None = None
    tags: dict[str, str] = field(default_factory=dict)
    cited_id: str | None = None  # a line built elsewhere (therapy) keeps its own citation
    therapies: list[str] | None = None  # therapy lines only (schema 1.1.0)
    match_level: MatchLevel | None = None  # CIViC and FDA lines (schema 1.2.0)

    @property
    def tool_call_id(self) -> str | None:
        return self.call.id if self.call is not None else self.cited_id

    @property
    def section(self) -> Section:
        return SECTION_OF[self.group]

    def sort_key(self) -> tuple[int, str, str, str]:
        return (GROUPS.index(self.group), self.source_record_id, self.source, self.text)


def record_date(call: ToolCall, fallback: str | None = None) -> dt.date:
    """The date of the record or of the source release: the snapshot date when the outputs
    carry one, else the release date logged on the call, else the call date."""
    snap = call.outputs.get("snapshot")
    if isinstance(snap, dict) and snap.get("date"):
        return dt.date.fromisoformat(str(snap["date"]))
    if fallback:
        return dt.date.fromisoformat(fallback[:10])
    if call.data_release_date is not None:
        return call.data_release_date
    return call.started_at.date()


def _variant_inputs(inp: Inputs) -> dict[str, Any]:
    return {"variant": inp.variant.model_dump(), "cancer_type": inp.cancer_type}


# --------------------------------------------------------------------------- known + germline

ONCOGENIC = {"oncogenic", "likely oncogenic"}
BENIGN = {"benign", "likely benign"}


def clinvar_direction(classification: Any) -> Direction:
    value = str(classification or "").strip().lower()
    if value in ONCOGENIC:
        return "supports_oncogenic"
    if value in BENIGN:
        return "against_oncogenic"
    return "not_assessed"


def civic_direction(item: dict[str, Any]) -> Direction:
    """CIViC Oncogenic items: Supports + an oncogenic significance supports oncogenicity;
    Does Not Support against it. Other item types are not oncogenicity evidence."""
    if item.get("evidence_type") != "Oncogenic":
        return "not_assessed"
    oncogenic = "oncogen" in str(item.get("significance") or "").lower()
    if item.get("evidence_direction") == "Supports" and oncogenic:
        return "supports_oncogenic"
    if item.get("evidence_direction") == "Does Not Support" and oncogenic:
        return "against_oncogenic"
    return "not_assessed"


def is_germline_civic(item: dict[str, Any]) -> bool:
    return (
        item.get("evidence_type") == "Predisposing"
        or "germline" in str(item.get("variant_origin") or "").lower()
    )


def known_and_germline(rec: Recorder, inp: Inputs) -> list[Draft]:
    """Cancer Hotspots, ClinVar, CIViC (non-therapy items; therapy items go to the therapy
    section), IntOGen."""
    v, drafts = inp.variant, []
    gene, change = v.gene or "", v.protein_change
    hot = rec.run(
        "hotspot_lookup",
        "Cancer Hotspots v2",
        {"gene": gene, "protein_change": change},
        lambda: hotspots.hotspot_lookup(rec.ctx, gene, change),
    )
    if hot is not None and rec.status("Cancer Hotspots v2", hot):
        o = hot.outputs
        drafts.append(
            Draft(
                "known",
                "Cancer Hotspots v2",
                f"{o.get('gene')}:{o.get('residue')}",
                hot.call,
                record_date(hot.call),
                "supports_oncogenic",
                "any",
                templates.hotspot(o),
            )
        )
    drafts += _clinvar(rec, inp)
    drafts += _civic(rec, inp)
    if gene:
        res = rec.run(
            "intogen_driver",
            "IntOGen 2024",
            {"gene": gene, "cancer_type": inp.cancer_type},
            lambda: intogen.intogen_driver(rec.ctx, gene, inp.cancer_type),
        )
        if res is not None and rec.status("IntOGen 2024", res):
            here = res.outputs.get("driver_in_cancer_type")
            match: CancerTypeMatch = (
                "same" if here is True else "other" if here is False else "not_applicable"
            )
            drafts.append(
                Draft(
                    "known",
                    "IntOGen 2024",
                    f"IntOGen:{gene}",
                    res.call,
                    record_date(res.call),
                    "not_assessed",
                    match,
                    templates.intogen(res.outputs, inp.cancer_type),
                )
            )
    else:
        rec.skip("intogen_driver", "IntOGen 2024", _variant_inputs(inp), "no gene given")
    return drafts


def _clinvar(rec: Recorder, inp: Inputs) -> list[Draft]:
    res = rec.run(
        "clinvar_lookup",
        "ClinVar",
        _variant_inputs(inp),
        lambda: clinvar.clinvar_lookup(rec.ctx, inp.variant),
    )
    if res is None or not rec.status("ClinVar", res):
        return []
    snap = res.outputs.get("snapshot") or {}
    genes = cancer_genes(rec.ctx.data_dir)
    drafts: list[Draft] = []
    somatic = germline_rejected = False
    for r in res.outputs.get("records") or []:
        vcv = f"VCV{int(r['variation_id']):09d}"
        for kind, key in (
            ("oncogenicity", "oncogenicity"),
            ("somatic clinical impact", "somatic_clinical_impact"),
        ):
            a = r.get(key)
            if not a:
                continue
            somatic = True
            drafts.append(
                Draft(
                    "known",
                    f"ClinVar {kind}",
                    vcv,
                    res.call,
                    record_date(res.call, r.get("last_evaluated")),
                    clinvar_direction(a.get("classification"))
                    if key == "oncogenicity"
                    else "not_assessed",
                    cancer_match.match(inp.cancer_type, a.get("conditions") or []),
                    templates.clinvar_assertion(kind, r, snap),
                )
            )
        g = r.get("germline")
        if not g:
            continue
        gene = inp.variant.gene or next(iter(r.get("genes") or []), None)
        if germline_counts(gene, g.get("classification"), g.get("conditions") or [], genes):
            drafts.append(
                Draft(
                    "germline",
                    "ClinVar germline",
                    vcv,
                    res.call,
                    record_date(res.call, r.get("last_evaluated")),
                    "not_assessed",
                    cancer_match.match(inp.cancer_type, g.get("conditions") or []),
                    templates.clinvar_assertion("germline", r, snap),
                )
            )
        elif str(g.get("classification") or "").lower() in {
            "pathogenic",
            "likely pathogenic",
            "pathogenic/likely pathogenic",
        }:
            germline_rejected = True
    if not somatic:
        rec.mark("ClinVar somatic/oncogenicity", res.call, "not_found")
    if germline_rejected:
        # A germline P/LP record outside the rule (gene not among the 640 cancer genes, or no
        # cancer condition): not germline cancer evidence, so no line.
        rec.mark("ClinVar germline (cancer condition rule)", res.call, "not_covered")
    return drafts


def _civic(rec: Recorder, inp: Inputs) -> list[Draft]:
    res = rec.run(
        "civic_lookup",
        "CIViC",
        _variant_inputs(inp),
        lambda: civic.civic_lookup(rec.ctx, inp.variant),
    )
    if res is None or not rec.status("CIViC", res):
        return []
    snap = res.outputs.get("snapshot") or {}
    items = [i for i in res.outputs.get("items") or [] if isinstance(i, dict)]
    shown = [i for i in items if i.get("evidence_type") != "Predictive"]  # therapy section
    if not shown:
        rec.mark("CIViC (non-therapy items)", res.call, "not_found")
    drafts = []
    for item in shown:
        germ = is_germline_civic(item)
        drafts.append(
            Draft(
                "germline" if germ else "known",
                "CIViC",
                f"EID{item.get('evidence_id')}",
                res.call,
                record_date(res.call),
                "not_assessed" if germ else civic_direction(item),
                cancer_match.match(inp.cancer_type, [item.get("disease")]),
                templates.civic_item(item, snap),
                match_level=item.get("match_level") or "exact",
            )
        )
    return drafts


# --------------------------------------------------------------------------- predicted


def _calibrated(
    rec: Recorder, inp: Inputs, model: calibration.ScoreModel, score: float | None
) -> tuple[ToolResult | None, str | None]:
    """The score_calibration call of a prediction (None when it cannot run)."""
    gene = inp.variant.gene
    if score is None or not gene:
        return None, "no gene given" if score is not None else "no score"
    res = rec.run(
        "score_calibration",
        f"score calibration ({model})",
        {"model": model, "score": score, "gene": gene, "variant": inp.variant.model_dump()},
        lambda: calibration.score_calibration(rec.ctx, model, score, gene, inp.variant),
    )
    if res is not None and res.status != "found":
        rec.status(f"score calibration ({model})", res)
    return res, None


def _prediction(
    group: str,
    source: str,
    record_id: str,
    score_call: ToolCall,
    cal: ToolResult | None,
    text: Callable[[str], str],
    why_not: str | None,
) -> Draft:
    found = cal is not None and cal.status == "found"
    strength: Strength | None = cal.outputs.get("strength") if found and cal else None
    direction: Direction = (
        "supports_oncogenic"
        if strength is not None and STRENGTH_ORDER.index(strength) > 0
        else "not_assessed"
    )
    phrase = templates.calibration_phrase(cal.outputs if cal else None, why_not)
    cite = cal.call if found and cal else score_call  # a calibrated line cites the calibration
    return Draft(
        group,
        source,
        record_id,
        cite,
        record_date(score_call),
        direction,
        "not_applicable",
        text(phrase),
        strength=strength,
    )


def predicted(rec: Recorder, inp: Inputs) -> list[Draft]:
    v, drafts = inp.variant, []
    am = rec.run(
        "alphamissense_score",
        "AlphaMissense",
        _variant_inputs(inp),
        lambda: alphamissense.alphamissense_score(rec.ctx, v),
    )
    if am is not None and rec.status("AlphaMissense", am):
        cal, why = _calibrated(rec, inp, "alphamissense", am.outputs.get("score"))
        o = am.outputs
        drafts.append(
            _prediction(
                "predicted",
                "AlphaMissense",
                f"AlphaMissense:{o.get('uniprot_id')}:{o.get('protein_variant')}",
                am.call,
                cal,
                lambda phrase: templates.alphamissense(o, am.call.model_version, phrase),
                why,
            )
        )
    if v.is_snv:
        av = rec.run(
            "avi_score", "AlphaGenome AVI", _variant_inputs(inp), lambda: avi.avi_score(rec.ctx, v)
        )
        if av is not None and rec.status("AlphaGenome AVI", av):
            cal, why = _calibrated(rec, inp, "avi", av.outputs.get("avi_percentile"))
            o = av.outputs
            drafts.append(
                _prediction(
                    "predicted",
                    "AlphaGenome AVI",
                    f"AVI:{o.get('variant')}",
                    av.call,
                    cal,
                    lambda phrase: templates.avi(o, av.call.model_version, phrase),
                    why,
                )
            )
    else:
        rec.skip("avi_score", "AlphaGenome AVI", _variant_inputs(inp), "AVI scores SNVs only")
    drafts += _alphagenome(rec, inp)
    return drafts


def needs_alphagenome(rec: Recorder, v: VariantQuery) -> tuple[bool, str]:
    """AlphaGenome runs for noncoding variants (no protein change) and for variants within the
    splice window of a GENCODE v46 exon boundary."""
    window = int(collector()["alphagenome"]["splice_window_bp"])
    if v.protein_change is None:
        return True, "no protein change (noncoding or unannotated)"
    annotation = gencode.load_annotation(rec.ctx)
    end = v.pos + max(len(v.ref.strip("-")), 1) - 1
    dist = int(annotation.boundary_distance(v.chrom, np.array([v.pos]), np.array([end]))[0])
    if dist <= window:
        return True, f"{dist} bp from an exon boundary"
    return False, (
        f"coding change {dist} bp from the nearest exon boundary: AlphaGenome is run for "
        f"noncoding variants and variants within {window} bp of an exon boundary"
    )


def _alphagenome(rec: Recorder, inp: Inputs) -> list[Draft]:
    v = inp.variant
    run, why = needs_alphagenome(rec, v)
    if not run:
        rec.skip("alphagenome_score", "AlphaGenome", _variant_inputs(inp), why)
        return []
    choice = alphagenome.tissue_for_cancer_type(inp.cancer_type)
    if choice.tissue is None:
        rec.skip(
            "alphagenome_score",
            "AlphaGenome",
            _variant_inputs(inp),
            f"no AlphaGenome tissue for cancer type {inp.cancer_type} (tools/tissues.yaml)",
        )
        return []
    tissue = choice.tissue
    res = rec.run(
        "alphagenome_score",
        "AlphaGenome",
        {**_variant_inputs(inp), "tissue": tissue},
        lambda: alphagenome.alphagenome_score(
            rec.ctx, v, tissue, gene=v.gene, accessibility_tissue=tissue
        ),
    )
    if res is None or not rec.status("AlphaGenome", res):
        return []
    tissue_name = (res.outputs.get("accessibility") or {}).get("tissue_name")
    drafts = []
    for item in res.outputs.get("evidence") or []:
        drafts.append(
            Draft(
                "predicted",
                "AlphaGenome",
                str(item.get("source_record_id")),
                res.call,
                record_date(res.call),
                "not_assessed",
                "same" if item.get("tissue") else "not_applicable",
                templates.alphagenome(item, res.call.model_version, tissue_name),
            )
        )
    return drafts


# --------------------------------------------------------------------------- measured


def mavedb_class(match: dict[str, Any]) -> str | None:
    """The functional class a MaveDB score falls in across the set's calibrations: `normal` or
    `abnormal` when the calibrations that classify it agree, else None."""
    classes = {
        str(c.get("variant_functional_classification"))
        for c in match.get("calibrations") or []
        if c.get("variant_functional_classification") in ("normal", "abnormal")
    }
    return classes.pop() if len(classes) == 1 else None


def measured(rec: Recorder, inp: Inputs) -> list[Draft]:
    v, drafts = inp.variant, []
    if v.gene and v.protein_change:
        gene, change = v.gene, v.protein_change
        res = rec.run(
            "mavedb_lookup",
            "MaveDB",
            {"gene": gene, "protein_change": change},
            lambda: mavedb.mavedb_lookup(rec.ctx, gene, change),
        )
        if res is not None and rec.status("MaveDB", res):
            matches = {str(m.get("accession")): m for m in res.outputs.get("matches") or []}
            for item in res.evidence:
                match = matches.get(str(item.source_record_id)) or {}
                cls = mavedb_class(match)
                drafts.append(
                    Draft(
                        "measured",
                        "MaveDB",
                        str(item.source_record_id),
                        res.call,
                        record_date(res.call),
                        "not_assessed",
                        "not_applicable",
                        templates.mavedb(item.description, res.outputs),
                        tags={"mavedb_class": cls} if cls else {},
                    )
                )
    else:
        rec.skip(
            "mavedb_lookup", "MaveDB", _variant_inputs(inp), "needs a gene and a protein change"
        )
    drafts += _rna(rec, inp)
    return drafts


def _rna(rec: Recorder, inp: Inputs) -> list[Draft]:
    source = "PCAWG RNA-seq"
    if not inp.sample_id:
        rec.skip("measured_rna", source, _variant_inputs(inp), "no sample_id given")
        return []
    sample = inp.sample_id
    res = rec.run(
        "measured_rna",
        source,
        {"donor_id": sample, "variant": inp.variant.model_dump()},
        lambda: rna.measured_rna(rec.ctx, sample, inp.variant),
    )
    if res is None or not rec.status(source, res):
        return []
    o, date, drafts = res.outputs, record_date(res.call), []
    for e in o.get("expression") or []:
        drafts.append(
            Draft(
                "measured", source, f"{sample}:{e['gene_id']}:expression", res.call, date,
                "not_assessed", "same", templates.rna_expression(e, sample),
            )
        )  # fmt: skip
    for a in o.get("ase") or []:
        drafts.append(
            Draft(
                "measured", source, f"{sample}:{a['gene_id']}:ase", res.call, date,
                "not_assessed", "same", templates.rna_ase(a, sample),
            )
        )  # fmt: skip
    for s in o.get("splicing") or []:
        if s.get("outcome") is None:
            continue
        drafts.append(
            Draft(
                "measured", source, f"{sample}:{s['gene_id']}:splicing", res.call, date,
                "not_assessed", "same", templates.rna_splicing(s, sample),
            )
        )  # fmt: skip
    return drafts


# --------------------------------------------------------------------------- population, context


def population_section(rec: Recorder, inp: Inputs) -> list[Draft]:
    res = rec.run(
        "gnomad_lookup",
        "gnomAD v4.1",
        _variant_inputs(inp),
        lambda: population.gnomad_lookup(rec.ctx, inp.variant),
    )
    if res is None or not rec.status("gnomAD v4.1", res):
        return []
    v = inp.variant
    return [
        Draft(
            "population",
            "gnomAD v4.1",
            f"gnomAD:{v.chrom}-{v.pos}-{v.ref}-{v.alt}",
            res.call,
            record_date(res.call),
            "not_assessed",
            "not_applicable",
            templates.gnomad(res.outputs),
        )
    ]


def tumor_context_section(rec: Recorder, inp: Inputs) -> list[Draft]:
    if not inp.sample_id:
        for tool, source in (("tumour_context", "tumor context"), ("selection_level", "selection")):
            rec.skip(tool, source, _variant_inputs(inp), "no sample_id given")
        return []
    sample, drafts = inp.sample_id, []
    ctx_res = rec.run(
        "tumour_context",
        "tumor context",
        {"sample_id": sample},
        lambda: context.tumour_context(rec.ctx, sample),
    )
    if ctx_res is not None and rec.status("tumor context", ctx_res):
        drafts.append(
            Draft(
                "tumor_context",
                "tumor context",
                f"{sample}:context",
                ctx_res.call,
                record_date(ctx_res.call),
                "not_assessed",
                "same",
                templates.tumor_context(ctx_res.outputs),
            )
        )
    if inp.variant.gene:
        sel = rec.run(
            "selection_level",
            "selection",
            {"sample_id": sample, **_variant_inputs(inp)},
            lambda: selection.selection_level(rec.ctx, sample, inp.variant, inp.cancer_type),
        )
        if sel is not None and rec.status("selection", sel):
            drafts.append(
                Draft(
                    "tumor_context",
                    "selection",
                    f"{sample}:selection",
                    sel.call,
                    record_date(sel.call),
                    "not_assessed",
                    "same",
                    templates.selection(sel.outputs),
                )
            )
    else:
        rec.skip("selection_level", "selection", _variant_inputs(inp), "no gene given")
    return drafts


# --------------------------------------------------------------------------- literature


def variant_cdna(rec: Recorder, v: VariantQuery, hgvsc: str | None = None) -> str | None:
    """The variant's cDNA change, one of the forms the literature tools look for: the MAF
    HGVSc when given, else computed on the gene's canonical CDS (SNVs, small deletions and
    insertions)."""
    if not (v.gene and v.protein_change):
        return None
    given = (hgvsc or "").strip().split(":")[-1]
    if given.startswith("c."):
        return given
    try:
        if v.is_snv:
            return consequence.cdna_change(rec.ctx, v.gene, v.chrom, v.pos, v.ref, v.alt)
        return consequence.indel_cdna_change(rec.ctx, v.gene, v.chrom, v.pos, v.ref, v.alt)
    except Exception:  # noqa: BLE001 (no cDNA form: the tools use the protein forms)
        return None


def literature_section(rec: Recorder, inp: Inputs) -> list[Draft]:
    """LitVar2, then passages of the newest N PMIDs, then verify_citation on each quote. Only
    verified quotes become lines (direction not_assessed: code does not judge papers)."""
    cfg = collector()["literature"]
    v = inp.variant
    cdna = variant_cdna(rec, v, inp.hgvsc)
    lit = rec.run(
        "litvar_lookup",
        "LitVar2",
        {"gene": v.gene, "protein_change": v.protein_change, "cdna_change": cdna},
        lambda: literature.litvar_lookup(
            rec.ctx, v.gene, v.protein_change, max_items=int(cfg["top_pmids"]), cdna_change=cdna
        ),
    )
    if lit is None or not rec.status("LitVar2", lit):
        return []
    terms = ([v.protein_change] if v.protein_change else []) + ([cdna] if cdna else [])
    text_match = lit.outputs.get("pubmed_text_match")
    via = str(text_match.get("label")) if isinstance(text_match, dict) else None
    drafts: list[Draft] = []
    for doc in (lit.outputs.get("items") or [])[: int(cfg["top_pmids"])]:
        doc_id = str(doc.get("id"))
        source = f"literature {doc_id}"
        res = rec.run(
            "extract_passages",
            source,
            {"doc_id": doc_id, "terms": terms},
            lambda d=doc_id: literature.extract_passages(  # type: ignore[misc]
                rec.ctx, d, terms, max_items=int(cfg["passages_per_document"])
            ),
        )
        if res is None or not rec.status(source, res):
            continue
        for item in res.outputs.get("items") or []:
            quote, at = str(item.get("quote") or ""), item.get("quote_at") or {}
            check = rec.run(
                "verify_citation",
                source,
                {"identifier": doc_id, "quote": quote},
                lambda q=quote, d=doc_id: literature.verify_citation(rec.ctx, d, q),  # type: ignore[misc]
            )
            if check is None:
                continue
            verification = check.outputs.get("verification")
            if check.status != "found" or verification != "verified":
                reason: NotCoveredReason = (
                    "not_covered" if verification == "retracted" else "not_found"
                )
                rec.mark(source, check.call, reason)
                continue
            docs = res.outputs.get("documents") or [{}]
            drafts.append(
                Draft(
                    "literature",
                    str(docs[0].get("source") or "PubMed"),
                    f"{doc_id}:{at.get('field')}:{at.get('start')}",
                    check.call,
                    dt.date.fromisoformat(str(item.get("date") or doc.get("date"))[:10]),
                    "not_assessed",
                    "not_applicable",
                    templates.literature(item, str(at.get("field")), via),
                    quote=Quote(
                        identifier=doc_id,
                        sentence=quote,
                        field=str(at.get("field")),
                        start=int(at.get("start", 0)),
                        end=int(at.get("end", 0)),
                        verification="verified",
                    ),
                )
            )
    return drafts
