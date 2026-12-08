"""Build the three example reports (examples/*.json) from cached tool outputs. No LLM.

Guards (no API calls; no derived files built in the data folder; writes outside this repo
are refused anyway by veritum/guard.py):
- every tool call must be a hit in cache/tools.sqlite: a miss raises before the tool computes,
  so no tool fetches anything or builds derived files in the data folder;
- the cache is never written, and network connections are refused.

One exception, labeled in the report: the examples predate VERITUM's tool for PCAWG RNA
(`measured_rna`), so example 3's measured-RNA line comes from a small example-only function
that reads one row of the T2 table data/processed/t2/expression_pairs.parquet (read only). It
is logged as a tool call
(`t2_expression_pair_example`) through `run_tool` without a cache.

Line texts and summary sentences are written here by hand-made code from the tool outputs; the
reports carry no verdicts (no checker model is used).

Examples 2 and 3 carry no AlphaGenome outputs (AlphaGenome output terms): the builder makes no
AlphaGenome or AVI call. Their original versions (with AlphaGenome lines) are in the data
deposit.

Run from the repo root: uv run python scripts/build_examples.py [example_2 example_3 ...]
"""

from __future__ import annotations

import datetime as dt
import json
import socket
from dataclasses import replace
from pathlib import Path
from typing import Any

import pandas as pd

from veritum import paths
from veritum.calibration import tool as calibration
from veritum.collector.collect import query_of
from veritum.schemas.evidence import ToolCall, Variant
from veritum.schemas.report import (
    EvidenceLine,
    NotCovered,
    SummarySentence,
    VariantReport,
)
from veritum.tools import alphamissense, base, civic, clinvar, hotspots
from veritum.tools.base import ToolContext, run_tool
from veritum.tools.timefreeze import releases
from veritum.tools.variants import VariantQuery

OUT = paths.REPO_ROOT / "examples"
RUN_ID = "s1-examples"


# --------------------------------------------------------------------------- guards


class CacheMissError(RuntimeError):
    """A tool call that is not in the cache (the examples use cached outputs only)."""


def _install_guards() -> None:
    original_get = base.ToolCache.get

    def get(self: base.ToolCache, tool: str, version: str, inputs_hash: str) -> Any:
        hit = original_get(self, tool, version, inputs_hash)
        if hit is None:
            raise CacheMissError(f"not cached: {tool} {version} {inputs_hash}")
        return hit

    def put(self: base.ToolCache, call: ToolCall) -> None:
        raise RuntimeError(f"cache write refused ({call.tool})")

    def no_network(*args: Any, **kwargs: Any) -> Any:
        raise RuntimeError("network access refused while building examples")

    base.ToolCache.get = get  # type: ignore[method-assign]
    base.ToolCache.put = put  # type: ignore[method-assign]
    socket.socket.connect = no_network  # type: ignore[method-assign]
    socket.create_connection = no_network


# --------------------------------------------------------------------------- helpers


def _ctx() -> ToolContext:
    return ToolContext(
        data_dir=paths.data_dir(), cache_path=paths.CACHE_PATH, runs_dir=None, run_id=RUN_ID
    )


def _release(source: str) -> dt.date:
    date = releases().sources[source].date
    assert date is not None, source
    return date


def _record_date(call: ToolCall, fallback: str) -> dt.date:
    return call.data_release_date or _release(fallback)


def _variant(q: VariantQuery) -> Variant:
    return Variant(chrom=q.chrom, pos=q.pos, ref=q.ref, alt=q.alt)


def _not_covered(source: str, call: ToolCall) -> NotCovered:
    status = call.outputs["status"]
    assert status in ("not_found", "not_covered"), (source, status)
    return NotCovered(source=source, tool_call_id=call.id, reason=status)


def _report(
    report_id: str,
    q: VariantQuery,
    cancer_type: str,
    sample_id: str | None,
    lines: list[EvidenceLine],
    not_covered: list[NotCovered],
    summary: list[SummarySentence],
    calls: list[ToolCall],
) -> VariantReport:
    return VariantReport(
        report_id=report_id,
        query=query_of(q),
        variant=_variant(q),
        sample_id=sample_id,
        cancer_type=cancer_type,
        lines=lines,
        not_covered=not_covered,
        summary=summary,
        tool_calls=calls,
        models=[],
        created_at=dt.datetime.now(dt.UTC),
    )


def _calibrated_line(
    line_id: str, model: str, cal: ToolCall, record_id: str, record_date: dt.date
) -> EvidenceLine:
    """A prediction with its calibrated strength; cites the score_calibration call, whose
    outputs hold the score, the likelihood ratio and the strength."""
    o = cal.outputs
    strength = o["strength"]
    name = {"alphamissense": "AlphaMissense", "avi": "AVI"}[model]
    role = {"tumour_suppressor": "tumor suppressor"}.get(o["role"], str(o["role"]))
    return EvidenceLine(
        line_id=line_id,
        section="predicted",
        source=name,
        source_record_id=record_id,
        tool_call_id=cal.id,
        record_date=record_date,
        direction="supports_oncogenic" if strength != "none" else "neutral",
        strength=strength,
        cancer_type_match="any",
        text=(
            f"{name} score {o['score']:.4f} in {o['gene']} ({role}): likelihood ratio for "
            f"oncogenic {o['likelihood_ratio']:.1f} (95% lower bound "
            f"{o['likelihood_ratio_lower']:.1f}), calibrated strength {strength}."
        ),
    )


# --------------------------------------------------------------------------- example 1


def kras_g12d_colorectal(ctx: ToolContext) -> VariantReport:
    """KRAS G12D in a colorectal tumor: known (hotspot, ClinVar), CIViC resistance lines,
    a calibrated prediction, and one summary sentence with one citation."""
    q = VariantQuery(
        chrom="chr12", pos=25245350, ref="C", alt="T", gene="KRAS", protein_change="G12D"
    )
    hot = hotspots.hotspot_lookup(ctx, "KRAS", "G12D").call
    cv = clinvar.clinvar_lookup(ctx, q).call
    cc = civic.civic_lookup(ctx, q).call
    am = alphamissense.alphamissense_score(ctx, q).call
    cal = calibration.score_calibration(ctx, "alphamissense", am.outputs["score"], "KRAS", q).call

    h = hot.outputs
    record = cv.outputs["records"][0]
    onc = record["oncogenicity"]
    lines = [
        EvidenceLine(
            line_id="L01",
            section="known",
            source="Cancer Hotspots v2",
            source_record_id=f"{h['gene']}:{h['residue']}",
            tool_call_id=hot.id,
            record_date=_record_date(hot, "cancer_hotspots"),
            direction="supports_oncogenic",
            cancer_type_match="any",
            text=(
                f"Cancer Hotspots v2: {h['gene']} {h['residue']} is a hotspot "
                f"({h['residue_mutation_count']:,} mutations at the residue, "
                f"{h['query_alt_count']:,} of them {h['protein_change']}; q = {h['qvalue']:g})."
            ),
        ),
        EvidenceLine(
            line_id="L02",
            section="known",
            source="ClinVar",
            source_record_id=f"VariationID:{record['variation_id']}",
            tool_call_id=cv.id,
            record_date=_record_date(cv, "clinvar"),
            direction="supports_oncogenic",
            cancer_type_match="any",
            text=(
                f"ClinVar VariationID {record['variation_id']}: oncogenicity "
                f"{onc['classification']} ({onc['stars']} star, {onc['review_status']}); "
                f"condition {', '.join(onc['conditions'])}."
            ),
        ),
    ]
    resistance = [
        i
        for i in cc.outputs["items"]
        if i["disease"] == "Colorectal Cancer"
        and i["evidence_type"] == "Predictive"
        and i["significance"] == "Resistance"
        and i["evidence_direction"] == "Supports"
        and i["evidence_level"] in ("A", "B")
        and not i["complex_profile"]
        and i["match_level"] == "exact"  # items for KRAS G12 or exon 2 are left out here
    ]
    for k, item in enumerate(resistance, start=3):
        lines.append(
            EvidenceLine(
                line_id=f"L{k:02d}",
                section="therapy",
                source="CIViC",
                source_record_id=f"EID{item['evidence_id']}",
                tool_call_id=cc.id,
                record_date=_record_date(cc, "civic"),
                direction="resistance",
                cancer_type_match="same",
                match_level="exact",
                text=(
                    f"CIViC EID{item['evidence_id']} (level {item['evidence_level']}, "
                    f"{item['evidence_type']}; CIViC item for this exact variant): "
                    f"{item['molecular_profile']} supports "
                    f"{item['significance'].lower()} to {', '.join(item['therapies'])} in "
                    f"{item['disease'].lower()} ({item['citation']}, PMID "
                    f"{item['citation_id']})."
                ),
            )
        )
    resistance_line = lines[2]
    lines.append(
        _calibrated_line(
            f"L{len(lines) + 1:02d}",
            "alphamissense",
            cal,
            am.outputs["evidence"][0]["source_record_id"],
            _record_date(am, "alphamissense"),
        )
    )
    item = resistance[0]
    summary = [
        SummarySentence(
            sentence_id="S01",
            text=(
                f"CIViC records level {item['evidence_level']} evidence that KRAS G12D confers "
                f"resistance to {item['therapies'][0].lower()} in colorectal cancer."
            ),
            cites=[resistance_line.line_id],
            kind="finding",
        )
    ]
    return _report(
        "VERITUM-EXAMPLE-1-KRAS-G12D-COADREAD",
        q,
        "COADREAD",
        None,
        lines,
        [],
        summary,
        [hot, cv, cc, am, cal],
    )


# --------------------------------------------------------------------------- example 2


def notch2_vus(ctx: ToolContext) -> VariantReport:
    """A missense VUS with a prediction only: Cancer Hotspots, ClinVar and CIViC have nothing.

    No AlphaGenome or AVI call (AlphaGenome output terms): AlphaGenome outputs are not shipped
    with the code; the original version with the AVI line is in the data deposit
    (docs/deposit.md)."""
    q = VariantQuery(
        chrom="chr1", pos=119968133, ref="C", alt="T", gene="NOTCH2", protein_change="C403Y"
    )
    hot = hotspots.hotspot_lookup(ctx, "NOTCH2", "C403Y").call
    cv = clinvar.clinvar_lookup(ctx, q).call
    cc = civic.civic_lookup(ctx, q).call
    am = alphamissense.alphamissense_score(ctx, q).call
    cal = calibration.score_calibration(ctx, "alphamissense", am.outputs["score"], "NOTCH2", q).call

    lines = [
        _calibrated_line(
            "L01",
            "alphamissense",
            cal,
            am.outputs["evidence"][0]["source_record_id"],
            _record_date(am, "alphamissense"),
        ),
    ]
    not_covered = [
        _not_covered("Cancer Hotspots v2", hot),
        _not_covered("ClinVar", cv),
        _not_covered("CIViC", cc),
    ]
    summary = [
        SummarySentence(
            sentence_id="S01",
            text=(
                "The only evidence on NOTCH2 C403Y is computational: AlphaMissense calibration "
                "rates it strong evidence for oncogenicity."
            ),
            cites=["L01"],
            kind="finding",
        ),
    ]
    return _report(
        "VERITUM-EXAMPLE-2-NOTCH2-C403Y-HCC",
        q,
        "HCC",
        "DO45227",
        lines,
        not_covered,
        summary,
        [hot, cv, cc, am, cal],
    )


# --------------------------------------------------------------------------- example 3

T2_PAIRS = "t2/expression_pairs.parquet"


def t2_expression_pair_example(ctx: ToolContext, donor_id: str, gene_id: str) -> ToolCall:
    """Example-only: one gene-donor row of the T2 expression table, logged as a tool call
    without a cache. Reports outside the examples use the `measured_rna` tool instead."""
    inputs = {"donor_id": donor_id, "gene_id": gene_id}

    def compute() -> dict[str, Any]:
        table = pd.read_parquet(ctx.processed(T2_PAIRS))
        rows = table[(table["donor_id"] == donor_id) & (table["gene_id"] == gene_id)]
        if len(rows) != 1:
            return {"status": "not_found", "reason": "no T2 expression pair", "evidence": []}
        r = rows.iloc[0]
        return {
            "status": "found",
            "table": f"data/processed/{T2_PAIRS}",
            "donor_id": donor_id,
            "gene_id": gene_id,
            "gene_name": str(r["gene_name"]),
            "zscore": float(r["zscore"]),
            "fpkm_uq": float(r["fpkm_uq"]),
            "fpkm_decile": int(r["fpkm_decile"]),
            "pair_type": str(r["pair_type"]),
            "copy_number": float(r["copy_number"]),
            "reason": str(r["reason"]),
            "evidence": [],
        }

    uncached = replace(ctx, cache_path=None)
    return run_tool(
        uncached, "t2_expression_pair_example", "t2_expression_pair_example/0+s1", inputs, compute
    ).call


def ccdc50_pcawg_splice(ctx: ToolContext) -> VariantReport:
    """A PCAWG noncoding (splice-site) variant: the donor's measured RNA expression of the gene.

    No AlphaGenome call (AlphaGenome output terms): AlphaGenome outputs are not shipped with the
    code; the original version with the AlphaGenome splicing and expression lines is in the data
    deposit (docs/deposit.md)."""
    donor, gene_id = "DO33552", "ENSG00000152492"
    q = VariantQuery(chrom="chr3", pos=191380826, ref="A", alt="T", gene="CCDC50")
    rna = t2_expression_pair_example(ctx, donor, gene_id)

    r = rna.outputs
    lines = [
        EvidenceLine(
            line_id="L01",
            section="measured",
            source="PCAWG RNA-seq (T2 table)",
            source_record_id=f"{donor}:{gene_id}",
            tool_call_id=rna.id,
            record_date=_release("pcawg"),
            direction="not_assessed",
            cancer_type_match="same",
            text=(
                f"Measured in this tumor (PCAWG RNA-seq): CCDC50 expression z = "
                f"{r['zscore']:.2f} (FPKM-UQ {r['fpkm_uq']:.2f}), a low outlier; gene copy "
                f"number {r['copy_number']:g}."
            ),
        ),
    ]
    summary = [
        SummarySentence(
            sentence_id="S01",
            text="The tumor's measured CCDC50 expression is a low outlier.",
            cites=["L01"],
            kind="finding",
        ),
        SummarySentence(
            sentence_id="S02",
            text=(
                "The gene has one copy in this tumor, which may by itself lower its expression, "
                "so the measured value does not show what the splice-site variant does."
            ),
            cites=["L01"],
            kind="uncertainty",
        ),
    ]
    return _report(
        "VERITUM-EXAMPLE-3-CCDC50-PCAWG-PAAD",
        q,
        "PAAD",
        donor,
        lines,
        [],
        summary,
        [rna],
    )


# --------------------------------------------------------------------------- main

EXAMPLES = {
    "example_1_kras_g12d_colorectal.json": kras_g12d_colorectal,
    "example_2_notch2_c403y_vus.json": notch2_vus,
    "example_3_ccdc50_pcawg_splice.json": ccdc50_pcawg_splice,
}


def main(only: list[str] | None = None) -> None:
    """Build the examples (all, or those whose file name contains one of `only`)."""
    _install_guards()
    ctx = _ctx()
    OUT.mkdir(exist_ok=True)
    for name, build in EXAMPLES.items():
        if only and not any(o in name for o in only):
            continue
        report = build(ctx)
        path: Path = OUT / name
        path.write_text(json.dumps(report.model_dump(mode="json"), indent=2) + "\n")
        VariantReport.model_validate_json(path.read_text())  # round trip
        print(f"wrote {path.relative_to(paths.REPO_ROOT)}: {len(report.lines)} lines")


if __name__ == "__main__":
    import sys

    main(sys.argv[1:])
