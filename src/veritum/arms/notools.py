"""Arm 1: no-tools LLM. Claude Sonnet 5.5 gets the variant, gene, protein change and cancer type
and writes evidence lines citing sources it names, then a summary (one structured-output call).
Many variants go in one Message Batch with `batch=True`."""

from __future__ import annotations

import time
from collections.abc import Sequence

from veritum.arms import prompts as P
from veritum.arms.calls import Caller, Request, safe_id
from veritum.arms.inputs import ArmVariant
from veritum.arms.output import parse_output
from veritum.arms.schema import ArmResult
from veritum.collector.collect import query_of
from veritum.summary.context import cancer_type_terms
from veritum.tools.variants import VariantQuery


def variant_query(v: ArmVariant) -> VariantQuery:
    return VariantQuery(
        chrom=v.chrom, pos=v.pos, ref=v.ref, alt=v.alt, gene=v.gene, protein_change=v.protein_change
    )


def query_block(v: ArmVariant, *, with_sample: bool) -> str:
    return P.query_text(
        v.gene,
        v.protein_change,
        f"{v.chrom}:{v.pos}:{v.ref}:{v.alt}",
        v.cancer_type,
        v.sample_id if with_sample else None,
        cancer_type_terms().get(v.cancer_type),
    )


def arm1_request(v: ArmVariant, run: int) -> Request:
    return Request(
        custom_id=safe_id(f"arm1-r{run}-{v.name}"),
        role="arm1",
        params=P.arm1_params(P.ARM1_USER.format(query=query_block(v, with_sample=False))),
        prompt_sha256=P.prompt_sha256("arm1"),
        case_id=v.item_id,
    )


def run_arm1(
    variants: Sequence[ArmVariant], caller: Caller, *, run: int, run_label: str
) -> list[ArmResult]:
    started = time.monotonic()
    requests = {v.item_id: arm1_request(v, run) for v in variants}
    results = caller.call_many(list(requests.values()))
    out = []
    for v in variants:
        res = results[requests[v.item_id].custom_id]
        errors = [res.error] if res.error else []
        report = parse_output(
            res.data,
            report_id=f"arm1-{v.name}",
            arm=1,
            query=query_of(variant_query(v), v.protein_change),
            cancer_type=v.cancer_type,
            errors=errors,
        )
        if res.model:
            report.models = [res.model]
        out.append(
            ArmResult(
                arm=1,
                run=run,
                item_id=v.item_id,
                name=v.name,
                run_label=run_label,
                status="error" if res.data is None else "ok",
                report=report.model_dump(mode="json"),
                usage=[res.usage_row()],
                seconds=round(time.monotonic() - started, 1),
                errors=errors,
                extra={"prompt_sha256": P.prompt_sha256("arm1")},
            )
        )
    return out
