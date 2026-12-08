"""Arms 3, 4 and 5: the collector's report (arm 4), and the summary pipeline on it without the
verifier (arm 3) and with it (arm 5).

Arms 3 and 5 call `summary.pipeline.summarize_reports` (the lockstep form of
`summarize_report`, same pipeline; one call per stage, or one Message Batch per stage with
`batch=True`). The summary pipeline's code is not changed.
"""

from __future__ import annotations

import dataclasses
import time
from collections import Counter
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from typing import Any

from veritum.arms.inputs import ArmVariant
from veritum.arms.notools import variant_query
from veritum.arms.schema import ArmResult, UsageRow
from veritum.collector.collect import Collected, collect, query_of
from veritum.schemas.report import VariantReport
from veritum.tools.base import ToolContext

# Tools whose cache misses go to an outside service (literature APIs, AlphaGenome).
OUTSIDE_TOOLS = frozenset(
    {
        "litvar_lookup",
        "pubmed_search",
        "pubmed_fetch",
        "europepmc_search",
        "europepmc_fulltext",
        "preprint_search",
        "extract_passages",
        "verify_citation",
        "alphagenome_score",
        "avi_score",
    }
)
THERAPY_TOOLS = ("civic_lookup", "fda_label_lookup")


def collect_one(v: ArmVariant, ctx: ToolContext | None = None) -> Collected:
    return collect(
        variant_query(v),
        v.cancer_type,
        v.sample_id,
        None,
        ctx=ctx,
        query=query_of(variant_query(v), v.protein_change),
        hgvsc=v.hgvsc,
    )


def run_arm4(
    variants: Sequence[ArmVariant],
    *,
    run: int,
    run_label: str,
    parallel: int = 4,
    base_ctx: ToolContext | None = None,
) -> list[ArmResult]:
    """The collector on every variant (tool calls logged under runs/<run_label>-<name>/)."""
    base = base_ctx or ToolContext()

    def one(v: ArmVariant) -> ArmResult:
        ctx = dataclasses.replace(base, run_id=f"{run_label}-{v.name}")
        started = time.monotonic()
        try:
            result = collect_one(v, ctx)
        except Exception as exc:  # noqa: BLE001 (a failed variant is recorded, the rest run)
            return ArmResult(
                arm=4,
                run=run,
                item_id=v.item_id,
                name=v.name,
                run_label=run_label,
                status="error",
                errors=[f"{type(exc).__name__}: {exc}"[:500]],
            )
        uncached = dict(result.uncached)
        return ArmResult(
            arm=4,
            run=run,
            item_id=v.item_id,
            name=v.name,
            run_label=run_label,
            report=result.report.model_dump(mode="json"),
            seconds=round(time.monotonic() - started, 1),
            extra={
                "uncached": uncached,
                "outside_calls": sum(n for t, n in uncached.items() if t in OUTSIDE_TOOLS),
                "therapy_cache_misses": {t: uncached.get(t, 0) for t in THERAPY_TOOLS},
            },
        )

    with ThreadPoolExecutor(max_workers=max(1, parallel)) as pool:
        return list(pool.map(one, variants))


def batch_summary(results: Sequence[ArmResult]) -> dict[str, Any]:
    """Arm 4's batch_summary.json: cache misses per tool, outside calls, therapy cache misses."""
    total: Counter[str] = Counter()
    for r in results:
        total.update(r.extra.get("uncached") or {})
    return {
        "reports": len(results),
        "errors": sum(r.status == "error" for r in results),
        "uncached_by_tool": dict(sorted(total.items())),
        "outside_calls": sum(n for t, n in total.items() if t in OUTSIDE_TOOLS),
        "therapy_cache_misses": {t: total.get(t, 0) for t in THERAPY_TOOLS},
        "per_variant": {
            r.name: {
                "outside_calls": r.extra.get("outside_calls", 0),
                "therapy_cache_misses": r.extra.get("therapy_cache_misses", {}),
                "seconds": r.seconds,
            }
            for r in results
        },
    }


def usage_rows(calls: Sequence[Any]) -> list[UsageRow]:
    """UsageRows from the summary pipeline's LLMResults."""
    return [
        UsageRow(
            role=str(c.role),
            model=c.model,
            cost_usd=round(float(c.cost_usd), 6),
            cached=bool(c.cached),
            batch=bool(c.batch),
            **{k: int(n) for k, n in (c.usage or {}).items()},
        )
        for c in calls
    ]


def verifier_flags(trace: Sequence[dict[str, Any]]) -> int:
    """Sentences the verifier did not pass in its first round (summary trace stage "verify")."""
    return sum(
        v.get("verdict") != "supported"
        for stage in trace
        if stage.get("stage") == "verify"
        for v in stage.get("verdicts") or []
    )


def run_summary_arm(
    arm: int,
    collected: Sequence[ArmResult],
    *,
    run: int,
    run_label: str,
    cache: bool,
    batch: bool = False,
    caller: Any = None,
    write_traces: bool = True,
) -> list[ArmResult]:
    """Arm 3 (verify=False) or arm 5 (verify=True) on arm 4's reports of the same run."""
    from veritum.summary.pipeline import make_caller, summarize_reports

    if arm not in (3, 5):
        raise ValueError(f"arm {arm} is not a summary arm of the summary pipeline")
    ok = [r for r in collected if r.status == "ok" and r.report is not None]
    reports = [VariantReport.model_validate(r.report) for r in ok]
    started = time.monotonic()
    done = (
        summarize_reports(
            reports,
            verify=arm == 5,
            run_label=run_label,
            cache=cache,
            caller=caller or make_caller(run_label, cache=cache, batch=batch),
            write_traces=write_traces,
        )
        if reports
        else []
    )
    seconds = round(time.monotonic() - started, 1)
    out = [
        ArmResult(
            arm=arm,
            run=run,
            item_id=r.item_id,
            name=r.name,
            run_label=run_label,
            status="error",
            errors=["no collected report"] + r.errors,
        )
        for r in collected
        if r not in ok
    ]
    for src, (released, state) in zip(ok, done, strict=True):
        out.append(
            ArmResult(
                arm=arm,
                run=run,
                item_id=src.item_id,
                name=src.name,
                run_label=run_label,
                status="ok",
                report=released.model_dump(mode="json"),
                usage=usage_rows(state.calls),
                seconds=seconds,
                errors=list(state.errors),
                extra={
                    "actions": dict(Counter(o.action for o in state.outcomes.values())),
                    "verifier_flags": verifier_flags(state.trace),
                    "unresolved": list(state.unresolved),
                    "collected_from": f"arm4/run{run}",
                },
            )
        )
    return out
