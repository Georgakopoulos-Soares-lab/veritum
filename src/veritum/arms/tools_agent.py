"""Arm 2: LLM + plain database tools. Claude Sonnet 5.5 runs a single-agent loop
(`arms/api_loop.py`) over VERITUM's tool server (`tools/server.py`), chooses which tools
to call, and cites its tool call IDs. Turns are capped (MAX_TURNS) and recorded.

Tools: the knowledge server's tools plus `fda_label_lookup` (the collector's FDA label tool,
registered here because the MCP server has no FDA tool), so arm 2 can reach the same sources as
the collector. Every tool call is logged as a ToolCall in `runs/<tool run id>/tool_calls.jsonl`;
the saved report carries all of them, which is what the scorer judges arm 2's sentences against.
"""

from __future__ import annotations

import dataclasses
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError as MCPToolError

from veritum import paths
from veritum.arms import api_loop as L
from veritum.arms import prompts as P
from veritum.arms.calls import safe_id
from veritum.arms.inputs import ArmVariant
from veritum.arms.notools import query_block, variant_query
from veritum.arms.output import fenced_json, parse_output
from veritum.arms.schema import ArmResult, UsageRow
from veritum.collector.collect import query_of
from veritum.llm.prices import cost_usd, load_prices
from veritum.schemas.evidence import ToolCall
from veritum.scoring.measures import token_usage
from veritum.tools import fda_labels
from veritum.tools.base import ToolContext, ToolError
from veritum.tools.paging import cap_payload, payload_of
from veritum.tools.server import build_server

STEP = "s6-arm2"


def arm2_server(ctx: ToolContext) -> MCPServer:
    """The knowledge server plus `fda_label_lookup`."""
    server = build_server(ctx)

    def fda_label_lookup(gene: str, protein_change: str, cancer_type: str) -> dict[str, Any]:
        """FDA drug label indications (openFDA bulk export) whose biomarker covers the variant:
        each match with its sentence, match level (exact / codon / exon / wild_type / gene),
        direction (sensitivity / not_indicated), therapies and cancer-type match."""
        try:
            call = fda_labels.fda_label_lookup(ctx, gene, protein_change, cancer_type).call
        except ToolError as exc:
            raise MCPToolError(str(exc)) from exc
        return cap_payload(payload_of(call), ctx.output_cap_tokens).sent

    server.add_tool(fda_label_lookup)
    return server


def tool_run_id(run_label: str, run: int, v: ArmVariant) -> str:
    return safe_id(f"{run_label}-{v.name}")


def logged_calls(ctx: ToolContext) -> list[ToolCall]:
    """Every ToolCall logged under the context's run id, in order (last copy of an id kept)."""
    log = ctx.run_log
    if log is None or not log.is_file():
        return []
    calls: dict[str, ToolCall] = {}
    with log.open(encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                call = ToolCall.model_validate_json(line)
                calls[call.id] = call
    return list(calls.values())


def turn_usage(turns: Sequence[L.Turn], model: str | None) -> list[UsageRow]:
    prices = load_prices()
    rows = []
    for t in turns:
        u = token_usage(t.usage)
        batch = t.batch_id is not None
        try:
            cost = cost_usd(prices, model or P.MODEL, u, batch=batch)
        except Exception:  # pragma: no cover - a model missing from the price table
            cost = 0.0
        rows.append(
            UsageRow(role="arm2", model=model, cost_usd=round(cost, 6), batch=batch, **t.usage)
        )
    return rows


def run_arm2(
    variants: Sequence[ArmVariant],
    client: Any,
    *,
    run: int,
    run_label: str,
    batch: bool = False,
    max_turns: int = P.MAX_TURNS,
    base_ctx: ToolContext | None = None,
    state_dir: Path | None = None,
) -> list[ArmResult]:
    """Run arm 2 for every variant (messages: one case after another; batch: lockstep)."""
    started = time.monotonic()
    base = base_ctx or ToolContext()
    ctxs = {
        v.item_id: dataclasses.replace(base, run_id=tool_run_id(run_label, run, v), as_of=None)
        for v in variants
    }
    cases = [
        L.CaseState(
            run_id=ctxs[v.item_id].run_id,
            case_id=v.item_id,
            model=P.MODEL,
            prompt=P.ARM2_USER.format(query=query_block(v, with_sample=True)),
            max_turns=max_turns,
        )
        for v in variants
    ]
    group = L.GroupState(
        group=f"{run_label}-arm2-r{run}",
        backend="batch" if batch else "messages",
        model=P.MODEL,
        system=P.ARM2_SYSTEM,
        cases=cases,
    )
    folder = state_dir or (paths.runs_dir() / run_label / "arm2" / f"run{run}")
    state_path = folder / "state.json"  # batch backend
    by_run = {c.run_id: ctxs[c.case_id] for c in cases}

    def tools_for(case: L.CaseState) -> L.LocalTools:
        return L.LocalTools(arm2_server(by_run[case.run_id]))

    if batch:
        L.run_batch_lockstep(group, state_path, client, tools_for, STEP)
    else:
        for case in cases:  # one group per case, so a failed request stops only its case
            one = dataclasses.replace(group, cases=[case])
            try:
                L.run_messages(
                    one,
                    folder / f"{case.case_id.replace(':', '_')}.state.json",
                    client,
                    tools_for,
                    STEP,
                )
            except Exception as exc:  # noqa: BLE001 (the loop marked the case failed)
                if type(exc).__name__ in ("CostLimitExceeded", "OutOfCredit"):
                    raise
    out = []
    for v, case in zip(variants, group.cases, strict=True):
        ctx = ctxs[v.item_id]
        errors = [case.error] if case.error else []
        data = fenced_json(case.answer) if case.done else None
        if case.done and data is None and not case.error:
            errors.append("no JSON block in the final answer")
        report = parse_output(
            data,
            report_id=f"arm2-{v.name}",
            arm=2,
            query=query_of(variant_query(v), v.protein_change),
            cancer_type=v.cancer_type,
            errors=errors,
        )
        report.tool_calls = logged_calls(ctx)
        report.models = [P.MODEL]
        out.append(
            ArmResult(
                arm=2,
                run=run,
                item_id=v.item_id,
                name=v.name,
                run_label=run_label,
                status="ok" if data is not None else "error",
                report=report.model_dump(mode="json"),
                usage=turn_usage(case.turns, P.MODEL),
                seconds=round(time.monotonic() - started, 1),
                errors=report.errors,
                extra={
                    "prompt_sha256": P.prompt_sha256("arm2"),
                    "turns": len(case.turns),
                    "max_turns": case.max_turns,
                    "tool_uses": sum(t.tool_uses for t in case.turns),
                    "cache_hit_rate": L.cache_hit_rate(case.turns),
                    "tool_run_id": ctx.run_id,
                    "stop": case.error or "end_turn",
                },
            )
        )
    return out
