"""Arm 6: multi-agent (exploratory; added after the main results).

Fixed stages, not free delegation:
- Stage 1: five specialist agents per variant (knowledge, literature, predictions and
  measurements, therapy, tumor context; the last only with a sample ID), each an arm-2 agent
  loop (`arms/api_loop.py`) with its own system prompt and tool subset (`multi_prompts.py`),
  returning evidence lines in arm 2's format that cite its own tool call IDs. Every specialist of
  every variant is one member of one lockstep group (`batch`), or runs one after another
  (`messages`).
- Merge (code): the specialists' lines in role order; a line whose source record ID an earlier
  line of another specialist already has is dropped (deduplication across specialists; a
  specialist's own lines are kept as written, as arm 2's are); the rest are renumbered L01...
- Stage 2: one writer request per variant (structured output, as arm 1's) gets the query and
  the merged lines (without their tool call IDs) and writes the summary under the summary
  pipeline's rules.
No verifier and no revision round.

Each specialist logs its tool calls under its own tool run id
(`runs/<run_label>-<variant>-<role suffix>/tool_calls.jsonl`); the saved `LLMReport` carries all
of them, so the frozen scorer judges arm 6's sentences as it judges arm 2's.
"""

from __future__ import annotations

import dataclasses
import json
import re
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from veritum import paths
from veritum.arms import api_loop as L
from veritum.arms import multi_prompts as MP
from veritum.arms.calls import Caller, Request, safe_id
from veritum.arms.inputs import ArmVariant
from veritum.arms.notools import query_block, variant_query
from veritum.arms.output import fenced_json, parse_output
from veritum.arms.schema import ArmLine, ArmResult, UsageRow
from veritum.arms.tools_agent import arm2_server, logged_calls
from veritum.collector.collect import query_of
from veritum.llm.prices import cost_usd, load_prices
from veritum.schemas.evidence import ToolCall
from veritum.scoring.measures import token_usage
from veritum.tools.base import ToolContext

STEP = "s13-arm6"
ARM = 6


def roles_for(v: ArmVariant) -> tuple[str, ...]:
    """The specialists of one variant (the tumor-context one only with a sample ID)."""
    return tuple(r for r in MP.ROLES if r != "tumor_context" or v.sample_id)


def member_run_id(run_label: str, v: ArmVariant, role: str) -> str:
    """The tool run id (and batch custom_id) of one specialist of one variant."""
    return safe_id(f"{run_label}-{v.name}-{MP.SUFFIX[role]}")


def member_case(v: ArmVariant, role: str, run_id: str, max_turns: int) -> L.CaseState:
    return L.CaseState(
        run_id=run_id,
        case_id=v.item_id,
        model=MP.MODEL,
        prompt=MP.SPECIALIST_USER.format(query=query_block(v, with_sample=True)),
        system=MP.SYSTEMS[role],
        tools=list(MP.tools_of(role)),
        max_turns=max_turns,
    )


# --------------------------------------------------------------------------- merge


def _record_key(record_id: str) -> str:
    return re.sub(r"\s+", "", record_id).lower()


def merge_lines(by_role: Sequence[tuple[str, Sequence[ArmLine]]]) -> tuple[list[ArmLine], int]:
    """The specialists' lines in role order, deduplicated across specialists by source record
    ID (the first specialist's line is kept), renumbered L01...; returns (lines, dropped)."""
    owner: dict[str, str] = {}
    kept: list[ArmLine] = []
    dropped = 0
    for role, lines in by_role:
        for line in lines:
            key = _record_key(line.source_record_id)
            if key and owner.get(key, role) != role:
                dropped += 1
                continue
            if key:
                owner.setdefault(key, role)
            kept.append(line)
    width = max(2, len(str(len(kept))))
    out = [line.model_copy(update={"line_id": f"L{k:0{width}d}"}) for k, line in enumerate(kept, 1)]
    return out, dropped


def writer_lines(lines: Sequence[ArmLine]) -> str:
    """The merged lines as the writer sees them: one JSON object per line, without the tool
    call IDs (the writer cites line IDs only)."""
    rows = []
    for line in lines:
        d = line.model_dump(mode="json", exclude={"citations"})
        if d.get("match_level") is None:
            d["match_level"] = "none"
        rows.append(json.dumps(d, ensure_ascii=False))
    return "\n".join(rows)


def writer_request(v: ArmVariant, run: int, lines: Sequence[ArmLine]) -> Request:
    user = MP.WRITER_USER.format(
        query=query_block(v, with_sample=False), lines=writer_lines(lines) or "(no lines)"
    )
    return Request(
        custom_id=safe_id(f"arm6-wr-r{run}-{v.name}"),
        role="arm6-writer",
        params=MP.writer_params(user),
        prompt_sha256=MP.prompt_sha256("writer"),
        case_id=v.item_id,
    )


# --------------------------------------------------------------------------- usage


def member_usage(case: L.CaseState, role: str) -> list[UsageRow]:
    prices = load_prices()
    rows = []
    for t in case.turns:
        batch = t.batch_id is not None
        try:
            cost = cost_usd(prices, case.model, token_usage(t.usage), batch=batch)
        except Exception:  # pragma: no cover - a model missing from the price table
            cost = 0.0
        rows.append(
            UsageRow(
                role=f"arm6-{role}",
                model=case.model,
                cost_usd=round(cost, 6),
                batch=batch,
                **t.usage,
            )
        )
    return rows


def member_summary(case: L.CaseState, role: str, lines: int) -> dict[str, Any]:
    return {
        "prompt_sha256": MP.prompt_sha256(role),
        "turns": len(case.turns),
        "max_turns": case.max_turns,
        "cap_hit": (case.error or "").startswith("max_turns"),
        "tool_uses": sum(t.tool_uses for t in case.turns),
        "cache_hit_rate": L.cache_hit_rate(case.turns),
        "tool_run_id": case.run_id,
        "stop": case.error or "end_turn",
        "lines": lines,
        "cost_usd": round(sum(u.cost_usd for u in member_usage(case, role)), 6),
    }


# --------------------------------------------------------------------------- stage 1


def state_path(folder: Path, group: L.GroupState) -> Path:
    """The lockstep state file of one set of members (one per chunk of variants, so
    a resumed chunk finds its own state and chunks never overwrite each other)."""
    import hashlib

    key = hashlib.sha1(",".join(sorted(c.run_id for c in group.cases)).encode()).hexdigest()[:10]
    return folder / "stage1" / f"state-{key}.json"


def _load_or_new(path: Path, group: L.GroupState) -> L.GroupState:
    """The saved group when it has the same members (resume), else the new one."""
    if path.is_file():
        old = L.GroupState.load(path)
        if [c.run_id for c in old.cases] == [c.run_id for c in group.cases]:
            return old
    return group


def run_stage1(
    group: L.GroupState,
    folder: Path,
    client: Any,
    ctxs: dict[str, ToolContext],
    batch: bool,
) -> L.GroupState:
    """Every specialist to its end (lockstep batch, or one member after another)."""

    def tools_for(case: L.CaseState) -> L.LocalTools:
        return L.LocalTools(arm2_server(ctxs[case.run_id]))

    if batch:
        path = state_path(folder, group)
        group = _load_or_new(path, group)
        L.run_batch_lockstep(group, path, client, tools_for, STEP)
        return group
    cases = []
    for case in group.cases:  # one group per member, so a failed request stops only that one
        path = folder / "stage1" / f"{case.run_id}.state.json"
        one = _load_or_new(path, dataclasses.replace(group, cases=[case]))
        try:
            L.run_messages(one, path, client, tools_for, STEP)
        except Exception as exc:  # noqa: BLE001 (the member fails; the others go on)
            if type(exc).__name__ in ("CostLimitExceeded", "OutOfCredit"):
                raise
            member = one.cases[0]
            if not member.done:  # a failure outside the request (e.g. applying the answer)
                member.done, member.finished_at = True, L._now()
                member.error = f"{type(exc).__name__}: {str(exc)[:300]}"
                one.save(path)
        cases.append(one.cases[0])
    return dataclasses.replace(group, cases=cases)


def specialist_lines(
    case: L.CaseState, v: ArmVariant, role: str
) -> tuple[list[ArmLine], str | None]:
    """A finished specialist's lines (parsed as arm 2's) and its error, if any."""
    if case.error:
        return [], case.error
    data = fenced_json(case.answer)
    if data is None:
        return [], "no JSON block in the final answer"
    parsed = parse_output(
        data,
        report_id=f"arm6-{MP.SUFFIX[role]}-{v.name}",
        arm=ARM,
        query=query_of(variant_query(v), v.protein_change),
        cancer_type=v.cancer_type,
    )
    return parsed.lines, None


# --------------------------------------------------------------------------- arm 6


def run_arm6(
    variants: Sequence[ArmVariant],
    client: Any,
    writer: Caller,
    *,
    run: int,
    run_label: str,
    batch: bool = False,
    max_turns: int = MP.MAX_TURNS,
    base_ctx: ToolContext | None = None,
    state_dir: Path | None = None,
) -> list[ArmResult]:
    """Run arm 6 for every variant: stage 1 (specialists), merge, stage 2 (writer)."""
    started = time.monotonic()
    base = base_ctx or ToolContext()
    members: dict[str, list[tuple[str, str]]] = {}  # item_id -> [(role, run_id)]
    ctxs: dict[str, ToolContext] = {}
    cases: list[L.CaseState] = []
    for v in variants:
        members[v.item_id] = []
        for role in roles_for(v):
            rid = member_run_id(run_label, v, role)
            ctxs[rid] = dataclasses.replace(base, run_id=rid, as_of=None)
            members[v.item_id].append((role, rid))
            cases.append(member_case(v, role, rid, max_turns))
    group = L.GroupState(
        group=f"{run_label}-stage1",
        backend="batch" if batch else "messages",
        model=MP.MODEL,
        system="",  # every member has its own system prompt
        cases=cases,
    )
    folder = state_dir or (paths.runs_dir() / run_label / "arm6" / f"run{run}")
    group = run_stage1(group, folder, client, ctxs, batch)
    stage1_s = round(time.monotonic() - started, 1)
    by_run = {c.run_id: c for c in group.cases}

    merged: dict[str, tuple[list[ArmLine], int]] = {}
    agents: dict[str, dict[str, Any]] = {}
    errors: dict[str, list[str]] = {}
    for v in variants:
        parts = []
        agents[v.item_id], errors[v.item_id] = {}, []
        for role, rid in members[v.item_id]:
            case = by_run[rid]
            lines, err = specialist_lines(case, v, role)
            parts.append((role, lines))
            agents[v.item_id][role] = member_summary(case, role, len(lines))
            if err:
                errors[v.item_id].append(f"{role}: {err}")
        merged[v.item_id] = merge_lines(parts)

    t1 = time.monotonic()
    requests = {v.item_id: writer_request(v, run, merged[v.item_id][0]) for v in variants}
    answers = writer.call_many(list(requests.values()))
    stage2_s = round(time.monotonic() - t1, 1)

    out = []
    for v in variants:
        lines, dropped = merged[v.item_id]
        res = answers[requests[v.item_id].custom_id]
        errs = list(errors[v.item_id])
        if res.error:
            errs.append(f"writer: {res.error}")
        data = {
            "evidence": [line.model_dump(mode="json") for line in lines],
            "sentences": (res.data or {}).get("sentences") or [],
        }
        report = parse_output(
            data,
            report_id=f"arm6-{v.name}",
            arm=ARM,
            query=query_of(variant_query(v), v.protein_change),
            cancer_type=v.cancer_type,
            errors=errs,
        )
        calls: dict[str, ToolCall] = {}
        for _, rid in members[v.item_id]:
            for call in logged_calls(ctxs[rid]):
                calls.setdefault(call.id, call)
        report.tool_calls = list(calls.values())
        report.models = [MP.MODEL]
        usage = [row for role, rid in members[v.item_id] for row in member_usage(by_run[rid], role)]
        usage.append(res.usage_row())
        out.append(
            ArmResult(
                arm=ARM,
                run=run,
                item_id=v.item_id,
                name=v.name,
                run_label=run_label,
                status="ok" if res.data is not None else "error",
                report=report.model_dump(mode="json"),
                usage=usage,
                seconds=round(time.monotonic() - started, 1),
                errors=report.errors,
                extra={
                    "prompt_sha256": MP.prompt_hashes(),
                    "agents": agents[v.item_id],
                    "writer": {
                        "prompt_sha256": MP.prompt_sha256("writer"),
                        "cost_usd": round(res.cost_usd, 6),
                        "cached": res.cached,
                        "stop": res.stop_reason or res.error,
                    },
                    "lines_merged": len(lines),
                    "lines_dropped_duplicate": dropped,
                    "turns": sum(a["turns"] for a in agents[v.item_id].values()),
                    "tool_uses": sum(a["tool_uses"] for a in agents[v.item_id].values()),
                    "cap_hits": sum(a["cap_hit"] for a in agents[v.item_id].values()),
                    "stage1_seconds": stage1_s,
                    "stage2_seconds": stage2_s,
                    "backend": "batch" if batch else "messages",
                },
            )
        )
    return out
