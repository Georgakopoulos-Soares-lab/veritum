"""Post hoc, exploratory: arm 11, "five specialists select, code writes".

- Stage 1: arm 6's five specialists (`multi_agent.roles_for`, tool subsets `multi_prompts.
  tools_of`, model, settings, turn cap), each with the selector prompt of
  `multi_selector_prompts` (arm 6's prompt up to its answer section + arm 9's answer section).
  Lockstep batch or one member after another, as arm 6's stage 1 (resumable from its state).
- Pool: the specialists' selections in arm 6's role order, deduplicated by record (the first
  specialist's selection is kept; duplicates counted).
- Render: arm 9's replay renderer (`selector.render`, `selector.build_report`), unchanged, on
  the union of the specialists' logged calls.
- Summary pipeline: arm 11 with the verifier (as arm 5) and arm 11a, the first summary (as arm 3),
  stored as arm number 12.
No writer. Nothing here changes arms 1-9.
"""

from __future__ import annotations

import dataclasses
import re
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from veritum import paths
from veritum.arms import api_loop as L
from veritum.arms import multi_prompts as MP
from veritum.arms import multi_selector_prompts as MS
from veritum.arms import selector as S
from veritum.arms.calls import safe_id
from veritum.arms.inputs import ArmVariant
from veritum.arms.multi_agent import member_usage, roles_for, state_path
from veritum.arms.notools import query_block
from veritum.arms.output import fenced_json
from veritum.arms.schema import ArmResult
from veritum.arms.tools_agent import arm2_server, logged_calls
from veritum.schemas.evidence import ToolCall
from veritum.tools.base import ToolContext

ARM = 11
ARM_FIRST = 12  # arm 11a: the first summary, before the verifier
ARM_LABELS = {ARM: "11", ARM_FIRST: "11a"}
STEP = "s14b-arm11"


def member_run_id(run_label: str, v: ArmVariant, role: str) -> str:
    return safe_id(f"{run_label}-{v.name}-{MP.SUFFIX[role]}")


def member_case(v: ArmVariant, role: str, run_id: str, max_turns: int) -> L.CaseState:
    return L.CaseState(
        run_id=run_id,
        case_id=v.item_id,
        model=MS.MODEL,
        prompt=MS.SPECIALIST_USER.format(query=query_block(v, with_sample=True)),
        system=MS.SYSTEMS[role],
        tools=list(MP.tools_of(role)),
        max_turns=max_turns,
    )


def _load_or_new(path: Path, group: L.GroupState) -> L.GroupState:
    if path.is_file():
        old = L.GroupState.load(path)
        if [c.run_id for c in old.cases] == [c.run_id for c in group.cases]:
            return old
    return group


def run_stage1(
    group: L.GroupState, folder: Path, client: Any, ctxs: dict[str, ToolContext], batch: bool
) -> L.GroupState:
    """Every specialist to its end (as arm 6's stage 1, under this arm's request-log step)."""

    def tools_for(case: L.CaseState) -> L.LocalTools:
        return L.LocalTools(arm2_server(ctxs[case.run_id]))

    if batch:
        path = state_path(folder, group)
        group = _load_or_new(path, group)
        L.run_batch_lockstep(group, path, client, tools_for, STEP)
        return group
    cases = []
    for case in group.cases:
        path = folder / "stage1" / f"{case.run_id}.state.json"
        one = _load_or_new(path, dataclasses.replace(group, cases=[case]))
        try:
            L.run_messages(one, path, client, tools_for, STEP)
        except Exception as exc:  # noqa: BLE001 (the member fails; the others go on)
            if type(exc).__name__ in ("CostLimitExceeded", "OutOfCredit"):
                raise
            member = one.cases[0]
            if not member.done:
                member.done, member.finished_at = True, L._now()
                member.error = f"{type(exc).__name__}: {str(exc)[:300]}"
                one.save(path)
        cases.append(one.cases[0])
    return dataclasses.replace(group, cases=cases)


def record_key(sel: S.Selection) -> str:
    """A selection's record across specialists: its record keys, else source family + ID."""
    keys = sorted(S.selection_keys(sel))
    if keys:
        return keys[0]
    rid = re.sub(r"\s+", "", sel.source_record_id).lower()
    return f"{S._family(sel.source)}:{rid}"


def pool(by_role: Sequence[tuple[str, Sequence[S.Selection]]]) -> tuple[list[S.Selection], int]:
    """The specialists' selections in role order, deduplicated by record across specialists
    (a specialist's own list is already deduplicated by `parse_selections`)."""
    owner: dict[str, str] = {}
    kept: list[S.Selection] = []
    dropped = 0
    for role, sels in by_role:
        for sel in sels:
            key = record_key(sel)
            if owner.get(key, role) != role:
                dropped += 1
                continue
            owner.setdefault(key, role)
            kept.append(sel)
    return kept, dropped


def member_summary(case: L.CaseState, role: str, selections: int, bad: int) -> dict[str, Any]:
    return {
        "prompt_sha256": MS.prompt_sha256(role),
        "turns": len(case.turns),
        "max_turns": case.max_turns,
        "cap_hit": (case.error or "").startswith("max_turns"),
        "tool_uses": sum(t.tool_uses for t in case.turns),
        "tool_run_id": case.run_id,
        "stop": case.error or "end_turn",
        "selections": selections,
        "malformed_selections": bad,
        "cost_usd": round(sum(u.cost_usd for u in member_usage(case, role)), 6),
    }


def run_arm11_lines(
    variants: Sequence[ArmVariant],
    client: Any,
    *,
    run: int,
    run_label: str,
    batch: bool = False,
    max_turns: int = MS.MAX_TURNS,
    base_ctx: ToolContext | None = None,
    state_dir: Path | None = None,
) -> list[ArmResult]:
    """Stage 1, pool and render for every variant; each result's report is the rendered
    VariantReport (no summary)."""
    started = time.monotonic()
    base = base_ctx or ToolContext()
    members: dict[str, list[tuple[str, str]]] = {}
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
        model=MS.MODEL,
        system="",
        cases=cases,
    )
    folder = state_dir or (paths.runs_dir() / run_label / "arm11" / f"run{run}")
    group = run_stage1(group, folder, client, ctxs, batch)
    by_run = {c.run_id: c for c in group.cases}
    out = []
    for v in variants:
        parts: list[tuple[str, list[S.Selection]]] = []
        agents: dict[str, dict[str, Any]] = {}
        errors: list[str] = []
        for role, rid in members[v.item_id]:
            case = by_run[rid]
            data = fenced_json(case.answer) if case.done and not case.error else None
            if case.error:
                errors.append(f"{role}: {case.error}")
            elif data is None:
                errors.append(f"{role}: no JSON block in the final answer")
            sels, bad = S.parse_selections(data)
            parts.append((role, sels))
            agents[role] = member_summary(case, role, len(sels), bad)
        pooled, duplicates = pool(parts)
        calls: dict[str, ToolCall] = {}
        for _, rid in members[v.item_id]:
            for call in logged_calls(ctxs[rid]):
                calls.setdefault(call.id, call)
        ctx = ctxs[members[v.item_id][0][1]]
        rendered = S.render(v, list(calls.values()), pooled, ctx)
        report = S.build_report(v, list(calls.values()), rendered, ctx)
        report = report.model_copy(
            update={"report_id": "arm11-" + report.report_id.removeprefix("arm9-")}
        )
        usage = [
            row.model_copy(update={"role": f"arm11-{role}"})
            for role, rid in members[v.item_id]
            for row in member_usage(by_run[rid], role)
        ]
        out.append(
            ArmResult(
                arm=ARM,
                run=run,
                item_id=v.item_id,
                name=v.name,
                run_label=run_label,
                status="ok" if pooled or not errors else "error",
                report=report.model_dump(mode="json"),
                usage=usage,
                seconds=round(time.monotonic() - started, 1),
                errors=errors,
                extra={
                    "stage": "lines",
                    "prompt_sha256": MS.prompt_hashes(),
                    "agents": agents,
                    "turns": sum(a["turns"] for a in agents.values()),
                    "max_turns": sum(a["max_turns"] for a in agents.values()),
                    "tool_uses": sum(a["tool_uses"] for a in agents.values()),
                    "cap_hits": sum(a["cap_hit"] for a in agents.values()),
                    "stop": "end_turn" if not errors else "; ".join(errors)[:300],
                    "selections": [dataclasses.asdict(s) for s in pooled],
                    "selections_before_dedup": sum(len(s) for _, s in parts),
                    "duplicates_across_specialists": duplicates,
                    "malformed_selections": sum(a["malformed_selections"] for a in agents.values()),
                    "dropped": rendered.dropped,
                    "gaps": rendered.gaps,
                    "rendered": rendered.rendered,
                    "resolved": dict(rendered.resolved),
                    "backend": "batch" if batch else "messages",
                },
            )
        )
    return out


def run_chunked(
    variants: Sequence[ArmVariant],
    client: Any,
    lines_dir: Path,
    *,
    chunk: int | None,
    progress: Any = print,
    **kw: Any,
) -> list[ArmResult]:
    """`run_arm11_lines` over chunks of `chunk` variants (one lockstep group each, so a turn's
    reservation stays within the label's ceiling), saving each result to
    `lines_dir/<name>.json`; a chunk whose results are all saved is read back, not re-run."""
    from veritum.arms.runner import arm6_chunks

    lines_dir.mkdir(parents=True, exist_ok=True)
    out: list[ArmResult] = []
    for part in arm6_chunks(variants, chunk):
        files = [lines_dir / f"{v.name}.json" for v in part]
        if all(f.is_file() for f in files):
            out += [ArmResult.model_validate_json(f.read_text("utf-8")) for f in files]
            continue
        progress(f"specialists: {len(part)} variants from {part[0].name}")
        done = run_arm11_lines(part, client, **kw)
        for r in done:
            (lines_dir / f"{r.name}.json").write_text(r.model_dump_json(indent=1) + "\n", "utf-8")
        out += done
    return out


def relabel(results: Sequence[ArmResult], arm: int, lines: Sequence[ArmResult]) -> list[ArmResult]:
    """The summary pipeline's arm-5/arm-3 results as arm 11/11a (11a stored as 12)."""
    by_item = {r.item_id: r for r in lines}
    out = []
    for r in results:
        src = by_item.get(r.item_id)
        extra = {
            **r.extra,
            "collected_from": f"arm11-lines/run{r.run}",
            "arm_label": ARM_LABELS[arm],
        }
        if src is not None:
            extra["selector"] = {
                k: src.extra.get(k) for k in ("turns", "tool_uses", "cap_hits", "stop")
            }
        out.append(r.model_copy(update={"arm": arm, "extra": extra}))
    return out


def summarize(
    lines: Sequence[ArmResult],
    *,
    run: int,
    label: str,
    label_first: str,
    batch: bool,
    max_usd: float | None,
) -> tuple[list[ArmResult], list[ArmResult]]:
    """Arm 11 (summary pipeline with the verifier) and 11a (first summary from arm 11's cached
    summarizer answer); a report with no line gets no summary call."""
    from veritum.arms.system_arms import run_summary_arm
    from veritum.summary.pipeline import make_caller as s5_caller

    usable = [
        r if (r.report or {}).get("lines") else r.model_copy(update={"status": "error"})
        for r in lines
    ]
    caller = s5_caller(label, cache=False, batch=batch, max_usd=max_usd)
    full = run_summary_arm(5, usable, run=run, run_label=label, cache=False, caller=caller)
    caller_a = s5_caller(label_first, cache=True, batch=batch, max_usd=max_usd)
    first = run_summary_arm(3, usable, run=run, run_label=label_first, cache=True, caller=caller_a)
    return relabel(full, ARM, lines), relabel(first, ARM_FIRST, lines)
