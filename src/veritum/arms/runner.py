"""Run the five arms on the same variants, run by run (`veritum arms run`).

Per run k (1, 2, 3, ...), in this order:
1. arm 4: the collector on every variant (always run when arm 3, 4 or 5 is asked: arms 3 and 5
   summarize this run's own reports);
2. arm 5: the summary pipeline with the verifier, fresh samples (`cache=False`);
3. arm 3: the summary pipeline without the verifier. When arm 5 ran in the same run, arm 3 reads the
   cache (`cache=True`), so its first summary is arm 5's fresh first summary of run k: arms 3 and
   5 differ only in the verifier. Without arm 5 in the run, arm 3 samples fresh;
4. arm 1 (one call per variant, fresh) and arm 2 (agent loop, fresh);
5. arm 6 (exploratory: five specialist agent loops, then one writer call; fresh).

Run labels (request-log run ids): `<prefix>-arm<n>-r<k>`, one per arm and run, so a per-run
cost limit (`max_usd`) applies to each arm and run. `max_total_usd` stops before an arm when
the charged cost in the request log under `<prefix>-` has reached it.
"""

from __future__ import annotations

import json
import sqlite3
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from veritum.arms.inputs import ArmVariant
from veritum.arms.schema import ArmResult, save_result
from veritum.arms.system_arms import batch_summary, run_arm4, run_summary_arm


class CostLimitReached(RuntimeError):
    """The run prefix's charged cost reached its limit."""


def prefix_cost(prefix: str, ledger_path: Path | None = None) -> float:
    """Charged dollars (plus open reservations) in the request log under run ids `<prefix>` and
    `<prefix>-*`."""
    from veritum.llm.costs import load_cost_config

    path = ledger_path or load_cost_config().resolved_ledger_path()
    if not path.is_file():
        return 0.0
    con = sqlite3.connect(path)
    try:
        row = con.execute(
            "SELECT COALESCE(SUM(CASE WHEN status = 'reserved' THEN reserved_usd "
            "ELSE COALESCE(cost_usd, 0) END), 0) FROM requests WHERE run_id = ? OR run_id LIKE ?",
            (prefix, f"{prefix}-%"),
        ).fetchone()
    finally:
        con.close()
    return float(row[0] or 0.0)


@dataclass
class ArmRun:
    """Options of one `run_arms` call."""

    out_dir: Path
    prefix: str
    arms: tuple[int, ...] = (1, 2, 3, 4, 5)
    runs: tuple[int, ...] = (1,)
    batch: bool = False  # arms 1, 3 and 5: Message Batches
    arm2_batch: bool = False  # arm 2: the lockstep batch backend (one batch per turn)
    arm6_batch: bool = False  # arm 6: specialists on the lockstep batch backend
    # Arm 6: variants per chunk (one lockstep group and one writer batch each), so the
    # request log reserves one chunk's worst case at a time; None: all variants at once.
    arm6_chunk: int | None = None
    max_usd: float | None = None  # per run label
    max_total_usd: float | None = None  # for everything under the prefix
    max_turns: int = 25
    # Run k -> arms (overrides `arms` for that run; the pilot runs arms 1-3 once, arm 5 twice).
    arms_by_run: dict[int, tuple[int, ...]] = field(default_factory=dict)
    progress: Callable[[str], None] = print

    def label(self, arm: int, run: int) -> str:
        return f"{self.prefix}-arm{arm}-r{run}"

    def arms_for(self, run: int) -> tuple[int, ...]:
        return self.arms_by_run.get(run, self.arms)


def _check_cost(opts: ArmRun, before: str) -> None:
    if opts.max_total_usd is None:
        return
    spent = prefix_cost(opts.prefix)
    if spent >= opts.max_total_usd:
        raise CostLimitReached(
            f"cost under {opts.prefix}- is ${spent:.2f}, at the ${opts.max_total_usd:.2f} limit; "
            f"stopped before {before}"
        )


def _save(opts: ArmRun, results: Sequence[ArmResult]) -> None:
    for r in results:
        save_result(opts.out_dir, r)


def plan_summary(
    variants: Sequence[ArmVariant],
    prefix: str,
    arms_by_run: dict[int, tuple[int, ...]],
    batch: bool = False,
    arm2_batch: bool = False,
    arm6_batch: bool = False,
) -> dict[str, Any]:
    """What `run_arms` would do, without doing it (`veritum arms run --dry-run`): per run, the
    arms in `run_arms`' order, each with its run label and its LLM requests per stage (upper
    bounds where a stage runs only for some variants). Calls nothing, writes nothing."""
    n = len(variants)
    stages: dict[int, dict[str, Any]] = {
        4: {"collector_runs": n, "llm_requests": 0},
        5: {"summarizer": n, "verifier": n, "revision_at_most": n},
        3: {"summarizer": n, "revision_at_most": n},
        1: {"requests": n},
        2: {"agent_loops": n, "turns_at_most_each": 25},
        6: {
            "specialist_loops_at_most": 5 * n,
            "turns_at_most_each": 25,
            "writer": n,
        },
    }
    runs: dict[str, Any] = {}
    for run, arms in sorted(arms_by_run.items()):
        steps = []
        order = ([4] if {3, 4, 5} & set(arms) else []) + [a for a in (5, 3, 1, 2, 6) if a in arms]
        for arm in order:
            step: dict[str, Any] = {"arm": arm, "label": f"{prefix}-arm{arm}-r{run}"}
            step.update(stages[arm])
            if arm == 3:
                step["first_summary"] = (
                    "arm 5's of this run (cache)" if 5 in arms else "fresh (no arm 5 in this run)"
                )
            if arm in (1, 3, 5):
                step["mode"] = "message_batches" if batch else "messages"
            if arm == 2:
                step["mode"] = "lockstep_batches" if arm2_batch else "messages"
            if arm == 6:
                step["mode"] = "lockstep_batches" if arm6_batch else "messages"
                step["writer_mode"] = "message_batches" if batch else "messages"
            steps.append(step)
        runs[str(run)] = steps
    return {
        "variants": n,
        "first": [v.item_id for v in variants[:3]],
        "cancer_types": dict(sorted(Counter(v.cancer_type for v in variants).items())),
        "runs": runs,
        "calls_made": 0,
    }


def arm6_chunks(variants: Sequence[ArmVariant], size: int | None) -> list[list[ArmVariant]]:
    """Arm 6's variants in chunks of `size` (None or 0: one chunk), in order."""
    if not variants:
        return []
    step = size or len(variants)
    return [list(variants[k : k + step]) for k in range(0, len(variants), step)]


def saved_results(
    out_dir: Path, arm: int, run: int, variants: Sequence[ArmVariant]
) -> list[ArmResult] | None:
    """The saved results of every variant of a chunk, or None when any is missing."""
    from veritum.arms.schema import result_path

    out = []
    for v in variants:
        path = result_path(out_dir, arm, run, v.name)
        if not path.is_file():
            return None
        out.append(ArmResult.model_validate_json(path.read_text("utf-8")))
    return out


def run_arms(variants: Sequence[ArmVariant], opts: ArmRun) -> dict[str, Any]:
    """Run the arms; results in `<out_dir>/arm<n>/run<k>/<name>.json`. Returns a summary."""
    from veritum.arms.calls import guarded_client, make_caller
    from veritum.arms.notools import run_arm1
    from veritum.arms.tools_agent import run_arm2

    summary: dict[str, Any] = {"variants": [v.item_id for v in variants], "runs": {}}
    for run in opts.runs:
        arms = opts.arms_for(run)
        done: dict[int, list[ArmResult]] = {}
        if {3, 4, 5} & set(arms):
            opts.progress(f"run {run}: arm 4 (collector)")
            done[4] = run_arm4(variants, run=run, run_label=opts.label(4, run))
            _save(opts, done[4])
            path = opts.out_dir / "arm4" / f"run{run}" / "batch_summary.json"
            path.write_text(json.dumps(batch_summary(done[4]), indent=2) + "\n", "utf-8")
        for arm in (5, 3):
            if arm not in arms:
                continue
            _check_cost(opts, f"arm {arm} run {run}")
            opts.progress(f"run {run}: arm {arm}")
            cache = arm == 3 and 5 in arms
            label = opts.label(arm, run)
            from veritum.summary.pipeline import make_caller as s5_caller

            caller = s5_caller(label, cache=cache, batch=opts.batch, max_usd=opts.max_usd)
            done[arm] = run_summary_arm(
                arm, done[4], run=run, run_label=label, cache=cache, caller=caller
            )
            _save(opts, done[arm])
        if 1 in arms:
            _check_cost(opts, f"arm 1 run {run}")
            opts.progress(f"run {run}: arm 1")
            label = opts.label(1, run)
            caller1 = make_caller(label, cache=False, batch=opts.batch, max_usd=opts.max_usd)
            done[1] = run_arm1(variants, caller1, run=run, run_label=label)
            _save(opts, done[1])
        if 2 in arms:
            _check_cost(opts, f"arm 2 run {run}")
            opts.progress(f"run {run}: arm 2")
            label = opts.label(2, run)
            done[2] = run_arm2(
                variants,
                guarded_client(label, opts.max_usd),
                run=run,
                run_label=label,
                batch=opts.arm2_batch,
                max_turns=opts.max_turns,
            )
            _save(opts, done[2])
        if 6 in arms:
            from veritum.arms.multi_agent import run_arm6

            _check_cost(opts, f"arm 6 run {run}")
            opts.progress(f"run {run}: arm 6")
            label = opts.label(6, run)
            client6 = guarded_client(label, opts.max_usd)
            writer = make_caller(
                label, cache=False, batch=opts.batch, max_usd=opts.max_usd, client=client6
            )
            done[6] = []
            for chunk in arm6_chunks(variants, opts.arm6_chunk):
                saved = saved_results(opts.out_dir, 6, run, chunk)
                if saved is not None:  # a chunk finished before an interruption
                    done[6] += saved
                    continue
                opts.progress(f"run {run}: arm 6, {len(chunk)} variants from {chunk[0].name}")
                part = run_arm6(
                    chunk,
                    client6,
                    writer,
                    run=run,
                    run_label=label,
                    batch=opts.arm6_batch,
                    max_turns=opts.max_turns,
                )
                _save(opts, part)
                done[6] += part
        summary["runs"][str(run)] = {
            str(a): {
                "ok": sum(r.status == "ok" for r in rs),
                "errors": sum(r.status == "error" for r in rs),
                "cost_usd": round(sum(u.cost_usd for r in rs for u in r.usage), 4),
            }
            for a, rs in sorted(done.items())
        }
    summary["cost_under_prefix_usd"] = round(prefix_cost(opts.prefix), 4)
    opts.out_dir.mkdir(parents=True, exist_ok=True)
    path = opts.out_dir / "run_summary.json"
    if path.is_file():  # several calls into one folder (e.g. run 1, then runs 2 and 3)
        old = json.loads(path.read_text("utf-8"))
        summary["runs"] = {**old.get("runs", {}), **summary["runs"]}
    path.write_text(json.dumps(summary, indent=2) + "\n", "utf-8")
    return summary
