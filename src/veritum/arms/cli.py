"""`veritum arms run`: the five arms on the dev slice, the pilot slice, and in the main test runs
the test slice and the correctness sets.

    veritum arms run --slice dev --ids A,B,C --plan dev --out runs/s6-dev/arms --prefix s6-dev
    veritum arms run --slice pilot --allow-pilot --plan pilot --batch-api --prefix s7-pilot ...
    veritum arms run --slice test --confirm-test-slice --plan full --batch-api --arm2-batch ...
    veritum arms run --slice horak --plan correctness --batch-api --arm2-batch ...
    veritum arms run --slice heldout --heldout-scope all --plan correctness ...

Plans: `dev` and `full` run every arm in runs 1-3; `pilot` runs arms 1-5 in run 1 and arms 3-5
in run 2; `heldout` (the held-out dev check; not the time-held-out set) runs arms 3-5 in runs
1 and 2; `correctness` (the Horak and time-held-out sets) runs arms 1, 2 and 4 once. Arm 3 is
in every run in which arm 5 runs (from that run's arm-5 first summary, before the
verifier). `--arms` and `--runs` override the plan. Arm 6 (multi-agent, exploratory) runs
only when asked by `--arm 6` (`--arm6-batch`: its specialists on the lockstep batch backend).

The test slice loads only with `--confirm-test-slice`. `--dry-run` loads the variants, prints the
plan (variants, arms per run, run labels, LLM requests per stage) and calls nothing, writes
nothing. A real run writes `<out>/inputs.jsonl` first: one row per variant with, for the
correctness sets, the items it came from (for scoring).
"""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path
from typing import Annotated

import typer

arms_app = typer.Typer(help="Comparison arms.", no_args_is_help=True)

PLANS: dict[str, dict[int, tuple[int, ...]]] = {
    "dev": {1: (1, 2, 3, 4, 5), 2: (1, 2, 3, 4, 5), 3: (1, 2, 3, 4, 5)},
    "full": {1: (1, 2, 3, 4, 5), 2: (1, 2, 3, 4, 5), 3: (1, 2, 3, 4, 5)},
    "pilot": {1: (1, 2, 3, 4, 5), 2: (3, 4, 5)},
    # Held-out dev check: the full system twice (stop signal 4), arm 3 in both runs.
    "heldout": {1: (3, 4, 5), 2: (3, 4, 5)},
    # The correctness sets (Horak, time-held-out): each arm's own evidence once; arms 3 and
    # 5 would score arm 4's evidence, so they are not run.
    "correctness": {1: (1, 2, 4)},
}
SLICE_NAMES = ("dev", "pilot", "test", "horak", "heldout")


def _ints(text: str | None) -> tuple[int, ...]:
    return tuple(int(x) for x in text.split(",") if x.strip()) if text else ()


@arms_app.command("run")
def run_command(
    out: Annotated[Path, typer.Option(help="Output folder (arm<n>/run<k>/<variant>.json)")],
    prefix: Annotated[str, typer.Option(help="Run-label prefix (labels <prefix>-arm<n>-r<k>)")],
    slice_name: Annotated[
        str, typer.Option("--slice", help="dev, pilot, test, horak or heldout")
    ] = "dev",
    ids: Annotated[str | None, typer.Option(help="Comma-separated TSV ids or item ids")] = None,
    plan: Annotated[str, typer.Option(help="dev, pilot, full, heldout or correctness")] = "dev",
    arms: Annotated[
        str | None, typer.Option("--arms", "--arm", help="Override: arms, e.g. 1,2,3 (or 6)")
    ] = None,
    runs: Annotated[str | None, typer.Option(help="Override: runs, e.g. 1 or 2,3")] = None,
    allow_pilot: Annotated[
        bool, typer.Option("--allow-pilot", help="The pilot and its one re-check")
    ] = False,
    confirm_test_slice: Annotated[
        bool,
        typer.Option("--confirm-test-slice", help="Test runs only: load the sealed test slice"),
    ] = False,
    heldout_scope: Annotated[
        str, typer.Option(help="Time-held-out set: all, or scorable (items with a class)")
    ] = "all",
    dry_run: Annotated[
        bool, typer.Option("--dry-run", help="Print the plan; no tool or LLM call, no files")
    ] = False,
    batch_api: Annotated[
        bool, typer.Option("--batch-api", help="Message Batches for arms 1, 3 and 5")
    ] = False,
    arm2_batch: Annotated[
        bool, typer.Option("--arm2-batch", help="Arm 2 on the lockstep batch backend")
    ] = False,
    arm6_batch: Annotated[
        bool, typer.Option("--arm6-batch", help="Arm 6 specialists on the lockstep batch backend")
    ] = False,
    arm6_chunk: Annotated[
        int | None, typer.Option(help="Arm 6: variants per chunk (default all)")
    ] = None,
    max_usd: Annotated[
        float | None, typer.Option(help="Cost limit per run label (dollars)")
    ] = None,
    max_total_usd: Annotated[
        float | None, typer.Option(help="Stop when the cost under the prefix reaches this")
    ] = None,
    max_turns: Annotated[int, typer.Option(help="Arm 2 turn cap (arm 6: per agent)")] = 25,
) -> None:
    """Run the arms and save one ArmResult per arm, run and variant."""
    from veritum.arms.inputs import load_slice
    from veritum.arms.runner import ArmRun, plan_summary, run_arms
    from veritum.arms.sets import SETS, load_set

    if plan not in PLANS:
        raise typer.BadParameter(f"plan must be one of {', '.join(PLANS)}")
    if slice_name not in SLICE_NAMES:
        raise typer.BadParameter(f"--slice must be one of {', '.join(SLICE_NAMES)}")
    wanted = [i.strip() for i in (ids or "").split(",") if i.strip()]
    loaded = None
    if slice_name in SETS:
        loaded = load_set(slice_name, wanted, heldout_scope=heldout_scope)
        variants = loaded.variants
    else:
        variants = load_slice(
            slice_name, wanted, allow_pilot=allow_pilot, confirm_test=confirm_test_slice
        )
    by_run = dict(PLANS[plan])
    run_list = _ints(runs) or tuple(by_run)
    if arms:
        by_run = dict.fromkeys(run_list, _ints(arms))
    if dry_run:
        arms_by_run = {k: v for k, v in by_run.items() if k in run_list}
        summary = plan_summary(variants, prefix, arms_by_run, batch_api, arm2_batch, arm6_batch)
        summary["slice"] = slice_name
        if loaded is not None:
            summary["set_counts"] = loaded.counts
            summary["not_run"] = loaded.skipped
        typer.echo(json.dumps(summary, indent=2))
        return
    out.mkdir(parents=True, exist_ok=True)
    rows = (
        loaded.input_rows()
        if loaded is not None
        else [{"set": slice_name, **dataclasses.asdict(v)} for v in variants]
    )
    (out / "inputs.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), "utf-8")
    opts = ArmRun(
        out_dir=out,
        prefix=prefix,
        runs=run_list,
        batch=batch_api,
        arm2_batch=arm2_batch,
        arm6_batch=arm6_batch,
        arm6_chunk=arm6_chunk,
        max_usd=max_usd,
        max_total_usd=max_total_usd,
        max_turns=max_turns,
        arms_by_run={k: v for k, v in by_run.items() if k in run_list},
        progress=typer.echo,
    )
    typer.echo(json.dumps(run_arms(variants, opts), indent=2))


@arms_app.command("resummarize")
def resummarize_command(
    from_dir: Annotated[Path, typer.Option(help="Saved arms folder (e.g. runs/s9-test/arms)")],
    out: Annotated[Path, typer.Option(help="Output folder (arm<n>/run<k>/<variant>.json)")],
    prefix: Annotated[str, typer.Option(help="Run-label prefix (e.g. s10b-gemini)")],
    seed: Annotated[int, typer.Option(help="Seed of the random subset (recorded)")],
    model: Annotated[str, typer.Option(help="Summary model")] = "gemini-4-carbon",
    n: Annotated[int, typer.Option(help="Reports drawn")] = 50,
    run: Annotated[int, typer.Option(help="Run of the saved arm-4 reports")] = 1,
    arms: Annotated[str, typer.Option(help="Summary arms (5 first)")] = "5,3",
    max_usd: Annotated[float, typer.Option(help="Stop at this cost under the prefix")] = 6.0,
    gemini_deadline: Annotated[
        str, typer.Option(help="Batch deadline: HH:MM America/Chicago or ISO")
    ] = "17:30",
    read_sdk_keys: Annotated[
        bool,
        typer.Option(
            "--read-sdk-keys", help="Also read answers cached under the SDK-processed key"
        ),
    ] = False,
    dry_run: Annotated[
        bool, typer.Option("--dry-run", help="Print the subset and plan; nothing sent or written")
    ] = False,
) -> None:
    """Summary-model robustness check: arms 5 and 3 again with another summary model on saved arm-4
    reports (no collector run)."""
    from veritum.arms.robustness import Resummarize, gemini_ledger_path, run_resummarize, select
    from veritum.arms.runner import prefix_cost
    from veritum.scoring.gemini_judge import parse_deadline
    from veritum.summary.gemini_caller import check_deadline
    from veritum.summary.pipeline import check_model

    check_model(model)
    if not model.startswith("gemini-"):
        raise typer.BadParameter("resummarize is for another model than the frozen one")
    deadline = parse_deadline(gemini_deadline)
    opts = Resummarize(
        from_dir=from_dir,
        out_dir=out,
        prefix=prefix,
        model=model,
        seed=seed,
        n=n,
        run=run,
        arms=_ints(arms),
        max_usd=max_usd,
        deadline=deadline,
        read_sdk_keys=read_sdk_keys,
        progress=typer.echo,
    )
    if dry_run:
        sel = select(opts)
        plan = sel.record(opts)
        plan.update(
            labels=[opts.label(a) for a in (5, 3) if a in opts.arms],
            deadline=deadline.isoformat(),
            cost_under_prefix_usd=round(prefix_cost(prefix, gemini_ledger_path()), 6),
            calls_made=0,
        )
        typer.echo(json.dumps(plan, indent=2))
        return
    check_deadline(deadline)
    typer.echo(json.dumps(run_resummarize(opts), indent=2))


@arms_app.command("hybrid")
def hybrid_command(
    kind: Annotated[str, typer.Option(help="6v (arm 7: arm 6 + summary verifier) or cw (arm 8)")],
    from_dir: Annotated[
        Path, typer.Option(help="Saved arms folder with arm6/run<k> (6v) or arm4/run<k> (cw)")
    ],
    out: Annotated[Path, typer.Option(help="Output folder (arm<n>/run<k>/<variant>.json)")],
    prefix: Annotated[str, typer.Option(help="Run-label prefix (labels <prefix>-arm<n>-r<k>)")],
    run: Annotated[int, typer.Option(help="Run of the saved outputs")] = 1,
    subset: Annotated[
        Path | None, typer.Option(help="TSV whose first column lists the item ids to use")
    ] = None,
    ids: Annotated[str | None, typer.Option(help="Comma-separated item ids or names")] = None,
    batch_api: Annotated[bool, typer.Option("--batch-api", help="Message Batches")] = False,
    max_usd: Annotated[
        float | None, typer.Option(help="Cost limit per run label (dollars)")
    ] = None,
    dry_run: Annotated[
        bool, typer.Option("--dry-run", help="Print the plan; nothing sent or written")
    ] = False,
) -> None:
    """Post hoc: hybrid arms from saved outputs, no tool call. 6v: arm 6's summary through
    the summary pipeline's rule checks, verifier and one revision round (arm 7). cw: arm 4's lines
    through arm 6's writer (arm 8)."""
    from veritum.arms import hybrids as H
    from veritum.arms.calls import make_caller as writer_caller
    from veritum.arms.schema import load_results, save_result
    from veritum.summary.pipeline import make_caller as s5_caller

    if kind not in ("6v", "cw"):
        raise typer.BadParameter("--kind must be 6v or cw")
    source_arm, arm = (6, H.ARM_6V) if kind == "6v" else (4, H.ARM_CW)
    keep: set[str] = set()
    if subset is not None:
        rows = subset.read_text("utf-8").splitlines()[1:]
        keep |= {r.split("\t")[0] for r in rows if r.strip()}
    keep |= {i.strip() for i in (ids or "").split(",") if i.strip()}
    saved = [
        r
        for r in load_results(from_dir)
        if r.arm == source_arm
        and r.run == run
        and (not keep or r.item_id in keep or r.name in keep)
    ]
    label = f"{prefix}-arm{arm}-r{run}"
    sentences = sum(len((r.report or {}).get("summary") or []) for r in saved)
    plan = {
        "kind": kind,
        "arm": arm,
        "label": label,
        "source": f"{from_dir}/arm{source_arm}/run{run}",
        "reports": len(saved),
        "source_summary_sentences": sentences,
        "errors_in_source": sum(r.status != "ok" for r in saved),
        "batch": batch_api,
    }
    if dry_run or not saved:
        typer.echo(json.dumps({**plan, "calls_made": 0}, indent=2))
        return
    if kind == "6v":
        caller = s5_caller(label, cache=False, batch=batch_api, max_usd=max_usd)
        results = H.run_6v(saved, caller, run=run, run_label=label)
    else:
        variants = H.load_variants(from_dir / "inputs.jsonl")
        writer = writer_caller(label, cache=False, batch=batch_api, max_usd=max_usd)
        results = H.run_cw(saved, variants, writer, run=run, run_label=label)
    for r in results:
        save_result(out, r)
    plan.update(
        ok=sum(r.status == "ok" for r in results),
        errors=sum(r.status != "ok" for r in results),
        cost_usd=round(sum(u.cost_usd for r in results for u in r.usage), 4),
        sentences_out=sum(len((r.report or {}).get("summary") or []) for r in results),
    )
    typer.echo(json.dumps(plan, indent=2))


@arms_app.command("selector")
def selector_command(
    out: Annotated[Path, typer.Option(help="Output folder (arm9 = 9, arm10 = 9a; lines/)")],
    prefix: Annotated[str, typer.Option(help="Label prefix (s14-...)")],
    slice_name: Annotated[str, typer.Option("--slice", help="dev or test")] = "dev",
    ids: Annotated[str | None, typer.Option(help="Comma-separated TSV ids or item ids")] = None,
    subset: Annotated[
        Path | None, typer.Option(help="TSV whose first column lists the item ids to use")
    ] = None,
    confirm_test_slice: Annotated[
        bool, typer.Option("--confirm-test-slice", help="Load the sealed test slice")
    ] = False,
    run: Annotated[int, typer.Option(help="Run number")] = 1,
    agent_batch: Annotated[
        bool, typer.Option("--agent-batch", help="Selector on the lockstep batch backend")
    ] = False,
    batch_api: Annotated[
        bool, typer.Option("--batch-api", help="Summary stages as Message Batches")
    ] = False,
    max_usd: Annotated[
        float | None, typer.Option(help="Cost limit per run label (dollars)")
    ] = None,
    max_turns: Annotated[int, typer.Option(help="Selector turn cap (arm 2's)")] = 25,
    lines_only: Annotated[
        bool, typer.Option("--lines-only", help="Selector and render only; no summary call")
    ] = False,
    from_lines: Annotated[
        bool, typer.Option("--from-lines", help="Reuse saved <out>/lines (no selector call)")
    ] = False,
    dry_run: Annotated[
        bool, typer.Option("--dry-run", help="Print the plan; nothing sent or written")
    ] = False,
) -> None:
    """Post hoc: arm 9, agent selects records and code writes the lines, then the summary (arm 9,
    with the verifier) and its first summary (arm 9a, saved as arm 10)."""
    from veritum.arms import selector as S
    from veritum.arms import selector_prompts as SP
    from veritum.arms.calls import guarded_client
    from veritum.arms.inputs import load_slice
    from veritum.arms.schema import ArmResult, save_result

    if slice_name not in ("dev", "test"):
        raise typer.BadParameter("--slice must be dev or test")
    wanted = [i.strip() for i in (ids or "").split(",") if i.strip()]
    variants = load_slice(slice_name, wanted, confirm_test=confirm_test_slice)
    if subset is not None:
        keep = {r.split("\t")[0] for r in subset.read_text("utf-8").splitlines()[1:] if r.strip()}
        variants = [v for v in variants if v.item_id in keep or v.name in keep]
    labels = {
        "selector": f"{prefix}-arm9sel-r{run}",
        "arm9": f"{prefix}-arm9-r{run}",
        "arm9a": f"{prefix}-arm9a-r{run}",
    }
    plan = {
        "slice": slice_name,
        "variants": len(variants),
        "run": run,
        "labels": labels,
        "prompt_sha256": SP.prompt_sha256(),
        "agent_batch": agent_batch,
        "batch_api": batch_api,
        "lines_only": lines_only,
        "from_lines": from_lines,
    }
    if dry_run or not variants:
        typer.echo(json.dumps({**plan, "calls_made": 0}, indent=2))
        return
    lines_dir = out / "lines" / f"run{run}"
    if from_lines:
        lines = [
            ArmResult.model_validate_json((lines_dir / f"{v.name}.json").read_text("utf-8"))
            for v in variants
        ]
    else:
        out.mkdir(parents=True, exist_ok=True)
        rows = [{"set": slice_name, **dataclasses.asdict(v)} for v in variants]
        (out / "inputs.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), "utf-8")
        lines = S.run_selector(
            variants,
            guarded_client(labels["selector"], max_usd),
            run=run,
            run_label=labels["selector"],
            batch=agent_batch,
            max_turns=max_turns,
        )
        lines_dir.mkdir(parents=True, exist_ok=True)
        for r in lines:
            (lines_dir / f"{r.name}.json").write_text(r.model_dump_json(indent=1) + "\n", "utf-8")
    plan["selector_ok"] = sum(r.status == "ok" for r in lines)
    plan["selector_cost_usd"] = round(sum(u.cost_usd for r in lines for u in r.usage), 4)
    plan["lines"] = sum(len((r.report or {}).get("lines") or []) for r in lines)
    if not lines_only:
        full, first = S.summarize(
            lines,
            run=run,
            label=labels["arm9"],
            label_first=labels["arm9a"],
            batch=batch_api,
            max_usd=max_usd,
        )
        for r in [*full, *first]:
            save_result(out, r)
        for name, rs in (("arm9", full), ("arm9a", first)):
            plan[f"{name}_ok"] = sum(r.status == "ok" for r in rs)
            plan[f"{name}_cost_usd"] = round(sum(u.cost_usd for r in rs for u in r.usage), 4)
    typer.echo(json.dumps(plan, indent=2))


@arms_app.command("multi-selector")
def multi_selector_command(
    out: Annotated[Path, typer.Option(help="Output folder (arm11 = 11, arm12 = 11a; lines/)")],
    prefix: Annotated[str, typer.Option(help="Label prefix (s14b-...)")],
    slice_name: Annotated[str, typer.Option("--slice", help="dev or test")] = "dev",
    ids: Annotated[str | None, typer.Option(help="Comma-separated TSV ids or item ids")] = None,
    subset: Annotated[
        Path | None, typer.Option(help="TSV whose first column lists the item ids to use")
    ] = None,
    confirm_test_slice: Annotated[
        bool, typer.Option("--confirm-test-slice", help="Load the sealed test slice")
    ] = False,
    run: Annotated[int, typer.Option(help="Run number")] = 1,
    agent_batch: Annotated[
        bool, typer.Option("--agent-batch", help="Specialists on the lockstep batch backend")
    ] = False,
    batch_api: Annotated[
        bool, typer.Option("--batch-api", help="Summary stages as Message Batches")
    ] = False,
    max_usd: Annotated[
        float | None, typer.Option(help="Cost limit per run label (dollars)")
    ] = None,
    max_turns: Annotated[int, typer.Option(help="Turn cap per specialist (arm 6's)")] = 25,
    chunk: Annotated[
        int | None, typer.Option(help="Variants per lockstep chunk (default: all at once)")
    ] = None,
    lines_only: Annotated[
        bool, typer.Option("--lines-only", help="Specialists and render only; no summary call")
    ] = False,
    from_lines: Annotated[
        bool, typer.Option("--from-lines", help="Reuse saved <out>/lines (no specialist call)")
    ] = False,
    dry_run: Annotated[
        bool, typer.Option("--dry-run", help="Print the plan; nothing sent or written")
    ] = False,
) -> None:
    """Post hoc: arm 11, arm 6's five specialists select records and code writes the
    lines, then the summary (arm 11, with the verifier) and its first summary (arm 11a, saved as
    12)."""
    from veritum.arms import multi_selector as M11
    from veritum.arms import multi_selector_prompts as MS
    from veritum.arms.calls import guarded_client
    from veritum.arms.inputs import load_slice
    from veritum.arms.schema import ArmResult, save_result

    if slice_name not in ("dev", "test"):
        raise typer.BadParameter("--slice must be dev or test")
    wanted = [i.strip() for i in (ids or "").split(",") if i.strip()]
    variants = load_slice(slice_name, wanted, confirm_test=confirm_test_slice)
    if subset is not None:
        keep = {r.split("\t")[0] for r in subset.read_text("utf-8").splitlines()[1:] if r.strip()}
        variants = [v for v in variants if v.item_id in keep or v.name in keep]
    labels = {
        "specialists": f"{prefix}-arm11sel-r{run}",
        "arm11": f"{prefix}-arm11-r{run}",
        "arm11a": f"{prefix}-arm11a-r{run}",
    }
    plan = {
        "slice": slice_name,
        "variants": len(variants),
        "run": run,
        "labels": labels,
        "prompt_sha256": MS.prompt_hashes(),
        "agent_batch": agent_batch,
        "batch_api": batch_api,
        "lines_only": lines_only,
        "from_lines": from_lines,
    }
    if dry_run or not variants:
        typer.echo(json.dumps({**plan, "calls_made": 0}, indent=2))
        return
    lines_dir = out / "lines" / f"run{run}"
    if from_lines:
        lines = [
            ArmResult.model_validate_json((lines_dir / f"{v.name}.json").read_text("utf-8"))
            for v in variants
        ]
    else:
        out.mkdir(parents=True, exist_ok=True)
        rows = [{"set": slice_name, **dataclasses.asdict(v)} for v in variants]
        (out / "inputs.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), "utf-8")
        lines = M11.run_chunked(
            variants,
            guarded_client(labels["specialists"], max_usd),
            lines_dir,
            chunk=chunk,
            run=run,
            run_label=labels["specialists"],
            batch=agent_batch,
            max_turns=max_turns,
            progress=typer.echo,
        )
    plan["specialists_ok"] = sum(r.status == "ok" for r in lines)
    plan["specialists_cost_usd"] = round(sum(u.cost_usd for r in lines for u in r.usage), 4)
    plan["lines"] = sum(len((r.report or {}).get("lines") or []) for r in lines)
    if not lines_only:
        full, first = M11.summarize(
            lines,
            run=run,
            label=labels["arm11"],
            label_first=labels["arm11a"],
            batch=batch_api,
            max_usd=max_usd,
        )
        for r in [*full, *first]:
            save_result(out, r)
        for key, rs in (("arm11", full), ("arm11a", first)):
            plan[f"{key}_ok"] = sum(r.status == "ok" for r in rs)
            plan[f"{key}_cost_usd"] = round(sum(u.cost_usd for r in rs for u in r.usage), 4)
    typer.echo(json.dumps(plan, indent=2))
