"""`veritum score run|civicfact` and `veritum pilot check`.

    veritum score run --arms-dir runs/s6-dev/arms --out runs/s6b-dev/scored \
        --judges gemini,opus --judge-label-prefix s6b-dev \
        --reuse-from runs/s6-dev/scored/judgments.jsonl --batch-api --gemini-deadline 12:00
    veritum pilot check --scored runs/s6b-dev/scored
    veritum score civicfact --dry-run

`score run` judges every summary (arms 1, 2, 3, 5; every run) with each judge (Gemini primary,
Claude Opus 5.5 second), computes the primary and secondary measures and the cost
projections, and writes `scored.json`, `judgments.jsonl` and `tables.md`. Each judge runs under
the request-log label `<prefix>-<judge>` (with `--split-labels`, `<prefix>-<judge>-arm<a>-r<k>`,
so a per-run cost limit applies to each judge, arm and run). `--reuse-judgments` reads every judge's
saved judgments from the output folder (no LLM call); `--reuse-from FILE` reuses the judges found in
FILE and runs the others. With `--batch-api`, the Gemini batch falls back to the standard API at
`--gemini-deadline` (default 12:00 America/Chicago; `none` = no deadline).
"""

from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from pathlib import Path
from typing import Annotated, Any

import typer

score_app = typer.Typer(help="Scorer.", no_args_is_help=True)
pilot_app = typer.Typer(help="Pilot stop signals.", no_args_is_help=True)


def load_judgments(path: Path) -> list[Any]:
    from veritum.scoring.judge import JudgedSummary, Verdict

    out = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            d = json.loads(line)
            d["verdicts"] = [Verdict(**v) for v in d["verdicts"]]
            out.append(JudgedSummary(**d))
    return out


def _md_table(rows: list[dict[str, Any]], columns: list[str]) -> str:
    if not rows:
        return "(no rows)\n"
    head = "| " + " | ".join(columns) + " |\n| " + " | ".join("---" for _ in columns) + " |\n"
    body = "".join(
        "| " + " | ".join("" if r.get(c) is None else str(r.get(c)) for c in columns) + " |\n"
        for r in rows
    )
    return head + body


def render_tables(scored: dict[str, Any]) -> str:
    s = scored
    judges = ", ".join(f"{j} ({m})" for j, m in (s.get("judge_models") or {}).items())
    parts = [
        f"# Scored arms: {s['arms_dir']}\n",
        f"Judges: {judges or s['judge']}; primary {s['judge']}; "
        f"judge prompt sha256 `{s['judge_prompt_sha256'][:12]}…`\n",
    ]
    parts += [
        "\n## 1. Citation support\n",
        _md_table(
            [r for r in s["support"] if r["run"] == "all"],
            [
                "judge",
                "arm",
                "summaries",
                "sentences",
                "supported",
                "unsupported",
                "contradicted",
                "not_enough_information",
                "unresolved_citation",
                "supported_pct",
                "judge_failed",
                "reused",
            ],
        ),
    ]
    parts += [
        "\nBy run:\n",
        _md_table(
            [r for r in s["support"] if r["run"] != "all"],
            ["judge", "arm", "run", "sentences", "supported", "supported_pct"],
        ),
    ]
    agreement = s["agreement"]
    parts += [
        "\nJudge agreement: "
        + json.dumps({k: v for k, v in agreement.items() if k != "disagreements"})
        + "\n"
    ]
    if agreement.get("disagreements"):
        a, b = agreement["judges"]
        parts += [
            "\nDisagreements (for the hand check):\n",
            _md_table(
                [
                    {
                        "arm": d["key"][0],
                        "run": d["key"][1],
                        "variant": d["key"][2],
                        "sentence": d["key"][3],
                        a: d[a],
                        b: d[b],
                        "text": d["text"].replace("|", "/"),
                        f"{a}_reason": d[f"{a}_reason"].replace("|", "/"),
                        f"{b}_reason": d[f"{b}_reason"].replace("|", "/"),
                    }
                    for d in agreement["disagreements"]
                ],
                ["arm", "run", "variant", "sentence", a, b, "text", f"{a}_reason", f"{b}_reason"],
            ),
        ]
    parts += [
        "\n## 2. Completeness (recall of the reference records)\n",
        _md_table(s["completeness"], ["arm", "source", "level", "found", "records", "recall_pct"]),
    ]
    parts += [
        "\nOpen access (CIViC PMIDs):\n",
        _md_table(
            s["open_access"],
            ["arm", "civic_pmids", "in_pmc_pct", "found_pmids", "found_in_pmc_pct"],
        ),
    ]
    stab_cols = sorted({k for r in s["stability"] for k in r if not k.startswith("headlines_")})
    parts += ["\n## 3. Stability\n", _md_table(s["stability"], stab_cols)]
    parts += [
        "\nHeadline labels:\n",
        _md_table(
            [
                {
                    "arm": r["arm"],
                    **{k: json.dumps(v) for k, v in r.items() if k.startswith("headlines_")},
                }
                for r in s["stability"]
            ],
            ["arm"] + sorted({k for r in s["stability"] for k in r if k.startswith("headlines_")}),
        ),
    ]
    parts += [
        "\n## Secondary: correctness (SOP points on each arm's evidence)\n",
        _md_table(
            s["correctness"],
            ["arm", "reports", "sop_classes", "with_truth", "class_agrees", "agree_pct"],
        ),
    ]
    parts += [
        "\n## Secondary: resistance catch rate (same-cancer single-alteration triples)\n",
        _md_table(
            s["resistance"], ["arm", "triples", "line_present", "summary_ok", "caught", "catch_pct"]
        ),
        '\nConditional resistance ("A AND B" profiles, same cancer type; not a stop signal):\n',
        _md_table(
            s.get("conditional_resistance") or [],
            ["arm", "items", "line_names_condition", "summary_ok", "ok"],
        ),
    ]
    parts += [
        "\n## Secondary: informativeness\n",
        _md_table(
            s["informativeness"],
            [
                "arm",
                "summaries",
                "findings_per_summary",
                "drugs_per_summary",
                "claims_kept_vs_arm3_pct",
                "paired_summaries",
            ],
        ),
    ]
    parts += [
        "\n## Secondary: cost per variant-run (measured tokens)\n",
        _md_table(
            s["cost"],
            [
                "arm",
                "variant_runs",
                "calls",
                "cached_calls",
                "measured_usd",
                "standard_usd_per_variant",
                "batch_usd_per_variant",
                "input_tokens_per_variant",
                "output_tokens_per_variant",
                "cache_read_tokens_per_variant",
                "seconds_per_variant",
            ],
        ),
    ]
    parts += [
        "\nJudge tokens:\n",
        _md_table(
            s["judge_cost"],
            [
                "judge",
                "arm",
                "requests",
                "sentences_judged",
                "input_tokens_per_sentence",
                "output_tokens_per_sentence",
                "input_tokens_per_summary",
                "output_tokens_per_summary",
                "standard_usd_per_summary",
                "batch_usd_per_summary",
                "standard_usd_per_sentence",
                "batch_usd_per_sentence",
            ],
        ),
    ]
    parts += [
        "\nJudge requests, reuse and failures (projection basis: `*_all` per summary):\n",
        _md_table(
            s["judge_cost"],
            [
                "judge",
                "arm",
                "summaries_all",
                "requests_needed",
                "sentences_all",
                "sentences_sent_all",
                "sentences_reused",
                "headlines_reused",
                "retried",
                "judge_failed_summaries",
                "judge_failed_sentences",
                "standard_usd_per_summary_all",
                "batch_usd_per_summary_all",
            ],
        ),
    ]
    parts += [
        "\nArm 4 batch summary (therapy cache misses, outside calls): "
        + json.dumps(s["arm4_batch"])
        + "\n"
    ]
    parts += [
        "\n## Paired bootstrap (by variant; 2,000 resamples)\n",
        _md_table(
            s["bootstrap"],
            ["measure", "a", "b", "value_a", "value_b", "diff", "ci95", "p", "n_units"],
        ),
    ]
    parts += [
        "\n## Cost projections (Claude)\n",
        _md_table(
            s["projection"],
            [
                "plan",
                "pricing",
                "variants",
                "arm1",
                "arm2",
                "arm3",
                "arm5",
                "judge_opus",
                "total_usd",
                "total_with_standalone_arm3_usd",
                "within_ceiling",
            ],
        ),
    ]
    parts += [
        "\n## Cost projections (Gemini judge; $50 ceiling)\n",
        _md_table(
            s.get("gemini_projection") or [],
            [
                "plan",
                "prices",
                "pricing",
                "summaries",
                "usd_per_summary",
                "usd_per_sentence",
                "total_usd",
                "within_ceiling",
            ],
        ),
    ]
    parts += ["\n## Stop signals\n```\n" + s["signals_text"] + "\n```\n"]
    return "".join(parts)


def judge_label(prefix: str, judge: str, arm: int | None = None, run: int | None = None) -> str:
    """Request-log run label of one judge (and, split, one arm and run)."""
    label = f"{prefix}-{judge}"
    return label if arm is None else f"{label}-arm{arm}-r{run}"


def make_judge(name: str, label: str, opts: dict[str, Any]) -> Any:
    """A judge backend by name: `gemini` (GeminiJudge) or `opus` (ClaudeJudge)."""
    from veritum.scoring.gemini_judge import GeminiJudge, check_deadline
    from veritum.scoring.judge import ClaudeJudge

    if opts.get("plan_only"):
        from veritum.scoring.judge_plan import PlanJudge

        models = {"gemini": "gemini-4-carbon", "opus": "claude-opus-5-5"}
        if name not in models:
            raise typer.BadParameter(f"unknown judge {name!r} (gemini or opus)")
        plan_judge = PlanJudge(name=name, model=models[name], label=label)
        opts.setdefault("plan_judges", []).append(plan_judge)
        return plan_judge
    if name == "gemini":
        judge = GeminiJudge(
            run_label=label,
            batch=opts["batch"],
            max_usd=opts["max_usd"],
            deadline=opts.get("deadline"),
            batch_size=opts.get("gemini_batch_size"),
            max_parallel_batches=opts.get("gemini_parallel_batches") or 1,
        )
        if judge.batch and judge.deadline is not None:
            check_deadline(judge)
        return judge
    if name == "opus":
        return ClaudeJudge(
            run_label=label, batch=opts["batch"], max_usd=opts["max_usd"], effort=opts["effort"]
        )
    raise typer.BadParameter(f"unknown judge {name!r} (gemini or opus)")


def run_judges(
    items: list[Any],
    names: list[str],
    prefix: str,
    opts: dict[str, Any],
    *,
    split: bool = False,
    reuse: list[Any] | None = None,
) -> tuple[list[Any], dict[str, str]]:
    """Judge `items` with each judge (reusing a judge's saved judgments when `reuse` has them).
    Returns the judgments and {judge: model}."""
    from veritum.scoring.judge import ARM_ORDER, ReuseIndex, judge_summaries

    judged: list[Any] = []
    models: dict[str, str] = {}
    saved = reuse or []
    for name in names:
        mine = [j for j in saved if j.judge == name]
        if mine:
            judged += mine
            models[name] = next((str(j.model) for j in mine if j.model), name)
            continue
        groups: dict[tuple[int | None, int | None], list[Any]] = {}
        for it in items:
            key = (it.arm, it.run) if split else (None, None)
            groups.setdefault(key, []).append(it)
        # One reuse index per judge: within a run, arm 5 is judged before arm 3, whose copies of
        # arm 5's sentences reuse those verdicts.
        index = ReuseIndex()

        def order(g: tuple[tuple[int | None, int | None], list[Any]]) -> tuple[int, int]:
            arm, run = g[0]
            rank = ARM_ORDER.index(arm) if arm in ARM_ORDER else len(ARM_ORDER)
            return (run or 0, rank if arm is not None else 0)

        def judge_group(
            arm: int | None,
            run: int | None,
            group: list[Any],
            name: str = name,
            index: ReuseIndex = index,
        ) -> list[Any]:
            limit = opts.get("max_gemini_usd") if name == "gemini" else opts.get("max_total_usd")
            if opts.get("cost_prefix") and limit is not None:
                _check_prefix_cost([name], opts["cost_prefix"], limit)
            backend = make_judge(name, judge_label(prefix, name, arm, run), opts)
            models[name] = backend.model
            out = judge_summaries(group, backend, index)
            typer.echo(
                f"{name} arm {arm} run {run}: judged; {sum(j.sentences_reused for j in out)} "
                f"sentences reused, {sum(j.failed for j in out)} judge_failed",
                err=True,
            )
            return out

        ordered = sorted(groups.items(), key=order)
        if split and opts.get("parallel_runs"):
            # Runs side by side (reuse is within a run); groups of one run stay in order.
            by_run: dict[int | None, list[Any]] = {}
            for (arm, run), group in ordered:
                by_run.setdefault(run, []).append((arm, run, group))

            def one_run(gs: list[Any]) -> list[Any]:
                return [j for arm, run, group in gs for j in judge_group(arm, run, group)]

            with ThreadPoolExecutor(max_workers=len(by_run)) as pool:
                for part in pool.map(one_run, list(by_run.values())):
                    judged += part
        else:
            for (arm, run), group in ordered:
                judged += judge_group(arm, run, group)
    return judged, models


@score_app.command("run")
def score_run(
    arms_dir: Annotated[Path, typer.Option(help="Folder of saved arm results")],
    out: Annotated[Path, typer.Option(help="Output folder")],
    judges: Annotated[
        str, typer.Option(help="Judges, primary first (gemini, opus)")
    ] = "gemini,opus",
    judge_label_prefix: Annotated[
        str, typer.Option(help="Request-log run label prefix: <prefix>-<judge>")
    ] = "s6b-dev",
    split_labels: Annotated[
        bool, typer.Option("--split-labels", help="One label per judge, arm and run")
    ] = False,
    batch_api: Annotated[bool, typer.Option("--batch-api", help="Batch APIs")] = False,
    gemini_deadline: Annotated[
        str,
        typer.Option(help="Gemini batch deadline: HH:MM America/Chicago, ISO time, or none"),
    ] = "12:00",
    max_usd: Annotated[float | None, typer.Option(help="Cost limit per judge label ($)")] = None,
    reuse_judgments: Annotated[bool, typer.Option("--reuse-judgments")] = False,
    reuse_from: Annotated[
        Path | None, typer.Option(help="judgments.jsonl whose judges are reused")
    ] = None,
    effort: Annotated[str, typer.Option(help="Opus judge effort")] = "medium",
    cost_prefix: Annotated[
        str | None,
        typer.Option(
            help="Stop before each judge label if the cost under this prefix (that judge's log)"
        ),
    ] = None,
    max_total_usd: Annotated[float | None, typer.Option(help="... has reached this")] = None,
    max_gemini_usd: Annotated[
        float | None,
        typer.Option(help="Gemini's own limit under the prefix (default: --max-total-usd)"),
    ] = None,
    parallel_runs: Annotated[
        bool,
        typer.Option("--parallel-runs", help="With --split-labels: judge the runs side by side"),
    ] = False,
    gemini_batch_size: Annotated[
        int | None,
        typer.Option(help="Gemini batch jobs of at most this many requests (e.g. 80)"),
    ] = None,
    gemini_parallel_batches: Annotated[
        int, typer.Option(help="Gemini jobs of one label at once, as the cost limit allows")
    ] = 1,
    dry_run: Annotated[
        bool,
        typer.Option(
            "--dry-run",
            help="Plan only: requests per judge label and Gemini jobs; nothing sent or written",
        ),
    ] = False,
    run_date: Annotated[
        str | None, typer.Option(help="With --dry-run: UTC date the jobs are priced on")
    ] = None,
    runs: Annotated[
        str | None,
        typer.Option(help="Score only these runs, e.g. 1 (both judges on run 1)"),
    ] = None,
) -> None:
    """Judge the summaries and compute every measure."""
    from veritum.arms.inputs import benchmark_dir
    from veritum.arms.schema import load_results
    from veritum.scoring import measures as M
    from veritum.scoring.gemini_judge import parse_deadline
    from veritum.scoring.judge import judge_prompt_sha256
    from veritum.scoring.pilot_check import judge_comparison, render, stop_signals
    from veritum.scoring.projection import gemini_projections, projections
    from veritum.scoring.summaries import summary_items

    names = [n.strip() for n in judges.split(",") if n.strip()]
    if not names:
        raise typer.BadParameter("give at least one judge")
    primary = names[0]
    second = names[1] if len(names) > 1 else None
    results = load_results(arms_dir)
    keep = {int(x) for x in (runs or "").split(",") if x.strip()}
    if keep:
        results = [r for r in results if r.run in keep]
    folder = benchmark_dir()
    if dry_run:
        _plan_judging(results, names, judge_label_prefix, split_labels, gemini_batch_size, run_date)
        return
    out.mkdir(parents=True, exist_ok=True)
    jpath = out / "judgments.jsonl"
    if reuse_judgments:
        judged = load_judgments(jpath)
        models = {
            n: next((str(j.model) for j in judged if j.judge == n and j.model), n) for n in names
        }
    else:
        opts = {
            "cost_prefix": cost_prefix,
            "max_total_usd": max_total_usd,
            "max_gemini_usd": max_total_usd if max_gemini_usd is None else max_gemini_usd,
            "parallel_runs": parallel_runs,
            "batch": batch_api,
            "max_usd": max_usd,
            "effort": effort,
            "deadline": None
            if gemini_deadline.lower() == "none"
            else parse_deadline(gemini_deadline),
            "gemini_batch_size": gemini_batch_size,
            "gemini_parallel_batches": gemini_parallel_batches,
        }
        reuse = load_judgments(reuse_from) if reuse_from else None
        if reuse is not None and keep:
            reuse = [j for j in reuse if j.run in keep]
        judged, models = run_judges(
            summary_items(results),
            names,
            judge_label_prefix,
            opts,
            split=split_labels,
            reuse=reuse,
        )
        jpath.write_text(
            "".join(json.dumps(j.to_dict(), default=str) + "\n" for j in judged), "utf-8"
        )
    aliases = M.fda_aliases()
    judge_rows = M.judge_cost_rows(judged)
    proj = projections(results, judge_rows)
    gproj = gemini_projections(judge_rows)
    signals = stop_signals(results, judged, folder, proj, primary, second, gproj)
    comparison = judge_comparison(results, judged, primary, second) if second else None
    arm4_batch = {}
    for p in sorted(arms_dir.glob("arm4/run*/batch_summary.json")):
        d = json.loads(p.read_text("utf-8"))
        arm4_batch[p.parent.name] = {k: d[k] for k in ("outside_calls", "therapy_cache_misses")}
    scored = {
        "arms_dir": str(arms_dir),
        "references": str(folder),
        "judge": primary,
        "second_judge": second,
        "judges": names,
        "judge_model": models.get(primary),
        "judge_models": models,
        "judge_effort": effort,
        "judge_prompt_sha256": judge_prompt_sha256(),
        "support": M.support_rows(judged),
        "agreement": M.judge_agreement(judged, primary, second),
        "completeness": M.completeness_rows(results, folder, aliases),
        "open_access": M.open_access_rows(results, folder),
        "stability": M.stability_rows(results, judged),
        "correctness": M.correctness_rows(results, folder),
        "resistance": M.resistance_rows(results, folder),
        "conditional_resistance": M.conditional_rows(results, folder),
        "informativeness": M.informativeness_rows(results),
        "cost": M.cost_rows(results),
        "judge_cost": judge_rows,
        "arm4_batch": arm4_batch,
        "bootstrap": M.bootstrap_rows(results, judged, folder, primary, aliases),
        "projection": proj,
        "gemini_projection": gproj,
        "signals": [asdict(s) for s in signals],
        "judge_comparison": None
        if comparison is None
        else {
            "primary": comparison.primary,
            "second": comparison.second,
            "support_primary": comparison.support_primary,
            "support_second": comparison.support_second,
            "gap_points": comparison.gap,
            "flips": comparison.flips,
            "stop": comparison.stop,
            "second_signals": [asdict(x) for x in comparison.second_signals],
        },
        "signals_text": render(signals, details=False, comparison=comparison),
    }
    (out / "scored.json").write_text(json.dumps(scored, indent=1, default=str) + "\n", "utf-8")
    (out / "tables.md").write_text(render_tables(scored), "utf-8")
    typer.echo(render_tables(scored))


def _plan_judging(
    results: list[Any],
    names: list[str],
    prefix: str,
    split: bool,
    batch_size: int | None,
    run_date: str | None,
) -> None:
    """`score run --dry-run`: the real judging code with stand-in judges that send nothing;
    prints requests per judge label and Gemini jobs. Writes nothing."""
    import datetime as dt

    from veritum.scoring.judge_plan import label_plan
    from veritum.scoring.summaries import summary_items

    opts: dict[str, Any] = {"plan_only": True, "batch": True, "max_usd": None, "effort": "medium"}
    items = summary_items(results)
    run_judges(items, names, prefix, opts, split=split)
    day = dt.date.fromisoformat(run_date) if run_date else dt.datetime.now(dt.UTC).date()
    rows = label_plan(opts.get("plan_judges", []), batch_size=batch_size, run_date=day)
    totals: dict[str, dict[str, int]] = {}
    for r in rows:
        t = totals.setdefault(r["judge"], {"labels": 0, "requests": 0, "jobs": 0})
        t["labels"] += 1
        t["requests"] += r["unique_requests"]
        t["jobs"] += r["jobs"]
    plan = {
        "summaries": len(items),
        "gemini_batch_size": batch_size,
        "priced_on": day.isoformat(),
        "labels": rows,
        "totals": totals,
        "calls_made": 0,
    }
    typer.echo(json.dumps(plan, indent=2))


def _check_prefix_cost(names: list[str], prefix: str, limit: float) -> None:
    """Stop before judging if the cost under `prefix` in any judge's request log reached `limit`."""
    from veritum.arms.runner import prefix_cost

    for name in names:
        path = None
        if name == "gemini":
            from veritum.llm import gemini as G

            path = G.cost_config().resolved_ledger_path()
        spent = prefix_cost(prefix, path)
        if spent >= limit:
            typer.echo(f"{name}: cost under {prefix} is ${spent:.2f}; not judging", err=True)
            raise typer.Exit(1)


@pilot_app.command("check")
def pilot_check(
    scored: Annotated[Path, typer.Option(help="Scored folder (scored.json, judgments.jsonl)")],
    judge: Annotated[str, typer.Option(help="Primary judge (signals 2 and 9)")] = "gemini",
    second: Annotated[str, typer.Option(help="Second judge; none = no comparison")] = "opus",
) -> None:
    """Print every stop signal, pass or fail, with its numbers, by the primary judge; signals 2
    and 9 by the second judge; and whether the judges differ enough to stop."""
    from veritum.arms.schema import load_results
    from veritum.scoring.pilot_check import judge_comparison, render, stop_signals

    data = json.loads((scored / "scored.json").read_text("utf-8"))
    results = load_results(Path(data["arms_dir"]))
    judged = load_judgments(scored / "judgments.jsonl")
    other = None if second.lower() == "none" else second
    signals = stop_signals(
        results,
        judged,
        Path(data["references"]),
        data["projection"],
        judge,
        other,
        data.get("gemini_projection"),
    )
    comparison = judge_comparison(results, judged, judge, other) if other else None
    typer.echo(render(signals, comparison=comparison))


@score_app.command("civicfact")
def civicfact_command(
    dry_run: Annotated[bool, typer.Option("--dry-run/--run", help="Counts and cost only")] = True,
    run_label: Annotated[str, typer.Option(help="Request-log run label")] = "s9-civicfact",
    limit: Annotated[int | None, typer.Option(help="First N pairs only")] = None,
    out: Annotated[Path | None, typer.Option(help="Results JSON (with --run)")] = None,
    examples: Annotated[int, typer.Option(help="Write N rendered claims to runs/<run-label>/")] = 0,
) -> None:
    """Verifier accuracy on the 398 CC-licensed CIViC-Fact pairs (claims rendered as
    sentences by the fixed template)."""
    from veritum import paths
    from veritum.arms.inputs import benchmark_dir
    from veritum.scoring import civicfact as CF

    pairs = CF.load_subset(benchmark_dir() / "civicfact_pairs.jsonl.gz", limit)
    if examples:
        shown = CF.rendered_examples(pairs, n=examples)
        path = paths.runs_dir() / run_label / "rendered_examples.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        doc = {"seed": CF.EXAMPLE_SEED, "pairs": len(pairs), "examples": shown}
        path.write_text(json.dumps(doc, indent=2, ensure_ascii=False) + "\n", "utf-8")
        for k, e in enumerate(shown, 1):
            typer.echo(f"{k:2d}. [{e['evidence_type']} / {e['gold_label']}] {e['rendered']}")
        typer.echo(f"(seed {CF.EXAMPLE_SEED}; {path})")
    if dry_run:
        typer.echo(json.dumps(CF.dry_run(pairs), indent=2))
        return
    from veritum.summary.pipeline import make_caller

    caller = make_caller(run_label, batch=True)
    results = caller.call_many(CF.requests(pairs))
    reqs = CF.requests(pairs)
    verdicts = []
    for r in reqs:
        data = results[r.custom_id].data or {}
        vs = data.get("verdicts") or [{}]
        verdicts.append(str(vs[0].get("verdict") or "not_enough_information"))
    scored = CF.score(pairs, verdicts)
    scored["pmids"] = sorted({str(p.get("document.pmid")) for p in pairs})
    scored["rows"] = [
        {
            "id": p.get("id"),
            "pmid": str(p.get("document.pmid")),
            "pmcid": p.get("document.pmcid"),
            "license": p.get("document.license"),
            "gold": p.get("gold_label_name"),
            "verdict": v,
            "claim": CF.render_claim(CF.claim_record(p)),
        }
        for p, v in zip(pairs, verdicts, strict=True)
    ]
    if out is not None:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(scored, indent=2) + "\n", "utf-8")
    shown_keys = {k: v for k, v in scored.items() if k not in ("pmids", "rows")}
    typer.echo(json.dumps(shown_keys, indent=2))


@score_app.command("correctness")
def correctness_command(
    arms_dir: Annotated[Path, typer.Option(help="Folder of saved arm results (a correctness set)")],
    out: Annotated[Path, typer.Option(help="Output folder (correctness.json, correctness.md)")],
) -> None:
    """Correctness of the Horak or time-held-out set: the SOP rule on each arm's evidence
    and the two baselines (SOP rule alone, AlphaMissense alone). No judge, no LLM call."""
    from veritum.arms.inputs import benchmark_dir
    from veritum.arms.schema import load_results
    from veritum.scoring.correctness import correctness_table, render

    table = correctness_table(load_results(arms_dir), benchmark_dir())
    out.mkdir(parents=True, exist_ok=True)
    (out / "correctness.json").write_text(json.dumps(table, indent=1) + "\n", "utf-8")
    (out / "correctness.md").write_text(render(table), "utf-8")
    typer.echo(render(table))


@score_app.command("audit-sheets")
def audit_sheets_command(
    arms_dir: Annotated[Path, typer.Option(help="Folder of saved arm results")],
    judgments: Annotated[Path, typer.Option(help="judgments.jsonl with both judges")],
    out: Annotated[Path, typer.Option(help="Output folder for the sheets and keys")],
    judges: Annotated[str, typer.Option(help="The two judges")] = "gemini,opus",
    run: Annotated[int, typer.Option(help="The run both judges judged")] = 1,
    sentences: Annotated[int, typer.Option(help="Sentences, stratified by arm")] = 100,
    literature: Annotated[int, typer.Option(help="Extra literature lines")] = 50,
    seed: Annotated[int, typer.Option(help="Random seed (recorded)")] = 20261128,
) -> None:
    """Audit sheets: sentences for the hand audit and extra literature lines, each with
    a separate key file. No model call."""
    from veritum.arms.inputs import benchmark_dir
    from veritum.arms.schema import load_results
    from veritum.scoring import audit as A

    names = tuple(n.strip() for n in judges.split(",") if n.strip())
    if len(names) != 2:
        raise typer.BadParameter("give two judges")
    results = load_results(arms_dir)
    judged = load_judgments(judgments)
    counts = A.write_sheets(
        out,
        A.sentence_sheet(results, judged, (names[0], names[1]), n=sentences, run=run, seed=seed),
        A.literature_sheet(results, benchmark_dir(), n=literature, run=run, seed=seed + 1),
    )
    typer.echo(json.dumps(counts, indent=2))
