"""Summary-model robustness check (post hoc): arms 5 and 3 again, with another summary model, on a
random subset of saved arm-4 reports (`veritum arms resummarize`).

The evidence is exactly what the frozen system summarized: the arm-4 reports saved by the main
test runs (`runs/s9-test/arms/arm4/run1/`) are read back; no collector runs. The subset is drawn
with `random.Random(seed).sample` from the sorted report names. Arm 5 (verifier) runs first with
fresh samples; arm 3 then reads the cache, so its first summary is arm 5's (as in the main test
runs: arms 3 and 5 differ only in the verifier). Run labels `<prefix>-arm<n>-r<run>`. Cost: before
each arm the charged cost (plus open reservations) under `<prefix>` in the Gemini request log is
read, and the arm's cost limit is what is left of `max_usd`, so the whole check never exceeds it.
"""

from __future__ import annotations

import datetime as dt
import json
import random
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from veritum.arms.runner import CostLimitReached, prefix_cost
from veritum.arms.schema import ArmResult, load_results, save_result
from veritum.arms.system_arms import run_summary_arm


def sample_names(names: Sequence[str], n: int, seed: int) -> list[str]:
    """`n` names drawn at random (seeded) from the sorted, de-duplicated names; sorted."""
    population = sorted(set(names))
    if n > len(population):
        raise ValueError(f"cannot draw {n} of {len(population)}")
    return sorted(random.Random(seed).sample(population, n))


def load_arm4(from_dir: Path, run: int) -> list[ArmResult]:
    """Saved arm-4 results of one run (status ok, with a report)."""
    return [
        r
        for r in load_results(from_dir)
        if r.arm == 4 and r.run == run and r.status == "ok" and r.report is not None
    ]


def gemini_ledger_path() -> Path:
    from veritum.llm import gemini as G

    return G.cost_config().resolved_ledger_path()


@dataclass
class Resummarize:
    """Options of one `run_resummarize` call."""

    from_dir: Path
    out_dir: Path
    prefix: str
    model: str
    seed: int
    n: int = 50
    run: int = 1
    arms: tuple[int, ...] = (5, 3)
    max_usd: float = 6.0
    deadline: dt.datetime | None = None
    progress: Callable[[str], None] = print
    # Also read answers cached under the SDK-processed key (arm 5 of s10b-gemini; see
    # summary.gemini_caller.sdk_processed_key).
    read_sdk_keys: bool = False
    make_caller: Callable[..., Any] | None = None  # tests pass a fake
    cost_so_far: Callable[[str], float] | None = None  # tests pass a fake

    def label(self, arm: int) -> str:
        return f"{self.prefix}-arm{arm}-r{self.run}"


@dataclass
class Selection:
    names: list[str]
    population: int
    results: list[ArmResult] = field(default_factory=list)

    def record(self, opts: Resummarize) -> dict[str, Any]:
        return {
            "seed": opts.seed,
            "n": opts.n,
            "population": self.population,
            "from_dir": str(opts.from_dir),
            "run": opts.run,
            "names": self.names,
            "item_ids": [r.item_id for r in self.results],
            "method": "random.Random(seed).sample(sorted(names), n), then sorted",
        }


def select(opts: Resummarize) -> Selection:
    arm4 = load_arm4(opts.from_dir, opts.run)
    by_name = {r.name: r for r in arm4}
    names = sample_names(list(by_name), opts.n, opts.seed)
    return Selection(names, len(by_name), [by_name[x] for x in names])


def run_resummarize(opts: Resummarize) -> dict[str, Any]:
    """Draw the subset, copy its arm-4 results, then run the summary arms with `opts.model`."""
    from veritum.summary.pipeline import make_caller

    caller_for = opts.make_caller or make_caller
    cost_so_far = opts.cost_so_far or (lambda p: prefix_cost(p, gemini_ledger_path()))
    sel = select(opts)
    opts.out_dir.mkdir(parents=True, exist_ok=True)
    (opts.out_dir / "sample.json").write_text(
        json.dumps(sel.record(opts), indent=2) + "\n", "utf-8"
    )
    for r in sel.results:
        save_result(opts.out_dir, r)
    summary: dict[str, Any] = {"model": opts.model, "sample": len(sel.results), "arms": {}}
    for arm in (5, 3):
        if arm not in opts.arms:
            continue
        left = round(opts.max_usd - cost_so_far(opts.prefix), 6)
        if left <= 0:
            raise CostLimitReached(
                f"Gemini cost under {opts.prefix} reached ${opts.max_usd:.2f}; stopped before "
                f"arm {arm}"
            )
        # Arm 3 always reads the cache: its first summary is arm 5's (run before it, in this
        # call or an earlier one into the same folder).
        cache = arm == 3
        label = opts.label(arm)
        opts.progress(
            f"arm {arm}: {len(sel.results)} reports, label {label}, cost limit ${left:.2f}"
        )
        caller = caller_for(
            label, cache=cache, batch=True, max_usd=left, model=opts.model, deadline=opts.deadline
        )
        if opts.read_sdk_keys and hasattr(caller, "read_sdk_keys"):
            caller.read_sdk_keys = True
        results = run_summary_arm(
            arm, sel.results, run=opts.run, run_label=label, cache=cache, caller=caller
        )
        for r in results:
            save_result(opts.out_dir, r)
        summary["arms"][str(arm)] = {
            "label": label,
            "ok": sum(r.status == "ok" for r in results),
            "errors": sum(bool(r.errors) for r in results),
            "cost_usd": round(sum(u.cost_usd for r in results for u in r.usage), 6),
            "batches": list(getattr(caller, "report", []) or []),
        }
    summary["cost_under_prefix_usd"] = round(cost_so_far(opts.prefix), 6)
    path = opts.out_dir / "run_summary.json"
    if path.is_file():  # an earlier call into this folder (e.g. arm 5, then arm 3)
        old = json.loads(path.read_text("utf-8"))
        summary["arms"] = {**old.get("arms", {}), **summary["arms"]}
    path.write_text(json.dumps(summary, indent=2) + "\n", "utf-8")
    return summary
