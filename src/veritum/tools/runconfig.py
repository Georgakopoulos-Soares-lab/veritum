"""Run configuration: evaluation mode (`as_of`), T1 cut-off rules, `exclude_tools`.

A run config is a small YAML file (example: configs/t1_example.yaml):

    task: T1
    as_of: 2025-07-06          # the T1 cut-off; every tool call of the run is frozen here
    exclude_tools: [avi_score] # ablation
    llm_models: [claude-opus-5-5]  # names from tools/llm_models.yaml (or full entries)
    tool_output_max_tokens: 8000   # size cap on tool results sent to agents (null: none)

A T1 config loads only if its cut-off is one of the T1 options in tools/snapshots.yaml (none
before `earliest_cutoff`, none before any static source's release) and is after every LLM's
training cutoff (tools/llm_models.yaml lists the project's models and their cutoffs).
`start_run` writes the config, with the tools' release dates, to runs/<run_id>/run_config.json
and returns the ToolContext for the run.
"""

from __future__ import annotations

import datetime as dt
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from functools import cache
from importlib.resources import files
from pathlib import Path
from typing import Any, Literal, Self

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from veritum import paths
from veritum.tools.base import ToolContext, new_run_id
from veritum.tools.paging import DEFAULT_MAX_TOKENS
from veritum.tools.snapshots import Snapshot, select_snapshot, snapshots
from veritum.tools.timefreeze import FreezeError, Releases, as_date, releases


@dataclass(frozen=True)
class T1Rules:
    """T1 cut-off options (tools/snapshots.yaml `t1`)."""

    earliest_cutoff: dt.date
    cutoffs: tuple[dt.date, ...]


def parse_t1_rules(
    config: Mapping[str, Any],
    available: dict[str, list[Snapshot]] | None = None,
    registry: Releases | None = None,
) -> T1Rules:
    """Check the T1 options: each on or after `earliest_cutoff`; `earliest_cutoff` on or after
    every static source's release; each option served by snapshots dated on or after
    `earliest_cutoff` (so no 2024 snapshot is a T1 cut-off) and older than the newest snapshot
    (the labels come later)."""
    t1 = config.get("t1") or {}
    if "earliest_cutoff" not in t1 or not t1.get("cutoffs"):
        raise FreezeError("snapshots.yaml needs t1.earliest_cutoff and t1.cutoffs")
    earliest = as_date(t1["earliest_cutoff"])
    cutoffs = tuple(as_date(c) for c in t1["cutoffs"])
    if list(cutoffs) != sorted(set(cutoffs)):
        raise FreezeError("t1.cutoffs must be strictly increasing")
    check_static_sources(earliest, registry)
    snaps = available or snapshots()
    for cutoff in cutoffs:
        if cutoff < earliest:
            raise FreezeError(f"T1 cut-off {cutoff} is before earliest_cutoff {earliest}")
        for source, entries in snaps.items():
            served = select_snapshot(source, cutoff, snaps)  # type: ignore[arg-type]
            if served.date < earliest:
                raise FreezeError(
                    f"T1 cut-off {cutoff} would serve {served.label}, dated before "
                    f"earliest_cutoff {earliest}"
                )
            if cutoff >= entries[-1].date:
                raise FreezeError(
                    f"T1 cut-off {cutoff} leaves no later {source} snapshot for the labels"
                )
    return T1Rules(earliest, cutoffs)


def check_static_sources(cutoff: dt.date, registry: Releases | None = None) -> None:
    """A T1 cut-off must not precede any static source's release."""
    late = {
        key: day
        for key, day in (registry or releases()).static_release_dates().items()
        if day > cutoff
    }
    if late:
        listed = ", ".join(f"{k} ({d})" for k, d in sorted(late.items()))
        raise FreezeError(f"T1 cut-off {cutoff} is before the release of static sources: {listed}")


@cache
def t1_rules() -> T1Rules:
    text = (files("veritum.tools") / "snapshots.yaml").read_text(encoding="utf-8")
    return parse_t1_rules(yaml.safe_load(text))


class LLMModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    name: str
    llm_training_cutoff: dt.date
    cutoff_basis: Literal["stated", "release_date_upper_bound"] = "stated"
    source: str | None = None
    checked_on: dt.date | None = None


def parse_llm_models(config: Mapping[str, Any]) -> dict[str, LLMModel]:
    """{name: model} from an llm_models.yaml mapping; names must be unique."""
    out: dict[str, LLMModel] = {}
    for entry in config.get("models") or []:
        model = LLMModel.model_validate(entry)
        if model.name in out:
            raise ValueError(f"llm_models.yaml lists {model.name} twice")
        out[model.name] = model
    return out


@cache
def llm_models() -> dict[str, LLMModel]:
    """The project's registered LLMs (tools/llm_models.yaml)."""
    text = (files("veritum.tools") / "llm_models.yaml").read_text(encoding="utf-8")
    return parse_llm_models(yaml.safe_load(text))


def llm_model(name: str) -> LLMModel:
    """A registered LLM by name; unknown names are refused (never guessed)."""
    registry = llm_models()
    if name not in registry:
        raise ValueError(f"unknown LLM {name!r}; registered: {sorted(registry)}")
    return registry[name]


class RunConfig(BaseModel):
    """One run's settings, logged in runs/<run_id>/run_config.json."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    task: Literal["T1", "dev"] = "dev"
    as_of: dt.date | None = Field(
        default=None, description="Evaluation mode: every tool call is frozen at this date"
    )
    exclude_tools: tuple[str, ...] = ()
    llm_models: tuple[LLMModel, ...] = ()
    tool_output_max_tokens: int | None = Field(
        default=DEFAULT_MAX_TOKENS,
        gt=0,
        description="Size cap on tool results sent to agents; larger results are paged",
    )

    @field_validator("llm_models", mode="before")
    @classmethod
    def _named_models(cls, value: Any) -> Any:
        """Names are looked up in tools/llm_models.yaml; full entries pass through."""
        if isinstance(value, list | tuple):
            return tuple(llm_model(v) if isinstance(v, str) else v for v in value)
        return value

    @property
    def evaluation(self) -> bool:
        return self.as_of is not None

    @model_validator(mode="after")
    def _check(self) -> Self:
        known = releases().tools
        unknown = sorted(set(self.exclude_tools) - set(known))
        if unknown:
            raise ValueError(f"exclude_tools names unknown tools {unknown}; known: {sorted(known)}")
        if self.task == "T1":
            check_t1_cutoff(self.as_of, self.llm_models)
        return self


def check_t1_cutoff(
    as_of: dt.date | None, llm_models: Sequence[LLMModel], rules: T1Rules | None = None
) -> None:
    """A T1 run needs a cut-off from the T1 options, after every LLM's training cutoff."""
    rules = rules or t1_rules()
    if as_of is None:
        raise ValueError("a T1 run needs as_of (the T1 cut-off)")
    if as_of < rules.earliest_cutoff:
        raise ValueError(f"T1 cut-off {as_of} is before the earliest {rules.earliest_cutoff}")
    if as_of not in rules.cutoffs:
        options = ", ".join(c.isoformat() for c in rules.cutoffs)
        raise ValueError(f"T1 cut-off {as_of} is not a T1 option ({options})")
    check_static_sources(as_of)
    check_llm_cutoffs(as_of, llm_models)


def check_llm_cutoffs(as_of: dt.date, llm_models: Sequence[LLMModel]) -> None:
    """The evaluation window must start after every LLM's training cutoff."""
    for model in llm_models:
        if as_of <= model.llm_training_cutoff:
            raise ValueError(
                f"T1 cut-off {as_of} does not come after {model.name}'s training cutoff "
                f"({model.llm_training_cutoff}); the evaluation window must start after it"
            )


def load_run_config(path: Path) -> RunConfig:
    return RunConfig.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")) or {})


def tool_release_table(config: RunConfig) -> list[dict[str, Any]]:
    """Each tool's freeze class and release date(s), and whether this run excludes it."""
    reg = releases()
    rows = []
    for name, info in sorted(reg.tools.items()):
        choices = info.choices or (None,)
        dates = {c or "all": reg.tool_release_date(name, c) for c in choices}
        rows.append(
            {
                "tool": name,
                "freezable": info.freezable,
                "sources": [*info.sources, *info.choices],
                "data_release_date": {
                    k: None if d is None else d.isoformat() for k, d in dates.items()
                },
                "excluded": name in config.exclude_tools,
            }
        )
    return rows


def start_run(
    config: RunConfig,
    data_dir: Path | None = None,
    cache_path: Path | None = paths.CACHE_PATH,
    runs_dir: Path | None = paths.RUNS_DIR,
    run_id: str | None = None,
) -> ToolContext:
    """The ToolContext of a run; logs the config to runs/<run_id>/run_config.json."""
    ctx = ToolContext(
        data_dir=paths.data_dir() if data_dir is None else data_dir,
        cache_path=cache_path,
        runs_dir=runs_dir,
        run_id=run_id or new_run_id(),
        as_of=config.as_of,
        exclude_tools=frozenset(config.exclude_tools),
        output_cap_tokens=config.tool_output_max_tokens,
    )
    if runs_dir is not None:
        out = runs_dir / ctx.run_id / "run_config.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        record = {
            "run_id": ctx.run_id,
            "config": config.model_dump(mode="json"),
            "evaluation": config.evaluation,
            "tools": tool_release_table(config),
        }
        out.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    return ctx
