"""Time-freeze for the T1 time-split: each tool's data release date and `as_of` checks.

T1 freezes all knowledge at a cut-off date. Every tool declares (in `releases.yaml`) how it can
be frozen and which data sources it reads:

- `snapshot`: served as of a date (ClinVar, CIViC: dated snapshots; MaveDB: score sets
  filtered by publication date);
- `static`: one release only; refused in evaluation mode when the release is newer than `as_of`;
- `model`: a predictor, not a label source; allowed, and every call records
  `released_after_cutoff`.

`freeze_check` turns (tool, run-level `as_of`, snapshot date) into the record logged on each
ToolCall, or raises `FreezeError` when the tool must not run. Dates and their sources are
listed in tools/releases.yaml.
"""

from __future__ import annotations

import datetime as dt
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from functools import cache
from importlib.resources import files
from typing import Any, cast, get_args

import yaml

from veritum.schemas.evidence import Freezable

FREEZABLE: tuple[str, ...] = get_args(Freezable)


class FreezeError(ValueError):
    """A tool call or run configuration breaks the time-freeze."""


def as_date(value: object) -> dt.date:
    if isinstance(value, dt.datetime):
        return value.date()
    if isinstance(value, dt.date):
        return value
    return dt.date.fromisoformat(str(value))


@dataclass(frozen=True)
class DataRelease:
    """One data source or model and the date it became public (None: dated per snapshot)."""

    key: str
    name: str
    kind: Freezable
    date: dt.date | None
    basis: str  # what the date is (e.g. "paper online", "release folder")
    citation: str  # where the date was checked


@dataclass(frozen=True)
class ToolData:
    """A tool's freeze class, the sources every call reads, and the sources one of which
    each call picks (`choices`, e.g. the AlphaGenome API or the published weights)."""

    tool: str
    freezable: Freezable
    sources: tuple[str, ...]
    choices: tuple[str, ...] = ()


@dataclass(frozen=True)
class Releases:
    sources: Mapping[str, DataRelease]
    tools: Mapping[str, ToolData]

    def tool_release_date(self, tool: str, choice: str | None = None) -> dt.date | None:
        """Latest dated source of a tool, with one per-call choice (None when every source is
        dated per snapshot)."""
        keys = [*self.tools[tool].sources, *([choice] if choice else [])]
        known = [d for d in (self.sources[k].date for k in keys) if d is not None]
        return max(known) if known else None

    def static_release_dates(self) -> dict[str, dt.date]:
        return {
            k: s.date for k, s in self.sources.items() if s.kind == "static" and s.date is not None
        }


def parse_releases(config: Mapping[str, Any]) -> Releases:
    sources: dict[str, DataRelease] = {}
    for key, entry in (config.get("sources") or {}).items():
        kind = entry.get("kind")
        if kind not in FREEZABLE:
            raise FreezeError(f"source {key}: kind must be one of {FREEZABLE}, got {kind!r}")
        date = entry.get("date")
        if kind != "snapshot" and date is None:
            raise FreezeError(f"source {key}: a {kind} source needs a release date")
        sources[str(key)] = DataRelease(
            key=str(key),
            name=str(entry["name"]),
            kind=cast(Freezable, kind),
            date=None if date is None else as_date(date),
            basis=str(entry.get("basis", "")),
            citation=str(entry.get("citation", "")),
        )
    tools: dict[str, ToolData] = {}
    for tool, entry in (config.get("tools") or {}).items():
        freezable = entry.get("freezable")
        if freezable not in FREEZABLE:
            raise FreezeError(f"tool {tool}: freezable must be one of {FREEZABLE}")
        used = tuple(str(s) for s in entry.get("sources") or ())
        choices = tuple(str(s) for s in entry.get("choices") or ())
        unknown = [s for s in (*used, *choices) if s not in sources]
        if unknown:
            raise FreezeError(f"tool {tool}: unknown sources {unknown}")
        kinds = {sources[s].kind for s in (*used, *choices)}
        if freezable == "snapshot" and "snapshot" not in kinds:
            raise FreezeError(f"tool {tool}: a snapshot tool needs a snapshot source")
        if freezable == "static" and kinds != {"static"}:
            raise FreezeError(f"tool {tool}: a static tool reads static sources only")
        if freezable == "model" and "model" not in kinds:
            raise FreezeError(f"tool {tool}: a model tool needs a model source")
        tools[str(tool)] = ToolData(str(tool), cast(Freezable, freezable), used, choices)
    if not tools:
        raise FreezeError("no tools declared")
    return Releases(sources, tools)


@cache
def releases() -> Releases:
    """Releases from the packaged releases.yaml."""
    text = (files("veritum.tools") / "releases.yaml").read_text(encoding="utf-8")
    return parse_releases(yaml.safe_load(text))


@dataclass(frozen=True)
class FreezeRecord:
    """What a ToolCall logs about the time-freeze."""

    as_of: dt.date | None
    data_release_date: dt.date | None
    freezable: Freezable | None
    released_after_cutoff: bool | None


def freeze_check(
    tool: str,
    as_of: dt.date | None,
    snapshot_date: dt.date | None = None,
    extra_sources: Iterable[str] = (),
    registry: Releases | None = None,
) -> FreezeRecord:
    """The time-freeze record of one call; raises FreezeError when it must not run.

    `snapshot_date`: the date of the snapshot the call serves (snapshot tools).
    `extra_sources`: the tool's per-call choices this call used (e.g. the sample's cohort).
    In evaluation mode (`as_of` set) a static source newer than `as_of` refuses the call;
    a model newer than `as_of` is allowed and flagged `released_after_cutoff`.
    """
    reg = registry or releases()
    info = reg.tools.get(tool)
    if info is None:
        if as_of is not None:
            raise FreezeError(
                f"{tool} declares no data release date, so it cannot run in evaluation mode"
            )
        return FreezeRecord(None, None, None, None)
    extra = list(extra_sources)
    if [k for k in extra if k not in info.choices] or (info.choices and not extra):
        raise FreezeError(
            f"{tool} must name one or more of its sources {info.choices}, got {extra}"
        )
    used = [reg.sources[k] for k in (*info.sources, *extra)]
    dates = [r.date for r in used if r.date is not None]
    if any(r.kind == "snapshot" for r in used):
        if snapshot_date is None:
            raise FreezeError(f"{tool} reads a snapshot source but gave no snapshot date")
        dates.append(snapshot_date)
    release = max(dates)
    if as_of is None:
        return FreezeRecord(None, release, info.freezable, None)
    late = [r for r in used if r.kind == "static" and r.date is not None and r.date > as_of]
    if late:
        names = ", ".join(f"{r.name} ({r.date})" for r in late)
        raise FreezeError(
            f"{tool} is refused in this evaluation run: {names} was released after as_of "
            f"{as_of.isoformat()}"
        )
    if snapshot_date is not None and snapshot_date > as_of:
        raise FreezeError(f"{tool}: snapshot {snapshot_date} is after as_of {as_of}")
    return FreezeRecord(as_of, release, info.freezable, release > as_of)


def resolve_as_of(run_as_of: dt.date | None, requested: dt.date | str | None) -> dt.date | None:
    """The `as_of` a call serves: the run's in evaluation mode (a different one is refused),
    else the one the call asked for."""
    asked = None if requested is None else as_date(requested)
    if run_as_of is None:
        return asked
    if asked is not None and asked != run_as_of:
        raise FreezeError(
            f"this evaluation run is frozen at {run_as_of.isoformat()}; "
            f"as_of {asked.isoformat()} is not allowed"
        )
    return run_as_of
