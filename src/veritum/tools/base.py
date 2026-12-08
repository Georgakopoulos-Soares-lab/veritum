"""Shared tool layer: ToolCall records, sqlite cache, run log, lookup statuses.

Every tool is a plain typed function that computes a JSON-serializable `outputs` dict.
`run_tool` wraps it: it hashes the inputs, returns a cached result when (tool, tool_version,
inputs_hash) was seen before, builds the ToolCall record, turns the `evidence` drafts in the
outputs into EvidenceItems that cite the call, and appends the call to the run log.

Lookup statuses:
- found: the source has a record for the query.
- not_found: the source covers this kind of variant/gene but has no record for it.
- not_covered: the source cannot say anything about it.
- timeout: a live source did not answer in time (e.g. MaveDB); it says nothing about the
  variant and is never cached, so the next call asks again.
`not_found`, `not_covered` and `timeout` carry no evidence and no classification: they never
mean "benign" or "not a driver" (enforced by `check_outputs`).
"""

from __future__ import annotations

import datetime as dt
import json
import secrets
import sqlite3
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from functools import cached_property
from pathlib import Path
from typing import Any, Literal

from veritum import derived, paths
from veritum.ingest.manifest import Manifest, load_manifest
from veritum.schemas.evidence import EvidenceItem, ToolCall
from veritum.tools.paging import DEFAULT_MAX_TOKENS
from veritum.tools.timefreeze import FreezeError, freeze_check, resolve_as_of

Status = Literal["found", "not_found", "not_covered", "timeout"]
STATUSES: tuple[Status, ...] = ("found", "not_found", "not_covered", "timeout")
UNCACHED_STATUSES = ("timeout",)  # transient: never cached
# Driver/passenger labels. Impact and selection are reported separately and never merged into
# such a label (schema 0.3.0): impact, selection and gene-burden reasons must not contain these
# words (checked case-insensitively by `veritum.schemas.evidence`).
DRIVER_LABEL_WORDS = ("passenger", "non-driver", "not a driver")
# Words that would turn an absence of evidence into a negative claim.
NEGATIVE_CLAIM_WORDS = ("benign", "neutral", *DRIVER_LABEL_WORDS)


class ToolError(RuntimeError):
    pass


class IndexMissingError(ToolError):
    """A lookup index has not been built (run `veritum data setup`)."""


class ToolRefusedError(ToolError):
    """The run does not allow this call: the tool is excluded, or the time-freeze refuses it."""


def new_run_id() -> str:
    now = dt.datetime.now(dt.UTC).strftime("%Y%m%dT%H%M%SZ")
    return f"{now}-{secrets.token_hex(3)}"


@dataclass
class ToolContext:
    """Where tools find data, cache results and log calls.

    `as_of` (evaluation mode): one date for every tool call of the run (time-freeze).
    `exclude_tools`: tools this run must not call (ablations, e.g. without avi_score).
    `output_cap_tokens`: size cap on results sent to agents by the MCP server (None: no cap).
    """

    data_dir: Path = field(default_factory=paths.data_dir)  # configs/paths.yaml
    cache_path: Path | None = field(default_factory=paths.cache_path)
    runs_dir: Path | None = field(default_factory=paths.runs_dir)
    run_id: str = field(default_factory=new_run_id)
    as_of: dt.date | None = None
    exclude_tools: frozenset[str] = frozenset()
    output_cap_tokens: int | None = DEFAULT_MAX_TOKENS

    @property
    def evaluation(self) -> bool:
        return self.as_of is not None

    @cached_property
    def manifest(self) -> Manifest:
        return load_manifest(self.data_dir / "manifest.yaml")

    def raw(self, source: str, rel: str) -> Path:
        return self.data_dir / "raw" / source / rel

    def processed(self, rel: str) -> Path:
        return self.data_dir / "processed" / rel

    def data_sha(self, source: str, rel: str) -> str:
        """sha256 of a raw file as recorded in data/manifest.yaml."""
        local = f"{self.data_dir.name}/raw/{source}/{rel}"
        entry = self.manifest.get(local)
        if entry is None:
            raise ToolError(f"{local} is not in the manifest; run `veritum data fetch`")
        return entry.sha256

    def data_version(self, source: str, rel: str) -> str:
        return f"sha256:{self.data_sha(source, rel)[:12]}"

    @property
    def run_log(self) -> Path | None:
        return None if self.runs_dir is None else self.runs_dir / self.run_id / "tool_calls.jsonl"


@dataclass(frozen=True)
class ToolResult:
    call: ToolCall
    evidence: list[EvidenceItem]

    @property
    def outputs(self) -> dict[str, Any]:
        return self.call.outputs

    @property
    def status(self) -> str:
        return str(self.call.outputs["status"])

    @property
    def cached(self) -> bool:
        return bool(self.call.outputs.get("cache", {}).get("hit"))


def evidence_draft(
    source: str,
    source_record_id: str | None,
    evidence_type: str,
    description: str,
    value: float | int | str | None = None,
    unit: str | None = None,
    model_version: str | None = None,
    tissue: str | None = None,
) -> dict[str, Any]:
    """An EvidenceItem without its tool_call_id (filled in by run_tool)."""
    draft = {
        "source": source,
        "source_record_id": source_record_id,
        "evidence_type": evidence_type,
        "description": description,
        "value": value,
        "unit": unit,
        "model_version": model_version,
        "tissue": tissue,
        "calibrated_strength": None,
    }
    EvidenceItem(**draft, tool_call_id="check")  # validate early
    return draft


def check_outputs(outputs: dict[str, Any]) -> None:
    """Outputs must be JSON-serializable, have a valid status, and only `found` carries evidence."""
    status = outputs.get("status")
    if status not in STATUSES:
        raise ToolError(f"outputs need a status in {STATUSES}, got {status!r}")
    try:
        text = json.dumps(outputs, allow_nan=False, sort_keys=True)
    except (TypeError, ValueError) as exc:
        raise ToolError(f"outputs are not JSON-serialisable: {exc}") from exc
    if status != "found":
        if outputs.get("evidence"):
            raise ToolError(f"status {status} must not carry evidence")
        lowered = text.lower()
        for word in NEGATIVE_CLAIM_WORDS:
            if word in lowered:
                raise ToolError(f"status {status} output must not claim {word!r}")


# --------------------------------------------------------------------------- cache

_SCHEMA = """
CREATE TABLE IF NOT EXISTS tool_cache (
    tool TEXT NOT NULL,
    tool_version TEXT NOT NULL,
    inputs_hash TEXT NOT NULL,
    outputs TEXT NOT NULL,
    model_version TEXT,
    call_id TEXT NOT NULL,
    stored_at TEXT NOT NULL,
    PRIMARY KEY (tool, tool_version, inputs_hash)
)
"""


class ToolCache:
    def __init__(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path = path
        with self._connect() as con:
            con.execute(_SCHEMA)

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(self.path)

    def get(
        self, tool: str, version: str, inputs_hash: str
    ) -> tuple[dict[str, Any], str, str] | None:
        with self._connect() as con:
            row = con.execute(
                "SELECT outputs, call_id, stored_at FROM tool_cache"
                " WHERE tool = ? AND tool_version = ? AND inputs_hash = ?",
                (tool, version, inputs_hash),
            ).fetchone()
        if row is None:
            return None
        return json.loads(row[0]), row[1], row[2]

    def put(self, call: ToolCall) -> None:
        with self._connect() as con:
            con.execute(
                "INSERT OR REPLACE INTO tool_cache VALUES (?, ?, ?, ?, ?, ?, ?)",
                (
                    call.tool,
                    call.tool_version,
                    call.inputs_hash,
                    json.dumps(call.outputs, sort_keys=True),
                    call.model_version,
                    call.id,
                    call.finished_at.isoformat(),
                ),
            )


# --------------------------------------------------------------------------- wrapper


def call_as_of(ctx: ToolContext, requested: dt.date | str | None) -> dt.date | None:
    """The `as_of` a snapshot tool serves: the run's in evaluation mode (asking for another
    date is refused), else the one the call asked for (None = newest)."""
    try:
        return resolve_as_of(ctx.as_of, requested)
    except FreezeError as exc:
        raise ToolRefusedError(str(exc)) from exc


def run_tool(
    ctx: ToolContext,
    tool: str,
    tool_version: str,
    inputs: dict[str, Any],
    compute: Callable[[], dict[str, Any]],
    model_version: str | None = None,
    snapshot_date: dt.date | None = None,
    extra_sources: Iterable[str] = (),
) -> ToolResult:
    """Run (or fetch from cache) one tool call; log it and build its EvidenceItems.

    Before anything else the run's `exclude_tools` and time-freeze are checked: an excluded
    tool, or a static source newer than the run's `as_of`, raises ToolRefusedError.
    `snapshot_date` (snapshot tools) and `extra_sources` (sources chosen per call) feed the
    time-freeze record logged on the ToolCall.
    """
    if tool in ctx.exclude_tools:
        raise ToolRefusedError(f"{tool} is excluded in this run (exclude_tools)")
    try:
        freeze = freeze_check(tool, ctx.as_of, snapshot_date, extra_sources)
    except FreezeError as exc:
        raise ToolRefusedError(str(exc)) from exc
    started = dt.datetime.now(dt.UTC)
    inputs_hash = ToolCall.hash_inputs(inputs)
    cache = ToolCache(ctx.cache_path) if ctx.cache_path is not None else None
    hit = cache.get(tool, tool_version, inputs_hash) if cache else None
    if hit is not None:
        outputs, original_id, stored_at = hit
        outputs["cache"] = {"hit": True, "original_call_id": original_id, "stored_at": stored_at}
    else:
        with derived.recording() as written:  # files built in the data folder
            outputs = compute()
        derived.record(ctx.data_dir, tool, tool_version, written)
        check_outputs(outputs)
        outputs["cache"] = {"hit": False}
    call = ToolCall(
        id=f"tc-{ctx.run_id}-{secrets.token_hex(4)}",
        tool=tool,
        tool_version=tool_version,
        inputs=inputs,
        inputs_hash=inputs_hash,
        outputs=outputs,
        model_version=model_version,
        started_at=started,
        # The wall clock can step back (time sync) during a call; never finish before starting.
        finished_at=max(dt.datetime.now(dt.UTC), started),
        as_of=freeze.as_of,
        data_release_date=freeze.data_release_date,
        freezable=freeze.freezable,
        released_after_cutoff=freeze.released_after_cutoff,
    )
    if cache is not None and hit is None and outputs["status"] not in UNCACHED_STATUSES:
        cache.put(call)
    if ctx.run_log is not None:
        ctx.run_log.parent.mkdir(parents=True, exist_ok=True)
        with ctx.run_log.open("a", encoding="utf-8") as fh:
            fh.write(call.model_dump_json() + "\n")
    evidence = [EvidenceItem(**d, tool_call_id=call.id) for d in outputs.get("evidence", [])]
    return ToolResult(call, evidence)
