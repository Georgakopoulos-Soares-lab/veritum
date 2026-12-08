"""Files that tools build in the data folder on a cache miss, recorded in data/manifest.yaml
(`derived`: path, tool and version, sha256, created).

Some tools build derived files the first time they need them (an AVI background table, a
knowledge index, GENCODE tables, a territory). `run_tool` wraps a tool's computation in
`recording()`; the write guard reports every allowed write to `note_write`; after the
computation, `record` keeps the files that now exist inside the data folder and upserts one
manifest entry per file. Nested tool calls are attributed to the innermost tool.
"""

from __future__ import annotations

import datetime as dt
import os
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path

from veritum import guard
from veritum.ingest.manifest import DerivedEntry, load_manifest, save_manifest, sha256_file

_written: ContextVar[list[str] | None] = ContextVar("veritum_derived_written", default=None)
_lock = threading.Lock()
MANIFEST = "manifest.yaml"


def note_write(path: str) -> None:
    """Guard listener: remember a write made while a tool computes."""
    written = _written.get()
    if written is not None:
        written.append(os.path.realpath(path))


guard.add_listener(note_write)


@contextmanager
def recording() -> Iterator[list[str]]:
    """Collect the paths written inside the block (this thread and context only)."""
    written: list[str] = []
    token = _written.set(written)
    try:
        yield written
    finally:
        _written.reset(token)


def record(data_dir: Path, tool: str, tool_version: str, written: list[str]) -> list[str]:
    """Upsert a `derived` manifest entry for every written file that exists inside
    `data_dir` (the manifest itself excluded). Returns their local paths."""
    root = os.path.realpath(data_dir)
    files = sorted(
        {
            p
            for p in written
            if p.startswith(root + os.sep) and os.path.isfile(p) and os.path.basename(p) != MANIFEST
        }
    )
    if not files:
        return []
    now = dt.datetime.now(dt.UTC).replace(microsecond=0)
    entries = [
        DerivedEntry(
            local_path=f"{data_dir.name}/{os.path.relpath(p, root)}",
            bytes=os.path.getsize(p),
            sha256=sha256_file(Path(p)),
            tool=tool,
            tool_version=tool_version,
            created_at=now,
        )
        for p in files
    ]
    with _lock:
        manifest = load_manifest(data_dir / MANIFEST)
        for entry in entries:
            manifest.derived = [d for d in manifest.derived if d.local_path != entry.local_path]
            manifest.derived.append(entry)
        manifest.derived.sort(key=lambda d: d.local_path)
        save_manifest(manifest, data_dir / MANIFEST)
    return [e.local_path for e in entries]
