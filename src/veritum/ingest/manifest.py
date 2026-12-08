"""`data/manifest.yaml`: one entry per downloaded file, written after every file."""

from __future__ import annotations

import hashlib
import os
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import yaml
from pydantic import AwareDatetime, BaseModel, ConfigDict


class ManifestEntry(BaseModel):
    model_config = ConfigDict(extra="forbid")

    source: str
    url: str
    local_path: str  # relative to the data directory's parent (the repo root in normal use)
    bytes: int
    sha256: str
    downloaded_at: AwareDatetime
    licence: str
    notes: str


class CopiedEntry(BaseModel):
    """A file copied from another project's data folder that has no download entry there
    (processed tables, benchmark manifests, a few raw files): hashed when it was copied."""

    model_config = ConfigDict(extra="forbid")

    local_path: str  # relative to the data directory's parent, like ManifestEntry.local_path
    bytes: int
    sha256: str
    copied_from: str  # <project>/<path in that project>, e.g. other-project/data/processed/x
    source_modified_at: AwareDatetime  # the source file's modification time (kept by the copy)
    copied_at: AwareDatetime
    notes: str = ""


class DerivedEntry(BaseModel):
    """A file a tool built in the data folder on a cache miss (`veritum.derived`)."""

    model_config = ConfigDict(extra="forbid")

    local_path: str
    bytes: int
    sha256: str
    tool: str
    tool_version: str
    created_at: AwareDatetime
    notes: str = ""


class Manifest(BaseModel):
    """`files`: downloads (what `ToolContext.data_sha` reads); `copied`: copied files without
    a download entry; `derived`: files tools built here on a cache miss."""

    model_config = ConfigDict(extra="forbid")

    files: list[ManifestEntry] = []
    copied: list[CopiedEntry] = []
    derived: list[DerivedEntry] = []

    def get(self, local_path: str) -> ManifestEntry | None:
        return next((e for e in self.files if e.local_path == local_path), None)

    def upsert(self, entry: ManifestEntry) -> None:
        self.files = [e for e in self.files if e.local_path != entry.local_path] + [entry]
        self.files.sort(key=lambda e: e.local_path)


def load_manifest(path: Path) -> Manifest:
    if not path.exists():
        return Manifest()
    raw: dict[str, Any] | None = yaml.safe_load(path.read_text(encoding="utf-8"))
    return Manifest.model_validate(raw or {})


def save_manifest(manifest: Manifest, path: Path) -> None:
    """Write atomically so an interrupted run never leaves a half-written manifest."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    data = manifest.model_dump(mode="json")
    tmp.write_text(yaml.safe_dump(data, sort_keys=False, allow_unicode=True), encoding="utf-8")
    os.replace(tmp, path)


def sha256_file(path: Path, chunk_size: int = 1 << 20) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def utc_now() -> datetime:
    return datetime.now(UTC)
