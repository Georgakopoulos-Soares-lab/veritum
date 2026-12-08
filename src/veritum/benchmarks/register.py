"""Register raw files already in `data/raw` as downloads (manifest `files`), without
downloading them again (e.g. the label-only CIViC nightly of 2026-11-21 and the ClinVar
20261101 .md5/.tbi, copied from the preliminary-development data folder without a download
entry; also files downloaded by hand, such as the Horak et al. 2022 supplementary tables).

The file must be a registered remote file (`ingest/sources.py`). Its sha256 is computed and, when
the manifest lists it under `copied`, checked against that entry, which is then replaced by the
download entry (download time: the copy's source modification time, i.e. when it was first
downloaded).
"""

from __future__ import annotations

import datetime as dt
from dataclasses import dataclass
from pathlib import Path

from veritum.ingest.manifest import ManifestEntry, load_manifest, save_manifest, sha256_file
from veritum.ingest.sources import SOURCES_BY_NAME


class RegisterError(ValueError):
    pass


@dataclass(frozen=True)
class Registered:
    local_path: str
    sha256: str
    bytes: int
    was_copied: bool


def register_local(
    data_dir: Path, source: str, filenames: list[str], note: str, today: dt.date | None = None
) -> list[Registered]:
    if source not in SOURCES_BY_NAME:
        raise RegisterError(f"unknown source {source!r}")
    src = SOURCES_BY_NAME[source]
    remotes = {f.filename: f for f in src.files}
    manifest_path = data_dir / "manifest.yaml"
    manifest = load_manifest(manifest_path)
    day = (today or dt.date.today()).isoformat()
    out = []
    for name in filenames:
        remote = remotes.get(name)
        if remote is None:
            raise RegisterError(f"{source}/{name} is not a registered remote file")
        path = data_dir / "raw" / source / name
        if not path.is_file():
            raise RegisterError(f"{path} does not exist")
        local = f"{data_dir.name}/raw/{source}/{name}"
        if manifest.get(local) is not None:
            raise RegisterError(f"{local} already has a download entry")
        sha = sha256_file(path)
        size = path.stat().st_size
        copied = next((c for c in manifest.copied if c.local_path == local), None)
        if copied is not None and (copied.sha256 != sha or copied.bytes != size):
            raise RegisterError(f"{local}: sha256/size differ from its copy entry")
        when = (
            copied.source_modified_at
            if copied is not None
            else dt.datetime.fromtimestamp(path.stat().st_mtime, dt.UTC)
        )
        notes = f"{remote.notes}; {note} (registered from the local file on {day}, sha256 checked)"
        manifest.upsert(
            ManifestEntry(
                source=source,
                url=remote.url,
                local_path=local,
                bytes=size,
                sha256=sha,
                downloaded_at=when,
                licence=src.licence,
                notes=notes,
            )
        )
        manifest.copied = [c for c in manifest.copied if c.local_path != local]
        out.append(Registered(local, sha, size, copied is not None))
    save_manifest(manifest, manifest_path)
    return out
