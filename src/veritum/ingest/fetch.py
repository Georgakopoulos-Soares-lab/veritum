"""Resumable, streaming downloader that records every file in the manifest.

A file is skipped when it is present and its sha256 matches the manifest. Otherwise it
streams into `<file>.part`; an interrupted download resumes from the `.part` file with an
HTTP Range request. The manifest is saved after every file.
"""

from __future__ import annotations

import os
import re
import time
import urllib.error
import urllib.request
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Protocol

from veritum import __version__
from veritum.ingest.manifest import (
    Manifest,
    ManifestEntry,
    load_manifest,
    save_manifest,
    sha256_file,
    utc_now,
)
from veritum.ingest.sources import RemoteFile, Source, check_allowed

CHUNK_SIZE = 1 << 20
USER_AGENT = f"veritum/{__version__} (research; open data only)"


class Response(Protocol):
    status: int

    @property
    def headers(self) -> _Headers: ...

    def read(self, amt: int = ..., /) -> bytes: ...

    def close(self) -> None: ...


class _Headers(Protocol):
    def get(self, name: str, default: str | None = None, /) -> str | None: ...


Opener = Callable[[urllib.request.Request, float], Response]
ProgressFn = Callable[[int, int | None], None]


def default_opener(request: urllib.request.Request, timeout: float) -> Response:
    response: Response = urllib.request.urlopen(request, timeout=timeout)
    return response


class IncompleteDownloadError(OSError):
    pass


@dataclass
class FetchResult:
    source: str
    local_path: str
    status: Literal["fetched", "skipped", "failed"]
    bytes: int
    error: str | None = None


def local_paths(source: Source, remote: RemoteFile, data_dir: Path) -> tuple[Path, str]:
    """Absolute path of the file and its manifest path (relative to data_dir's parent)."""
    local = data_dir / "raw" / source.name / remote.filename
    return local, local.relative_to(data_dir.parent).as_posix()


def is_up_to_date(local: Path, rel: str, url: str, manifest: Manifest) -> bool:
    entry = manifest.get(rel)
    return (
        entry is not None
        and entry.url == url
        and local.is_file()
        and local.stat().st_size == entry.bytes
        and sha256_file(local) == entry.sha256
    )


def _content_range(value: str | None) -> tuple[int, int | None] | None:
    """Parse `bytes start-end/total` into (start, total)."""
    match = re.fullmatch(r"bytes (\d+)-\d+/(\d+|\*)", (value or "").strip())
    if not match:
        return None
    total = None if match.group(2) == "*" else int(match.group(2))
    return int(match.group(1)), total


def _download_once(
    url: str, part: Path, opener: Opener, timeout: float, progress: ProgressFn | None
) -> None:
    offset = part.stat().st_size if part.exists() else 0
    headers = {"User-Agent": USER_AGENT}
    if offset:
        headers["Range"] = f"bytes={offset}-"
    try:
        response = opener(urllib.request.Request(url, headers=headers), timeout)
    except urllib.error.HTTPError as exc:
        if exc.code == 416 and offset:  # .part is unusable for this server; start over
            part.unlink()
        raise
    try:
        total: int | None
        if response.status == 206:
            parsed = _content_range(response.headers.get("Content-Range"))
            if parsed is None or parsed[0] != offset:
                part.unlink(missing_ok=True)
                raise IncompleteDownloadError(f"server returned an unexpected range for {url}")
            total, mode = parsed[1], "ab"
        else:
            length = response.headers.get("Content-Length")
            total, mode, offset = (int(length) if length else None), "wb", 0
        done = offset
        with part.open(mode) as handle:
            while chunk := response.read(CHUNK_SIZE):
                handle.write(chunk)
                done += len(chunk)
                if progress:
                    progress(done, total)
    finally:
        response.close()
    if total is not None and part.stat().st_size != total:
        raise IncompleteDownloadError(
            f"got {part.stat().st_size} of {total} bytes for {url}; re-run to resume"
        )


def fetch_file(
    source: Source,
    remote: RemoteFile,
    data_dir: Path,
    manifest: Manifest,
    *,
    opener: Opener = default_opener,
    retries: int = 3,
    timeout: float = 60.0,
    sleep: Callable[[float], None] = time.sleep,
    progress: ProgressFn | None = None,
) -> FetchResult:
    """Download one file unless it is already present with a matching checksum."""
    check_allowed(remote.url)
    local, rel = local_paths(source, remote, data_dir)
    if is_up_to_date(local, rel, remote.url, manifest):
        return FetchResult(source.name, rel, "skipped", local.stat().st_size)

    local.parent.mkdir(parents=True, exist_ok=True)
    part = local.with_name(local.name + ".part")
    error: str | None = None
    for attempt in range(1, retries + 1):
        try:
            _download_once(remote.url, part, opener, timeout, progress)
            error = None
            break
        except urllib.error.HTTPError as exc:
            error = f"HTTP {exc.code} for {remote.url}"
            if exc.code in (401, 403, 404, 410):
                break  # retrying will not help
        except OSError as exc:  # includes URLError, timeouts and incomplete downloads
            error = f"{type(exc).__name__}: {exc}"
        if attempt < retries:
            sleep(2.0**attempt)
    if error is not None:
        return FetchResult(source.name, rel, "failed", 0, error)

    os.replace(part, local)
    size = local.stat().st_size
    manifest.upsert(
        ManifestEntry(
            source=source.name,
            url=remote.url,
            local_path=rel,
            bytes=size,
            sha256=sha256_file(local),
            downloaded_at=utc_now(),
            licence=source.licence,
            notes=remote.notes,
        )
    )
    return FetchResult(source.name, rel, "fetched", size)


def fetch_sources(
    sources: Iterable[Source],
    data_dir: Path,
    *,
    opener: Opener = default_opener,
    log: Callable[[str], None] = print,
    progress_factory: Callable[[str], ProgressFn | None] = lambda _: None,
    sleep: Callable[[float], None] = time.sleep,
) -> list[FetchResult]:
    """Fetch every file of `sources`, saving the manifest after each one."""
    manifest_path = data_dir / "manifest.yaml"
    manifest = load_manifest(manifest_path)
    items = [(s, f) for s in sources for f in s.files]
    results: list[FetchResult] = []
    for i, (source, remote) in enumerate(items, start=1):
        label = f"[{i}/{len(items)}] {source.name}/{remote.filename}"
        log(f"{label} ...")
        result = fetch_file(
            source,
            remote,
            data_dir,
            manifest,
            opener=opener,
            sleep=sleep,
            progress=progress_factory(label),
        )
        save_manifest(manifest, manifest_path)
        detail = result.error if result.status == "failed" else format_bytes(result.bytes)
        log(f"{label} {result.status} ({detail})")
        results.append(result)
    return results


def summarise(results: list[FetchResult]) -> str:
    counts = {s: sum(r.status == s for r in results) for s in ("fetched", "skipped", "failed")}
    present = sum(r.bytes for r in results if r.status != "failed")
    lines = [
        f"Summary: {counts['fetched']} fetched, {counts['skipped']} skipped, "
        f"{counts['failed']} failed; {format_bytes(present)} on disk for these files."
    ]
    lines += [f"  FAILED {r.local_path}: {r.error}" for r in results if r.status == "failed"]
    if counts["failed"]:
        lines.append("Re-run the same command to retry; partial files resume.")
    return "\n".join(lines)


def format_bytes(n: int) -> str:
    size = float(n)
    for unit in ("B", "KB", "MB", "GB"):
        if size < 1000 or unit == "GB":
            return f"{size:.1f} {unit}" if unit != "B" else f"{n} B"
        size /= 1000
    raise AssertionError("unreachable")
