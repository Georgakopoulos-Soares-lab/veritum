"""`veritum data setup`: get the pinned public data into this install's `data/` folder.

Steps, each reported per file:

1. Raw files (`configs/data_pins.yaml`, evidence sources; `--minimal`: only what the three dev
   variants read; `--with-evaluation` adds the benchmark sources). A file already present with
   the pinned sha256 is kept. Otherwise it is copied from `--mirror` (another data folder, e.g.
   a colleague's or an older install) or downloaded from its URL (allowed hosts only,
   `ingest.sources.check_allowed`), and then checked against the pinned sha256: a file that does
   not match is moved aside (`*.mismatch`) and reported, never used. `extract` and `manual`
   files cannot be downloaded (see `release.pins`); they come only from `--mirror`. Cancer
   Hotspots (`SOURCE_ONLY`) is always downloaded from its own URL, never copied from a mirror.
2. Every verified raw file gets its pinned entry in `data/manifest.yaml` (the entry the tools'
   version strings read).
3. Processed tables: the ones VERITUM builds from raw files are built now (GENCODE tables, the
   hg38 FASTA, the AlphaMissense and ClinVar indexes, the FDA label index); the dev variants'
   other tables (`keyed`, `command`) are copied from `--processed-from` (a data folder with
   those files, such as the unpacked data deposit) when given and their sha256 matches, else
   reported missing. `command` tables can instead be built with the `veritum data build-*`
   commands (`ingest/build_cli.py`). A tool that finds a
   table missing reports its source as not covered (never as benign).
4. Keys: whether `ALPHAGENOME_API_KEY` is set (environment or this install's `.env`). The value
   is never read into the report, printed or logged. Without it, AlphaGenome and AVI lines are
   "not covered".

Nothing is written outside this repo folder (`veritum.guard`).
"""

from __future__ import annotations

import dataclasses
import datetime as dt
import os
import shutil
import ssl
import time
import urllib.error
import urllib.request
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from veritum.ingest.fetch import (
    IncompleteDownloadError,
    Opener,
    _download_once,
    format_bytes,
)
from veritum.ingest.manifest import (
    CopiedEntry,
    ManifestEntry,
    load_manifest,
    save_manifest,
    sha256_file,
)
from veritum.ingest.sources import DisallowedURLError, check_allowed
from veritum.paths import REPO_ROOT
from veritum.release.pins import Pins, ProcessedPin, RawPin

# Added to `--minimal`: the raw inputs of the `tool` tables the dev variants read, and the
# liftover chain (read by the C++ `liftover` library, which a traced run cannot see; CIViC and
# the selection level lift GRCh37 coordinates with it).
MINIMAL_BUILD_INPUTS = (
    "raw/ucsc_chain/hg19ToHg38.over.chain.gz",
    "raw/alphamissense/AlphaMissense_hg38.tsv.gz",
    "raw/clinvar/archive/clinvar_20261101.vcf.gz",
    "raw/gencode/gencode.v46.basic.annotation.gtf.gz",
    "raw/grch38/hg38.fa.gz",
)
MINIMAL_BUILD_PREFIXES = ("raw/openfda/drug-label-2026-11-20/drug-label-",)
# Tables a dev report depends on without opening them: measured_rna's version reads the T2
# tables' manifest entries (tools/rna.py `data_version`).
MINIMAL_EXTRA_PROCESSED = tuple(
    f"processed/t2/{name}"
    for name in (
        "expression.parquet",
        "expression_pairs.parquet",
        "truncating.parquet",
        "splicing.parquet",
    )
)
KEY_NAME = "ALPHAGENOME_API_KEY"
# Sources whose files are never copied from `--mirror`: each install downloads them from their
# own URL, so no copy of them is handed on (Cancer Hotspots states no data license; it is
# shown with its citation, never redistributed).
SOURCE_ONLY = frozenset({"cancer_hotspots"})

Status = Literal[
    "present",
    "copied",
    "downloaded",
    "mismatch",
    "missing",
    "failed",
    "planned",
    "built",
    "on first use",
]
FIRST_USE = "on first use"


@dataclass
class Step:
    path: str
    status: Status
    detail: str = ""


@dataclass
class SetupReport:
    raw: list[Step] = field(default_factory=list)
    built: list[Step] = field(default_factory=list)
    processed: list[Step] = field(default_factory=list)
    alphagenome_key: bool = False

    @property
    def ok(self) -> bool:
        bad = {"mismatch", "missing", "failed"}
        return not any(s.status in bad for s in [*self.raw, *self.built, *self.processed])


def _rel(local_path: str) -> str:
    """data/raw/x -> raw/x (path inside the data folder)."""
    return local_path.split("/", 1)[1]


def is_minimal_input(rel: str) -> bool:
    return rel in MINIMAL_BUILD_INPUTS or rel.startswith(MINIMAL_BUILD_PREFIXES)


def select_raw(
    pins: Pins, minimal: bool, with_evaluation: bool, only: Iterable[str] = ()
) -> list[RawPin]:
    """The raw pins to get: evidence sources (and evaluation ones on request), all or the
    minimal set, narrowed to paths containing one of `only` when given."""
    wanted = list(only)
    out = []
    for p in pins.raw:
        if wanted and not any(w in p.local_path for w in wanted):
            continue
        if p.role == "evaluation" and not with_evaluation:
            continue
        if minimal and not (p.minimal or is_minimal_input(_rel(p.local_path))):
            continue
        out.append(p)
    return out


def certifi_context() -> ssl.SSLContext:
    """TLS context with certifi's certificate bundle: Python's system
    certificates on macOS fail for hgdownload.soe.ucsc.edu."""
    import certifi

    return ssl.create_default_context(cafile=certifi.where())


def certifi_opener(request: urllib.request.Request, timeout: float) -> Any:
    """`ingest.fetch.default_opener` with certifi's certificate bundle."""
    return urllib.request.urlopen(request, timeout=timeout, context=certifi_context())


def _matches(path: Path, size: int, sha: str) -> bool:
    return path.is_file() and path.stat().st_size == size and sha256_file(path) == sha


def _quarantine(path: Path) -> str:
    bad = path.with_name(path.name + ".mismatch")
    os.replace(path, bad)
    return bad.name


def _download(
    url: str, target: Path, opener: Opener, retries: int, sleep: Callable[[float], None]
) -> str | None:
    """Download to `target` (resuming a .part file); an error message, or None."""
    part = target.with_name(target.name + ".part")
    error: str | None = None
    for attempt in range(1, retries + 1):
        try:
            _download_once(url, part, opener, 120.0, None)
            os.replace(part, target)
            return None
        except urllib.error.HTTPError as exc:
            error = f"HTTP {exc.code}"
            if exc.code in (401, 403, 404, 410):
                break
        except (OSError, IncompleteDownloadError) as exc:
            error = f"{type(exc).__name__}: {exc}"
        if attempt < retries:
            sleep(2.0**attempt)
    return error


def get_raw(
    pin: RawPin,
    data_dir: Path,
    *,
    mirror: Path | None,
    dry_run: bool,
    opener: Opener,
    retries: int = 3,
    sleep: Callable[[float], None] = time.sleep,
) -> Step:
    rel = _rel(pin.local_path)
    target = data_dir / rel
    size = format_bytes(pin.bytes)
    if _matches(target, pin.bytes, pin.sha256):
        return Step(rel, "present", size)
    source = mirror / rel if mirror is not None and pin.source not in SOURCE_ONLY else None
    have_mirror = source is not None and source.is_file()
    if dry_run:
        where = "mirror" if have_mirror else (pin.url if pin.how == "download" else "not found")
        return Step(rel, "planned", f"{size} from {where}")
    target.parent.mkdir(parents=True, exist_ok=True)
    if have_mirror and source is not None:
        if not _matches(source, pin.bytes, pin.sha256):
            return Step(rel, "mismatch", "the mirror's copy does not match the pinned sha256")
        shutil.copyfile(source, target)
        return Step(rel, "copied", f"{size} from the mirror")
    if pin.how != "download":
        why = {
            "extract": "a gnomAD extract (read by HTTP range: veritum data gnomad-extract); "
            "no direct URL",
            "manual": f"no downloadable URL ({pin.url})",
        }[pin.how]
        return Step(rel, "missing", f"{why}; give --mirror with a copy")
    try:
        check_allowed(pin.url)
    except DisallowedURLError as exc:
        return Step(rel, "failed", str(exc))
    error = _download(pin.url, target, opener, retries, sleep)
    if error is not None:
        return Step(rel, "failed", f"{error} for {pin.url}")
    if not _matches(target, pin.bytes, pin.sha256):
        moved = _quarantine(target)
        return Step(
            rel,
            "mismatch",
            f"{pin.url} now serves a different file (kept as {moved}); the pinned version "
            "is not available from this URL",
        )
    return Step(rel, "downloaded", size)


def record_raw(data_dir: Path, pins: Iterable[RawPin], now: dt.datetime) -> int:
    """Add the pinned manifest entry of every raw file that is present and verified."""
    path = data_dir / "manifest.yaml"
    manifest = load_manifest(path)
    n = 0
    for p in pins:
        entry = manifest.get(p.local_path)
        if entry is None or (entry.sha256, entry.url) != (p.sha256, p.url):
            manifest.upsert(
                ManifestEntry(
                    source=p.source,
                    url=p.url,
                    local_path=p.local_path,
                    bytes=p.bytes,
                    sha256=p.sha256,
                    downloaded_at=now,
                    licence=p.licence,
                    notes=p.notes,
                )
            )
            n += 1
    save_manifest(manifest, path)
    return n


def build_tables(data_dir: Path, dry_run: bool = False) -> list[Step]:
    """Build the processed tables VERITUM can build from raw files (skipped when their raw
    file is not here). Uses the tools' own builders, so a table lands where the tools look."""
    from veritum.tools import alphamissense, clinvar, fda_labels, gencode, reference
    from veritum.tools.base import ToolContext
    from veritum.tools.snapshots import snapshots

    ctx = dataclasses.replace(ToolContext(), data_dir=data_dir, cache_path=None, runs_dir=None)
    manifest = load_manifest(data_dir / "manifest.yaml")

    def have(rel: str) -> bool:
        return manifest.get(f"{data_dir.name}/{rel}") is not None and (data_dir / rel).is_file()

    jobs: list[tuple[str, list[str], Callable[[], Path], Callable[[], object]]] = [
        (
            "GENCODE tables",
            [f"raw/gencode/{gencode.RAW}"],
            lambda: gencode.tables_dir(ctx) / "cds.parquet",
            lambda: gencode.build_tables(ctx),
        ),
        (
            "hg38 FASTA",
            [f"raw/grch38/{reference.RAW}"],
            lambda: Path(f"{reference.reference_path(ctx)}.fai"),
            lambda: reference.build_reference(ctx),
        ),
        (
            "AlphaMissense index",
            [f"raw/alphamissense/{alphamissense.RAW}"],
            lambda: alphamissense.index_path(ctx),
            lambda: alphamissense.build_index(ctx),
        ),
    ]
    for snap in snapshots()["clinvar"]:
        jobs.append(
            (
                f"ClinVar index {snap.release}",
                [f"raw/clinvar/{snap.path()}"],
                lambda snap=snap: clinvar.index_path(ctx, snap),  # type: ignore[misc]
                lambda snap=snap: clinvar.build_index(ctx, snap),  # type: ignore[misc]
            )
        )
    jobs.append(
        (
            "FDA label index",
            [f"raw/{fda_labels.SOURCE}/{p}" for p in fda_labels.PARTS],
            lambda: fda_labels.index_path(ctx),
            lambda: fda_labels.ensure_index(ctx),
        )
    )
    steps = []
    for name, inputs, out, build in jobs:
        if not all(have(i) for i in inputs):
            continue
        target = out()
        if target.is_file():
            steps.append(Step(name, "present", target.relative_to(data_dir).as_posix()))
            continue
        if dry_run:
            steps.append(Step(name, "planned", target.relative_to(data_dir).as_posix()))
            continue
        started = time.monotonic()
        try:
            build()
        except Exception as exc:  # report every build, not just the first failure
            steps.append(Step(name, "failed", f"{type(exc).__name__}: {exc}"))
            continue
        took = time.monotonic() - started
        steps.append(
            Step(name, "built", f"{target.relative_to(data_dir).as_posix()} in {took:.0f} s")
        )
    return steps


def get_processed(
    pin: ProcessedPin, data_dir: Path, *, processed_from: Path | None, dry_run: bool
) -> Step:
    rel = _rel(pin.local_path)
    target = data_dir / rel
    if _matches(target, pin.bytes, pin.sha256):
        if pin.mtime_ns is not None and target.stat().st_mtime_ns != pin.mtime_ns:
            os.utime(target, ns=(pin.mtime_ns, pin.mtime_ns))
        return Step(rel, "present", f"{pin.built}: {pin.builder}")
    if target.is_file() and pin.built == "tool":
        return Step(rel, "present", "built by VERITUM here (bytes differ from the pinned copy)")
    if pin.built == "tool" and FIRST_USE in pin.builder:
        return Step(rel, "on first use", pin.builder)
    if pin.built == "tool":
        return Step(
            rel, "missing", f"not built: {pin.builder}; its raw file is missing or its build failed"
        )
    source = processed_from / rel if processed_from is not None else None
    if source is None or not source.is_file():
        how = (
            "needs AlphaGenome outputs (your own key) or a copy (--processed-from)"
            if pin.built == "keyed"
            else "build it with that command, or give --processed-from with a copy"
        )
        return Step(rel, "missing", f"{pin.builder}; {how}")
    if dry_run:
        return Step(rel, "planned", "from --processed-from")
    if not _matches(source, pin.bytes, pin.sha256):
        return Step(rel, "mismatch", "the --processed-from copy does not match the pinned sha256")
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source, target)
    if pin.mtime_ns is not None:
        os.utime(target, ns=(pin.mtime_ns, pin.mtime_ns))
    return Step(rel, "copied", f"{format_bytes(pin.bytes)} from --processed-from ({pin.built})")


def record_processed(
    data_dir: Path, pins: Iterable[ProcessedPin], steps: Iterable[Step], origin: Path, now: Any
) -> None:
    copied = {s.path for s in steps if s.status == "copied"}
    if not copied:
        return
    path = data_dir / "manifest.yaml"
    manifest = load_manifest(path)
    for p in pins:
        if _rel(p.local_path) not in copied:
            continue
        manifest.copied = [c for c in manifest.copied if c.local_path != p.local_path]
        src = origin / _rel(p.local_path)
        manifest.copied.append(
            CopiedEntry(
                local_path=p.local_path,
                bytes=p.bytes,
                sha256=p.sha256,
                copied_from=str(src),
                source_modified_at=dt.datetime.fromtimestamp(src.stat().st_mtime, dt.UTC),
                copied_at=now,
                notes=f"veritum data setup --processed-from ({p.built}: {p.builder})",
            )
        )
    manifest.copied.sort(key=lambda c: c.local_path)
    save_manifest(manifest, path)


def has_alphagenome_key(env_file: Path | None = None) -> bool:
    """True when ALPHAGENOME_API_KEY is set in the environment or this install's .env. The
    value is never returned, printed or logged."""
    if os.environ.get(KEY_NAME):
        return True
    env = env_file if env_file is not None else REPO_ROOT / ".env"
    if not env.is_file():
        return False
    for line in env.read_text(encoding="utf-8").splitlines():
        name, _, value = line.partition("=")
        if name.strip() == KEY_NAME and value.strip().strip("'\""):
            return True
    return False


def setup_data(
    pins: Pins,
    data_dir: Path,
    *,
    minimal: bool = False,
    with_evaluation: bool = False,
    mirror: Path | None = None,
    processed_from: Path | None = None,
    build: bool = True,
    only: Iterable[str] = (),
    dry_run: bool = False,
    opener: Opener = certifi_opener,
    log: Callable[[str], None] = print,
    sleep: Callable[[float], None] = time.sleep,
) -> SetupReport:
    report = SetupReport(alphagenome_key=has_alphagenome_key())
    chosen = select_raw(pins, minimal, with_evaluation, only)
    if not dry_run:
        data_dir.mkdir(parents=True, exist_ok=True)
    for i, pin in enumerate(chosen, 1):
        step = get_raw(pin, data_dir, mirror=mirror, dry_run=dry_run, opener=opener, sleep=sleep)
        log(f"[{i}/{len(chosen)}] {step.path}: {step.status} {step.detail}".rstrip())
        report.raw.append(step)
    now = dt.datetime.now(dt.UTC)
    if not dry_run:
        ok = {s.path for s in report.raw if s.status in ("present", "copied", "downloaded")}
        record_raw(data_dir, [p for p in chosen if _rel(p.local_path) in ok], now)
    # Copies first: some builds read copied tables (the FDA label index reads the calibration
    # labels' gene list).
    wanted = [p for p in pins.processed if (p.minimal or not minimal) and not list(only)]
    copies = {
        p.local_path: get_processed(p, data_dir, processed_from=processed_from, dry_run=dry_run)
        for p in wanted
        if p.built != "tool"
    }
    if processed_from is not None and not dry_run:
        record_processed(data_dir, wanted, copies.values(), processed_from, now)
    if build:
        for step in build_tables(data_dir, dry_run=dry_run):
            log(f"build {step.path}: {step.status} {step.detail}".rstrip())
            report.built.append(step)
    for ppin in wanted:
        step = copies.get(ppin.local_path) or get_processed(
            ppin, data_dir, processed_from=processed_from, dry_run=dry_run
        )
        log(f"processed {step.path}: {step.status} {step.detail}".rstrip())
        report.processed.append(step)
    return report


def summary(report: SetupReport) -> str:
    def counts(steps: list[Step]) -> str:
        found: dict[str, int] = {}
        for s in steps:
            found[s.status] = found.get(s.status, 0) + 1
        return ", ".join(f"{n} {k}" for k, n in sorted(found.items())) or "none"

    lines = [
        f"Raw files: {counts(report.raw)}.",
        f"Built tables: {counts(report.built)}.",
        f"Processed tables (dev variants): {counts(report.processed)}.",
        "AlphaGenome key: "
        + (
            "set (AlphaGenome and AVI lines can be computed)."
            if report.alphagenome_key
            else "not set; AlphaGenome and AVI lines will be reported as not covered."
        ),
    ]
    bad = [s for s in [*report.raw, *report.built, *report.processed] if s.status in
           ("mismatch", "missing", "failed")]  # fmt: skip
    lines += [f"  {s.status.upper()} {s.path}: {s.detail}" for s in bad]
    return "\n".join(lines)
