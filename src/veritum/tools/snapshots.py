"""Dated ClinVar and CIViC snapshots (configured in snapshots.yaml) and `as_of` selection.

Snapshots marked `label_only` (the refreshed T1 label snapshots, amendment 2026-11-20) are
never served by the tools: `select_snapshot` skips them, so runs without a cut-off (`as_of`
None) use the newest other snapshot — the pinned files the system was validated on (ClinVar
20261101, CIViC nightly of 2026-11-07). The T1 label builder picks them by release name.
"""

from __future__ import annotations

import datetime as dt
from dataclasses import dataclass
from functools import cache
from importlib.resources import files
from typing import Literal

import yaml

SnapshotSource = Literal["clinvar", "civic"]
CLINVAR_ARCHIVE = "https://ftp.ncbi.nlm.nih.gov/pub/clinvar/vcf_GRCh38/archive_2.0/"
CLINVAR_CURRENT = "https://ftp.ncbi.nlm.nih.gov/pub/clinvar/vcf_GRCh38/clinvar.vcf.gz"
CIVIC_DOWNLOADS = "https://civicdb.org/downloads/"
CIVIC_KINDS = ("VariantSummaries", "MolecularProfileSummaries", "ClinicalEvidenceSummaries")


class SnapshotError(ValueError):
    pass


@dataclass(frozen=True)
class Snapshot:
    source: SnapshotSource
    date: dt.date
    release: str  # ClinVar: YYYYMMDD or "current"; CIViC: DD-Mon-YYYY, "nightly" or nightly-<date>
    label_only: bool = False  # a T1 label snapshot: never served by select_snapshot

    @property
    def label(self) -> str:
        return f"{self.source}:{self.release}:{self.date.isoformat()}"

    def files(self) -> dict[str, str]:
        """{path under data/raw/<source>/: URL} for this snapshot."""
        if self.source == "clinvar":
            if self.release == "current":
                return {"clinvar.vcf.gz": CLINVAR_CURRENT}
            name = f"clinvar_{self.release}.vcf.gz"
            return {f"archive/{name}": f"{CLINVAR_ARCHIVE}{self.release[:4]}/{name}"}
        folder = "" if self.release == "nightly" else f"{self.release}/"
        # A dated nightly (`nightly-YYYY-MM-DD`) is a kept copy of an earlier nightly download:
        # its URL is the nightly's, which now serves later data (so it cannot be re-fetched).
        remote = "nightly" if self.release.startswith("nightly") else self.release
        return {
            f"{folder}{self.release}-{kind}.tsv": (f"{CIVIC_DOWNLOADS}{remote}/{remote}-{kind}.tsv")
            for kind in CIVIC_KINDS
        }

    def path(self, kind: str = "") -> str:
        """Path under data/raw/<source>/ of the ClinVar VCF, or of one CIViC table."""
        if self.source == "clinvar":
            return next(iter(self.files()))
        return next(p for p in self.files() if p.endswith(f"-{kind}.tsv"))


def parse_snapshots(config: dict[str, list[dict[str, object]]]) -> dict[str, list[Snapshot]]:
    out: dict[str, list[Snapshot]] = {}
    for source in ("clinvar", "civic"):
        entries = config.get(source) or []
        snaps = [
            Snapshot(source, _as_date(e["date"]), str(e["release"]), bool(e.get("label_only")))
            for e in entries
        ]
        if not snaps:
            raise SnapshotError(f"no {source} snapshots configured")
        dates = [s.date for s in snaps]
        if dates != sorted(dates) or len(set(dates)) != len(dates):
            raise SnapshotError(f"{source} snapshot dates must be strictly increasing")
        out[source] = snaps
    return out


def _as_date(value: object) -> dt.date:
    if isinstance(value, dt.date):
        return value
    return dt.date.fromisoformat(str(value))


@cache
def snapshots() -> dict[str, list[Snapshot]]:
    """Snapshots from the packaged snapshots.yaml."""
    text = (files("veritum.tools") / "snapshots.yaml").read_text(encoding="utf-8")
    return parse_snapshots(yaml.safe_load(text))


def select_snapshot(
    source: SnapshotSource,
    as_of: dt.date | str | None,
    available: dict[str, list[Snapshot]] | None = None,
) -> Snapshot:
    """Latest servable snapshot on or before `as_of` (None = the latest servable one, i.e. the
    pinned normal-mode release). `label_only` snapshots are never served."""
    snaps = [s for s in (available or snapshots())[source] if not s.label_only]
    if as_of is None:
        return snaps[-1]
    when = _as_date(as_of)
    eligible = [s for s in snaps if s.date <= when]
    if not eligible:
        raise SnapshotError(
            f"as_of {when.isoformat()} is before the earliest {source} snapshot "
            f"({snaps[0].date.isoformat()})"
        )
    return eligible[-1]
