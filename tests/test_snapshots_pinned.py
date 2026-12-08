"""Pinned normal-mode knowledge files and T1 label-only snapshots (amendment 2026-11-20)."""

from __future__ import annotations

import datetime as dt

from veritum.tools.runconfig import parse_t1_rules
from veritum.tools.snapshots import Snapshot, parse_snapshots, select_snapshot, snapshots

D = dt.date.fromisoformat


def test_normal_mode_resolves_to_the_pinned_files() -> None:
    """No cut-off (as_of None): ClinVar 20261101 and the CIViC nightly of 2026-11-07, the
    files the system was validated on; never the refreshed T1 label snapshots."""
    clinvar, civic = select_snapshot("clinvar", None), select_snapshot("civic", None)
    assert (clinvar.release, clinvar.date) == ("20261101", D("2026-11-01"))
    assert (civic.release, civic.date) == ("nightly-2026-11-07", D("2026-11-07"))
    assert not clinvar.label_only and not civic.label_only
    # a date after every snapshot still never reaches a label-only one
    assert select_snapshot("clinvar", "2027-06-30").release == "20261101"
    assert select_snapshot("civic", "2027-06-30").release == "nightly-2026-11-07"


def test_t1_freeze_mode_still_resolves_to_the_cutoff() -> None:
    assert select_snapshot("clinvar", "2026-07-06").release == "20260706"
    assert select_snapshot("civic", "2026-07-06").release == "01-Jul-2026"
    rules = parse_t1_rules(
        {"t1": {"earliest_cutoff": "2025-01-01", "cutoffs": ["2026-07-06"]}}, snapshots()
    )
    assert rules.cutoffs == (D("2026-07-06"),)  # the label snapshots still come later


def test_label_only_parsing_and_dated_nightly_paths() -> None:
    snaps = parse_snapshots(
        {
            "clinvar": [
                {"date": "2026-01-04", "release": "20260104"},
                {"date": "2026-11-15", "release": "current", "label_only": True},
            ],
            "civic": [
                {"date": "2026-11-07", "release": "nightly-2026-11-07"},
                {"date": "2026-11-19", "release": "nightly", "label_only": True},
            ],
        }
    )
    assert select_snapshot("clinvar", None, snaps).release == "20260104"
    assert select_snapshot("civic", None, snaps).release == "nightly-2026-11-07"
    pinned = Snapshot("civic", D("2026-11-07"), "nightly-2026-11-07")
    assert pinned.path("VariantSummaries") == (
        "nightly-2026-11-07/nightly-2026-11-07-VariantSummaries.tsv"
    )
    assert set(pinned.files().values()) == {
        f"https://civicdb.org/downloads/nightly/nightly-{k}.tsv"
        for k in ("VariantSummaries", "MolecularProfileSummaries", "ClinicalEvidenceSummaries")
    }
    assert Snapshot("civic", D("2026-11-19"), "nightly").path("VariantSummaries") == (
        "nightly-VariantSummaries.tsv"
    )
