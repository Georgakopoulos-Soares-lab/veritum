"""openFDA drug label bulk export: check that the downloaded files are the pinned export.

openFDA keeps only its newest weekly export, at fixed file names, so a fetch made after the
next weekly update would silently get different labels. `veritum data fetch openfda` saves the
download index (`download.json`) with the parts, and `check_export` compares the index's
drug label export date and part count with the pin in `ingest/sources.py`.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from veritum.ingest.sources import OPENFDA_LABEL_DIR, OPENFDA_LABEL_EXPORT, OPENFDA_LABEL_PARTS


class ExportMismatchError(ValueError):
    """The downloaded openFDA index is not the pinned drug label export."""


def label_export(index: dict[str, Any]) -> tuple[str, int, int]:
    """(export date, number of parts, total records) of the drug label export in an index."""
    label = index["results"]["drug"]["label"]
    return str(label["export_date"]), len(label["partitions"]), int(label["total_records"])


def check_export(data_dir: Path) -> str:
    """Raise ExportMismatchError unless the saved index is the pinned export; return a summary."""
    path = data_dir / "raw" / "openfda" / OPENFDA_LABEL_DIR / "download.json"
    if not path.is_file():
        raise ExportMismatchError(f"{path} is missing; run `veritum data fetch openfda`")
    date, parts, records = label_export(json.loads(path.read_text(encoding="utf-8")))
    if (date, parts) != (OPENFDA_LABEL_EXPORT, OPENFDA_LABEL_PARTS):
        raise ExportMismatchError(
            f"openFDA now serves the drug label export of {date} ({parts} parts), not the "
            f"pinned {OPENFDA_LABEL_EXPORT} ({OPENFDA_LABEL_PARTS} parts): the downloaded parts "
            "may mix exports. Update the pin in ingest/sources.py and fetch again."
        )
    return f"openFDA drug label export {date}: {parts} parts, {records:,} records"
