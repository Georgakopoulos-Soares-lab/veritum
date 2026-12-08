"""CIViC-Fact claim–evidence pairs for the verifier test.

Build v2026.06.09 (`data/raw/civicfact/`). The dataset adds no license of its own: each entry
inherits its source article's license (`document.license`). VERITUM keeps every pair with its
label and license; the default verifier subset is the `test` partition restricted to entries
with a Creative Commons or CC0 license (docs/data-sources.md).
"""

from __future__ import annotations

import gzip
import json
from collections import Counter
from pathlib import Path
from typing import Any

CC_LICENSES = {"CC BY", "CC BY-NC", "CC BY-NC-ND", "CC BY-NC-SA", "CC BY-SA", "CC BY-ND", "CC0"}
KEEP = (
    "id",
    "civic.id",
    "claim.id",
    "claim.generated",
    "claim.source",
    "claim.flat",
    "evidence.flat",
    "gold_label_name",
    "partition",
    "document.pmid",
    "document.pmcid",
    "document.license",
)


def license_group(value: object) -> str:
    text = str(value or "").strip()
    return text if text in CC_LICENSES else "none"


def load_pairs(path: Path) -> list[dict[str, Any]]:
    with gzip.open(path, "rt", encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def slim(pairs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out = []
    for p in pairs:
        row = {k: p.get(k) for k in KEEP}
        row["license_group"] = license_group(p.get("document.license"))
        row["verifier_subset"] = row["partition"] == "test" and row["license_group"] != "none"
        out.append(row)
    return out


def counts(rows: list[dict[str, Any]]) -> dict[str, Any]:
    by = Counter((r["partition"], r["gold_label_name"]) for r in rows)
    subset = [r for r in rows if r["verifier_subset"]]
    return {
        "pairs": len(rows),
        "civic_claims": len({r["civic.id"] for r in rows if r["civic.id"]}),
        "documents": len({r["document.pmid"] for r in rows if r["document.pmid"]}),
        "by_partition_label": {f"{p}/{lab}": n for (p, lab), n in sorted(by.items())},
        "by_license": dict(Counter(r["license_group"] for r in rows).most_common()),
        "generated_claims": sum(1 for r in rows if str(r["claim.generated"]) == "True"),
        "verifier_subset": len(subset),
        "verifier_subset_by_label": dict(Counter(r["gold_label_name"] for r in subset)),
    }
