"""Open-access status of the v3 reference PMIDs: reporting metadata kept
outside the frozen set.

The v3 references (`references.jsonl`, frozen) list 30 CIViC PMIDs with `unknown` open-access
status: PMIDs of codon, exon and class items that the v2 PMC ID Converter request did not
cover. One more request (approved 2026-11-23) asks NCBI's PMC ID Converter for
them. The answer and the updated statuses are written to `oa_status_v3.json` next to the frozen
files; `freeze.json` and the frozen files are not touched, and the file is not one of the
files the v3 freeze lists.
"""

from __future__ import annotations

import datetime as dt
import json
import urllib.request
from collections import Counter
from collections.abc import Callable
from pathlib import Path
from typing import Any

from veritum.ingest.sources import check_allowed

OUT_NAME = "oa_status_v3.json"
IDCONV_BASE = (
    "https://pmc.ncbi.nlm.nih.gov/tools/idconv/api/v1/articles/?tool=veritum&format=json&ids="
)


def pmid_status(refs_path: Path) -> dict[str, str]:
    """PMID -> open-access status in a references file (the same PMID has one status)."""
    out: dict[str, str] = {}
    with refs_path.open(encoding="utf-8") as fh:
        for line in fh:
            for lit in json.loads(line)["references"]["literature"]:
                out[lit["pmid"]] = lit["open_access"]
    return out


def report_pmids(refs_path: Path, manifest_path: Path) -> set[str]:
    """PMIDs of report-set variants (the counts in docs/benchmark.md)."""
    import csv

    with manifest_path.open(encoding="utf-8", newline="") as fh:
        report = {r["item_id"] for r in csv.DictReader(fh, delimiter="\t") if r["set"] == "report"}
    out: set[str] = set()
    with refs_path.open(encoding="utf-8") as fh:
        for line in fh:
            rec = json.loads(line)
            if rec["item_id"] in report:
                out |= {lit["pmid"] for lit in rec["references"]["literature"]}
    return out


def idconv_statuses(answer: dict[str, Any]) -> dict[str, dict[str, str]]:
    """PMID -> {status, pmcid} from a PMC ID Converter answer: `pmc` (a PMC copy; license not
    reported by the converter), `no_pmc` (valid PMID, no PMC copy) or `unknown` (invalid ID),
    as in the v2 rule (`benchmarks.sources.add_idconv`)."""
    out: dict[str, dict[str, str]] = {}
    for rec in answer.get("records") or []:
        pmid = str(rec.get("pmid") or rec.get("requested-id") or "").strip()
        if not pmid.isdigit():
            continue
        pmcid = str(rec.get("pmcid") or "").strip()
        err = str(rec.get("errmsg") or "").lower()
        if pmcid:
            out[pmid] = {"status": "pmc", "pmcid": pmcid}
        elif "invalid" in err:
            out[pmid] = {"status": "unknown", "pmcid": ""}
        else:
            out[pmid] = {"status": "no_pmc", "pmcid": ""}
    return out


def shares(status: dict[str, str]) -> dict[str, Any]:
    counts = Counter(status.values())
    in_pmc = counts["pmc"] + counts["pmc_cc"]
    known = in_pmc + counts["no_pmc"]
    n = len(status)
    return {
        "pmids": n,
        "open_access": dict(sorted(counts.items())),
        "in_pmc_share_all": round(in_pmc / n, 3) if n else None,
        "in_pmc_share_known": round(in_pmc / known, 3) if known else None,
        "cc_license_share_all": round(counts["pmc_cc"] / n, 3) if n else None,
    }


def _get(url: str) -> dict[str, Any]:
    check_allowed(url)
    req = urllib.request.Request(url, headers={"User-Agent": "veritum (research)"})
    with urllib.request.urlopen(req, timeout=60) as resp:  # noqa: S310 (allowlisted https)
        answer: dict[str, Any] = json.loads(resp.read().decode("utf-8"))
    return answer


def build_oa_status(
    out_dir: Path,
    today: dt.date | None = None,
    fetch: Callable[[str], dict[str, Any]] = _get,
) -> dict[str, Any]:
    """One PMC ID Converter request for the frozen references' `unknown` PMIDs; writes
    `oa_status_v3.json` (refuses to overwrite it, so the request is made once)."""
    target = out_dir / OUT_NAME
    if target.exists():
        raise FileExistsError(f"{target} exists: the request was made already")
    refs = out_dir / "references.jsonl"
    status = pmid_status(refs)
    unknown = sorted((p for p, s in status.items() if s == "unknown"), key=int)
    url = IDCONV_BASE + ",".join(unknown)
    answer = fetch(url) if unknown else {"records": []}
    found = idconv_statuses(answer)
    updated = {
        p: (found[p]["status"] if p in found and s == "unknown" else s) for p, s in status.items()
    }
    report = report_pmids(refs, out_dir / "manifest.tsv")
    record = {
        "note": "Reporting metadata outside the frozen v3 set: open-access status "
        "of the v3 reference PMIDs after one PMC ID Converter request for those with unknown "
        "status. freeze.json and the frozen files are unchanged.",
        "date": (today or dt.date.today()).isoformat(),
        "request": {"url": url, "pmids": unknown, "service": "NCBI PMC ID Converter API"},
        "answer": answer,
        "requested": {p: found.get(p, {"status": "unknown", "pmcid": ""}) for p in unknown},
        "status_by_pmid": dict(sorted(updated.items(), key=lambda x: int(x[0]))),
        "report_set": {
            "frozen_v3": shares({p: status[p] for p in report}),
            "updated": shares({p: updated[p] for p in report}),
        },
        "all_variants": {"frozen_v3": shares(status), "updated": shares(updated)},
    }
    target.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    return record
