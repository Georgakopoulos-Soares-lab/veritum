"""One PMC ID Converter request for the v3 references' unknown PMIDs, written
outside the frozen set."""

from __future__ import annotations

import datetime as dt
import json
from pathlib import Path
from typing import Any

import pytest

from veritum.benchmarks import oa_status


def _refs(out: Path) -> None:
    rows = [
        {"item_id": "A", "references": {"literature": [
            {"pmid": "1", "open_access": "pmc_cc"}, {"pmid": "2", "open_access": "unknown"}]}},
        {"item_id": "B", "references": {"literature": [
            {"pmid": "3", "open_access": "unknown"}, {"pmid": "4", "open_access": "unknown"},
            {"pmid": "5", "open_access": "no_pmc"}]}},
    ]  # fmt: skip
    (out / "references.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    (out / "manifest.tsv").write_text("set\titem_id\nreport\tA\ndev\tB\n")
    (out / "freeze.json").write_text("{}\n")


ANSWER: dict[str, Any] = {
    "records": [
        {"pmid": 2, "pmcid": "PMC22"},
        {"requested-id": "3"},  # valid PMID, no PMC copy
        {"requested-id": "4", "errmsg": "invalid article id"},
    ]
}


def test_build_oa_status(tmp_path: Path) -> None:
    _refs(tmp_path)
    urls: list[str] = []

    def fetch(url: str) -> dict[str, Any]:
        urls.append(url)
        return ANSWER

    frozen = (tmp_path / "freeze.json").read_bytes()
    rec = oa_status.build_oa_status(tmp_path, dt.date(2026, 11, 23), fetch)
    assert urls == [oa_status.IDCONV_BASE + "2,3,4"] and "tool=veritum" in urls[0]
    assert "email" not in urls[0]
    assert rec["requested"] == {
        "2": {"status": "pmc", "pmcid": "PMC22"},
        "3": {"status": "no_pmc", "pmcid": ""},
        "4": {"status": "unknown", "pmcid": ""},
    }
    assert rec["status_by_pmid"] == {"1": "pmc_cc", "2": "pmc", "3": "no_pmc", "4": "unknown",
                                     "5": "no_pmc"}  # fmt: skip
    assert rec["report_set"]["frozen_v3"]["open_access"] == {"pmc_cc": 1, "unknown": 1}
    assert rec["report_set"]["updated"]["in_pmc_share_all"] == 1.0
    assert rec["all_variants"]["updated"]["in_pmc_share_known"] == 0.5
    assert (tmp_path / "freeze.json").read_bytes() == frozen  # the freeze is not touched
    on_disk = json.loads((tmp_path / oa_status.OUT_NAME).read_text())
    assert on_disk["date"] == "2026-11-23" and on_disk["answer"] == ANSWER
    with pytest.raises(FileExistsError):
        oa_status.build_oa_status(tmp_path, fetch=fetch)
    assert len(urls) == 1
