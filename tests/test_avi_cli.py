"""Input builders for the AVI batch (synthetic tables)."""

from pathlib import Path

import pandas as pd

from veritum.tools.avi_cli import dev_case_calls, t2_calls


def _calls(id_col: str, ids: list[str], status: list[str]) -> pd.DataFrame:
    n = len(ids)
    return pd.DataFrame(
        {
            id_col: ids,
            "chrom_38": ["chr1"] * n,
            "start_38": list(range(100, 100 + n)),
            "ref_38": ["A"] * n,
            "alt_38": ["G"] * n,
            "liftover_status": status,
        }
    )


def test_dev_case_calls(tmp_path: Path) -> None:
    processed = tmp_path / "processed"
    processed.mkdir()
    pd.DataFrame({"case_id": ["T1", "M1", "D1"], "cohort": ["TCGA", "MSK-CHORD", "PCAWG"]}).to_csv(
        processed / "dev_cases.tsv", sep="\t", index=False
    )
    _calls("sample_id", ["T1", "T1", "T9"], ["ok", "unmapped", "ok"]).to_parquet(
        processed / "tcga_mutations.parquet"
    )
    _calls("Tumor_Sample_Barcode", ["M1"], ["ok"]).to_parquet(
        processed / "msk_chord_mutations.parquet"
    )
    _calls("Donor_ID", ["D1", "D2"], ["ok", "ok"]).to_parquet(processed / "pcawg_mutations.parquet")
    out = dev_case_calls(tmp_path)
    assert sorted(out["case_id"]) == ["D1", "M1", "T1"]
    assert set(out["cohort"]) == {"TCGA", "MSK-CHORD", "PCAWG"}


def test_t2_calls(tmp_path: Path) -> None:
    t2 = tmp_path / "processed" / "t2"
    t2.mkdir(parents=True)
    for name, n in (("splicing", 2), ("expression", 1), ("truncating", 1)):
        _calls("Donor_ID", ["D1"] * n, ["ok"] * n).drop(columns="liftover_status").to_parquet(
            t2 / f"{name}.parquet"
        )
    out = t2_calls(tmp_path)
    assert len(out) == 4 and out["t2_set"].value_counts().to_dict() == {
        "splicing": 2,
        "expression": 1,
        "truncating": 1,
    }
