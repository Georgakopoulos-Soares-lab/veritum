"""IntOGen 2024 driver compendium (Compendium_Cancer_Genes.tsv). Evidence type: known.

All cohorts in the compendium are used as published, including those IntOGen computed on
Hartwig data: IntOGen's CC0 release is the source used, not Hartwig data directly.
"""

from __future__ import annotations

import io
import zipfile
from dataclasses import dataclass
from functools import cache, lru_cache
from importlib.resources import files
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

from veritum.tools.base import ToolContext, ToolResult, evidence_draft, run_tool

TOOL = "intogen_driver"
CODE_VERSION = "1"
SOURCE, RAW = "intogen", "IntOGen-Drivers-20240920.zip"
MEMBER = "Compendium_Cancer_Genes.tsv"
RELEASE = "IntOGen-Drivers-20240920"
ROLES = {"Act": "activating", "LoF": "LoF", "ambiguous": "ambiguous", "amb": "ambiguous"}
SYSTEMS = ("tcga", "oncotree", "pcawg")


@lru_cache(maxsize=2)
def _load(path: Path) -> pd.DataFrame:
    with zipfile.ZipFile(path) as zf:
        name = next(n for n in zf.namelist() if n.endswith(MEMBER))
        data = zf.read(name)
    return pd.read_csv(io.BytesIO(data), sep="\t", dtype=str)


def load(ctx: ToolContext) -> pd.DataFrame:
    return _load(ctx.raw(SOURCE, RAW))


@cache
def cancer_type_map() -> dict[str, dict[str, list[str]]]:
    text = (files("veritum.tools") / "cancer_types.yaml").read_text(encoding="utf-8")
    raw = yaml.safe_load(text)
    return {system: {str(k): list(v or []) for k, v in raw[system].items()} for system in SYSTEMS}


@dataclass(frozen=True)
class ResolvedType:
    query: str
    system: str | None  # tcga / oncotree / pcawg / intogen, None if unknown
    intogen_types: list[str]


def resolve_cancer_type(cancer_type: str, intogen_types: set[str]) -> ResolvedType:
    """Map a TCGA code, OncoTree code, PCAWG histology or IntOGen code to IntOGen types."""
    mapping = cancer_type_map()
    for system in SYSTEMS:
        if cancer_type in mapping[system]:
            return ResolvedType(cancer_type, system, mapping[system][cancer_type])
    if cancer_type in intogen_types:
        return ResolvedType(cancer_type, "intogen", [cancer_type])
    return ResolvedType(cancer_type, None, [])


def unmapped_types(observed: dict[str, set[str]]) -> dict[str, list[str]]:
    """Per system: observed types that are missing from the map or map to no IntOGen type."""
    mapping = cancer_type_map()
    return {
        system: sorted(t for t in types if not mapping[system].get(t))
        for system, types in observed.items()
    }


def role_from_counts(role_counts: pd.Series) -> str:
    """ROLE can differ between cohorts: take the most common one; a tie is ambiguous."""
    top = role_counts[role_counts == role_counts.max()]
    return str(top.index[0]) if len(top) == 1 else "ambiguous"


def roles_by_gene(ctx: ToolContext) -> dict[str, str]:
    """IntOGen role (activating / LoF / ambiguous) of every compendium gene, as `lookup`."""
    table = load(ctx)
    return {
        str(gene): role_from_counts(
            rows["ROLE"].dropna().map(lambda r: ROLES.get(r, r)).value_counts()
        )
        for gene, rows in table.groupby("SYMBOL")
    }


def lookup(ctx: ToolContext, gene: str, cancer_type: str | None) -> dict[str, Any]:
    """Outputs for one gene (the computation behind `intogen_driver`)."""
    table = load(ctx)
    resolved = resolve_cancer_type(cancer_type, set(table["CANCER_TYPE"])) if cancer_type else None
    base: dict[str, Any] = {
        "gene": gene,
        "release": RELEASE,
        "cancer_type": None
        if resolved is None
        else {
            "query": resolved.query,
            "system": resolved.system,
            "intogen_types": resolved.intogen_types,
        },
    }
    rows = table[table["SYMBOL"] == gene]
    if rows.empty:
        return {
            **base,
            "status": "not_found",
            "reason": f"{gene} is not in the IntOGen 2024 driver compendium",
            "evidence": [],
        }
    role_counts = rows["ROLE"].dropna().map(lambda r: ROLES.get(r, r)).value_counts()
    cohorts = [
        {
            "cohort": r["COHORT"],
            "cancer_type": r["CANCER_TYPE"],
            "methods": [m for m in str(r["METHODS"]).split(",") if m],
            "samples": int(float(r["SAMPLES"])),
            "qvalue": float(r["QVALUE_COMBINATION"]),
        }
        for r in rows.sort_values(["CANCER_TYPE", "COHORT"]).to_dict("records")
    ]
    driver_types = sorted(rows["CANCER_TYPE"].unique())
    in_type: bool | None = None
    if resolved is not None and resolved.intogen_types:
        in_type = bool(set(resolved.intogen_types) & set(driver_types))
    role = role_from_counts(role_counts)
    description = (
        f"IntOGen 2024: {gene} is a driver ({role}) in {len(cohorts)} cohort(s), "
        f"{len(driver_types)} cancer type(s)"
    )
    if in_type is not None and resolved is not None:
        description += (
            f"; detected in {resolved.query} ({', '.join(resolved.intogen_types)}): "
            f"{'yes' if in_type else 'no'}"
        )
    return {
        **base,
        "status": "found",
        "is_driver": True,
        "role": role,
        "role_counts": {str(k): int(v) for k, v in role_counts.items()},
        "driver_cancer_types": driver_types,
        "n_cohorts": len(cohorts),
        "cohorts": cohorts,
        "methods": sorted({m for c in cohorts for m in c["methods"]}),
        "driver_in_cancer_type": in_type,
        "evidence": [
            evidence_draft("IntOGen", f"{RELEASE}:{gene}", "known", description, value=role)
        ],
    }


def intogen_driver(ctx: ToolContext, gene: str, cancer_type: str | None = None) -> ToolResult:
    version = f"{TOOL}/{CODE_VERSION}+{ctx.data_version(SOURCE, RAW)}"
    inputs = {"gene": gene, "cancer_type": cancer_type}
    return run_tool(ctx, TOOL, version, inputs, lambda: lookup(ctx, gene, cancer_type))
