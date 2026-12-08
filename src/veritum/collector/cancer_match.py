"""Cancer-type match of a record's disease or condition names (configs/cancer_type_names.yaml)."""

from __future__ import annotations

from collections.abc import Iterable

from veritum.collector.settings import cancer_type_names
from veritum.schemas.report import CancerTypeMatch


def _norm(name: str) -> str:
    return " ".join(str(name).replace("_", " ").lower().split())


def match(cancer_type: str, names: Iterable[str | None]) -> CancerTypeMatch:
    """`same` if any name contains a term of the cancer type; else `any` if a whole name is a
    pan-cancer term; else `other` (the type has terms) or `not_applicable` (no terms for the
    type, or no names)."""
    config = cancer_type_names()
    terms = [_norm(t) for t in (config.get("codes") or {}).get(cancer_type.upper(), [])]
    pan = {_norm(t) for t in config.get("pan_cancer") or []}
    given = [_norm(n) for n in names if n and _norm(n)]
    if not given:
        return "not_applicable"
    if terms and any(t in n for n in given for t in terms):
        return "same"
    if any(n in pan for n in given):
        return "any"
    return "other" if terms else "not_applicable"
