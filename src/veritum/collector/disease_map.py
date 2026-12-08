"""Cancer-type match of therapy records (configs/disease_map.yaml).

CIViC diseases are matched by Disease Ontology ID, FDA label indications by disease phrases in
the indication text. A mapped disease is `same` when its groups contain the report's cancer type
(OncoTree or TCGA code), `any` when it is pan-cancer, otherwise `other`; an unmapped disease is
`other` and keeps its name (never dropped).
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from functools import cache
from typing import Any

import yaml

from veritum import paths
from veritum.schemas.report import CancerTypeMatch

CONFIG = paths.REPO_ROOT / "configs" / "disease_map.yaml"


@dataclass(frozen=True)
class DiseaseMap:
    groups: Mapping[str, frozenset[str]]
    doids: Mapping[str, tuple[str, tuple[str, ...]]]  # DOID -> (name, groups)
    pan_doids: frozenset[str]
    pan_terms: tuple[str, ...]
    label_terms: tuple[tuple[str, tuple[str, ...]], ...]  # longest phrase first


def parse(config: Mapping[str, Any]) -> DiseaseMap:
    groups = {str(k): frozenset(str(c).upper() for c in v) for k, v in config["groups"].items()}
    doids: dict[str, tuple[str, tuple[str, ...]]] = {}
    for doid, entry in (config.get("doids") or {}).items():
        names = tuple(str(g) for g in entry["groups"])
        unknown = [g for g in names if g not in groups]
        if unknown:
            raise ValueError(f"DOID {doid}: unknown groups {unknown}")
        doids[normalize_doid(doid)] = (str(entry["name"]), names)
    terms: list[tuple[str, tuple[str, ...]]] = []
    for term, names in (config.get("label_terms") or {}).items():
        unknown = [g for g in names if g not in groups]
        if unknown:
            raise ValueError(f"label term {term!r}: unknown groups {unknown}")
        terms.append((_words(str(term)), tuple(str(g) for g in names)))
    terms.sort(key=lambda t: (-len(t[0]), t[0]))
    return DiseaseMap(
        groups=groups,
        doids=doids,
        pan_doids=frozenset(normalize_doid(d) for d in config.get("pan_cancer_doids") or ()),
        pan_terms=tuple(
            sorted((_words(str(t)) for t in config.get("pan_cancer_terms") or ()), key=len)
        )[::-1],
        label_terms=tuple(terms),
    )


@cache
def disease_map() -> DiseaseMap:
    return parse(yaml.safe_load(CONFIG.read_text(encoding="utf-8")))


def _words(text: str) -> str:
    """Lower case, every run of non-alphanumerics one space ("non-small" -> "non small")."""
    return " ".join(re.sub(r"[^a-z0-9]+", " ", text.lower()).split())


def normalize_doid(doid: Any) -> str:
    """ "DOID:9256", "9256", 9256 -> "9256" (CIViC's TSV drops the prefix, keeps zeros)."""
    text = str(doid or "").strip()
    return text.split(":", 1)[1] if text.upper().startswith("DOID:") else text


def codes_of(groups: Iterable[str], dm: DiseaseMap | None = None) -> frozenset[str]:
    m = dm or disease_map()
    return frozenset().union(*(m.groups[g] for g in groups)) if groups else frozenset()


def doid_groups(doid: Any, dm: DiseaseMap | None = None) -> tuple[str, ...] | None:
    """The groups of a mapped DOID (None: unmapped)."""
    m = dm or disease_map()
    entry = m.doids.get(normalize_doid(doid))
    return entry[1] if entry else None


def match_doid(doid: Any, cancer_type: str, dm: DiseaseMap | None = None) -> CancerTypeMatch:
    """same / any / other for a CIViC disease (by DOID) and the report's cancer type."""
    m = dm or disease_map()
    d = normalize_doid(doid)
    if d in m.pan_doids:
        return "any"
    groups = doid_groups(d, m)
    if groups and cancer_type.upper() in codes_of(groups, m):
        return "same"
    return "other"


def label_groups(text: str, dm: DiseaseMap | None = None) -> tuple[list[str], bool]:
    """Disease groups named in an FDA indication text, and whether it names a pan-cancer
    term ("solid tumors"). Longest phrases first; a matched span is not read again."""
    m = dm or disease_map()
    lowered = " " + _words(text) + " "
    used: list[tuple[int, int]] = []
    found: list[str] = []

    def take(term: str) -> bool:
        hit = False
        for mt in re.finditer(r"(?<= )" + re.escape(term) + r"(?= )", lowered):
            span = (mt.start(), mt.end())
            if any(span[0] < e and s < span[1] for s, e in used):
                continue
            used.append(span)
            hit = True
        return hit

    for term, groups in m.label_terms:
        if take(term):
            found += [g for g in groups if g not in found]
    pan = any(take(t) for t in m.pan_terms) if not found else False
    return found, pan


def match_label_text(text: str, cancer_type: str, dm: DiseaseMap | None = None) -> CancerTypeMatch:
    """same / any / other for an FDA indication text; not_applicable when it names no disease."""
    m = dm or disease_map()
    groups, pan = label_groups(text, m)
    if groups:
        return "same" if cancer_type.upper() in codes_of(groups, m) else "other"
    return "any" if pan else "not_applicable"


def doid_of_name(name: str | None, dm: DiseaseMap | None = None) -> str | None:
    """The DOID of a CIViC disease name listed in the map (exact name, case-insensitive)."""
    m = dm or disease_map()
    wanted = " ".join(str(name or "").lower().split())
    for doid, (listed, _) in m.doids.items():
        if listed.lower() == wanted:
            return doid
    return None


def match_disease_name(
    name: str | None, cancer_type: str, dm: DiseaseMap | None = None
) -> CancerTypeMatch:
    """same / any / other for a CIViC disease given by name ("Cancer" is pan-cancer); an
    unmapped name is `other`."""
    m = dm or disease_map()
    if " ".join(str(name or "").lower().split()) == "cancer":
        return "any"
    doid = doid_of_name(name, m)
    return "other" if doid is None else match_doid(doid, cancer_type, m)
