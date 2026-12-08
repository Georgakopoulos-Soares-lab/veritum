"""Drug names and classes: the one place where therapy names are normalized.

Every therapy line carries `therapies`: normalized drug names, lower-case generic names, with a
combination as one entry whose names are sorted and joined by " + ". CIViC therapy names and
FDA label drug names go through the same `normalize`, so the same drug matches across sources
(configs/drug_names.yaml). Drug classes (configs/drug_classes.yaml) let the verifier catch
a summary that names a class.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from functools import cache
from typing import Any

import yaml

from veritum import paths

CONFIGS = paths.REPO_ROOT / "configs"
JOIN = " + "
_SUFFIX = re.compile(r"^(?P<base>[a-z][a-z0-9 ]{3,})-[a-z]{4}$")  # biosimilar/biologic suffix
_TRAILING_PAREN = re.compile(r"\s*\([^)]*\)\s*$")
_SPLIT_PRODUCT = re.compile(r",\s*and\s+|\s+and\s+|,\s*|\s*/\s*")


@dataclass(frozen=True)
class NameRules:
    prefixes: tuple[str, ...]
    salt_words: frozenset[str]
    aliases: Mapping[str, str]
    excipients: frozenset[str]


def _load(name: str) -> dict[str, Any]:
    data = yaml.safe_load((CONFIGS / name).read_text(encoding="utf-8")) or {}
    if not isinstance(data, dict):
        raise ValueError(f"configs/{name} must hold a mapping")
    return data


@cache
def name_rules() -> NameRules:
    cfg = _load("drug_names.yaml")
    return NameRules(
        prefixes=tuple(str(p) for p in cfg.get("prefixes") or ()),
        salt_words=frozenset(str(w) for w in cfg.get("salt_words") or ()),
        aliases={str(k).lower(): str(v).lower() for k, v in (cfg.get("aliases") or {}).items()},
        excipients=frozenset(str(e).lower() for e in cfg.get("excipients") or ()),
    )


def normalize(name: str, rules: NameRules | None = None) -> str:
    """One drug name, normalized: "Imatinib Mesylate" -> "imatinib",
    "fam-trastuzumab deruxtecan-nxki" -> "trastuzumab deruxtecan"."""
    r = rules or name_rules()
    text = " ".join(str(name).lower().split())
    text = _TRAILING_PAREN.sub("", text).strip()
    if text in r.aliases:
        return r.aliases[text]
    for prefix in r.prefixes:
        if text.startswith(prefix) and len(text) > len(prefix) + 3:
            text = text[len(prefix) :]
    words = text.split(" ")
    if words:
        m = _SUFFIX.match(words[-1])
        if m:
            words[-1] = m.group("base")
    while len(words) > 1 and words[-1] in r.salt_words:
        words.pop()
    text = " ".join(words)
    return r.aliases.get(text, text)


def combination(names: Iterable[str], rules: NameRules | None = None) -> str:
    """One entry for drugs given together: normalized, de-duplicated, sorted, joined by " + "."""
    return JOIN.join(sorted({normalize(n, rules) for n in names if str(n).strip()}))


def civic_therapies(names: Iterable[str], interaction: str | None) -> list[str]:
    """`therapies` of a CIViC item: Substitutes are separate entries; Combination and
    Sequential are one entry (a regimen); a single drug is one entry."""
    drugs = [n for n in names if str(n).strip()]
    if not drugs:
        return []
    if len(drugs) > 1 and (interaction or "").strip().lower() != "substitutes":
        return [combination(drugs)]
    return sorted({normalize(d) for d in drugs})


def product_drugs(generic_name: str, rules: NameRules | None = None) -> list[str]:
    """Drugs of an FDA product's generic name ("pertuzumab, trastuzumab, and hyaluronidase-zzxf"
    -> ["pertuzumab", "trastuzumab"]), excipients dropped, in label order."""
    r = rules or name_rules()
    out: list[str] = []
    for part in _SPLIT_PRODUCT.split(" ".join(generic_name.lower().split())):
        if not part.strip():
            continue
        drug = normalize(part, r)
        if drug and drug not in r.excipients and drug not in out:
            out.append(drug)
    return out


def split_entry(entry: str) -> list[str]:
    """The drugs of one therapies entry ("dabrafenib + trametinib" -> both)."""
    return [d for d in entry.split(JOIN) if d]


# --------------------------------------------------------------------------- classes


@dataclass(frozen=True)
class DrugClass:
    name: str
    members: frozenset[str]
    civic_names: frozenset[str]


@cache
def drug_classes() -> dict[str, DrugClass]:
    cfg = _load("drug_classes.yaml")
    out: dict[str, DrugClass] = {}
    for name, entry in (cfg.get("classes") or {}).items():
        members = frozenset(normalize(m) for m in entry.get("members") or ())
        if not members:
            raise ValueError(f"drug class {name!r} has no members")
        out[str(name)] = DrugClass(
            str(name),
            members,
            frozenset(normalize(c) for c in entry.get("civic_names") or ()),
        )
    return out


def classes_of(drug: str) -> list[str]:
    """Classes a normalized drug (or a CIViC class name) belongs to, sorted."""
    d = normalize(drug)
    return sorted(c.name for c in drug_classes().values() if d in c.members or d in c.civic_names)


def class_for_name(name: str) -> str | None:
    """The class a CIViC class-level therapy name stands for ("Hormone Therapy" ->
    "endocrine therapy"), or None for a single drug."""
    n = normalize(name)
    for c in drug_classes().values():
        if n in c.civic_names or n == c.name:
            return c.name
    return None
