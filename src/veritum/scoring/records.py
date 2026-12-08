"""Record keys: one normalized key per source record, read from reference records and from the
lines (and, for arms 1 and 2, the citations) of an arm's report.

Keys: `civic:EID<n>`, `clinvar:<variation id>`, `hotspot:<GENE>:<residue>`,
`mavedb:<score set urn>`, `fda:<label set id>`, `pmid:<n>`, `gnomad:found`, `intogen:<GENE>`.
A record counts as found when the report has a line, or (arms 1 and 2) a citation, carrying
that key (completeness). Keys are read from a line's source record ID, its citations,
its quote's identifier and its text.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from typing import Any

_EID = re.compile(r"(?i)\bEID[:\s#]*(\d+)\b")
_VCV = re.compile(r"(?i)\bVCV0*(\d+)")
_CLINVAR_ID = re.compile(r"(?i)\bClinVar[:\s]+(?:VCV)?0*(\d+)\b")
_PMID = re.compile(r"(?i)\bPMID[:\s]*(\d+)\b")
_MAVEDB = re.compile(r"(?i)\burn:mavedb:([0-9]+-[0-9a-z]+-[0-9]+)")
_SET_ID = re.compile(r"(?i)\b([0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12})\b")
_HOTSPOT_CITE = re.compile(r"(?i)\bhotspots?(?:_v2)?:(?:SNV:|INDEL:)?([A-Za-z0-9-]+):[A-Z*]?(\d+)")
_GENE_RESIDUE = re.compile(r"^([A-Za-z0-9-]+):[A-Z*]?(\d+)")
_INTOGEN = re.compile(r"(?i)\bIntOGen:([A-Za-z0-9-]+)\b")


def keys_in_text(text: str) -> set[str]:
    """Keys of every record ID written in `text` (any source)."""
    out: set[str] = set()
    out |= {f"civic:EID{n}" for n in _EID.findall(text)}
    out |= {f"clinvar:{int(n)}" for n in _VCV.findall(text)}
    out |= {f"clinvar:{int(n)}" for n in _CLINVAR_ID.findall(text)}
    out |= {f"pmid:{n}" for n in _PMID.findall(text)}
    out |= {f"mavedb:{u.lower()}" for u in _MAVEDB.findall(text)}
    out |= {f"hotspot:{g.upper()}:{int(n)}" for g, n in _HOTSPOT_CITE.findall(text)}
    out |= {f"intogen:{g.upper()}" for g in _INTOGEN.findall(text)}
    if re.search(r"(?i)\bFDA\b|openFDA", text):
        out |= {f"fda:{s.lower()}" for s in _SET_ID.findall(text)}
    return out


def line_keys(
    source: str,
    source_record_id: str,
    *,
    section: str = "",
    citations: Iterable[str] = (),
    quote_id: str | None = None,
    text: str = "",
) -> set[str]:
    """Keys of one line: its source record ID read in its source's context, plus every record
    ID in its citations, quote identifier and text."""
    out = keys_in_text(" ".join([source_record_id, *citations, quote_id or "", text]))
    src = source.lower()
    rid = source_record_id.strip()
    if "hotspot" in src:
        m = _GENE_RESIDUE.match(rid)
        if m:
            out.add(f"hotspot:{m.group(1).upper()}:{int(m.group(2))}")
    if "clinvar" in src and rid.isdigit():
        out.add(f"clinvar:{int(rid)}")
    if "fda" in src:
        m = _SET_ID.search(rid)
        if m:
            out.add(f"fda:{m.group(1).lower()}")
    if "civic" in src and rid.isdigit():
        out.add(f"civic:EID{rid}")
    if "gnomad" in src or section == "population":
        out.add("gnomad:found")
    if "intogen" in src:
        m = re.search(r"(?i)intogen:([A-Za-z0-9-]+)", rid)
        if m:
            out.add(f"intogen:{m.group(1).upper()}")
    return out


def report_line_keys(line: Mapping[str, Any]) -> set[str]:
    """Keys of a line given as a dict (EvidenceLine or ArmLine JSON)."""
    quote = line.get("quote") or {}
    return line_keys(
        str(line.get("source") or ""),
        str(line.get("source_record_id") or ""),
        section=str(line.get("section") or ""),
        citations=[str(c) for c in line.get("citations") or []],
        quote_id=quote.get("identifier") if isinstance(quote, Mapping) else None,
        text=str(line.get("text") or ""),
    )


def report_keys(report: Mapping[str, Any]) -> dict[str, set[str]]:
    """line_id -> keys, for every line of a saved report (VariantReport or LLMReport JSON)."""
    return {str(line["line_id"]): report_line_keys(line) for line in report.get("lines") or []}


def all_keys(report: Mapping[str, Any]) -> set[str]:
    out: set[str] = set()
    for keys in report_keys(report).values():
        out |= keys
    return out


# ---------------------------------------------------------------------- references


def reference_key(source: str, record: Mapping[str, Any]) -> str | None:
    """The key of one v3 reference record (references.jsonl) of `source`."""
    if source == "civic":
        m = _EID.search(str(record.get("source_record_id") or ""))
        return f"civic:EID{m.group(1)}" if m else None
    if source == "clinvar":
        vid = str(record.get("variation_id") or "")
        return f"clinvar:{int(vid)}" if vid.isdigit() else None
    if source == "hotspots":
        parts = str(record.get("source_record_id") or "").split(":")
        if len(parts) >= 4 and parts[-1].isdigit():
            return f"hotspot:{parts[-2].upper()}:{int(parts[-1])}"
        return None
    if source == "fda":
        m = _SET_ID.search(str(record.get("record_id") or ""))
        return f"fda:{m.group(1).lower()}" if m else None
    if source == "literature":
        pmid = str(record.get("pmid") or "")
        return f"pmid:{pmid}" if pmid.isdigit() else None
    return None


def fda_keys(report: Mapping[str, Any], aliases: Mapping[str, str]) -> set[str]:
    """FDA label keys of lines that name a label by drug, brand or application number (arm 1
    cites `FDA:<drug>`; arm 2 may write the application number): `aliases` maps those names
    (lower case) to the label's set ID, as the label index has them."""
    out: set[str] = set()
    for line in report.get("lines") or []:
        cites = [str(c) for c in line.get("citations") or []]
        named = [c.split(":", 1)[1] for c in cites if c.upper().startswith("FDA:")]
        if "fda" in str(line.get("source") or "").lower():
            named += [
                str(line.get("source_record_id") or ""),
                *map(str, line.get("therapies") or []),
            ]
        for name in named:
            set_id = aliases.get(name.strip().lower())
            if set_id:
                out.add(f"fda:{set_id.lower()}")
    return out
