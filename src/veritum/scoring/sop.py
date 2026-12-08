"""Correctness (secondary): the oncogenicity SOP points rule applied to each arm's own evidence.

The rule comes from VERITUM's preliminary development (Horak et al. 2022 restricted to the
criteria the allowed sources can evaluate; same points, criteria and classes). Here its inputs come
from what an arm's report contains, not from the databases, so an arm gets the points of the
evidence it found:

- OS1 (+4) / OM4 (+2): a known line from ClinVar or CIViC supporting oncogenicity for the exact
  change / for its codon (match_level codon);
- OS3 (+4) / OM3 (+2) / OP3 (+1): a Cancer Hotspots line; with the hotspot tool's counts
  (residue >= 50 and change >= 10 / change >= 10 / fewer) when the line cites a hotspot_lookup
  call, else OP3 (an arm-1 line has no counts); not applied when OS1 or OM4 applies;
- OVS1 (+8): a null change (nonsense, frameshift, splice) with an IntOGen line naming role LoF;
- OM2 (+2): an in-frame indel with an IntOGen driver-gene line;
- OP1 (+1) / SBP1 (-1): an AlphaMissense line, class pathogenic / benign (from the cited call's
  class, else the line's direction);
- OP4 (+1) / SBS1 (-4) / SBVS1 (-8): from a gnomad_lookup call cited by a line or a not-covered
  entry (not found / AF_grpmax > 1% / > 5%); arms without such a call are not evaluated for these.
  OP4 is the SOP's own criterion (absence counts toward oncogenic); it never reads a missing
  record as benign.
Classes: oncogenic >= 10, likely oncogenic 6-9, VUS 0-5, likely benign -1 to -6, benign <= -7.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

POINTS = {
    "OVS1": 8,
    "OS1": 4,
    "OS3": 4,
    "OM2": 2,
    "OM3": 2,
    "OM4": 2,
    "OP1": 1,
    "OP3": 1,
    "OP4": 1,
    "SBVS1": -8,
    "SBS1": -4,
    "SBP1": -1,
}


def sop_class(points: int) -> str:
    if points >= 10:
        return "oncogenic"
    if points >= 6:
        return "likely_oncogenic"
    if points >= 0:
        return "uncertain"
    if points >= -6:
        return "likely_benign"
    return "benign"


def change_kind(protein_change: str | None) -> str:
    """null / inframe / missense / other, from the protein change as given."""
    pc = (protein_change or "").strip()
    if not pc:
        return "other"
    if pc.endswith("*") or "fs" in pc or re.search(r"\*\d*$", pc) or "splice" in pc.lower():
        return "null"
    if re.search(r"(del|ins|dup)", pc):
        return "inframe"
    if re.fullmatch(r"[A-Z]\d+[A-Z]", pc):
        return "missense"
    return "other"


@dataclass
class SopResult:
    points: int
    sop_class: str
    met: list[str]
    inputs: dict[str, Any] = field(default_factory=dict)


def _cited_calls(report: Mapping[str, Any]) -> dict[str, Mapping[str, Any]]:
    """Tool calls the report's lines cite (tool_call_id, or arm-2 citations) and the calls its
    not-covered entries cite (the collector records "not in gnomAD" there), by id."""
    calls = {str(c.get("id")): c for c in report.get("tool_calls") or []}
    cited: set[str] = {str(n.get("tool_call_id")) for n in report.get("not_covered") or []}
    for line in report.get("lines") or []:
        if line.get("tool_call_id"):
            cited.add(str(line["tool_call_id"]))
        cited |= {str(c) for c in line.get("citations") or []}
    return {k: v for k, v in calls.items() if k in cited}


def _tool_outputs(report: Mapping[str, Any], tool: str) -> list[Mapping[str, Any]]:
    return [
        c.get("outputs") or {}
        for c in _cited_calls(report).values()
        if c.get("tool") == tool and (c.get("outputs") or {}).get("status") == "found"
    ] + [
        c.get("outputs") or {}
        for c in _cited_calls(report).values()
        if c.get("tool") == tool and (c.get("outputs") or {}).get("status") != "found"
    ]


def sop_score(report: Mapping[str, Any]) -> SopResult:
    """SOP points from one saved report (VariantReport or LLMReport JSON)."""
    lines = list(report.get("lines") or [])
    query = report.get("query") or {}
    kind = change_kind(query.get("protein_change"))
    met: list[str] = []
    inputs: dict[str, Any] = {"change_kind": kind}

    def src(line: Mapping[str, Any]) -> str:
        return f"{line.get('source', '')} {line.get('source_record_id', '')}".lower()

    established = [
        x
        for x in lines
        if x.get("section") == "known"
        and x.get("direction") == "supports_oncogenic"
        and ("clinvar" in src(x) or "civic" in src(x))
    ]
    exact = [x for x in established if (x.get("match_level") or "exact") == "exact"]
    codon = [x for x in established if x.get("match_level") == "codon"]
    if exact:
        met.append("OS1")
    elif codon:
        met.append("OM4")
    hotspot_lines = [x for x in lines if "hotspot" in src(x) and x.get("section") == "known"]
    if hotspot_lines and not ({"OS1", "OM4"} & set(met)):
        counts = [o for o in _tool_outputs(report, "hotspot_lookup") if o.get("status") == "found"]
        if counts:
            residue = int(counts[0].get("residue_mutation_count") or 0)
            same = int(counts[0].get("query_alt_count") or 0)
            inputs["hotspot_counts"] = [residue, same]
            met.append("OS3" if residue >= 50 and same >= 10 else "OM3" if same >= 10 else "OP3")
        else:
            met.append("OP3")
    intogen = [x for x in lines if "intogen" in src(x)]
    roles = [str(o.get("role")) for o in _tool_outputs(report, "intogen_driver") if o.get("role")]
    for x in intogen:
        m = re.search(r"role (\w+)", str(x.get("text") or ""))
        if m:
            roles.append(m.group(1))
        elif re.search(r"(?i)tumou?r suppressor|loss of function", str(x.get("text") or "")):
            roles.append("LoF")
    inputs["intogen_roles"] = sorted(set(roles))
    if kind == "null" and "LoF" in roles:
        met.append("OVS1")
    if kind == "inframe" and intogen:
        met.append("OM2")
    am = [x for x in lines if "alphamissense" in src(x)]
    am_class = next(
        (
            str(o.get("class"))
            for o in _tool_outputs(report, "alphamissense_score")
            if o.get("class")
        ),
        None,
    )
    if am_class is None and am:
        direction = am[0].get("direction")
        am_class = {"supports_oncogenic": "pathogenic", "against_oncogenic": "benign"}.get(
            str(direction)
        )
    inputs["alphamissense_class"] = am_class
    if kind == "missense" and am_class == "pathogenic":
        met.append("OP1")
    elif kind == "missense" and am_class == "benign":
        met.append("SBP1")
    gnomad = _tool_outputs(report, "gnomad_lookup")
    if gnomad:
        g = gnomad[0]
        af = g.get("af_grpmax")
        inputs["gnomad"] = {"status": g.get("status"), "af_grpmax": af}
        if g.get("status") == "not_found":
            met.append("OP4")
        elif isinstance(af, int | float) and af > 0.05:
            met.append("SBVS1")
        elif isinstance(af, int | float) and af > 0.01:
            met.append("SBS1")
    points = sum(POINTS[c] for c in met)
    return SopResult(points, sop_class(points), met, inputs)


def truth_class(value: str) -> str | None:
    """Normalize an expert or ClinVar oncogenicity class to the SOP class names."""
    v = value.strip().lower().replace("_", " ").replace("-", " ")
    if "likely oncogenic" in v:
        return "likely_oncogenic"
    if "oncogenic" in v:
        return "oncogenic"
    if "likely benign" in v:
        return "likely_benign"
    if "benign" in v:
        return "benign"
    if "uncertain" in v or v == "vus":
        return "uncertain"
    return None
