"""What a summary sentence is judged against: exactly what it cites (citation support).

- Arms 3 and 5: the cited bundle lines, all fields (as the summary verifier sees them).
- Arm 2 (also arms 6 and 7): for each cited line, the logged outputs of the tool calls
  that line cites. Arm 8 is judged as arms 3 and 5.
- Arm 1: for each cited line, the sources its citations name, resolved from pinned local copies
  or the literature tools' cache: PubMed title and abstract (`PMID:`), the CIViC evidence item of
  the pinned release (`CIViC:EID`), the ClinVar record of the pinned VCF (`ClinVar:`), the FDA
  label's biomarker sentences from the label index (`FDA:<drug>`), and, also local, the Cancer
  Hotspots v2 entry (`Hotspots:GENE:residue`) and the IntOGen 2024 role (`IntOGen:GENE`).

A cited line that does not exist, a line with no citations, or a citation that cannot be resolved
makes the sentence unsupported (`Evidence.unresolved`); the judge is not asked about it.
Resolved sources are cached in memory per scoring run. Texts longer than MAX_CHARS are cut, and
the cut is marked in the text and counted.
"""

from __future__ import annotations

import gzip
import json
import re
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from functools import cache
from pathlib import Path
from typing import Any

from veritum import paths

MAX_CHARS = 12000
CIVIC_RELEASE = "nightly-2026-11-07"
CLINVAR_RELEASE = "20261101"
CIVIC_FIELDS = (
    "evidence_id",
    "molecular_profile",
    "disease",
    "therapies",
    "evidence_type",
    "evidence_direction",
    "evidence_level",
    "significance",
    "evidence_statement",
    "variant_origin",
    "citation",
    "citation_id",
)


@dataclass
class Evidence:
    """What one sentence cites, resolved."""

    items: list[dict[str, Any]] = field(default_factory=list)  # {id, kind, content}
    unresolved: list[str] = field(default_factory=list)
    truncated: int = 0


def _cut(text: str) -> tuple[str, bool]:
    if len(text) <= MAX_CHARS:
        return text, False
    return text[:MAX_CHARS] + f" [... cut at {MAX_CHARS} characters]", True


# ---------------------------------------------------------------------- arms 3 and 5


def bundle_evidence(report: Mapping[str, Any], cites: Sequence[str]) -> Evidence:
    lines = {str(x["line_id"]): x for x in report.get("lines") or []}
    ev = Evidence()
    for c in cites:
        line = lines.get(c)
        if line is None:
            ev.unresolved.append(f"{c} (not a line of this report)")
            continue
        content = {k: v for k, v in line.items() if v is not None}
        ev.items.append({"id": c, "kind": "report line", "content": content})
    return ev


# ---------------------------------------------------------------------- arm 2


def tool_payload(call: Mapping[str, Any]) -> dict[str, Any]:
    """A logged ToolCall as the agent saw it: the server's payload under the default size cap
    (a result above the cap is the summary with `paging` the agent got first)."""
    from veritum.schemas.evidence import ToolCall
    from veritum.tools.paging import DEFAULT_MAX_TOKENS, cap_payload, payload_of

    try:
        sent: dict[str, Any] = cap_payload(
            payload_of(ToolCall.model_validate(call)), DEFAULT_MAX_TOKENS
        ).sent
    except Exception:  # noqa: BLE001 (a call the payload code cannot read: raw outputs)
        sent = {
            "tool_call_id": call.get("id"),
            "tool": call.get("tool"),
            "outputs": call.get("outputs"),
        }
    return {"inputs": call.get("inputs"), **sent}


def tool_evidence(report: Mapping[str, Any], cites: Sequence[str]) -> Evidence:
    lines = {str(x["line_id"]): x for x in report.get("lines") or []}
    calls = {str(c.get("id")): c for c in report.get("tool_calls") or []}
    ev = Evidence()
    for c in cites:
        line = lines.get(c)
        if line is None:
            ev.unresolved.append(f"{c} (not a line of this output)")
            continue
        ids = [str(x) for x in line.get("citations") or []]
        if not ids:
            ev.unresolved.append(f"{c} (the line cites no tool call)")
        for tid in ids:
            call = calls.get(tid)
            if call is None:
                ev.unresolved.append(f"{tid} (cited by {c}; not a logged tool call of this run)")
                continue
            text, cut = _cut(json.dumps(tool_payload(call), ensure_ascii=False, default=str))
            ev.truncated += cut
            ev.items.append({"id": tid, "kind": "tool output", "content": text})
    return ev


# ---------------------------------------------------------------------- arm 1

Resolver = Callable[[str], dict[str, Any] | None]


def citation_kind(citation: str) -> tuple[str, str] | None:
    """(kind, value) of an arm-1 citation, or None when its form is not one of the allowed."""
    text = citation.strip()
    patterns = (
        ("pmid", r"(?i)^PMID[:\s]*(\d+)$"),
        ("civic", r"(?i)^CIViC[:\s]*EID[:\s]*(\d+)$"),
        ("clinvar", r"(?i)^ClinVar[:\s]*(?:VCV)?0*(\d+)$"),
        ("fda", r"(?i)^FDA[:\s]+(.+)$"),
        ("hotspots", r"(?i)^Hotspots?[:\s]+([A-Za-z0-9-]+):[A-Z*]?(\d+)[A-Z*]?$"),
        ("intogen", r"(?i)^IntOGen[:\s]+([A-Za-z0-9-]+)$"),
    )
    for kind, pattern in patterns:
        m = re.match(pattern, text)
        if m:
            return kind, ":".join(m.groups())
    return None


@dataclass
class SourceResolver:
    """Resolves arm-1 citations; each kind's lookup can be replaced (tests)."""

    data_dir: Path = field(default_factory=paths.data_dir)
    lookups: dict[str, Resolver] = field(default_factory=dict)
    _cache: dict[str, dict[str, Any] | None] = field(default_factory=dict)

    def __post_init__(self) -> None:
        defaults: dict[str, Resolver] = {
            "pmid": self._pmid,
            "civic": self._civic,
            "clinvar": self._clinvar,
            "fda": self._fda,
            "hotspots": self._hotspot,
            "intogen": self._intogen,
        }
        self.lookups = {**defaults, **self.lookups}

    def resolve(self, citation: str) -> dict[str, Any] | None:
        kind = citation_kind(citation)
        if kind is None:
            return None
        key = f"{kind[0]}:{kind[1]}".lower()
        if key not in self._cache:
            try:
                self._cache[key] = self.lookups[kind[0]](kind[1])
            except Exception:  # noqa: BLE001 (a lookup failure leaves the citation unresolved)
                self._cache[key] = None
        return self._cache[key]

    def prefetch_clinvar(self, citations: Iterable[str]) -> None:
        """One scan of the pinned ClinVar VCF for every ClinVar citation at once."""
        ids = set()
        for c in citations:
            kind = citation_kind(c)
            if kind and kind[0] == "clinvar" and f"clinvar:{kind[1]}" not in self._cache:
                ids.add(kind[1])
        if not ids:
            return
        found = clinvar_records(self.data_dir, frozenset(ids))
        for vid in ids:
            self._cache[f"clinvar:{vid}"] = found.get(vid)

    # lookups -----------------------------------------------------------------

    def _pmid(self, pmid: str) -> dict[str, Any] | None:
        from veritum.tools.base import ToolContext
        from veritum.tools.literature import records as R
        from veritum.tools.literature.http import client_for

        rec = R.efetch(client_for(ToolContext(data_dir=self.data_dir)), [pmid]).get(pmid)
        if rec is None:
            return None
        return {
            "source": "PubMed",
            "id": f"PMID:{pmid}",
            "title": rec.title,
            "abstract": rec.abstract or "(no abstract)",
            "date": rec.date,
        }

    def _civic(self, eid: str) -> dict[str, Any] | None:
        from veritum.benchmarks.sources import load_civic

        ev = load_civic(self.data_dir, CIVIC_RELEASE).evidence
        rows = ev[ev["evidence_id"].astype(str) == eid]
        if rows.empty:
            return None
        row = rows.iloc[0]
        out = {k: row[k] for k in CIVIC_FIELDS if k in row and isinstance(row[k], str)}
        return {"source": f"CIViC ({CIVIC_RELEASE}, accepted items)", **out}

    def _clinvar(self, vid: str) -> dict[str, Any] | None:
        return clinvar_records(self.data_dir, frozenset({vid})).get(vid)

    def _fda(self, drug: str) -> dict[str, Any] | None:
        from veritum.tools import fda_labels
        from veritum.tools.base import ToolContext

        name = drug.strip().lower()
        index = fda_labels.load_index(ToolContext(data_dir=self.data_dir))
        for lab in index["labels"]:
            names = {str(d).lower() for d in lab.get("drugs") or []}
            names |= {
                str(lab.get("generic_name") or "").lower(),
                str(lab.get("brand_name") or "").lower(),
            }
            if name in names:
                return {
                    "source": "FDA label (openFDA bulk export)",
                    "generic_name": lab.get("generic_name"),
                    "brand_name": lab.get("brand_name"),
                    "set_id": lab.get("set_id"),
                    "biomarker_sentences": [s.get("text") for s in lab.get("sentences") or []],
                }
        return None

    def _hotspot(self, value: str) -> dict[str, Any] | None:
        from veritum.benchmarks.sources import hotspots_by_gene

        gene, residue = value.split(":")
        for h in hotspots_by_gene(self.data_dir).get(gene.upper(), ()):
            if h.kind == "SNV" and re.sub(r"\D", "", str(h.residue)) == residue:
                return {"source": "Cancer Hotspots v2", **_as_dict(h)}
        return None

    def _intogen(self, gene: str) -> dict[str, Any] | None:
        from veritum.benchmarks.sources import intogen_roles

        role = intogen_roles(self.data_dir).get(gene.upper())
        if role is None:
            return None
        return {"source": "IntOGen 2024", "gene": gene.upper(), "driver_gene": True, "role": role}


def _as_dict(obj: Any) -> dict[str, Any]:
    if hasattr(obj, "__dataclass_fields__"):
        return {k: getattr(obj, k) for k in obj.__dataclass_fields__}
    return dict(obj) if isinstance(obj, Mapping) else {"value": str(obj)}


@cache
def clinvar_records(data_dir: Path, ids: frozenset[str]) -> dict[str, dict[str, Any]]:
    """ClinVar records of the pinned VCF by variation ID (one scan of the file)."""
    from veritum.benchmarks.sources import clinvar_path

    out: dict[str, dict[str, Any]] = {}
    path = clinvar_path(data_dir, CLINVAR_RELEASE)
    with gzip.open(path, "rt", encoding="utf-8") as fh:
        for line in fh:
            if line.startswith("#"):
                continue
            parts = line.rstrip("\n").split("\t", 8)
            if parts[2] not in ids:
                continue
            info = dict(kv.split("=", 1) for kv in parts[7].split(";") if "=" in kv)
            keep = (
                "GENEINFO",
                "CLNSIG",
                "CLNREVSTAT",
                "CLNDN",
                "ONC",
                "ONCDN",
                "ONCREVSTAT",
                "SCI",
                "SCIDN",
                "ORIGIN",
                "CLNHGVS",
                "MC",
            )
            out[parts[2]] = {
                "source": f"ClinVar ({CLINVAR_RELEASE} VCF)",
                "variation_id": parts[2],
                "variant": f"{parts[0]}:{parts[1]}:{parts[3]}:{parts[4]}",
                **{k: info[k] for k in keep if k in info},
            }
            if len(out) == len(ids):
                break
    return out


def source_evidence(
    report: Mapping[str, Any], cites: Sequence[str], resolver: SourceResolver
) -> Evidence:
    lines = {str(x["line_id"]): x for x in report.get("lines") or []}
    ev = Evidence()
    for c in cites:
        line = lines.get(c)
        if line is None:
            ev.unresolved.append(f"{c} (not a line of this output)")
            continue
        citations = [str(x) for x in line.get("citations") or []]
        if not citations:
            ev.unresolved.append(f"{c} (the line cites no source)")
        for cit in citations:
            found = resolver.resolve(cit)
            if found is None:
                ev.unresolved.append(f"{cit} (cited by {c}; could not be resolved)")
                continue
            text, cut = _cut(json.dumps(found, ensure_ascii=False, default=str))
            ev.truncated += cut
            ev.items.append({"id": cit, "kind": "source record", "content": text})
    return ev


def evidence_for(
    arm: int, report: Mapping[str, Any], cites: Sequence[str], resolver: SourceResolver | None
) -> Evidence:
    if arm in (3, 5, 8, 9, 10, 11, 12):  # 8 (C+W), 9/9a, 11/11a: as 3 and 5
        return bundle_evidence(report, cites)
    if arm in (2, 6, 7):  # arm 6 cites its specialists' tool calls, judged as arm 2's
        return tool_evidence(report, cites)  # arm 7 (6+V): arm 6's lines and calls
    if arm == 1:
        if resolver is None:
            raise ValueError("arm 1 needs a SourceResolver")
        return source_evidence(report, cites, resolver)
    raise ValueError(f"arm {arm} has no summary")
