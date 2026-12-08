"""Build the judge's items from saved arm results: every summary sentence of arms 1, 2, 3 and 5
with exactly what it cites."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from veritum.arms.prompts import query_text
from veritum.arms.schema import SUMMARY_ARMS, ArmResult
from veritum.scoring.judge import SentenceItem, SummaryItem
from veritum.scoring.resolve import SourceResolver, evidence_for
from veritum.summary.context import cancer_type_terms


def report_query(report: dict[str, Any]) -> str:
    q = report.get("query") or {}
    ct = str(report.get("cancer_type") or "")
    return query_text(
        q.get("gene"),
        q.get("protein_change"),
        f"{q.get('chrom')}:{q.get('pos')}:{q.get('ref')}:{q.get('alt')}",
        ct,
        None,
        cancer_type_terms().get(ct),
    )


def summary_items(
    results: Sequence[ArmResult], resolver: SourceResolver | None = None
) -> list[SummaryItem]:
    """One SummaryItem per saved summary-arm result with a report."""
    resolver = resolver or SourceResolver()
    usable = [r for r in results if r.arm in SUMMARY_ARMS and r.report is not None]
    resolver.prefetch_clinvar(
        c
        for r in usable
        if r.arm == 1
        for line in (r.report or {}).get("lines") or []
        for c in line.get("citations") or []
    )
    items = []
    for r in usable:
        report = r.report or {}
        sentences = [
            SentenceItem(
                sentence_id=str(s["sentence_id"]),
                text=str(s.get("text") or ""),
                cites=[str(c) for c in s.get("cites") or []],
                evidence=evidence_for(
                    r.arm, report, [str(c) for c in s.get("cites") or []], resolver
                ),
            )
            for s in report.get("summary") or []
        ]
        for s in sentences:
            if not s.cites:
                s.evidence.unresolved.append("(the sentence cites nothing)")
        items.append(SummaryItem(r.arm, r.run, r.name, r.item_id, report_query(report), sentences))
    return items
