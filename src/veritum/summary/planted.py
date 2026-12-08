"""Planted-error test: hand-made faulty and correct summary sentences on dev reports,
run through the rule checks and the verifier.

The set lives in tests/fixtures/s5_planted/: `planted.jsonl` (one item per line: item_id, report,
label = an error type or "correct", text, cites) and `contexts.json` (the `ReportContext` of each
report used, built from the collected dev reports by `build_contexts`, so the test needs no report
files). Only open-tier and public-source lines are in it. Since 2026-11-29 (AlphaGenome output
terms) the numbers on the AlphaGenome and AVI lines (scores, quantiles, Phred, percentile, top %,
and the AVI likelihood ratios) are synthetic, not AlphaGenome outputs, and the five items that quote
them (E03, E32, C25, C28, C31) quote the synthetic values; the rule-check results are unchanged. The
contexts with the real values are in the data deposit (docs/deposit.md).

Error types: prediction_as_fact, codon_as_exact, other_cancer_as_this, germline_as_somatic,
benefit_despite_resistance, changed_number, no_cited_support, not_covered_as_benign,
wording_stretch (added with the v3 rules: a qualifier, quantity word, characterization or
denominator the cited text does not give; R01-R04 are the four real full-system sentences the two
judges disagreed on in development, W01-W08 were written with the v3 rules); added with rule 14 and
verifier v4: number_moved (M01-M04: a number or category moved from what the source attaches it to),
scope_word (P01-P03: "all", "only", "and others" beyond the cited items), source_misnamed (N01-N03:
the report's own disease map, selection comparison or rule note credited to a database),
abbreviation_expanded (A01-A03), and their correct forms G01-G08; all written with the v4 rules, on
dev reports (never from pilot sentences). Items may carry an `origin` note.

The verifier gets one call per report with that report's items (sentence IDs S01, S02, ... in
file order), exactly as in the pipeline: each sentence with only its cited lines.
"""

from __future__ import annotations

import json
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from veritum import paths
from veritum.schemas.report import VariantReport
from veritum.summary.context import ReportContext
from veritum.summary.llm import Caller
from veritum.summary.pipeline import _request, verifier_user
from veritum.summary.rules import Draft, check_sentence

PLANTED_DIR = paths.REPO_ROOT / "tests" / "fixtures" / "s5_planted"
ERROR_TYPES = (
    "prediction_as_fact",
    "codon_as_exact",
    "other_cancer_as_this",
    "germline_as_somatic",
    "benefit_despite_resistance",
    "changed_number",
    "no_cited_support",
    "not_covered_as_benign",
    "wording_stretch",
    "number_moved",
    "scope_word",
    "source_misnamed",
    "abbreviation_expanded",
)


@dataclass
class ItemResult:
    item_id: str
    label: str
    text: str
    rules: list[str]
    rule_messages: list[str]
    verdict: str | None
    reason: str | None

    @property
    def by_rules(self) -> bool:
        return bool(self.rules)

    @property
    def by_verifier(self) -> bool:
        return self.verdict is not None and self.verdict != "supported"


def load_items(path: Path = PLANTED_DIR / "planted.jsonl") -> list[dict[str, Any]]:
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]


def build_contexts(items: Sequence[dict[str, Any]], report_dir: Path) -> dict[str, Any]:
    """{report name: ReportContext dict} for the reports the items use."""
    out: dict[str, Any] = {}
    for name in sorted({str(i["report"]) for i in items}):
        report = VariantReport.model_validate_json(
            (report_dir / f"{name}.json").read_text(encoding="utf-8")
        )
        out[name] = ReportContext.from_report(report).to_dict()
    return out


def load_contexts(path: Path = PLANTED_DIR / "contexts.json") -> dict[str, ReportContext]:
    data = json.loads(path.read_text(encoding="utf-8"))
    return {k: ReportContext.from_dict(v) for k, v in data.items()}


def evaluate(
    items: Sequence[dict[str, Any]],
    contexts: dict[str, ReportContext],
    caller: Caller | None,
) -> list[ItemResult]:
    """Rule checks on every item; the verifier too when `caller` is given."""
    by_report: dict[str, list[tuple[str, dict[str, Any]]]] = defaultdict(list)
    results: dict[str, ItemResult] = {}
    for item in items:
        ctx = contexts[item["report"]]
        sid = f"S{len(by_report[item['report']]) + 1:02d}"
        by_report[item["report"]].append((sid, item))
        check = check_sentence(Draft(sid, item["text"], item["cites"], "finding"), ctx)
        results[item["item_id"]] = ItemResult(
            item["item_id"],
            item["label"],
            item["text"],
            sorted({f.rule for f in check.failures}),
            [f.message for f in check.failures],
            None,
            None,
        )
    if caller is None:
        return list(results.values())
    requests = {}
    for k, (name, pairs) in enumerate(sorted(by_report.items())):
        ctx = contexts[name]
        drafts = [Draft(sid, it["text"], it["cites"], "finding") for sid, it in pairs]
        drafts = [d for d in drafts if all(c in ctx.lines for c in d.cites)]
        requests[name] = _request("verifier", verifier_user(ctx, drafts), name, f"p{k:03d}")
    answers = caller.call_many(list(requests.values()))
    for name, pairs in by_report.items():
        res = answers[requests[name].custom_id]
        given = {
            str(v.get("sentence_id")): v
            for v in (res.data or {}).get("verdicts") or []
            if isinstance(v, dict)
        }
        for sid, item in pairs:
            v = given.get(sid)
            r = results[item["item_id"]]
            r.verdict = str(v["verdict"]) if v else "not_enough_information"
            r.reason = str(v.get("reason")) if v else f"no verdict ({res.error})"
    return list(results.values())


def catch_table(results: Sequence[ItemResult]) -> list[dict[str, Any]]:
    """Per label: items, caught by rules, by verifier, by both, by either, missed by both.
    For correct items "caught" means a false alarm."""
    rows = []
    labels = [*ERROR_TYPES, "correct"]
    for label in [*labels, "all errors"]:
        mine = [
            r
            for r in results
            if r.label == label or (label == "all errors" and r.label != "correct")
        ]
        if not mine:
            continue
        rows.append(
            {
                "label": label,
                "n": len(mine),
                "rules": sum(r.by_rules for r in mine),
                "verifier": sum(r.by_verifier for r in mine),
                "both": sum(r.by_rules and r.by_verifier for r in mine),
                "either": sum(r.by_rules or r.by_verifier for r in mine),
                "missed": sum(not (r.by_rules or r.by_verifier) for r in mine),
            }
        )
    return rows


def markdown_table(rows: Sequence[dict[str, Any]]) -> str:
    head = "| Type | n | Rule checks | Verifier | Both | Either | Missed by both |"
    out = [head, "| --- | --- | --- | --- | --- | --- | --- |"]
    for r in rows:
        out.append(
            f"| {r['label']} | {r['n']} | {r['rules']} | {r['verifier']} | {r['both']} | "
            f"{r['either']} | {r['missed']} |"
        )
    return "\n".join(out)
