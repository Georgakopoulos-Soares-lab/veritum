"""Verifier accuracy on CIViC-Fact (secondary measure).

The 398 CC-licensed pairs of the verifier subset (evaluation set: `test` partition with a
Creative Commons license; `data/benchmark/s4/civicfact_pairs.jsonl.gz`). Each pair becomes one
verifier request, unchanged: the claim, rendered as one plain sentence by the fixed template
below, is the sentence, and the evidence passage is its one cited line (a literature line
whose quote is the passage, from the pair's PMID). The verifier's
verdict is compared with the gold label: SUPPORTS -> supported; REVISIONS (the claim needs
revising; REFUTES elsewhere) -> contradicted or unsupported; NEI -> unsupported or
not_enough_information. Each pair's source article is attributed by its
PMID in the results (license terms, docs/data-sources.md).

Since 2026-11-27: CIViC-Fact claims are structured CIViC records (`claim.flat` is a JSON object:
molecularProfile, disease, evidenceType, evidenceDirection, significance, variantOrigin and,
where present, therapies, therapyInteractionType and phenotypes), not sentences. `render_claim`
turns one record into one sentence; it reads only that record, never the gold label or the
fields that describe how a claim was perturbed (`claim.generated`, `claim.source`). The template
is written out in docs/analysis-plan.md.
"""

from __future__ import annotations

import datetime as dt
import gzip
import json
import random
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from veritum.schemas.report import EvidenceLine, Quote
from veritum.summary.context import QueryInfo, ReportContext
from veritum.summary.llm import LLMRequest
from veritum.summary.pipeline import verifier_user
from veritum.summary.prompts import prompt_sha256, request_params
from veritum.summary.rules import Draft

RELEASE_DATE = dt.date(2026, 6, 9)
EXAMPLE_SEED = 9028  # seed of the 15 rendered examples


def load_subset(path: Path, limit: int | None = None) -> list[dict[str, Any]]:
    """The verifier subset (rows flagged `verifier_subset`), in file order."""
    with gzip.open(path, "rt", encoding="utf-8") as fh:
        rows = [json.loads(x) for x in fh if x.strip()]
    subset = [r for r in rows if str(r.get("verifier_subset")) == "True"]
    return subset[:limit] if limit else subset


# ---------------------------------------------------------------- claim template

# CIViC's evidence types, as the noun that opens the sentence.
EVIDENCE_TYPE_WORDS = {
    "PREDICTIVE": "predictive",
    "DIAGNOSTIC": "diagnostic",
    "PROGNOSTIC": "prognostic",
    "PREDISPOSING": "predisposing",
    "ONCOGENIC": "oncogenic",
    "FUNCTIONAL": "functional",
}

DIRECTION_WORDS = {"SUPPORTS": "supports", "DOES_NOT_SUPPORT": "does not support"}

# Variant origin in parentheses after the molecular profile; N/A (and a missing origin) is left out.
ORIGIN_WORDS = {
    "SOMATIC": "somatic",
    "RARE_GERMLINE": "rare germline",
    "COMMON_GERMLINE": "common germline",
    "MIXED": "mixed origin",
    "UNKNOWN": "origin unknown",
    "N/A": "",
}

# Significance -> predicate. `{therapy}` is the therapy phrase; `{disease}` puts the disease in
# the predicate (then no "In <disease>, " opening). Keyed by significance alone, so a record whose
# significance belongs to another evidence type keeps its own evidence-type word and the
# significance's predicate (the build has DIAGNOSTIC + predisposition, FUNCTIONAL + oncogenicity).
SIGNIFICANCE_PREDICATES = {
    # predictive
    "sensitivity/response": "is associated with sensitivity or response to {therapy}",
    "sensitivity": "is associated with sensitivity to {therapy}",
    "reduced sensitivity": "is associated with reduced sensitivity to {therapy}",
    "resistance": "is associated with resistance to {therapy}",
    "adverse response": "is associated with an adverse response to {therapy}",
    # diagnostic
    "positive": "is associated with a diagnosis of {disease}",
    "negative": "is associated with the absence of {disease}",
    # prognostic
    "better outcome": "is associated with a better outcome",
    "poor outcome": "is associated with a poor outcome",
    # predisposing
    "predisposition": "confers a predisposition to {disease}",
    "protectiveness": "is protective against {disease}",
    # oncogenic
    "oncogenicity": "is oncogenic",
    # functional
    "gain of function": "causes a gain of function",
    "loss of function": "causes a loss of function",
    "unaltered function": "leaves protein function unaltered",
    "neomorphic": "causes a neomorphic (new) function",
    "dominant negative": "has a dominant negative effect",
    "unknown": "has an unknown effect on function",
}


def claim_record(pair: Mapping[str, Any]) -> dict[str, Any]:
    """The pair's structured CIViC claim (`claim.flat`, a JSON object)."""
    raw = pair.get("claim.flat")
    record = json.loads(raw) if isinstance(raw, str) else raw
    if not isinstance(record, dict):
        raise ValueError(f"claim.flat of pair {pair.get('id')} is not a JSON object")
    return record


def _unique(items: Any) -> list[str]:
    """Non-empty strings in their first order, each once (the build repeats some therapies)."""
    out: list[str] = []
    for x in items if isinstance(items, list) else []:
        text = str(x).strip()
        if text and text not in out:
            out.append(text)
    return out


def _join(items: Sequence[str], word: str) -> str:
    if len(items) <= 1:
        return "".join(items)
    return f"{', '.join(items[:-1])} {word} {items[-1]}"


def therapy_phrase(therapies: Sequence[str], interaction: str | None) -> str:
    """CIViC therapies: one drug as is; COMBINATION "the combination of A and B"; SUBSTITUTES
    "A or B" (any one of them); SEQUENTIAL "A followed by B"; no type given "A and B"."""
    if not therapies:
        return "an unspecified therapy"
    if len(therapies) == 1:
        return therapies[0]
    kind = (interaction or "").upper()
    if kind == "COMBINATION":
        return f"the combination of {_join(therapies, 'and')}"
    if kind == "SUBSTITUTES":
        return _join(therapies, "or")
    if kind == "SEQUENTIAL":
        return " followed by ".join(therapies)
    return _join(therapies, "and")


def render_claim(record: Mapping[str, Any]) -> str:
    """One plain sentence from one structured CIViC-Fact claim (fixed template):

    [In <disease>, ]<evidence type> evidence <supports|does not support> that
    <molecular profile>[ (<origin>)] <predicate>[, in the context of <therapy>][; phenotypes: ...].

    The predicate comes from the significance (SIGNIFICANCE_PREDICATES). The opening "In
    <disease>, " is used unless the predicate names the disease itself (diagnostic, predisposing);
    a missing disease drops the opening, or reads "an unspecified disease" inside a predicate.
    Therapies not used by the predicate (none in the build) are added as "in the context of".
    """
    etype = str(record.get("evidenceType") or "").strip().upper()
    direction = str(record.get("evidenceDirection") or "").strip().upper()
    if direction not in DIRECTION_WORDS:
        raise ValueError(f"unknown evidenceDirection {direction!r}")
    type_word = EVIDENCE_TYPE_WORDS.get(etype, etype.lower().replace("_", " ") or "unspecified")
    profile = str(record.get("molecularProfile") or "").strip() or "an unspecified variant"
    origin_key = str(record.get("variantOrigin") or "N/A").strip().upper()
    origin = ORIGIN_WORDS.get(origin_key, origin_key.lower().replace("_", " "))
    disease = str(record.get("disease") or "").strip()
    significance = str(record.get("significance") or "").strip().lower()
    therapies = _unique(record.get("therapies"))
    therapy = therapy_phrase(therapies, record.get("therapyInteractionType"))

    predicate = SIGNIFICANCE_PREDICATES.get(
        significance, f"is associated with {significance or 'an unspecified significance'}"
    )
    disease_inside = "{disease}" in predicate
    predicate = predicate.replace("{disease}", disease or "an unspecified disease")
    if "{therapy}" in predicate:
        predicate = predicate.replace("{therapy}", therapy)
    elif therapies:
        predicate += f", in the context of {therapy}"

    subject = f"{profile} ({origin})" if origin else profile
    body = f"{type_word} evidence {DIRECTION_WORDS[direction]} that {subject} {predicate}"
    sentence = f"In {disease}, {body}" if disease and not disease_inside else body
    phenotypes = _unique(record.get("phenotypes"))
    if phenotypes:
        sentence += f"; phenotypes: {_join(phenotypes, 'and')}"
    return sentence[0].upper() + sentence[1:] + "."


def rendered_examples(
    pairs: Sequence[Mapping[str, Any]], n: int = 15, seed: int = EXAMPLE_SEED
) -> list[dict[str, Any]]:
    """`n` rendered claims stratified by evidence type and gold label (shown before the run):
    strata in sorted order, pairs shuffled within each stratum with `seed`, then taken one per
    stratum in turn. The gold label only picks and labels examples; it never enters a claim."""
    strata: dict[tuple[str, str], list[Mapping[str, Any]]] = defaultdict(list)
    for pair in pairs:
        etype = str(claim_record(pair).get("evidenceType") or "")
        strata[(etype, str(pair.get("gold_label_name") or ""))].append(pair)
    rng = random.Random(seed)
    queues = []
    for key in sorted(strata):
        members = list(strata[key])
        rng.shuffle(members)
        queues.append((key, members))
    out: list[dict[str, Any]] = []
    while len(out) < min(n, len(pairs)):
        for (etype, gold), members in queues:
            if members and len(out) < n:
                pair = members.pop(0)
                out.append(
                    {
                        "id": pair.get("id"),
                        "pmid": str(pair.get("document.pmid")),
                        "evidence_type": etype,
                        "gold_label": gold,
                        "claim_record": claim_record(pair),
                        "rendered": render_claim(claim_record(pair)),
                    }
                )
    return out


def pair_context(pair: Mapping[str, Any]) -> tuple[ReportContext, Draft]:
    pmid = str(pair.get("document.pmid") or "unknown")
    passage = str(pair.get("evidence.flat") or "").strip() or "(empty)"
    line = EvidenceLine(
        line_id="L01",
        section="literature",
        source="CIViC-Fact evidence passage",
        source_record_id=f"PMID:{pmid}",
        quote=Quote(
            identifier=f"PMID:{pmid}",
            sentence=passage,
            field="evidence",
            start=0,
            end=len(passage),
            verification="verified",
        ),
        record_date=RELEASE_DATE,
        direction="not_assessed",
        cancer_type_match="not_applicable",
        text=f"Evidence passage from PMID:{pmid} (CIViC-Fact build v2026.06.09).",
    )
    ctx = ReportContext(
        report_id=f"civicfact-{pair.get('id')}",
        query=QueryInfo(gene=None, protein_change=None, cancer_type="NA", variant="(not given)"),
        lines={"L01": line},
    )
    return ctx, Draft("S01", render_claim(claim_record(pair)), ["L01"], "finding")


def requests(pairs: Sequence[Mapping[str, Any]]) -> list[LLMRequest]:
    out = []
    for k, pair in enumerate(pairs):
        ctx, draft = pair_context(pair)
        out.append(
            LLMRequest(
                custom_id=f"cf{k:04d}",
                role="verifier",
                params=request_params("verifier", verifier_user(ctx, [draft])),
                prompt_sha256=prompt_sha256("verifier"),
                case_id=ctx.report_id,
            )
        )
    return out


def expected(gold: str) -> set[str]:
    g = gold.upper().replace(" ", "_")
    if g == "SUPPORTS":
        return {"supported"}
    if g in ("REFUTES", "REVISIONS"):  # the build's labels are SUPPORTS, REVISIONS and NEI
        return {"contradicted", "unsupported"}
    return {"unsupported", "not_enough_information"}


def score(pairs: Sequence[Mapping[str, Any]], verdicts: Sequence[str]) -> dict[str, Any]:
    """Agreement with the gold labels: overall, by gold label, flag agreement (supported vs not)."""
    rows = []
    for pair, verdict in zip(pairs, verdicts, strict=True):
        gold = str(pair.get("gold_label_name") or "")
        rows.append((gold, verdict, verdict in expected(gold)))
    by = Counter((g, ok) for g, _v, ok in rows)
    flag_ok = sum((g.upper() == "SUPPORTS") == (v == "supported") for g, v, _ok in rows)
    return {
        "pairs": len(rows),
        "agree": sum(ok for *_x, ok in rows),
        "flag_agree": flag_ok,
        "by_gold": {
            g: {"agree": by[(g, True)], "n": by[(g, True)] + by[(g, False)]}
            for g in sorted({g for g, *_x in rows})
        },
        "confusion": dict(Counter(f"{g}->{v}" for g, v, _ok in rows)),
    }


def dry_run(pairs: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Counts and a rough cost (characters / 3.5 input tokens, 500 output tokens per pair;
    Claude Sonnet 5.5 batch prices $1 / $5 per million) without calling anything."""
    reqs = requests(pairs)
    chars = sum(len(r.params["system"]) + len(r.params["messages"][0]["content"]) for r in reqs)
    tokens_in = chars / 3.5
    return {
        "pairs": len(reqs),
        "by_gold": dict(Counter(str(p.get("gold_label_name")) for p in pairs)),
        "estimated_input_tokens": round(tokens_in),
        "estimated_batch_usd": round(tokens_in / 1e6 * 1.0 + 500 * len(reqs) / 1e6 * 5.0, 2),
    }
