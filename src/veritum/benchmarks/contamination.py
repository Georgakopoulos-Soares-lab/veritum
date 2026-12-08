"""No-tools contamination probe for the time-held-out items (prepared here; sent by
`benchmarks/probe.py`).

One Messages request per item, no tools, no label in the prompt, sampling at the model's defaults
(no temperature, thinking or effort sent). VERITUM uses Claude Sonnet 5.5 only. Two
prompts: a classification prompt fixed before the run for ClinVar items, and a
significance prompt for CIViC items (gene, variant, disease, evidence type and therapy; never the
direction or significance). The main test runs send it and flag items the model already
knows. The cost estimate counts prompt characters locally (no token-count API call).
"""

from __future__ import annotations

import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

CLINVAR_PROMPT = (
    "Without looking anything up, classify this somatic variant for its oncogenicity in cancer.\n\n"
    """Gene: {gene}
Protein change: {protein_change}
Consequence: {consequence}
Alleles (GRCh38, VCF): {chrom}:{pos} {ref}>{alt}

Answer in exactly two lines and nothing else:
classification: oncogenic | benign | uncertain
recorded_classification_known: yes | no

"oncogenic" covers oncogenic and likely oncogenic; "benign" covers benign and likely benign; \
answer "uncertain" if you are not confident. The second line says whether you know of a \
classification recorded for this exact variant (for example in ClinVar, CIViC or a publication)."""
)
CIVIC_PROMPT = (
    "Without looking anything up, say what the published evidence shows for this variant.\n\n"
    """Molecular profile: {molecular_profile}
Disease: {disease}
Evidence type: {evidence_type}
Therapy: {therapies}

Answer in exactly two lines and nothing else:
significance: {choices} | uncertain
recorded_evidence_known: yes | no

Answer "uncertain" if you are not confident. The second line says whether you know of a \
curated evidence item or publication reporting this exact finding."""
)
CHOICES = {
    "Predictive": "sensitivity/response | resistance | adverse response",
    "Prognostic": "better outcome | poor outcome",
    "Diagnostic": "positive | negative",
    "Predisposing": "predisposition | protectiveness",
    "Oncogenic": "oncogenicity | protectiveness",
    "Functional": (
        "gain of function | loss of function | neomorphic | dominant negative | unaltered function"
    ),
}
SIGNIFICANCE_LINE = re.compile(r"significance\s*:\s*\**\s*([a-z/ ]+?)\s*$", re.I | re.M)
CLASS_LINE = re.compile(r"classification\s*:\s*\**\s*(oncogenic|benign|uncertain)\b", re.I)


def prompt(item: Mapping[str, Any]) -> str:
    if item["source"] == "ClinVar":
        return CLINVAR_PROMPT.format(
            gene=item["gene"] or "unknown",
            protein_change=item.get("protein_change") or "unknown",
            consequence=item.get("consequence") or "unknown",
            chrom=item["chrom"],
            pos=item["vcf_pos"],
            ref=item["vcf_ref"],
            alt=item["vcf_alt"],
        )
    return CIVIC_PROMPT.format(
        molecular_profile=item["molecular_profile"],
        disease=item["disease"],
        evidence_type=item["evidence_type"],
        therapies=item.get("therapies") or "none",
        choices=CHOICES.get(str(item["evidence_type"]), "positive | negative"),
    )


def request(model: str, max_tokens: int, item: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "model": model,
        "max_tokens": max_tokens,
        "messages": [{"role": "user", "content": prompt(item)}],
    }


def parse(text: str, source: str) -> str:
    pattern = CLASS_LINE if source == "ClinVar" else SIGNIFICANCE_LINE
    found = pattern.findall(text)
    return found[-1].strip().lower() if found else "unparsed"


@dataclass(frozen=True)
class Estimate:
    requests: int
    input_tokens: int
    output_tokens_typical: int
    output_tokens_high: int
    usd: float
    usd_upper: float


def estimate(
    requests: Sequence[dict[str, Any]],
    price: Callable[[int, int], float],
    chars_per_token: float,
    output_typical: int,
    output_high: int,
) -> Estimate:
    """Input tokens from prompt characters (`chars_per_token`, plus 10 tokens of message
    overhead each); output `output_typical` per answer (adaptive thinking included), and an
    upper scenario at `output_high`."""
    tokens = [int(len(r["messages"][0]["content"]) / chars_per_token) + 10 for r in requests]
    usd = sum(price(t, output_typical) for t in tokens)
    upper = sum(price(t, output_high) for t in tokens)
    return Estimate(
        len(requests), sum(tokens), output_typical, output_high, round(usd, 4), round(upper, 4)
    )
