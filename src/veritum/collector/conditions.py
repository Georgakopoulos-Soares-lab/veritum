"""Germline rule of the collector: which ClinVar germline P/LP records count as germline cancer
evidence.

A germline Pathogenic / Likely pathogenic record counts only if its gene is one of the 640
cancer genes **and** at least one of its conditions is a cancer, tumor or cancer-predisposition
condition. Germline lines are shown, but never as somatic oncogenicity evidence.

The condition rule and its string lists were fixed before development (final decisions of
2026-11-22) and are used unchanged.
Deterministic rule on the condition name (ClinVar CLNDN; underscores read as spaces, case
ignored):

- a cancer or tumor word: `CANCER_WORDS` (cancer, carcinoma, tumor/tumour, neoplasm/neoplasia,
  sarcoma, leukemia/leukaemia, lymphoma, myeloma, melanoma, glioma, -blastoma, adenoma,
  polyposis, myelodysplastic / myeloproliferative, ...); "tumor necrosis factor" and
  "non-Fanconi anemia" are read out first;
- or a named cancer-predisposition syndrome whose name carries no such word:
  `PREDISPOSITION_SYNDROMES` (Lynch, Li-Fraumeni, von Hippel-Lindau, Cowden, Peutz-Jeghers,
  Gorlin, Fanconi anemia, ataxia-telangiectasia, Bloom, Nijmegen breakage, xeroderma
  pigmentosum, Werner, Rothmund-Thomson, tuberous sclerosis, neurofibromatosis,
  schwannomatosis, DICER1, Beckwith-Wiedemann, Carney complex, constitutional mismatch repair
  deficiency, Birt-Hogg-Dube, BAP1, Bannayan-Riley-Ruvalcaba, Costello,
  lymphangioleiomyomatosis).

Gene-named umbrella terms ("NF1-related disorder", also DICER1- and BAP1-related disorder),
"Aldosterone-producing adenoma with seizures and neurological abnormalities", "not provided",
"not specified" and every other condition do not count.

The 640 cancer genes (`cancer_genes`, from `calibration.labels.cancer_gene_segments`) are the
IntOGen 2024 genes with a GENCODE v46 canonical CDS plus genes with a positive calibration
label. They are recomputed from VERITUM's data
copy (the label table `calibration/labels_v0.2d42426e90.parquet`) without reading the older
ClinVar/CIViC snapshots the label builder used.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from functools import cache
from pathlib import Path
from typing import Any

import pandas as pd

CANCER_WORDS = re.compile(
    r"cancer|carcinom|carcinoid|tumou?r|neoplas|sarcoma|leuka?emi|lymphoma|myeloma|melanoma|"
    r"mesothelioma|glioma|blastoma|astrocytoma|ependymoma|meningioma|schwannoma|neurofibroma|"
    r"adenoma|polyposis|paraganglioma|ph?a?eochromocytoma|myelodysplastic|myeloproliferative|"
    r"myelofibrosis|thrombocythemia|polycythemia vera|macroglobulinemia|hamartoma|thymoma|"
    r"chordoma|osteochondroma|leiomyoma|angiomyolipoma|malignan",
    re.I,
)
NOT_CANCER = re.compile(r"tumou?r necrosis factor|non.fanconi an(a)?emia", re.I)
PREDISPOSITION_SYNDROMES = re.compile(
    r"lynch|li.fraumeni|hippel.lindau|cowden|peutz.jeghers|gorlin|basal cell nevus|"
    r"fanconi an(a)?emia|ataxia.telangiectasia|bloom syndrome|nijmegen breakage|"
    r"xeroderma pigmentosum|werner syndrome|rothmund.thomson|tuberous sclerosis|"
    r"neurofibromatosis|schwannomatosis|dicer1|beckwith.wiedemann|carney complex|"
    r"mismatch repair (cancer|deficiency)|birt.hogg.dub|bap1|bannayan.riley.ruvalcaba|"
    r"costello syndrome|lymphangi(o)?(leio)?myomatosis",
    re.I,
)


def normalise(condition: Any) -> str:
    """A condition name as read: underscores to spaces, whitespace collapsed."""
    return " ".join(str(condition or "").replace("_", " ").split())


def split_clndn(value: Any) -> list[str]:
    """Condition names of a ClinVar CLNDN value (`A|B`), normalized; empty for none."""
    if not isinstance(value, str) or not value:
        return []
    return [n for n in (normalise(p) for p in value.split("|")) if n]


# Final rule (2026-11-22): gene-named umbrella strings never count, even when the
# gene is a tumor-predisposition gene (DICER1-, BAP1-related disorder); named syndromes do.
GENE_NAMED = re.compile(r"^[A-Za-z0-9.-]+[ -]related disorders?$", re.I)
REJECTED_NAMES = frozenset(
    {"aldosterone-producing adenoma with seizures and neurological abnormalities"}
)


def cancer_condition(condition: Any, final: bool = True) -> bool:
    """One condition name is a cancer, tumor or cancer-predisposition condition. `final`
    (default) applies the final string decisions (gene-named "X-related disorder(s)"
    and `REJECTED_NAMES` never count); False is the earlier 2026-11-22 rule, kept for the
    attribution of the final rebuild."""
    name = normalise(condition)
    if final and (GENE_NAMED.match(name) or name.lower() in REJECTED_NAMES):
        return False
    text = NOT_CANCER.sub(" ", name)
    return bool(CANCER_WORDS.search(text) or PREDISPOSITION_SYNDROMES.search(text))


def has_cancer_condition(conditions: Iterable[Any], final: bool = True) -> bool:
    """At least one of a germline record's conditions counts."""
    return any(cancer_condition(c, final) for c in conditions)


# --------------------------------------------------------------------------- cancer genes (VERITUM)

LABELS = "calibration/labels_v0.2d42426e90.parquet"
PLP = frozenset({"pathogenic", "likely pathogenic", "pathogenic/likely pathogenic"})


@cache
def _cancer_genes(data_dir: Path) -> frozenset[str]:
    from veritum.tools import gencode, intogen
    from veritum.tools.base import ToolContext

    ctx = ToolContext(data_dir=data_dir, cache_path=None, runs_dir=None)
    roles = set(intogen.roles_by_gene(ctx))
    cds = set(gencode.cds_table(ctx)["gene_name"])
    labels = pd.read_parquet(ctx.processed(LABELS), columns=["gene", "pos_clinvar", "pos_civic"])
    positive = set(labels.loc[labels["pos_clinvar"] | labels["pos_civic"], "gene"])
    return frozenset((roles & cds) | positive)


def cancer_genes(data_dir: Path) -> frozenset[str]:
    """The 640 cancer genes (germline gene scope of the rule)."""
    return _cancer_genes(data_dir)


def is_plp(classification: Any) -> bool:
    """A germline Pathogenic / Likely pathogenic classification (not "Conflicting ...")."""
    return str(classification or "").strip().lower() in PLP


def germline_counts(
    gene: str | None, classification: Any, conditions: Iterable[Any], genes: frozenset[str]
) -> bool:
    """The rule: a germline P/LP record in one of the cancer genes with a cancer condition."""
    return (
        bool(gene) and gene in genes and is_plp(classification) and has_cancer_condition(conditions)
    )
