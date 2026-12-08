"""The report set (TCGA strata + PCAWG noncoding/splice), pilot / test / dev slices.

Cases used in the preliminary development and preliminary testing of VERITUM's tools and agent
designs are excluded by patient (all samples of a patient), and the variants asked about there
without a tumor are excluded by variant key and by gene-protein change. The exclusions are frozen
input files in `benchmark/exclusions/` of the data folder (the deposit's data archive):
`preliminary_cases.tsv` (TCGA patients and PCAWG donors, with the reason "preliminary development
case" or "preliminary testing case"), `excluded_variants.tsv` and `excluded_gene_changes.tsv`.
Strata are exclusive and filled rarest first, one variant per tumor, picking tumors in a seeded
random order (so hypermutated tumors are not favored). The dev slice comes from the preliminary
development cases only.
"""

from __future__ import annotations

import random
import re
from collections import Counter, defaultdict
from collections.abc import Iterable
from dataclasses import dataclass, field
from functools import cache
from pathlib import Path
from typing import Any

import pandas as pd
import pyarrow.parquet as pq
import yaml

from veritum import paths
from veritum.benchmarks.fda import PROTEIN_ALTERING
from veritum.benchmarks.references import (
    ReferenceBuilder,
    VariantRow,
    clinvar_terms,
    is_oncogenic_onc,
)
from veritum.benchmarks.sources import config, intogen_roles
from veritum.benchmarks.variants import Key, maf_key, short_protein
from veritum.collector.conditions import has_cancer_condition, is_plp, split_clndn

STRATA_ORDER = (
    "mainly_germline",
    "therapy_evidence",
    "hotspot_or_known_oncogenic",
    "inframe_indel",
    "truncating_tsg",
    "missense_vus",
)
RULES = paths.REPO_ROOT / "configs" / "resistance_rules.yaml"
GOLD = paths.REPO_ROOT / "tests" / "gold" / "fda_pairs.yaml"
DISEASE_MAP = paths.REPO_ROOT / "configs" / "disease_map.yaml"
HAND_CHECKED = {("KRAS", "G12D"), ("EGFR", "T790M"), ("PDGFRA", "D842V"), ("ESR1", "Y537S")}


# ------------------------------------------------------------------------------- exclusions


@dataclass
class Exclusions:
    patients: dict[str, str] = field(default_factory=dict)  # patient / donor -> reason
    variants: set[Key] = field(default_factory=set)
    gene_changes: set[tuple[str, str]] = field(default_factory=set)

    def rows(self) -> list[dict[str, str]]:
        return [{"patient_or_donor": p, "reason": r} for p, r in sorted(self.patients.items())]


def patient_of(case_id: str) -> str:
    """TCGA sample -> patient (first three barcode fields); PCAWG donor IDs as they are."""
    return "-".join(case_id.split("-")[:3]) if case_id.startswith("TCGA-") else case_id


DEV_REASON = "preliminary development case"
TEST_REASON = "preliminary testing case"
EXCLUSIONS_DIR = Path("benchmark") / "exclusions"


def load_exclusions(data_dir: Path) -> Exclusions:
    """The frozen exclusion inputs (`benchmark/exclusions/` in the data folder)."""
    folder = data_dir / EXCLUSIONS_DIR
    ex = Exclusions()
    cases = pd.read_csv(folder / "preliminary_cases.tsv", sep="\t", dtype=str)
    for patient, reason in zip(cases["patient_or_donor"], cases["reason"], strict=True):
        if reason not in (DEV_REASON, TEST_REASON):
            raise ValueError(f"unknown exclusion reason {reason!r} for {patient}")
        ex.patients[patient] = reason
    variants = pd.read_csv(folder / "excluded_variants.tsv", sep="\t", dtype=str)
    for v in variants.itertuples(index=False):
        ex.variants.add(maf_key(v.chrom, v.pos, v.ref, v.alt))
    changes = pd.read_csv(folder / "excluded_gene_changes.tsv", sep="\t", dtype=str)
    ex.gene_changes = set(zip(changes["gene"], changes["protein_change"], strict=True))
    return ex


# ------------------------------------------------------------------------------- candidates

TCGA_COLUMNS = [
    "Hugo_Symbol",
    "Variant_Classification",
    "HGVSp_Short",
    "HGVSc",
    "Exon_Number",
    "FILTER",
    "sample_id",
    "patient_id",
    "Chromosome",
    "Start_Position",
    "Reference_Allele",
    "Tumor_Seq_Allele2",
    "chrom_38",
    "start_38",
    "ref_38",
    "alt_38",
    "liftover_status",
]


def exon_number(value: object) -> int | None:
    m = re.match(r"^(\d+)/\d+$", str(value or ""))
    return int(m.group(1)) if m else None


def tcga_candidates(data_dir: Path, genes: frozenset[str], classes: set[str]) -> pd.DataFrame:
    """PASS, lifted calls in the cancer genes with the given MAF classes, with cancer types."""
    table = pd.read_parquet(data_dir / "processed" / "tcga_mutations.parquet", columns=TCGA_COLUMNS)
    table = table[
        (table["FILTER"] == "PASS")
        & (table["liftover_status"] == "ok")
        & table["Hugo_Symbol"].isin(genes)
        & table["Variant_Classification"].isin(classes)
    ].copy()
    samples = pd.read_parquet(
        data_dir / "processed" / "tcga_samples.parquet", columns=["sample_id", "cancer_type"]
    )
    return table.merge(samples, on="sample_id", how="inner")


def tcga_rows(table: pd.DataFrame, oncotree: dict[str, str]) -> list[VariantRow]:
    out = []
    for r in table.itertuples(index=False):
        key = maf_key(r.chrom_38, r.start_38, r.ref_38, r.alt_38)
        out.append(
            VariantRow(
                item_id=f"TCGA:{r.sample_id}:{key.text()}",
                cohort="TCGA",
                sample_id=str(r.sample_id),
                cancer_type=str(r.cancer_type),
                oncotree=oncotree.get(str(r.cancer_type), str(r.cancer_type)),
                gene=str(r.Hugo_Symbol),
                protein_change=short_protein(r.HGVSp_Short),
                variant_class=str(r.Variant_Classification),
                exon=exon_number(r.Exon_Number),
                key=key,
                grch37=(
                    f"chr{r.Chromosome}",
                    int(r.Start_Position),
                    str(r.Reference_Allele),
                    str(r.Tumor_Seq_Allele2),
                ),
                hgvsc=str(r.HGVSc or ""),
            )
        )
    return out


def pcawg_rows(
    data_dir: Path,
    genes: frozenset[str],
    classes: dict[str, list[str]],
    excluded: dict[str, str],
    pcawg_map: dict[str, list[str]],
) -> list[tuple[str, VariantRow]]:
    """(class group, row) for noncoding / splice calls in cancer genes of donors with open WGS
    and RNA, not excluded."""
    donors = pd.read_parquet(data_dir / "processed" / "pcawg_donors.parquet")
    donors = donors[
        donors["has_rna"] & donors["has_open_wgs"] & donors["histology"].isin(list(pcawg_map))
    ]
    donors = donors[~donors["icgc_donor_id"].isin(list(excluded))]
    histology = dict(zip(donors["icgc_donor_id"], donors["histology"], strict=True))
    group_of = {c: g for g, cs in classes.items() for c in cs}
    table = pq.read_table(
        data_dir / "processed" / "pcawg_mutations.parquet",
        columns=[
            "Hugo_Symbol",
            "Variant_Classification",
            "Donor_ID",
            "chrom_38",
            "start_38",
            "ref_38",
            "alt_38",
            "liftover_status",
            "Chromosome",
            "Start_position",
            "Reference_Allele",
            "Tumor_Seq_Allele2",
        ],
        filters=[
            ("Variant_Classification", "in", list(group_of)),
            ("Donor_ID", "in", list(histology)),
        ],
    ).to_pandas()
    table = table[(table["liftover_status"] == "ok") & table["Hugo_Symbol"].isin(genes)]
    out = []
    for r in table.itertuples(index=False):
        hist = histology[str(r.Donor_ID)]
        code, onco = pcawg_map[hist]
        key = maf_key(r.chrom_38, r.start_38, r.ref_38, r.alt_38)
        out.append(
            (
                group_of[str(r.Variant_Classification)],
                VariantRow(
                    item_id=f"PCAWG:{r.Donor_ID}:{key.text()}",
                    cohort="PCAWG",
                    sample_id=str(r.Donor_ID),
                    cancer_type=code,
                    oncotree=onco,
                    gene=str(r.Hugo_Symbol),
                    protein_change="",
                    variant_class=str(r.Variant_Classification),
                    exon=None,
                    key=key,
                    grch37=(
                        f"chr{r.Chromosome}",
                        int(r.Start_position),
                        str(r.Reference_Allele),
                        str(r.Tumor_Seq_Allele2),
                    ),
                ),
            )
        )
    return out


# ---------------------------------------------------------------------------------- strata


@dataclass
class Flags:
    germline_plp: bool = False
    somatic_curated: bool = False
    therapy: bool = False
    known_oncogenic: bool = False
    any_curated: bool = False


def flags_for(builder: ReferenceBuilder, row: VariantRow) -> Flags:
    f = Flags()
    items = builder.civic_items(row)
    if len(items):
        f.any_curated = True
        somatic = items[~items["variant_origin"].fillna("").str.contains("ermline")]
        f.somatic_curated = len(somatic) > 0
        f.therapy = bool((items["evidence_type"] == "Predictive").any())
        onc = items[
            (items["evidence_type"] == "Oncogenic") & (items["evidence_direction"] == "Supports")
        ]
        f.known_oncogenic = len(onc) > 0
    for rec in builder.clinvar_records(row):
        f.any_curated = True
        if rec.onc or rec.sci:
            f.somatic_curated = True
        if is_oncogenic_onc(rec.onc):
            f.known_oncogenic = True
        if (
            rec.gene in builder.genes
            and is_plp(rec.clnsig.replace("_", " "))
            and has_cancer_condition(split_clndn(rec.clndn))
        ):
            f.germline_plp = True
    from veritum.benchmarks.sources import hotspot_matches

    if hotspot_matches(
        builder.data_dir,
        row.gene,
        row.protein_change,
        row.variant_class in {"In_Frame_Del", "In_Frame_Ins"},
    ):
        f.any_curated = True
        f.somatic_curated = True
        f.known_oncogenic = True
    if not f.therapy and row.gene in builder._labels_by_gene:
        f.therapy = any(
            m.level in ("exact", "codon", "exon") and m.direction == "sensitivity"
            for m in builder.fda(row)
        )
    return f


def stratum_of(row: VariantRow, f: Flags, roles: dict[str, str], cfg: dict[str, Any]) -> str | None:
    if f.germline_plp and not f.somatic_curated:
        return "mainly_germline"
    if f.therapy:
        return "therapy_evidence"
    if f.known_oncogenic:
        return "hotspot_or_known_oncogenic"
    if row.variant_class in cfg["inframe"]:
        return "inframe_indel"
    if row.variant_class in cfg["truncating"] and roles.get(row.gene) == "LoF":
        return "truncating_tsg"
    if row.variant_class in cfg["missense"] and not f.any_curated:
        return "missense_vus"
    return None


# --------------------------------------------------------------------------- pilot helpers


@cache
def disease_groups() -> dict[str, set[str]]:
    groups = yaml.safe_load(DISEASE_MAP.read_text(encoding="utf-8"))["groups"]
    return {str(k): set(v) for k, v in groups.items()}


@cache
def resistance_rows() -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = yaml.safe_load(RULES.read_text(encoding="utf-8"))["rows"]
    return rows


def resistance_matches(
    row: VariantRow, rules: list[dict[str, Any]], groups: dict[str, set[str]]
) -> list[dict[str, Any]]:
    """Rule-table rows (resistance or not indicated, exact or codon class) that a variant in its
    tumor's cancer type matches."""
    out = []
    for rule in rules:
        if rule["gene"] != row.gene or rule["status"] not in ("resistance", "not_indicated"):
            continue
        if row.cancer_type not in groups.get(str(rule["cancer_type"]), set()):
            continue
        v = str(rule["variant"])
        if rule["variant_class"] == "exact" and v == row.protein_change:
            out.append(rule)
        elif rule["variant_class"] == "codon" and re.match(
            rf"^{re.escape(v)}(?!\d)", row.protein_change or ""
        ):
            out.append(rule)
    return out


def gold_pairs() -> list[dict[str, Any]]:
    pairs: list[dict[str, Any]] = yaml.safe_load(GOLD.read_text(encoding="utf-8"))["pairs"]
    return [p for p in pairs if p["expect"] == "sensitivity"]


def gold_matches(row: VariantRow, pairs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    ok = {"COADREAD": {"COAD", "READ"}}
    return [
        p
        for p in pairs
        if p["gene"] == row.gene
        and p["protein_change"] == row.protein_change
        and row.cancer_type in ok.get(p["cancer_type"], {p["cancer_type"]})
    ]


# ------------------------------------------------------------------------------- selection


@dataclass
class Item:
    row: VariantRow
    stratum: str
    slice: str = "test"
    pilot_reasons: list[str] = field(default_factory=list)


@dataclass
class Selection:
    items: list[Item]
    dev: list[Item]
    exclusions: Exclusions
    available: dict[str, int]
    pilot_check: dict[str, Any]


class Picker:
    """One variant per tumor, each variant key once, at most `max_gene` per gene and stratum."""

    def __init__(self, rng: random.Random, max_gene: int) -> None:
        self.rng = rng
        self.max_gene = max_gene
        self.tumors: set[str] = set()
        self.keys: set[Key] = set()
        self.per_gene: Counter[tuple[str, str]] = Counter()

    def ok(self, row: VariantRow, stratum: str) -> bool:
        return (
            row.sample_id not in self.tumors
            and row.key not in self.keys
            and self.per_gene[(stratum, row.gene)] < self.max_gene
        )

    def take(self, row: VariantRow, stratum: str) -> None:
        self.tumors.add(row.sample_id)
        self.keys.add(row.key)
        self.per_gene[(stratum, row.gene)] += 1

    def fill(self, candidates: list[VariantRow], stratum: str, n: int) -> list[VariantRow]:
        by_tumor: dict[str, list[VariantRow]] = defaultdict(list)
        for row in candidates:
            by_tumor[row.sample_id].append(row)
        tumors = sorted(by_tumor)
        self.rng.shuffle(tumors)
        out: list[VariantRow] = []
        for tumor in tumors:
            if len(out) >= n:
                break
            options = [r for r in by_tumor[tumor] if self.ok(r, stratum)]
            if options:
                pick = self.rng.choice(sorted(options, key=lambda r: r.item_id))
                self.take(pick, stratum)
                out.append(pick)
        return out


def select(data_dir: Path, builder: ReferenceBuilder, progress: Any = print) -> Selection:
    cfg = config()
    rng = random.Random(cfg["seed"])
    ex = load_exclusions(data_dir)
    roles = intogen_roles(data_dir)
    classes = set(cfg["truncating"]) | set(cfg["inframe"]) | set(cfg["missense"]) | PROTEIN_ALTERING
    table = tcga_candidates(data_dir, builder.genes, classes)
    table["patient"] = table["sample_id"].map(patient_of)
    dev_patients = {p for p, r in ex.patients.items() if r == DEV_REASON}
    dev_table = table[table["patient"].isin(dev_patients)]
    table = table[~table["patient"].isin(list(ex.patients))]
    progress(f"TCGA candidates after exclusions: {len(table):,} calls")
    rows = [
        r
        for r in tcga_rows(table, cfg["oncotree"]["tcga"])
        if r.key not in ex.variants and (r.gene, r.protein_change) not in ex.gene_changes
    ]
    dev_rows = tcga_rows(dev_table, cfg["oncotree"]["tcga"])
    pc_rows = pcawg_rows(
        data_dir, builder.genes, cfg["pcawg_classes"], {}, cfg["oncotree"]["pcawg"]
    )
    pcawg_dev = [(g, r) for g, r in pc_rows if r.sample_id in dev_patients]
    pc_rows = [(g, r) for g, r in pc_rows if r.sample_id not in ex.patients]
    keys = {r.key for r in rows} | {r.key for r in dev_rows}
    progress(f"ClinVar scan for {len(keys):,} keys")
    builder.load_clinvar(keys)
    progress("openFDA labels")
    builder.load_labels({r.gene for r in rows} | {r.gene for r in dev_rows})
    progress("stratum flags")
    stratum: dict[str, str] = {}
    for r in rows + dev_rows:
        s = stratum_of(r, flags_for(builder, r), roles, cfg)
        if s:
            stratum[r.item_id] = s
    by_stratum: dict[str, list[VariantRow]] = defaultdict(list)
    for r in rows:
        if r.item_id in stratum:
            by_stratum[stratum[r.item_id]].append(r)
    available = {s: len({r.sample_id for r in by_stratum[s]}) for s in STRATA_ORDER}
    available["pcawg_noncoding_splice"] = len({r.sample_id for _, r in pc_rows})

    picker = Picker(rng, int(cfg["max_per_gene_per_stratum"]))
    items: list[Item] = []
    need = cfg["pilot_requirements"]

    # Pilot requirements first: resistance cases, FDA pairs, mainly-germline variants.
    rules, groups, pairs = resistance_rows(), disease_groups(), gold_pairs()
    res_options = [(r, resistance_matches(r, rules, groups)) for r in rows if r.item_id in stratum]
    res_options = [(r, m) for r, m in res_options if m]
    res_options.sort(
        key=lambda x: ((x[0].gene, x[0].protein_change) not in HAND_CHECKED, x[0].item_id)
    )
    hand = [x for x in res_options if (x[0].gene, x[0].protein_change) in HAND_CHECKED]
    rest = [x for x in res_options if (x[0].gene, x[0].protein_change) not in HAND_CHECKED]
    rng.shuffle(hand)
    rng.shuffle(rest)
    chosen_changes: set[tuple[str, str]] = set()
    for r, matches in hand + rest:
        if (
            sum("resistance case" in i.pilot_reasons[0] for i in items if i.pilot_reasons)
            >= need["resistance_cases"]
        ):
            break
        if (r.gene, r.protein_change) in chosen_changes or not picker.ok(r, stratum[r.item_id]):
            continue
        picker.take(r, stratum[r.item_id])
        chosen_changes.add((r.gene, r.protein_change))
        drugs = sorted({m["drug"] for m in matches})
        items.append(
            Item(
                r,
                stratum[r.item_id],
                "pilot",
                [
                    f"resistance case: {r.gene} {r.protein_change} {r.cancer_type}"
                    f" ({', '.join(drugs[:4])})"
                ],
            )
        )
    fda_options = [(r, gold_matches(r, pairs)) for r in rows if r.item_id in stratum]
    fda_options = [(r, m) for r, m in fda_options if m]
    rng.shuffle(fda_options)
    fda_genes: set[str] = set()
    n_fda = 0
    for r, matches in sorted(fda_options, key=lambda x: x[0].gene in {i.row.gene for i in items}):
        if n_fda >= need["fda_pairs"]:
            break
        if r.gene in fda_genes or not picker.ok(r, stratum[r.item_id]):
            continue
        picker.take(r, stratum[r.item_id])
        fda_genes.add(r.gene)
        n_fda += 1
        items.append(Item(r, stratum[r.item_id], "pilot", [f"FDA pair: {matches[0]['name']}"]))
    for r in picker.fill(by_stratum["mainly_germline"], "mainly_germline", need["mainly_germline"]):
        items.append(
            Item(r, "mainly_germline", "pilot", ["mainly germline (cancer-condition rule)"])
        )

    # Fill every stratum to its target.
    for s in STRATA_ORDER:
        have = sum(1 for i in items if i.stratum == s)
        for r in picker.fill(by_stratum[s], s, max(0, int(cfg["strata"][s]) - have)):
            items.append(Item(r, s))
    split = cfg["pcawg_split"]
    for group, n in split.items():
        cands = [r for g, r in pc_rows if g == group]
        for r in picker.fill(cands, "pcawg_noncoding_splice", int(n)):
            items.append(Item(r, "pcawg_noncoding_splice"))

    # The rest of the pilot slice: round-robin over strata in seeded random order.
    pool = [i for i in items if i.slice != "pilot"]
    rng.shuffle(pool)
    order = list(STRATA_ORDER) + ["pcawg_noncoding_splice"]
    while sum(i.slice == "pilot" for i in items) < int(cfg["pilot_size"]) and pool:
        for s in order:
            if sum(i.slice == "pilot" for i in items) >= int(cfg["pilot_size"]):
                break
            pick = next((i for i in pool if i.stratum == s), None)
            if pick is not None:
                pick.slice = "pilot"
                pool.remove(pick)

    # Dev slice: preliminary development cases only (never the test slice's tumors).
    dev_picker = Picker(random.Random(cfg["seed"] + 1), 2)
    dev_by_stratum: dict[str, list[VariantRow]] = defaultdict(list)
    for r in dev_rows:
        if r.item_id in stratum:
            dev_by_stratum[stratum[r.item_id]].append(r)
    dev: list[Item] = []
    per = max(1, int(cfg["dev_size"]) // (len(STRATA_ORDER) + 1))
    for s in STRATA_ORDER:
        dev += [Item(r, s, "dev") for r in dev_picker.fill(dev_by_stratum[s], s, per)]
    dev += [
        Item(r, "pcawg_noncoding_splice", "dev")
        for r in dev_picker.fill([r for _, r in pcawg_dev], "pcawg_noncoding_splice", per)
    ]
    leftovers = [r for s in STRATA_ORDER for r in dev_by_stratum[s]]
    for r in dev_picker.fill(leftovers, "fill", int(cfg["dev_size"]) - len(dev)):
        dev.append(Item(r, stratum[r.item_id], "dev"))

    pilot = [i for i in items if i.slice == "pilot"]
    check = {
        "resistance_cases": [
            i.pilot_reasons[0]
            for i in pilot
            if i.pilot_reasons and i.pilot_reasons[0].startswith("resistance")
        ],
        "fda_pairs": [
            i.pilot_reasons[0]
            for i in pilot
            if i.pilot_reasons and i.pilot_reasons[0].startswith("FDA")
        ],
        "mainly_germline": [
            f"{i.row.gene} {i.row.protein_change or i.row.hgvsc} {i.row.cancer_type}"
            f" ({i.row.sample_id})"
            for i in pilot
            if i.stratum == "mainly_germline"
        ],
    }
    check["met"] = (
        len(check["resistance_cases"]) >= need["resistance_cases"]
        and len(check["fda_pairs"]) >= need["fda_pairs"]
        and len(check["mainly_germline"]) >= need["mainly_germline"]
    )
    return Selection(items, dev, ex, available, check)


def disjoint(selection: Selection) -> dict[str, bool]:
    """Dev slice tumors never in the report set, and report-set tumors never dev tumors."""
    dev_tumors = {patient_of(i.row.sample_id) for i in selection.dev}
    report_tumors = {patient_of(i.row.sample_id) for i in selection.items}
    dev_patients = {p for p, r in selection.exclusions.patients.items() if r == DEV_REASON}
    return {
        "dev_vs_report_set": not (dev_tumors & report_tumors),
        "report_set_vs_dev_tumors": not (report_tumors & dev_patients),
        "dev_from_dev_tumors": dev_tumors <= dev_patients,
        "one_variant_per_tumor": len(report_tumors) == len(selection.items),
    }


def strata_counts(items: Iterable[Item]) -> dict[str, dict[str, int]]:
    out: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    for i in items:
        out[i.stratum][i.slice] += 1
    return {s: dict(v) for s, v in out.items()}


__all__ = ["Selection", "select", "clinvar_terms"]
