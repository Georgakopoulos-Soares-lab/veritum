"""The correctness sets as arm inputs: the Horak et al. 2022 set and the time-held-out set.

Both are run as their own sets in the main test runs (docs/analysis-plan.md, secondary measure
"correctness"): arms 1, 2 and 4 once (arms 3 and 5 would use arm 4's evidence, so they are not run),
then the SOP points rule on each arm's evidence (`scoring/sop.py`, unchanged). Loading reads only
the frozen files and local data tables; it calls no tool and no LLM.

**Horak set** (`horak.jsonl`, 70 missense variants): GRCh38 coordinates and the liftover status
from the file (built with the evaluation set); a row whose status is not `ok` has no GRCh38 key and
is not run (listed with its status). Cancer type `NOT_SPECIFIED`: the Horak SOP classes oncogenicity
independent of tumor type, and the rows carry none. (The report schema takes a code,
`^[A-Z][A-Z0-9_]*$`, so "not specified" is written as `NOT_SPECIFIED`; no tool knows the code, so
cancer-type matches are `not_applicable` or `other`.) No sample, no HGVSc (the collector computes
the cDNA change on the canonical CDS, as for any variant without a MAF HGVSc).

**Time-held-out set** (`heldout.jsonl`, 481 ClinVar and 4 CIViC items): turned into the distinct
variants to run, each keeping the items it came from (`ItemLink`) for scoring:
- ClinVar items carry a GRCh38 MAF-style key. Gene, protein change and HGVSc come from the TCGA
  open-tier MAF rows with that key (the source the report set used; the most common annotation
  when rows differ); a key seen only in PCAWG (no protein change there) keeps the item's gene and
  no protein change.
- CIViC items carry no coordinates: each variant of the item's molecular profile gets its GRCh37
  alleles from CIViC's own variant record (the item's release), lifted with the UCSC chain
  (rule 5) and checked against the GRCh38 reference base; the lifted key is looked up in the
  pinned ClinVar table (recorded, not required). The protein change is CIViC's variant name.
- Cancer type: the record's conditions (ClinVar CLNDN; CIViC disease) mapped with the
  collector's cancer-type keyword map (`configs/cancer_type_names.yaml`) by
  `condition_cancer_type`; otherwise `NOT_SPECIFIED`.
- One variant per (GRCh38 key, cancer type). `scope="scorable"` keeps only the variants linked
  to a ClinVar item with an oncogenicity class (`new_onc`), the items the scorer can grade
  (`scoring/references.heldout_clinvar`).
"""

from __future__ import annotations

import json
import re
from collections import Counter
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from veritum.arms.inputs import ArmVariant, SliceRefusedError, benchmark_dir

NOT_SPECIFIED = "NOT_SPECIFIED"
SETS = ("horak", "heldout")
HELDOUT_SCOPES = ("all", "scorable")


@dataclass(frozen=True)
class ItemLink:
    """One source item of a correctness-set variant."""

    item_id: str  # e.g. ClinVar:376493, CIViC:EID13281, HORAK:FLT3:D835Y
    source: str  # ClinVar, CIViC, horak2022
    truth: str | None = None  # the class the scorer grades against, when there is one


@dataclass
class LoadedSet:
    """The variants of a correctness set, their items, and what could not be run."""

    name: str
    variants: list[ArmVariant]
    items: dict[str, list[ItemLink]]  # variant item_id -> its source items
    skipped: list[dict[str, str]] = field(default_factory=list)  # item_id, reason
    counts: dict[str, Any] = field(default_factory=dict)

    def input_rows(self) -> list[dict[str, Any]]:
        """One JSON row per variant: the arm input and its items (written next to the runs)."""
        return [
            {
                "set": self.name,
                "item_id": v.item_id,
                "name": v.name,
                "chrom": v.chrom,
                "pos": v.pos,
                "ref": v.ref,
                "alt": v.alt,
                "cancer_type": v.cancer_type,
                "gene": v.gene,
                "protein_change": v.protein_change,
                "hgvsc": v.hgvsc,
                "items": [
                    {"item_id": i.item_id, "source": i.source, "truth": i.truth}
                    for i in self.items.get(v.item_id, [])
                ],
            }
            for v in self.variants
        ]


def _jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def file_name(prefix: str, chrom: str, pos: int, ref: str, alt: str, *extra: str) -> str:
    """A file-safe variant name in the style of the batch TSV ids (`PREFIX_chr1_123_A_G`)."""
    raw = "_".join([prefix, chrom, str(pos), ref, alt, *extra])
    return re.sub(r"[^A-Za-z0-9_-]", "-", raw)


def _keep(variants: list[ArmVariant], ids: Iterable[str]) -> list[ArmVariant]:
    wanted = [i for i in ids if i]
    if not wanted:
        return variants
    by = {v.name: v for v in variants} | {v.item_id: v for v in variants}
    missing = [i for i in wanted if i not in by]
    if missing:
        raise SliceRefusedError(f"not in the set: {', '.join(missing)}")
    return [by[i] for i in wanted]


# --------------------------------------------------------------------------- Horak


def load_horak(folder: Path | None = None, ids: Iterable[str] = ()) -> LoadedSet:
    """The Horak set: one variant per table-3 row with a GRCh38 key (liftover `ok`)."""
    rows = _jsonl((folder or benchmark_dir()) / "horak.jsonl")
    variants: list[ArmVariant] = []
    items: dict[str, list[ItemLink]] = {}
    skipped: list[dict[str, str]] = []
    seen: dict[str, str] = {}
    for r in rows:
        if r.get("liftover_status") != "ok" or not r.get("chrom") or not r.get("start"):
            skipped.append(
                {"item_id": r["item_id"], "reason": f"liftover {r.get('liftover_status')}"}
            )
            continue
        key = f"{r['chrom']}:{r['start']}:{r['ref']}:{r['alt']}"
        if key in seen:
            skipped.append({"item_id": r["item_id"], "reason": f"same GRCh38 key as {seen[key]}"})
            continue
        seen[key] = r["item_id"]
        v = ArmVariant(
            item_id=r["item_id"],
            name=file_name("HORAK", r["chrom"], int(r["start"]), r["ref"], r["alt"]),
            slice="horak",
            chrom=r["chrom"],
            pos=int(r["start"]),
            ref=r["ref"],
            alt=r["alt"],
            cancer_type=NOT_SPECIFIED,
            gene=r.get("gene") or None,
            protein_change=r.get("protein_change") or None,
            sample_id=None,
            hgvsc=None,
        )
        variants.append(v)
        items[v.item_id] = [
            ItemLink(r["item_id"], "horak2022", str(r.get("oncogenicity") or "") or None)
        ]
    counts = {
        "rows": len(rows),
        "variants": len(variants),
        "not_run": len(skipped),
        "by_class": dict(Counter(str(r.get("oncogenicity")) for r in rows)),
        "cancer_type": {NOT_SPECIFIED: len(variants)},
    }
    return LoadedSet("horak", _keep(variants, ids), items, skipped, counts)


# --------------------------------------------------------------------------- cancer type


def _norm(name: str) -> str:
    return " ".join(str(name).replace("_", " ").lower().split())


def _has_term(term: str, condition: str) -> bool:
    """`term` starts a word of `condition` ("rectal" is not in "colorectal"; "pancrea" is in
    "pancreatic")."""
    return re.search(r"(?<![a-z0-9])" + re.escape(term), condition) is not None


def condition_cancer_type(
    conditions: Iterable[str], codes: Mapping[str, Iterable[str]] | None = None
) -> tuple[str, str]:
    """(cancer type, reason) of a record's condition names, with the collector's keyword map.

    Only cancer conditions count (`collector.conditions.cancer_condition`). A code is a
    candidate when one of its terms starts a word of a cancer condition; the candidates with the
    most matched terms are kept. Of those, the cancer type is the code whose term list is
    contained in every other candidate's (the one that claims least: "lung cancer" -> NSCLC,
    "carcinoma of colon" -> COAD; identical lists such as SKCM/MEL -> the first listed); else
    the code whose term list contains every other candidate's (the umbrella: "colorectal
    cancer" -> COADREAD). No candidate, or neither code -> `NOT_SPECIFIED` with the reason."""
    from veritum.collector.conditions import cancer_condition
    from veritum.collector.settings import cancer_type_names

    table = codes if codes is not None else (cancer_type_names().get("codes") or {})
    cancer = [_norm(c) for c in conditions if c and cancer_condition(c)]
    if not cancer:
        return NOT_SPECIFIED, "no cancer condition"
    terms = {code: [_norm(t) for t in ts] for code, ts in table.items()}
    hits = {
        code: {t for t in ts if any(_has_term(t, c) for c in cancer)} for code, ts in terms.items()
    }
    hits = {code: h for code, h in hits.items() if h}
    if not hits:
        return NOT_SPECIFIED, "no cancer-type term"
    most = max(len(h) for h in hits.values())
    top = [code for code, h in hits.items() if len(h) == most]
    for code in top:
        if all(set(terms[code]) <= set(terms[other]) for other in top):
            return code, "mapped"
    for code in top:
        if all(set(terms[other]) <= set(terms[code]) for other in top):
            return code, "mapped"
    return NOT_SPECIFIED, "ambiguous: " + ", ".join(top)


# --------------------------------------------------------------------------- time-held-out


@dataclass(frozen=True)
class _Annotation:
    gene: str | None
    protein_change: str | None
    hgvsc: str | None
    source: str  # tcga_maf, item, civic


def tcga_annotations(data_dir: Path, keys: set[str]) -> dict[str, _Annotation]:
    """GRCh38 MAF-style key -> gene, protein change and HGVSc from the TCGA open-tier MAF (the
    most common annotation of the rows with that key; a splice placeholder is no change)."""
    import pandas as pd

    from veritum.benchmarks.variants import chrom_name, short_protein

    starts = sorted({int(k.split(":")[1]) for k in keys})
    df = pd.read_parquet(
        data_dir / "processed" / "tcga_mutations.parquet",
        columns=["Hugo_Symbol", "HGVSp_Short", "HGVSc", "chrom_38", "start_38", "ref_38", "alt_38"],
        filters=[("start_38", "in", starts)],
    )
    found: dict[str, Counter[tuple[str, str, str]]] = {}
    for r in df.itertuples(index=False):
        key = f"{chrom_name(r.chrom_38)}:{int(r.start_38)}:{r.ref_38}:{r.alt_38}"
        if key not in keys:
            continue
        protein = short_protein(r.HGVSp_Short)
        hgvsc = str(r.HGVSc) if isinstance(r.HGVSc, str) else ""
        found.setdefault(key, Counter())[(str(r.Hugo_Symbol), protein, hgvsc)] += 1
    out = {}
    for key, c in found.items():
        (gene, protein, hgvsc), _ = sorted(c.items(), key=lambda kv: (-kv[1], kv[0]))[0]
        out[key] = _Annotation(
            gene or None,
            None if not protein or protein.endswith("_splice") else protein,
            hgvsc or None,
            "tcga_maf",
        )
    return out


def civic_keys(data_dir: Path, item: Mapping[str, Any]) -> list[tuple[str, str, str, str]]:
    """(GRCh38 key or "", gene, CIViC variant name, status) for each variant of a CIViC item's
    molecular profile: CIViC's GRCh37 alleles lifted with the UCSC chain, reference base
    checked on GRCh38."""
    from veritum.benchmarks.heldout import item_variants
    from veritum.benchmarks.horak import reference_bases
    from veritum.benchmarks.sources import load_civic
    from veritum.ingest.lift import lift_interval, open_chain

    civic = load_civic(data_dir, str(item["first_release"]))
    eid = str(item["item_id"]).split("EID")[-1]
    ev = civic.evidence[civic.evidence["evidence_id"] == eid]
    if ev.empty:
        return [("", "", "", "item not in its release")]
    variants = item_variants(civic, str(ev["molecular_profile_id"].iloc[0]))
    chain = open_chain(data_dir / "raw" / "ucsc_chain" / "hg19ToHg38.over.chain.gz")
    out: list[tuple[str, str, str, str]] = []
    pending: list[tuple[str, str, str, str, str, int]] = []
    for v in variants.itertuples(index=False):
        gene, name = str(v.feature_name), str(v.variant)
        build = str(getattr(v, "reference_build", "") or "")
        ref = v.reference_bases if isinstance(v.reference_bases, str) else ""
        alt = v.variant_bases if isinstance(v.variant_bases, str) else ""
        start = int(v.start) if isinstance(v.start, str) and v.start.isdigit() else None
        if build != "GRCh37" or start is None or not ref or not alt:
            out.append(("", gene, name, "no GRCh37 alleles in CIViC"))
            continue
        lf = lift_interval(chain, str(v.chromosome), start, start + len(ref) - 1)
        if lf.status != "ok" or lf.chrom is None or lf.start is None or lf.strand != "+":
            out.append(("", gene, name, f"liftover {lf.status}"))
            continue
        pending.append((lf.chrom, ref, alt, gene, name, lf.start))
    bases = reference_bases(
        data_dir / "raw" / "grch38" / "hg38.fa.gz", [(c, p) for c, _r, _a, _g, _n, p in pending]
    )
    for chrom, ref, alt, gene, name, pos in pending:
        if bases.get((chrom, pos)) != ref[0]:
            out.append(("", gene, name, "GRCh38 reference base differs"))
            continue
        out.append((f"{chrom}:{pos}:{ref}:{alt}", gene, name, "ok"))
    return out


def clinvar_pinned_keys(data_dir: Path, keys: set[str]) -> set[str]:
    """Which MAF-style keys have a record in the pinned ClinVar table (20261101)."""
    import pandas as pd

    from veritum.benchmarks.sources import config

    release = config()["snapshots"]["clinvar_pinned"]
    path = next((data_dir / "processed" / "knowledge").glob(f"clinvar_{release}.*.parquet"))
    starts = sorted({int(k.split(":")[1]) for k in keys})
    df = pd.read_parquet(
        path, columns=["chrom", "pos", "ref", "alt"], filters=[("pos", "in", starts)]
    )
    have = {f"{r.chrom}:{int(r.pos)}:{r.ref}:{r.alt}" for r in df.itertuples(index=False)}
    return have & keys


def load_heldout(
    folder: Path | None = None,
    data_dir: Path | None = None,
    *,
    scope: str = "all",
    ids: Iterable[str] = (),
) -> LoadedSet:
    """The time-held-out set as distinct variants (one per GRCh38 key and cancer type)."""
    from veritum import paths
    from veritum.collector.conditions import split_clndn

    if scope not in HELDOUT_SCOPES:
        raise SliceRefusedError(f"scope {scope!r}: one of {', '.join(HELDOUT_SCOPES)}")
    base = folder or benchmark_dir()
    data = data_dir or paths.data_dir()
    rows = _jsonl(base / "heldout.jsonl")
    skipped: list[dict[str, str]] = []
    # (key, gene, protein change from the item, cancer type, reason, link)
    raw: list[tuple[str, str | None, str | None, str, str, ItemLink]] = []
    civic_status: Counter[str] = Counter()
    for r in rows:
        if r["source"] == "ClinVar":
            code, why = condition_cancer_type(split_clndn(r.get("conditions")))
            truth = str(r.get("new_onc") or "") or None
            link = ItemLink(r["item_id"], "ClinVar", truth)
            raw.append((str(r["key"]), r.get("gene") or None, None, code, why, link))
            continue
        code, why = condition_cancer_type([str(r.get("disease") or "")])
        for key, gene, name, status in civic_keys(data, r):
            civic_status[status] += 1
            if not key:
                skipped.append({"item_id": r["item_id"], "reason": f"{gene} {name}: {status}"})
                continue
            raw.append(
                (key, gene or None, name or None, code, why, ItemLink(r["item_id"], "CIViC"))
            )
    keys = {k for k, *_ in raw}
    tcga = tcga_annotations(data, keys)
    in_clinvar = clinvar_pinned_keys(data, keys)
    variants: dict[tuple[str, str], ArmVariant] = {}
    items: dict[str, list[ItemLink]] = {}
    sources: Counter[str] = Counter()
    for key, igene, iprotein, code, _why, link in raw:
        chrom, pos, ref, alt = key.split(":")
        item_id = f"HELDOUT:{key}:{code}"
        if (key, code) not in variants:
            ann = tcga.get(key)
            if ann is None:
                ann = _Annotation(igene, iprotein, None, "civic" if iprotein else "item")
            elif iprotein and ann.protein_change and iprotein != ann.protein_change:
                ann = _Annotation(ann.gene, iprotein, None, "civic")  # CIViC's own name
            sources[ann.source] += 1
            variants[(key, code)] = ArmVariant(
                item_id=item_id,
                name=file_name("HELDOUT", chrom, int(pos), ref, alt, code),
                slice="heldout",
                chrom=chrom,
                pos=int(pos),
                ref=ref,
                alt=alt,
                cancer_type=code,
                gene=ann.gene,
                protein_change=ann.protein_change,
                sample_id=None,
                hgvsc=ann.hgvsc,
            )
        items.setdefault(item_id, []).append(link)
    chosen = list(variants.values())
    if scope == "scorable":
        chosen = [
            v for v in chosen if any(i.source == "ClinVar" and i.truth for i in items[v.item_id])
        ]
    mapping = Counter(why if why != "mapped" else f"mapped {code}" for *_, code, why, _ in raw)
    by_source = Counter(r["source"] for r in rows)
    counts = {
        "items": len(rows),
        "items_by_source": dict(by_source),
        "items_with_truth_class": sum(1 for *_, link in raw if link.truth),
        "distinct_variants": len(variants),
        "variants_in_scope": len(chosen),
        "scope": scope,
        "unmappable_items": len({s["item_id"] for s in skipped}),
        "civic_variant_status": dict(civic_status),
        "annotation": dict(sources),
        "in_pinned_clinvar": sum(
            1 for v in variants.values() if f"{v.chrom}:{v.pos}:{v.ref}:{v.alt}" in in_clinvar
        ),
        "cancer_type_mapping": dict(sorted(mapping.items(), key=lambda kv: (-kv[1], kv[0]))),
        "variant_cancer_types": dict(Counter(v.cancer_type for v in chosen).most_common()),
    }
    return LoadedSet("heldout", _keep(chosen, ids), items, skipped, counts)


def load_set(
    name: str,
    ids: Iterable[str] = (),
    *,
    folder: Path | None = None,
    data_dir: Path | None = None,
    heldout_scope: str = "all",
) -> LoadedSet:
    if name == "horak":
        return load_horak(folder, ids)
    if name == "heldout":
        return load_heldout(folder, data_dir, scope=heldout_scope, ids=ids)
    raise SliceRefusedError(f"set {name!r}: one of {', '.join(SETS)}")
