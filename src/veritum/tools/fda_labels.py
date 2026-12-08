"""FDA drug label lookups (openFDA bulk export). Evidence type: known.

`fda_label_lookup(gene, protein_change, cancer_type)` finds oncology labels whose Indications
and Usage (including its Limitations of Use) name the gene with a variant pattern that covers
the variant, by deterministic parsing only (`fda_parse`). Each match carries the label record
(set ID, version, effective date), the indication sentence and the biomarker as written, the
match level, the direction (`sensitivity`, or `not_indicated` for a wild-type requirement or a
limitation) and the therapies (normalized names, `drugs`).

The label index is built once from the downloaded export (data/raw/openfda/, terms in
docs/data-sources.md) into data/processed/openfda/ and recorded as a derived file. One label
per drug is kept (the drug's NDA/BLA label first, then the newest effective date), so generic
copies of the same label do not repeat a line; the number of labels for the drug is kept.
openFDA serves current labels only: the download date is the release date in
tools/releases.yaml, so calls in evaluation mode are flagged `released_after_cutoff`.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import re
import zipfile
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from functools import cache, lru_cache
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

from veritum import derived, paths
from veritum.collector import disease_map
from veritum.ingest.sources import OPENFDA_LABEL_DIR, OPENFDA_LABEL_PARTS
from veritum.ingest.sources import OPENFDA_LABEL_EXPORT as OPENFDA_LABEL_EXPORT
from veritum.tools import drugs, fda_parse, gencode
from veritum.tools.base import ToolContext, ToolResult, run_tool
from veritum.tools.variants import normalise_protein_change

TOOL = "fda_label_lookup"
INDEX_TOOL = "fda_label_index"
CODE_VERSION = "1"  # bump when the index or the matching changes
SOURCE = "openfda"
CONFIG = paths.REPO_ROOT / "configs" / "fda_labels.yaml"
CONFIG_FILES = ("fda_labels.yaml", "drug_names.yaml", "disease_map.yaml")
PARTS = tuple(
    f"{OPENFDA_LABEL_DIR}/drug-label-{k:04d}-of-{OPENFDA_LABEL_PARTS:04d}.json.zip"
    for k in range(1, OPENFDA_LABEL_PARTS + 1)
)
SOURCE_NAME = "FDA label (openFDA)"
# A sentence states an indication or a limitation only if it has one of these words; a bare
# heading ("1.2 BRAF V600E Mutation-Positive Metastatic Colorectal Cancer (mCRC)") has none.
INDICATION_WORDS = re.compile(r"\b(?:indicated|treatment|patients|therapy|adults)\b", re.I)


@cache
def label_config() -> dict[str, Any]:
    data = yaml.safe_load(CONFIG.read_text(encoding="utf-8")) or {}
    if not isinstance(data, dict):
        raise ValueError(f"{CONFIG} must hold a mapping")
    return data


def config_hash() -> str:
    """sha256 (12 hex) of the configs that change the index or the matches."""
    digest = hashlib.sha256()
    for name in CONFIG_FILES:
        digest.update((paths.REPO_ROOT / "configs" / name).read_bytes())
    return digest.hexdigest()[:12]


def parse_config(genes: frozenset[str]) -> fda_parse.ParseConfig:
    cfg = label_config()
    return fda_parse.ParseConfig(
        genes=genes,
        aliases={str(k): tuple(v) for k, v in (cfg.get("gene_aliases") or {}).items()},
        skip_phrases=tuple(str(p).lower() for p in cfg.get("skip_phrases") or ()),
        not_indicated_phrases=tuple(str(p).lower() for p in cfg.get("not_indicated_phrases") or ()),
        exclusions={
            str(word).lower(): {str(g): tuple(str(c) for c in cs) for g, cs in genes.items()}
            for word, genes in (cfg.get("qualifier_exclusions") or {}).items()
        },
    )


def data_shas(ctx: ToolContext) -> str:
    digest = hashlib.sha256()
    for part in PARTS:
        digest.update(ctx.data_sha(SOURCE, part).encode())
    return digest.hexdigest()[:12]


def tool_version(ctx: ToolContext) -> str:
    export = f"openfda:{OPENFDA_LABEL_EXPORT}"
    return f"{TOOL}/{CODE_VERSION}+{export}+sha256:{data_shas(ctx)}+cfg:{config_hash()}"


def index_path(ctx: ToolContext) -> Path:
    name = f"drug_label_index.{OPENFDA_LABEL_EXPORT}.{data_shas(ctx)}.cfg{config_hash()}.json"
    return ctx.processed(f"openfda/{name}")


# --------------------------------------------------------------------------- index build


def iter_records(ctx: ToolContext) -> Iterator[dict[str, Any]]:
    """Every label record of the pinned export, part by part."""
    for part in PARTS:
        with zipfile.ZipFile(ctx.raw(SOURCE, part)) as zf:
            for name in sorted(zf.namelist()):
                yield from json.loads(zf.read(name))["results"]


def _first(record: Mapping[str, Any], key: str) -> str | None:
    values = (record.get("openfda") or {}).get(key) or []
    return str(values[0]) if values else None


def _indications(record: Mapping[str, Any]) -> str:
    return " ".join(str(t) for t in record.get("indications_and_usage") or [])


def is_oncology(text: str, terms: frozenset[str]) -> bool:
    words = set("".join(c if c.isalnum() else " " for c in text.lower()).split())
    return bool(words & terms)


def label_name(record: Mapping[str, Any], brands: Mapping[str, str]) -> str | None:
    """The record's generic name: openFDA's harmonized one, else its brand (first words of the
    SPL product elements) looked up among the other records' brand names and the aliases."""
    generic = _first(record, "generic_name")
    if generic:
        return generic
    elements = (record.get("spl_product_data_elements") or [""])[0].split()
    for k in (3, 2, 1):
        key = " ".join(elements[:k]).lower()
        if key in brands:
            return brands[key]
        if key in drugs.name_rules().aliases:
            return drugs.name_rules().aliases[key]
    return None


def _rank(record: Mapping[str, Any]) -> tuple[int, str, str]:
    """Sort key of the labels of one drug: NDA/BLA first, newest effective date, set ID."""
    app = (_first(record, "application_number") or "").upper()
    innovator = 0 if app.startswith(("NDA", "BLA")) else 1
    return (innovator, _neg_date(str(record.get("effective_time") or "")), str(record["set_id"]))


def _neg_date(value: str) -> str:
    return "".join(str(9 - int(c)) if c.isdigit() else c for c in value)


def build_index(ctx: ToolContext) -> dict[str, Any]:
    """Parse the export into the label index (one label per drug with biomarker sentences)."""
    from veritum.collector.conditions import cancer_genes

    cfg = label_config()
    terms = frozenset(str(t).lower() for t in cfg.get("oncology_terms") or ())
    pcfg = parse_config(cancer_genes(ctx.data_dir))
    token = pcfg.token_pattern()
    candidates: list[dict[str, Any]] = []
    brands: dict[str, str] = {}
    total = 0
    for record in iter_records(ctx):
        total += 1
        generic, brand = _first(record, "generic_name"), _first(record, "brand_name")
        if generic and brand:
            brands.setdefault(brand.lower(), generic)
        text = _indications(record)
        if text and is_oncology(text, terms) and token.search(text):
            candidates.append(record)
    groups: dict[tuple[str, ...], list[tuple[dict[str, Any], list[dict[str, Any]]]]] = {}
    unnamed = 0
    for record in candidates:
        name = label_name(record, brands)
        if name is None:
            unnamed += 1
            continue
        product = tuple(drugs.product_drugs(name))
        sentences = []
        for sentence in fda_parse.split_sentences(_indications(record)):
            if not INDICATION_WORDS.search(sentence):  # a bare section heading
                continue
            mentions, limitation = fda_parse.parse_sentence(sentence, pcfg)
            if mentions:
                sentences.append(
                    {
                        "text": sentence,
                        "limitation": limitation,
                        "mentions": [m.to_dict() for m in mentions],
                    }
                )
        if sentences and product:
            groups.setdefault(product, []).append((record, sentences))
    labels = []
    for product, items in sorted(groups.items()):
        items.sort(key=lambda it: _rank(it[0]))
        record, sentences = items[0]
        labels.append(
            {
                "drugs": list(product),
                "generic_name": label_name(record, brands),
                "brand_name": _first(record, "brand_name"),
                "application_number": _first(record, "application_number"),
                "id": record.get("id"),
                "set_id": record["set_id"],
                "version": str(record.get("version")),
                "effective_time": str(record.get("effective_time")),
                "labels_for_drug": len(items),
                "other_set_ids": sorted(str(it[0]["set_id"]) for it in items[1:]),
                "sentences": sentences,
            }
        )
    vocabulary = sorted(
        {d for lab in labels for d in lab["drugs"]}
        | {drugs.normalize(p) for p in cfg.get("partner_drugs") or ()}
    )
    return {
        "export": OPENFDA_LABEL_EXPORT,
        "records": total,
        "oncology_candidates": len(candidates),
        "unnamed_candidates": unnamed,
        "labels": labels,
        "vocabulary": vocabulary,
    }


def ensure_index(ctx: ToolContext) -> Path:
    """The label index file, built (and recorded as a derived file) when missing."""
    path = index_path(ctx)
    if path.is_file():
        return path
    with derived.recording() as written:
        index = build_index(ctx)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(index, sort_keys=True), encoding="utf-8")
        tmp.replace(path)
        written.append(str(path.resolve()))
    derived.record(ctx.data_dir, INDEX_TOOL, tool_version(ctx), written)
    return path


@lru_cache(maxsize=4)
def _read_index(path: Path) -> dict[str, Any]:
    data: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    return data


def load_index(ctx: ToolContext) -> dict[str, Any]:
    return _read_index(ensure_index(ctx))


# --------------------------------------------------------------------------- exons


@lru_cache(maxsize=4)
def _exon_tables(cds_path: Path, exons_path: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    cds = pd.read_parquet(cds_path)
    exons = pd.read_parquet(exons_path, columns=["transcript_id", "start", "end", "strand"])
    exons = exons[exons["transcript_id"].isin(set(cds["transcript_id"]))]
    return cds, exons


def exon_of_codon(ctx: ToolContext, gene: str, codon: int) -> int | None:
    """Exon number (from the 5' end of the gene's GENCODE canonical transcript) holding the
    first base of a codon; None when the gene or codon is not in the canonical CDS."""
    gencode.cds_table(ctx)  # builds cds.parquet when missing
    folder = gencode.tables_dir(ctx)
    cds, exons = _exon_tables(folder / "cds.parquet", folder / "exons.parquet")
    seg = cds[cds["gene_name"] == gene]
    if seg.empty or codon < 1:
        return None
    strand = str(seg["strand"].iloc[0])
    seg = seg.sort_values("start", ascending=strand == "+")
    offset = (codon - 1) * 3
    genomic: int | None = None
    for start, end in zip(seg["start"], seg["end"], strict=True):
        length = int(end) - int(start) + 1
        if offset < length:
            genomic = int(start) + offset if strand == "+" else int(end) - offset
            break
        offset -= length
    if genomic is None:
        return None
    tx = exons[exons["transcript_id"] == seg["transcript_id"].iloc[0]]
    tx = tx.sort_values("start", ascending=strand == "+").reset_index(drop=True)
    for number, (start, end) in enumerate(zip(tx["start"], tx["end"], strict=True), 1):
        if int(start) <= genomic <= int(end):
            return number
    return None


# --------------------------------------------------------------------------- lookup


@dataclass(frozen=True)
class Match:
    label: Mapping[str, Any]
    sentence: Mapping[str, Any]
    mention: Mapping[str, Any]
    level: fda_parse.MatchLevel
    direction: str


def direction_of(mention: Mapping[str, Any], limitation: bool) -> str | None:
    """sensitivity for a variant pattern in an indication; not_indicated for a wild-type or
    absence requirement, or for a variant pattern in a limitation; None for a wild-type named
    in a limitation ("not indicated for wild-type BRAF melanoma" says nothing against a
    mutation)."""
    negative = mention["kind"] in ("wildtype", "absence")
    if limitation:
        return None if negative else "not_indicated"
    return "not_indicated" if negative else "sensitivity"


def find_matches(
    index: Mapping[str, Any], gene: str, protein_change: str, exon: int | None
) -> list[Match]:
    out: list[Match] = []
    for label in index["labels"]:
        for sentence in label["sentences"]:
            for mention in sentence["mentions"]:
                if mention["gene"] != gene:
                    continue
                level = fda_parse.match_mention(mention, protein_change, exon)
                direction = direction_of(mention, bool(sentence["limitation"]))
                if level is not None and direction is not None:
                    out.append(Match(label, sentence, mention, level, direction))
    return out


def sentence_therapies(
    sentence: str, product: list[str], vocabulary: list[str], mention: Mapping[str, Any]
) -> list[str]:
    """The regimens a sensitivity sentence states for the product, as therapies entries."""
    found = fda_parse.regimens(sentence, product, vocabulary, int(mention.get("start", 0)))
    return sorted({drugs.combination(r) for r in found})


def _therapies(m: Match, vocabulary: list[str]) -> list[str]:
    """Sensitivity: the regimens the sentence states (product plus "in combination with"
    partners, alternatives as separate entries). not_indicated: the product, whose use the
    label restricts in any regimen."""
    product = list(m.label["drugs"])
    if m.direction != "sensitivity":
        return [drugs.combination(product)]
    return sentence_therapies(m.sentence["text"], product, vocabulary, m.mention)


def _effective(value: str) -> str:
    return f"{value[:4]}-{value[4:6]}-{value[6:8]}" if len(value) == 8 else value


def lookup(
    ctx: ToolContext, gene: str | None, protein_change: str | None, cancer_type: str
) -> dict[str, Any]:
    """Outputs of `fda_label_lookup` for one variant (the computation behind the tool)."""
    base: dict[str, Any] = {
        "query": {"gene": gene, "protein_change": protein_change, "cancer_type": cancer_type},
        "export": {"date": OPENFDA_LABEL_EXPORT, "source": "openFDA drug label bulk export"},
        "evidence": [],
    }
    if not gene or not protein_change:
        return {
            **base,
            "status": "not_covered",
            "reason": "FDA label biomarkers are read for a gene with a protein change; none given",
        }
    shape = fda_parse.variant_shape(protein_change)
    if not shape.protein_altering:
        return {
            **base,
            "status": "not_covered",
            "reason": f"protein change {protein_change} is not protein-altering",
        }
    index = load_index(ctx)
    exon = exon_of_codon(ctx, gene, shape.pos) if shape.pos else None
    base["variant"] = {"shape": shape.kind, "codon": shape.pos, "exon": exon}
    base["index"] = {
        "records": index["records"],
        "oncology_candidates": index["oncology_candidates"],
        "labels": len(index["labels"]),
    }
    matches = find_matches(index, gene, protein_change, exon)
    if not matches:
        return {
            **base,
            "status": "not_found",
            "reason": "no oncology label indication names this gene with a pattern covering "
            "the variant",
        }
    rows: dict[tuple[Any, ...], dict[str, Any]] = {}
    for m in matches:
        therapies = _therapies(m, index["vocabulary"])
        groups, pan = disease_map.label_groups(m.sentence["text"])
        row = {
            "set_id": m.label["set_id"],
            "version": m.label["version"],
            "label_id": m.label["id"],
            "effective_date": _effective(m.label["effective_time"]),
            "generic_name": m.label["generic_name"],
            "brand_name": m.label["brand_name"],
            "application_number": m.label["application_number"],
            "labels_for_drug": m.label["labels_for_drug"],
            "sentence": m.sentence["text"],
            "limitation": m.sentence["limitation"],
            "biomarker": m.mention["text"],
            "mention_kind": m.mention["kind"],
            "match_level": m.level,
            "direction": m.direction,
            "therapies": therapies,
            "disease_groups": groups,
            "pan_cancer": pan,
            "cancer_type_match": disease_map.match_label_text(m.sentence["text"], cancer_type),
        }
        key = (row["set_id"], row["direction"], tuple(therapies), tuple(groups), pan)
        old = rows.get(key)
        if old is None or _better(row, old):
            rows[key] = row
    ordered = sorted(
        rows.values(),
        key=lambda r: (r["generic_name"] or "", r["set_id"], r["direction"], r["sentence"]),
    )
    return {**base, "status": "found", "matches": ordered}


def _better(new: Mapping[str, Any], old: Mapping[str, Any]) -> bool:
    order = fda_parse.LEVEL_ORDER
    a, b = order.index(new["match_level"]), order.index(old["match_level"])
    if a != b:
        return a < b
    if len(new["sentence"]) != len(old["sentence"]):
        return len(new["sentence"]) > len(old["sentence"])
    return str(new["sentence"]) < str(old["sentence"])


def fda_label_lookup(
    ctx: ToolContext, gene: str | None, protein_change: str | None, cancer_type: str
) -> ToolResult:
    """FDA label indications covering a variant (logged, cached by input hash)."""
    change = normalise_protein_change(protein_change) if protein_change else None
    inputs = {"gene": gene, "protein_change": change, "cancer_type": cancer_type.upper()}
    return run_tool(
        ctx,
        TOOL,
        tool_version(ctx),
        inputs,
        lambda: lookup(ctx, gene, change, cancer_type.upper()),
    )


def release_date() -> dt.date:
    """The download date of the export (tools/releases.yaml `openfda_labels`)."""
    from veritum.tools.timefreeze import releases

    date = releases().sources["openfda_labels"].date
    assert date is not None
    return date
