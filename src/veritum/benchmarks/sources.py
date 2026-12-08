"""Readers of the pinned raw files for the benchmark references (own code; no tool imports).

Each reader parses a raw file in `data/raw` (or the copied MaveDB / literature HTTP caches in
`cache/`) directly, so reference records do not depend on the collector's lookups.
"""

from __future__ import annotations

import csv
import gzip
import io
import json
import re
import zipfile
from collections import defaultdict
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field
from functools import cache
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

from veritum import paths
from veritum.benchmarks.civic_levels import LEVEL_ORDER, NameScope, covered, name_scope
from veritum.benchmarks.variants import Key, chrom_name, vcf_to_maf

CONFIG = paths.REPO_ROOT / "configs" / "benchmark.yaml"
CIVIC_KINDS = ("ClinicalEvidenceSummaries", "MolecularProfileSummaries", "VariantSummaries")


@cache
def config(path: Path = CONFIG) -> dict[str, Any]:
    loaded: dict[str, Any] = yaml.safe_load(path.read_text(encoding="utf-8"))
    return loaded


# --------------------------------------------------------------------------------------- CIViC


def civic_path(data_dir: Path, release: str, kind: str) -> Path:
    folder = data_dir / "raw" / "civic"
    if release == "nightly":
        return folder / f"nightly-{kind}.tsv"
    return folder / release / f"{release}-{kind}.tsv"


@dataclass
class Civic:
    """One CIViC release: accepted evidence items, variants and molecular profiles."""

    release: str
    evidence: pd.DataFrame
    variants: pd.DataFrame
    profiles: pd.DataFrame
    _by_name: dict[tuple[str, str], set[str]] = field(default_factory=dict, repr=False)
    _by_coord: dict[tuple[str, int, str, str], set[str]] = field(default_factory=dict, repr=False)
    _profiles_of: dict[str, set[str]] = field(default_factory=dict, repr=False)
    _scopes: dict[str, list[tuple[str, str, NameScope]]] = field(default_factory=dict, repr=False)
    _names: dict[str, str] = field(default_factory=dict, repr=False)  # variant ID -> gene + name

    def __post_init__(self) -> None:
        for row in self.variants.itertuples(index=False):
            vid = str(row.variant_id)
            gene = str(row.feature_name)
            self._names[vid] = f"{gene} {' '.join(str(row.variant).split())}"
            if str(getattr(row, "feature_type", "Gene")) == "Gene":
                types = getattr(row, "variant_types", "")
                scope = name_scope(str(row.variant), types if isinstance(types, str) else "")
                if scope is not None:
                    self._scopes.setdefault(gene, []).append((vid, str(row.variant), scope))
            names = {str(row.variant)}
            if isinstance(row.variant_aliases, str):
                names |= {a.strip() for a in row.variant_aliases.split(",")}
            for name in names:
                self._by_name.setdefault((gene, name.upper()), set()).add(vid)
            if isinstance(row.start, str) and row.start.isdigit():
                ref = row.reference_bases if isinstance(row.reference_bases, str) else ""
                alt = row.variant_bases if isinstance(row.variant_bases, str) else ""
                if ref or alt:
                    coord = (chrom_name(row.chromosome), int(row.start), ref or "-", alt or "-")
                    self._by_coord.setdefault(coord, set()).add(vid)
        for row in self.profiles.itertuples(index=False):
            if isinstance(row.variant_ids, str):
                for vid in row.variant_ids.split(","):
                    self._profiles_of.setdefault(vid.strip(), set()).add(
                        str(row.molecular_profile_id)
                    )

    def variant_ids(
        self, gene: str, protein_change: str, grch37: tuple[str, int, str, str] | None = None
    ) -> set[str]:
        """CIViC variants for a gene + protein change (name or alias) or GRCh37 alleles."""
        out = (
            set(self._by_name.get((gene, protein_change.upper()), set()))
            if protein_change
            else set()
        )
        if grch37 is not None:
            out |= self._by_coord.get(grch37, set())
        return out

    def broader_ids(
        self, gene: str, protein_change: str, maf_class: str, exon: int | None
    ) -> dict[str, tuple[str, str]]:
        """CIViC variants written for the call's residue, exon or mutation type: variant ID ->
        (name, level) (`civic_levels`)."""
        return {
            vid: (self._names[vid], scope.level)
            for vid, _name, scope in self._scopes.get(gene, [])
            if covered(scope, maf_class, protein_change, exon)
        }

    def leveled_items(
        self, exact_ids: Iterable[str], broader: dict[str, tuple[str, str]]
    ) -> pd.DataFrame:
        """Accepted items of every profile containing a matched variant, each with its
        `match_level` (the best level among the profile's matched variants) and the CIViC
        variant it was matched through (`matched_variant`)."""
        levels = {vid: (self._names.get(vid, ""), "exact") for vid in exact_ids}
        for vid, value in broader.items():
            levels.setdefault(vid, value)
        best: dict[str, tuple[str, str]] = {}  # profile -> (level, variant id)
        for vid, (_, level) in levels.items():
            for mp in self._profiles_of.get(vid, set()):
                old = best.get(mp)
                key = (LEVEL_ORDER.index(level), int(vid))
                if old is None or key < (LEVEL_ORDER.index(old[0]), int(old[1])):
                    best[mp] = (level, vid)
        items = self.evidence[self.evidence["molecular_profile_id"].isin(best)].copy()
        items["match_level"] = [best[mp][0] for mp in items["molecular_profile_id"]]
        items["matched_variant"] = [levels[best[mp][1]][0] for mp in items["molecular_profile_id"]]
        return items

    def items(self, variant_ids: Iterable[str]) -> pd.DataFrame:
        """Accepted evidence items of every molecular profile that contains one of the variants."""
        mps: set[str] = set()
        for vid in variant_ids:
            mps |= self._profiles_of.get(vid, set())
        return self.evidence[self.evidence["molecular_profile_id"].isin(mps)]


@cache
def load_civic(data_dir: Path, release: str) -> Civic:
    def read(kind: str) -> pd.DataFrame:
        return pd.read_csv(civic_path(data_dir, release, kind), sep="\t", dtype=str)

    evidence = read("ClinicalEvidenceSummaries")
    evidence = evidence[evidence["evidence_status"] == "accepted"].reset_index(drop=True)
    return Civic(release, evidence, read("VariantSummaries"), read("MolecularProfileSummaries"))


# ------------------------------------------------------------------------------------- ClinVar


@dataclass(frozen=True)
class ClinVarRecord:
    variation_id: str
    key: Key
    gene: str
    clnsig: str
    clnrevstat: str
    onc: str
    sci: str
    origin: str
    clndn: str
    oncdn: str
    scidn: str

    def classification(self) -> tuple[str, str, str]:
        return (self.clnsig, self.onc, self.sci)


def _info(text: str) -> dict[str, str]:
    out: dict[str, str] = {}
    for part in text.split(";"):
        k, _, v = part.partition("=")
        out[k] = v
    return out


def clinvar_path(data_dir: Path, release: str) -> Path:
    if release == "current":
        return data_dir / "raw" / "clinvar" / "clinvar.vcf.gz"
    return data_dir / "raw" / "clinvar" / "archive" / f"clinvar_{release}.vcf.gz"


def scan_clinvar(path: Path, keys: set[Key] | None = None) -> Iterator[ClinVarRecord]:
    """ClinVar VCF records (MAF-style keys), optionally only those whose key is in `keys`."""
    wanted: set[Key] = keys or set()
    positions = None if keys is None else {(k.chrom, k.start) for k in wanted}
    with gzip.open(path, "rt", encoding="utf-8") as fh:
        for line in fh:
            if line.startswith("#"):
                continue
            chrom, pos, vid, ref, alt, _q, _f, info = line.rstrip("\n").split("\t")[:8]
            if alt in (".", "") or not re.fullmatch(r"[ACGTN]+", alt):
                continue
            key = vcf_to_maf(chrom, int(pos), ref, alt)
            if positions is not None and (
                (key.chrom, key.start) not in positions or key not in wanted
            ):
                continue
            f = _info(info)
            yield ClinVarRecord(
                variation_id=vid,
                key=key,
                gene=f.get("GENEINFO", "").split(":")[0],
                clnsig=f.get("CLNSIG", ""),
                clnrevstat=f.get("CLNREVSTAT", ""),
                onc=f.get("ONC", ""),
                sci=f.get("SCI", ""),
                origin=f.get("ORIGIN", ""),
                clndn=f.get("CLNDN", ""),
                oncdn=f.get("ONCDN", ""),
                scidn=f.get("SCIDN", ""),
            )


# ------------------------------------------------------------------------------ Cancer Hotspots


@dataclass(frozen=True)
class Hotspot:
    record_id: str
    gene: str
    residue: str  # position or range, as in the sheet
    kind: str  # SNV or INDEL
    variants: dict[str, int]  # amino acid (SNV) or protein change (indel) -> sample count


def _counts(text: object) -> dict[str, int]:
    out: dict[str, int] = {}
    for part in str(text or "").split("|"):
        name, _, n = part.rpartition(":")
        if name and n.isdigit():
            out[name] = int(n)
    return out


@cache
def load_hotspots(data_dir: Path) -> tuple[Hotspot, ...]:
    """One entry per (kind, gene, residue); the sheets have one row per residue and variant
    amino acid, merged here."""
    path = data_dir / "raw" / "cancer_hotspots" / "hotspots_v2.xls"
    merged: dict[tuple[str, str, str], dict[str, int]] = {}
    for sheet, kind in (("SNV-hotspots", "SNV"), ("INDEL-hotspots", "INDEL")):
        table = pd.read_excel(path, sheet_name=sheet, dtype=str)
        for row in table.itertuples(index=False):
            key = (kind, str(row.Hugo_Symbol), str(row.Amino_Acid_Position))
            merged.setdefault(key, {}).update(_counts(row.Variant_Amino_Acid))
    return tuple(
        Hotspot(f"hotspots_v2:{kind}:{gene}:{pos}", gene, pos, kind, variants)
        for (kind, gene, pos), variants in merged.items()
    )


@cache
def hotspots_by_gene(data_dir: Path) -> dict[str, tuple[Hotspot, ...]]:
    out: dict[str, list[Hotspot]] = defaultdict(list)
    for h in load_hotspots(data_dir):
        out[h.gene].append(h)
    return {g: tuple(v) for g, v in out.items()}


def hotspot_matches(data_dir: Path, gene: str, protein_change: str, inframe: bool) -> list[Hotspot]:
    """Hotspot entries for a variant: the SNV residue (missense/nonsense at that codon), or an
    indel hotspot whose range covers the first changed residue (in-frame indels)."""
    m = re.match(r"^[A-Z*](\d+)", protein_change or "")
    if not m:
        return []
    pos = int(m.group(1))
    out = []
    for h in hotspots_by_gene(data_dir).get(gene, ()):
        if h.kind == "SNV" and not inframe and h.residue == str(pos):
            out.append(h)
        elif h.kind == "INDEL" and inframe:
            lo, _, hi = h.residue.partition("-")
            if lo.isdigit() and int(lo) <= pos <= int(hi or lo):
                out.append(h)
    return out


# ------------------------------------------------------------------------------------- gnomAD


@cache
def _gnomad_chrom(
    data_dir: Path, chrom: str
) -> tuple[dict[Key, dict[str, str]], list[tuple[int, int]]]:
    folder = data_dir / "raw" / "gnomad" / "extracts"
    table = pd.read_csv(folder / f"gnomad.exomes.v4.1.af.{chrom}.tsv.gz", sep="\t", dtype=str)
    records: dict[Key, dict[str, str]] = {}
    for row in table.itertuples(index=False):
        key = vcf_to_maf(row.chrom, int(row.pos), str(row.ref), str(row.alt))
        records[key] = {
            "AF": str(row.AF),
            "AF_grpmax": str(row.AF_grpmax),
            "filter": str(row.filter),
        }
    regions = pd.read_csv(folder / f"gnomad.exomes.v4.1.af.{chrom}.regions.tsv", sep="\t")
    spans = sorted(zip(regions["start"].astype(int), regions["end"].astype(int), strict=True))
    return records, spans


def gnomad_lookup(data_dir: Path, key: Key) -> tuple[str, dict[str, str] | None]:
    """('found', fields), ('not_found', None) inside the extract's regions, or ('not_covered',
    None) outside them or on a chromosome without an extract."""
    try:
        records, spans = _gnomad_chrom(data_dir, key.chrom)
    except FileNotFoundError:
        return "not_covered", None
    if key in records:
        return "found", records[key]
    covered = any(lo <= key.start <= hi for lo, hi in spans)
    return ("not_found" if covered else "not_covered"), None


# ------------------------------------------------------------------------------------ IntOGen


@cache
def intogen_roles(data_dir: Path) -> dict[str, str]:
    """Gene -> its most frequent ROLE in the IntOGen 2024 compendium (Act, LoF, ambiguous)."""
    path = data_dir / "raw" / "intogen" / "IntOGen-Drivers-20240920.zip"
    with zipfile.ZipFile(path) as zf:
        name = next(n for n in zf.namelist() if n.endswith("Compendium_Cancer_Genes.tsv"))
        with zf.open(name) as fh:
            table = pd.read_csv(fh, sep="\t", dtype=str)
    roles: dict[str, str] = {}
    for gene, group in table.groupby("SYMBOL"):
        counts = group["ROLE"].fillna("ambiguous").value_counts()
        roles[str(gene)] = str(counts.index[0])
    return roles


# ------------------------------------------------------------------------- MaveDB (HTTP cache)


@cache
def mavedb_cache(cache_dir: Path) -> dict[str, str]:
    """URL -> body of every response in the copied MaveDB cache (`cache/mavedb/`)."""
    out: dict[str, str] = {}
    for path in cache_dir.glob("*.json"):
        entry = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(entry, dict) and isinstance(entry.get("body"), str):
            out[str(entry.get("url"))] = entry["body"]
    return out


MAVEDB_API = "https://api.mavedb.org/api/v1"


def mavedb_row_matches(value: str, gene: str, hgvs_pro: str) -> bool:
    """A score table's `hgvs_pro` names the protein change: written bare ("p.Gly12Asp") or with
    the target gene as prefix ("KRAS:p.Gly12Asp", as multi-target score sets write it). Another
    prefix names another target and does not match (v4)."""
    prefix, sep, change = value.strip().rpartition(":")
    return change == hgvs_pro and (not sep or prefix == gene)


def _numeric(text: str) -> bool:
    try:
        value = float(text)
    except ValueError:
        return False
    return value == value  # not NaN


def mavedb_table_scores(body: str, gene: str, hgvs_pro: str) -> bool:
    """True when a score table (CSV) has a numeric score for the protein change (v4: a row
    without a numeric score is not a score; columns found by header name)."""
    rows = list(csv.reader(io.StringIO(body)))
    if not rows or "hgvs_pro" not in rows[0] or "score" not in rows[0]:
        return False
    i_pro, i_score = rows[0].index("hgvs_pro"), rows[0].index("score")
    return any(
        len(r) > max(i_pro, i_score)
        and mavedb_row_matches(r[i_pro], gene, hgvs_pro)
        and _numeric(r[i_score])
        for r in rows[1:]
    )


def mavedb_score_sets(cache_dir: Path, gene: str, hgvs_pro: str | None) -> dict[str, Any]:
    """MaveDB score sets of a gene that score the protein change, read from the cached
    responses only. status: found / not_found / not_available (gene listing or a score table
    not in the local cache; no network here).

    v4: only sets whose target is the gene, a row matches with or without the gene prefix
    (`mavedb_row_matches`) and needs a numeric score; the same rule as `mavedb_lookup`
    (own code)."""
    bodies = mavedb_cache(cache_dir)
    listing = bodies.get(f"{MAVEDB_API}/genes/{gene}?limit=100&offset=0")
    if listing is None:
        return {"status": "not_available", "reason": "gene listing not cached", "sets": []}
    sets = [
        s
        for s in json.loads(listing).get("scoreSets") or []
        if any(gene in (t.get("mappedHgncName"), t.get("name")) for t in s.get("targetGenes") or [])
    ]
    urns = sorted({str(s.get("urn")) for s in sets if s.get("urn")})
    if not urns:
        return {"status": "not_found", "reason": "no score set for the gene", "sets": []}
    if hgvs_pro is None:
        return {"status": "not_found", "reason": "no missense protein change", "sets": []}
    found, missing = [], []
    for urn in urns:
        body = bodies.get(f"{MAVEDB_API}/score-sets/{urn.replace(':', '%3A')}/scores")
        if body is None:
            missing.append(urn)
            continue
        if mavedb_table_scores(body, gene, hgvs_pro):
            found.append(urn)
    if found:
        return {"status": "found", "sets": found, "uncached_sets": missing}
    if missing:
        return {
            "status": "not_available",
            "reason": "score tables not cached",
            "sets": [],
            "uncached_sets": missing,
        }
    return {"status": "not_found", "reason": "change not scored", "sets": []}


# ----------------------------------------------------------------------- literature HTTP cache


@dataclass
class PubMedInfo:
    pmcid: str = ""
    license: str = ""  # the PMC license as CIViC-Fact records it (CC BY, ...); '' unknown
    year: str = ""
    date: str = ""  # YYYY-MM-DD when PubMed gives a full date
    seen: bool = False  # the PMID's PubMed record is in the cache


_MONTHS = {
    m: i
    for i, m in enumerate(
        ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"],
        start=1,
    )
}


def _pub_date(article: str) -> tuple[str, str]:
    m = re.search(
        r'<PubMedPubDate PubStatus="pubmed">\s*<Year>(\d{4})</Year>\s*'
        r"<Month>(\d+)</Month>\s*<Day>(\d+)</Day>",
        article,
    )
    if m:
        return m.group(1), f"{m.group(1)}-{int(m.group(2)):02d}-{int(m.group(3)):02d}"
    m = re.search(
        r"<PubDate>\s*<Year>(\d{4})</Year>(?:\s*<Month>(\w+)</Month>)?(?:\s*<Day>(\d+)</Day>)?",
        article,
    )
    if m:
        year, month, day = m.group(1), m.group(2), m.group(3)
        if month and day:
            mm = _MONTHS.get(month[:3]) or (int(month) if month.isdigit() else None)
            if mm:
                return year, f"{year}-{mm:02d}-{int(day):02d}"
        return year, ""
    m = re.search(r"<MedlineDate>(\d{4})", article)
    return (m.group(1), "") if m else ("", "")


@cache
def literature_index(cache_dir: Path) -> dict[str, PubMedInfo]:
    """PMID -> PMC ID and publication date, from cached PubMed records (NCBI efetch XML) and
    LitVar2 publication lists (PMIDs with PMC IDs), in `cache/literature/`."""
    out: dict[str, PubMedInfo] = defaultdict(PubMedInfo)
    for path in (cache_dir / "ncbi").glob("*.json"):
        body = str(json.loads(path.read_text(encoding="utf-8")).get("body") or "")
        for article in re.findall(r"<PubmedArticle>.*?</PubmedArticle>", body, re.S):
            pm = re.search(r'<PMID Version="\d+">(\d+)</PMID>', article)
            if not pm:
                continue
            info = out[pm.group(1)]
            info.seen = True
            pmc = re.search(r'<ArticleId IdType="pmc">(PMC\d+)</ArticleId>', article)
            if pmc:
                info.pmcid = pmc.group(1)
            info.year, info.date = _pub_date(article)
    for path in (cache_dir / "litvar").glob("*.json"):
        try:
            body = json.loads(json.loads(path.read_text(encoding="utf-8")).get("body") or "{}")
        except (json.JSONDecodeError, TypeError):
            continue
        if not isinstance(body, dict):
            continue
        pmids, pmcids = body.get("pmids") or [], body.get("pmcids") or []
        if len(pmids) == len(pmcids):  # LitVar2 pairs them only when the lists line up
            for pmid, pmcid in zip(pmids, pmcids, strict=True):
                if pmcid:
                    out[str(pmid)].pmcid = out[str(pmid)].pmcid or str(pmcid)
    return dict(out)


def add_civicfact_documents(index: dict[str, PubMedInfo], path: Path) -> dict[str, PubMedInfo]:
    """Add the PMC ID and license that CIViC-Fact records for each of its source documents
    (`document.pmid`, `document.pmcid`, `document.license`); a document without a PMC ID was
    used as a PubMed abstract only. Returns a new index."""
    out = {k: PubMedInfo(v.pmcid, v.license, v.year, v.date, v.seen) for k, v in index.items()}
    if not path.is_file():
        return out
    with gzip.open(path, "rt", encoding="utf-8") as fh:
        for line in fh:
            rec = json.loads(line)
            pmid = str(rec.get("document.pmid") or "").strip()
            if not pmid:
                continue
            info = out.setdefault(pmid, PubMedInfo())
            info.seen = True
            pmcid = str(rec.get("document.pmcid") or "").strip()
            if pmcid and not info.pmcid:
                info.pmcid = pmcid if pmcid.startswith("PMC") else f"PMC{pmcid}"
            lic = str(rec.get("document.license") or "").strip()
            if lic.upper().startswith("CC") and not info.license:
                info.license = lic
    return out


def add_idconv(index: dict[str, PubMedInfo], path: Path) -> dict[str, PubMedInfo]:
    """Add the PMC IDs from a saved PMC ID Converter answer (JSON `records`). A record with a
    `pmcid` gives a PMC copy; a record for a valid PMID without one ("not found in PMC") means
    no PMC copy; an invalid ID changes nothing. Returns a new index."""
    out = {k: PubMedInfo(v.pmcid, v.license, v.year, v.date, v.seen) for k, v in index.items()}
    if not path.is_file():
        return out
    body = json.loads(path.read_text(encoding="utf-8"))
    for rec in body.get("records") or []:
        pmid = str(rec.get("pmid") or rec.get("requested-id") or "").strip()
        if not pmid.isdigit():
            continue
        pmcid = str(rec.get("pmcid") or "").strip()
        err = str(rec.get("errmsg") or "").lower()
        if not pmcid and "invalid" in err:
            continue
        info = out.setdefault(pmid, PubMedInfo())
        info.seen = True
        if pmcid and not info.pmcid:
            info.pmcid = pmcid
    return out


# -------------------------------------------------------------------------------- openFDA raw


@dataclass(frozen=True)
class Label:
    set_id: str
    version: str
    effective_time: str
    generic_name: str
    brand_name: str
    application: str
    indications: str
    limitations: str


ONCOLOGY = re.compile(
    r"cancer|carcinoma|tumou?r|leuka?emia|lymphoma|melanoma|sarcoma|myeloma|neoplasm|glioma|"
    r"mastocytosis|myelodysplastic|myelofibrosis|astrocytoma|cholangiocarcinoma",
    re.I,
)


def _text(record: dict[str, Any], field_name: str) -> str:
    value = record.get(field_name) or []
    return " ".join(str(v) for v in value) if isinstance(value, list) else str(value)


def read_labels(label_dir: Path, genes: Iterable[str]) -> list[Label]:
    """Oncology labels from the openFDA export zips whose Indications and Usage name one of
    `genes` (whole word, case-insensitive)."""
    pattern = re.compile(
        r"\b(" + "|".join(sorted({re.escape(g) for g in genes}, key=len, reverse=True)) + r")\b",
        re.I,
    )
    out: list[Label] = []
    for part in sorted(label_dir.glob("drug-label-*-of-*.json.zip")):
        with zipfile.ZipFile(part) as zf:
            for name in zf.namelist():
                with zf.open(name) as fh:
                    results = json.load(fh).get("results") or []
                for rec in results:
                    ind = _text(rec, "indications_and_usage")
                    if not ind or not ONCOLOGY.search(ind) or not pattern.search(ind):
                        continue
                    openfda = rec.get("openfda") or {}
                    out.append(
                        Label(
                            set_id=str(rec.get("set_id", "")),
                            version=str(rec.get("version", "")),
                            effective_time=str(rec.get("effective_time", "")),
                            generic_name=" ".join(openfda.get("generic_name") or []).lower(),
                            brand_name=" ".join(openfda.get("brand_name") or []),
                            application=" ".join(openfda.get("application_number") or []),
                            indications=ind,
                            limitations=_text(rec, "limitations_of_use"),
                        )
                    )
    return out
