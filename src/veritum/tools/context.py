"""Tumor context (`tumour_context(sample_id)`).

Per sample, from its own calls (liftover `ok`; TCGA MC3 PASS only):
- territory: where the assay can see mutations: the genome (PCAWG WGS), the exome (TCGA WES:
  GENCODE v46 canonical CDS, 33.7 Mb) or the panel (MSK-CHORD: the canonical CDS of the panel's
  genes from a gene panel definition file in the study archive when there is one, else, as a
  fallback, of the genes any MSK-CHORD sample on that panel version has a call in; `basis` says
  which). SNV and indel counts are over the territory.
- the 96-channel SNV spectrum (GRCh38 trinucleotide context; calls whose reference base does not
  match GRCh38 are counted and left out), named features (C>T at CpG, APOBEC TCW>T/G), the share
  of indels that are 1-bp indels at a homopolymer, POLE exonuclease-domain missense (PASS);
- TMB (nonsynonymous per Mb: the cohort tables for TCGA and MSK-CHORD, nonsynonymous PCAWG calls
  / 30 Mb, the same definition);
- MSI (decision 1): the published TCGA call (TCGAbiolinks `TCGAquery_subtype`) where there is
  one, else a mutation-based call (TMB and the homopolymer indel share, coding territory;
  thresholds fitted on MSK-CHORD by the largest Youden J before any test-slice run and
  validated on 808 TCGA samples, tools/selection.yaml; MSK-CHORD data are not shipped, see
  `veritum context fit-msi` to refit).
No signature fitting (decision 2).
"""

from __future__ import annotations

import hashlib
import json
import re
import tarfile
from dataclasses import dataclass
from functools import cache
from importlib.resources import files
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow.dataset as ds
import yaml

from veritum.ingest.build import EXOME_MB, NONSYNONYMOUS, pole_exo_samples
from veritum.tools import gencode, reference
from veritum.tools.base import ToolContext, ToolError, ToolResult, run_tool
from veritum.tools.spectrum import (
    CHANNELS,
    channel_index,
    indel_at_homopolymer,
    named_features,
    spectrum,
    trinuc_counts,
)

TOOL = "tumour_context"
CODE_VERSION = "2"
COHORTS = {
    # cohort: (mutation table, its sample column, sample table, its id column)
    "tcga": ("tcga_mutations", "sample_id", "tcga_samples", "sample_id"),
    "pcawg": ("pcawg_mutations", "Donor_ID", "pcawg_donors", "icgc_donor_id"),
    "msk_chord": ("msk_chord_mutations", "Tumor_Sample_Barcode", "msk_chord_samples", "sample_id"),
}
CALL_COLUMNS = ["Hugo_Symbol", "Variant_Classification", "Variant_Type"]
LIFT = ["chrom_38", "start_38", "end_38", "ref_38", "alt_38", "liftover_status"]
GENOME_CHUNK = 10_000_000
SPECTRUM_ORDER = "SBS96 pyrimidine order: C>A, C>G, C>T, T>A, T>C, T>G x 5' x 3' (ACGT)"


@cache
def settings() -> dict[str, Any]:
    text = (files("veritum.tools") / "selection.yaml").read_text(encoding="utf-8")
    data: dict[str, Any] = yaml.safe_load(text)
    return data


def settings_hash() -> str:
    return hashlib.sha256(json.dumps(settings(), sort_keys=True).encode()).hexdigest()[:10]


def present(value: Any) -> Any:
    """A table value, or None when it is missing (NaN is not valid in tool outputs)."""
    try:
        return None if pd.isna(value) else value
    except (TypeError, ValueError):  # lists and other non-scalars
        return value


def cohort_of(sample_id: str) -> str:
    if sample_id.startswith("TCGA-"):
        return "tcga"
    if sample_id.startswith("DO"):
        return "pcawg"
    if sample_id.startswith("P-"):
        return "msk_chord"
    raise ToolError(
        f"{sample_id!r} is not a TCGA (TCGA-...), PCAWG (DO...) or MSK-CHORD (P-...) sample"
    )


# --------------------------------------------------------------------------- calls


def classify(ref: str, alt: str) -> str:
    if ref == "-" and alt not in ("-", ""):
        return "INS"
    if alt == "-" and ref not in ("-", ""):
        return "DEL"
    if len(ref) == 1 and len(alt) == 1 and ref in "ACGT" and alt in "ACGT" and ref != alt:
        return "SNV"
    return "OTHER"


def normalise_calls(df: pd.DataFrame) -> pd.DataFrame:
    """Calls -> chrom, start, end, ref, alt, kind, gene, vclass, protein_change (+ HGVSp/FILTER
    columns kept for the POLE check)."""
    out = pd.DataFrame(
        {
            "chrom": df["chrom_38"].astype(str),
            "start": df["start_38"].astype("int64"),
            "end": df["end_38"].astype("int64"),
            "ref": df["ref_38"].astype(str),
            "alt": df["alt_38"].astype(str),
            "gene": df["Hugo_Symbol"].astype(str),
            "vclass": df["Variant_Classification"].astype(str),
        }
    )
    out["kind"] = [classify(r, a) for r, a in zip(out["ref"], out["alt"], strict=True)]
    out["protein_change"] = (
        df["HGVSp_Short"].astype(str).str.removeprefix("p.").replace({"nan": None, "": None})
        if "HGVSp_Short" in df.columns
        else None
    )
    for col in ("HGVSp_Short", "FILTER"):
        if col in df.columns:
            out[col] = df[col].values
    out["Hugo_Symbol"] = out["gene"]
    out["Variant_Classification"] = out["vclass"]
    return out.reset_index(drop=True)


def sample_calls(ctx: ToolContext, sample_id: str) -> pd.DataFrame:
    """A sample's liftover-ok calls (TCGA: MC3 PASS only), normalized."""
    cohort = cohort_of(sample_id)
    table, column = COHORTS[cohort][:2]
    path = ctx.processed(f"{table}.parquet")
    names = set(ds.dataset(path).schema.names)
    cols = [*CALL_COLUMNS, *LIFT, *[c for c in ("HGVSp_Short", "FILTER") if c in names]]
    frame = (
        ds.dataset(path).to_table(filter=ds.field(column) == sample_id, columns=cols).to_pandas()
    )
    frame = frame[frame["liftover_status"] == "ok"]
    if cohort == "tcga":
        frame = frame[frame["FILTER"] == "PASS"]
    return normalise_calls(frame)


def sample_row(ctx: ToolContext, sample_id: str) -> dict[str, Any]:
    cohort = cohort_of(sample_id)
    table, column = COHORTS[cohort][2:]
    frame = pd.read_parquet(ctx.processed(f"{table}.parquet"), filters=[(column, "==", sample_id)])
    if frame.empty:
        raise ToolError(f"{sample_id} is not in {table}")
    row: dict[str, Any] = frame.iloc[0].to_dict()
    return row


# --------------------------------------------------------------------------- territories


@dataclass
class Territory:
    name: str
    intervals: dict[str, tuple[np.ndarray, np.ndarray]]  # chrom -> sorted starts, ends (closed)
    bp: int
    opportunities: np.ndarray  # 32 folded trinucleotides
    basis: str = ""  # how the territory was defined (MSK panels: definition file or fallback)

    def contains(self, chrom: str, pos: np.ndarray) -> np.ndarray:
        if chrom not in self.intervals:
            return np.zeros(len(pos), dtype=bool)
        starts, ends = self.intervals[chrom]
        i = np.searchsorted(starts, pos, side="right") - 1
        ok = i >= 0
        out = np.zeros(len(pos), dtype=bool)
        out[ok] = pos[ok] <= ends[i[ok]]
        return out

    def mask(self, calls: pd.DataFrame) -> np.ndarray:
        out = np.zeros(len(calls), dtype=bool)
        for chrom, idx in calls.groupby("chrom").groups.items():
            out[np.asarray(list(idx))] = self.contains(
                str(chrom), calls.loc[idx, "start"].to_numpy()
            )
        return out


def territory_name(ctx: ToolContext, sample_id: str) -> str:
    cohort = cohort_of(sample_id)
    if cohort == "pcawg":
        return "genome"
    if cohort == "tcga":
        return "exome"
    return f"panel:{sample_row(ctx, sample_id)['gene_panel']}"


def _merged(segments: pd.DataFrame) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    out = {}
    for chrom, g in segments.groupby("chrom"):
        pairs = gencode.merge_intervals(g["start"], g["end"])
        out[str(chrom)] = (
            np.array([s for s, _ in pairs], dtype=np.int64),
            np.array([e for _, e in pairs], dtype=np.int64),
        )
    return out


MSK_SOURCE, MSK_RAW = "msk_chord", "msk_chord_2024.tar.gz"
PANEL_FILE = re.compile(r"(^|/)(data_gene_panel_(?!matrix)[^/]*\.txt|gene_panels/[^/]+\.txt)$")


def parse_panel_file(text: str) -> tuple[str, set[str]] | None:
    """(stable_id, genes) of a cBioPortal gene panel file (`stable_id:` and `gene_list:` lines)."""
    fields: dict[str, str] = {}
    for line in text.splitlines():
        key, sep, value = line.partition(":")
        if sep:
            fields[key.strip()] = value.strip()
    if "stable_id" not in fields or "gene_list" not in fields:
        return None
    return fields["stable_id"], set(fields["gene_list"].split())


def panel_definitions(archive: Path) -> dict[str, tuple[set[str], str]]:
    """Panel stable_id -> (genes, archive member) for every gene panel definition file in the
    study archive (none in msk_chord_2024 as downloaded on 2026-11-07)."""
    out: dict[str, tuple[set[str], str]] = {}
    if not archive.is_file():
        return out
    with tarfile.open(archive, "r:gz") as tar:
        for member in tar.getmembers():
            if not member.isfile() or not PANEL_FILE.search(member.name):
                continue
            handle = tar.extractfile(member)
            if handle is None:
                continue
            parsed = parse_panel_file(handle.read().decode("utf-8", errors="replace"))
            if parsed:
                out[parsed[0]] = (parsed[1], member.name)
    return out


@cache
def _panel_definitions(archive: Path) -> dict[str, tuple[set[str], str]]:
    return panel_definitions(archive)


def observed_panel_genes(ctx: ToolContext, panel: str) -> set[str]:
    """Genes any MSK-CHORD sample on this panel version has a call in (the fallback)."""
    samples = pd.read_parquet(
        ctx.processed("msk_chord_samples.parquet"), columns=["sample_id", "gene_panel"]
    )
    ids = set(samples.loc[samples["gene_panel"] == panel, "sample_id"])
    calls = pd.read_parquet(
        ctx.processed("msk_chord_mutations.parquet"),
        columns=["Tumor_Sample_Barcode", "Hugo_Symbol"],
    )
    return set(calls.loc[calls["Tumor_Sample_Barcode"].isin(ids), "Hugo_Symbol"].astype(str))


def panel_genes(ctx: ToolContext, panel: str) -> tuple[set[str], str]:
    """(genes, basis): the panel's definition file in the MSK-CHORD archive when there is one,
    else the genes observed mutated on that panel version."""
    defs = _panel_definitions(ctx.raw(MSK_SOURCE, MSK_RAW).resolve())
    if panel in defs:
        genes, member = defs[panel]
        return genes, f"panel definition ({member})"
    return observed_panel_genes(ctx, panel), (
        "fallback: genes observed mutated on this panel in MSK-CHORD "
        "(no gene panel definition file in msk_chord_2024.tar.gz)"
    )


def _territory_cache(ctx: ToolContext, name: str, genes: set[str] | None = None) -> Path:
    tag = f"{reference.data_version(ctx)}.{gencode.data_version(ctx)}".replace(":", "-").replace(
        "+", "_"
    )
    if genes is not None:  # panels: the gene set is part of the key
        tag += "." + hashlib.sha256(",".join(sorted(genes)).encode()).hexdigest()[:10]
    return ctx.processed(f"context/territory.{name.replace(':', '_')}.{tag}.json")


@cache
def _territory(data_dir: Path, name: str) -> Territory:
    ctx = ToolContext(data_dir=data_dir, cache_path=None, runs_dir=None)
    ref = reference.load_reference(ctx)
    genes: set[str] | None = None
    if name == "genome":
        intervals = {
            c: (np.array([1]), np.array([ref.length(c)])) for c in ref.index if c != "chrM"
        }
        basis = "primary chromosomes (no chrM)"
    else:
        cds = gencode.cds_table(ctx)
        basis = "GENCODE v46 canonical CDS of protein-coding genes"
        if name.startswith("panel:"):
            genes, basis = panel_genes(ctx, name.split(":", 1)[1])
            basis = f"canonical CDS of {len(genes)} panel genes; {basis}"
            cds = cds[cds["gene_name"].isin(genes)]
        intervals = _merged(cds)
    cache_file = _territory_cache(ctx, name, genes)
    if cache_file.is_file():
        stored = json.loads(cache_file.read_text())
        bp, opp = int(stored["bp"]), np.array(stored["opportunities"])
        return Territory(name, intervals, bp, opp, basis)
    counts = np.zeros(32, dtype=np.int64)
    bp = 0
    for chrom, (starts, ends) in intervals.items():
        for s, e in zip(starts.tolist(), ends.tolist(), strict=True):
            for lo in range(s, e + 1, GENOME_CHUNK):
                hi = min(e, lo + GENOME_CHUNK - 1)
                codes = ref.codes(chrom, lo - 1, hi + 1)
                counts += trinuc_counts(codes)
                bp += int((codes[1:-1] < 4).sum())
    cache_file.parent.mkdir(parents=True, exist_ok=True)
    cache_file.write_text(json.dumps({"bp": bp, "opportunities": counts.tolist()}))
    return Territory(name, intervals, bp, counts, basis)


def territory(ctx: ToolContext, name: str) -> Territory:
    return _territory(ctx.data_dir.resolve(), name)


# --------------------------------------------------------------------------- features


def snv_channels(ref: reference.Reference, snvs: pd.DataFrame) -> tuple[list[int | None], int]:
    """96-channel index per SNV and the number whose reference base does not match GRCh38."""
    out: list[int | None] = []
    mismatches = 0
    for chrom, pos, r, a in zip(
        snvs["chrom"], snvs["start"], snvs["ref"], snvs["alt"], strict=True
    ):
        ctx3 = ref.fetch(chrom, int(pos) - 1, int(pos) + 1)
        if ctx3[1] != r:
            mismatches += 1
            out.append(None)
            continue
        out.append(channel_index(ctx3[0], r, ctx3[2], a))
    return out, mismatches


def homopolymer_flags(ref: reference.Reference, indels: pd.DataFrame, min_run: int) -> np.ndarray:
    """Per indel: a 1-bp insertion or deletion at a reference homopolymer of >= min_run bases."""
    flags = []
    flank = min_run + 2
    for chrom, start, kind, r, a in zip(
        indels["chrom"], indels["start"], indels["kind"], indels["ref"], indels["alt"], strict=True
    ):
        if kind == "DEL" and len(r) == 1:
            anchor_pos = int(start)  # the deleted base
            codes = ref.codes(chrom, anchor_pos - flank, anchor_pos + flank)
            flags.append(indel_at_homopolymer("DEL", r, codes, flank, min_run))
        elif kind == "INS" and len(a) == 1:
            anchor_pos = int(start) + 1  # MAF insertion: start is the base before the insertion
            codes = ref.codes(chrom, anchor_pos - flank, anchor_pos + flank)
            flags.append(indel_at_homopolymer("INS", a, codes, flank, min_run))
        else:
            flags.append(False)
    return np.array(flags, dtype=bool)


def nonsyn_tmb(calls: pd.DataFrame) -> float:
    return float(calls["vclass"].isin(NONSYNONYMOUS).sum()) / EXOME_MB


def msi_features(
    ref: reference.Reference, calls: pd.DataFrame, coding: Territory, tmb: float
) -> dict[str, Any]:
    """Mutation-based MSI inputs over the coding territory (exome or panel)."""
    in_coding = coding.mask(calls)
    indels = calls[in_coding & calls["kind"].isin(["INS", "DEL"])]
    hp = homopolymer_flags(ref, indels, int(settings()["msi"]["homopolymer_min"]))
    n = len(indels)
    return {
        "tmb_per_mb": tmb,
        "n_coding_indels": n,
        "n_homopolymer_1bp_indels": int(hp.sum()),
        "hp_fraction": float(hp.sum()) / n if n else 0.0,
    }


def mutation_msi_call(features: dict[str, Any]) -> tuple[str | None, str]:
    cfg = settings()["msi"]
    if cfg.get("tmb_min") is None or cfg.get("hp_fraction_min") is None:
        return None, "mutation-based MSI thresholds not fitted (tools/selection.yaml)"
    high = (
        features["tmb_per_mb"] >= cfg["tmb_min"]
        and features["hp_fraction"] >= cfg["hp_fraction_min"]
    )
    return ("MSI-H" if high else "MSS"), (
        f"TMB {features['tmb_per_mb']:.1f}/Mb (>= {cfg['tmb_min']}) and homopolymer 1-bp indel "
        f"share {features['hp_fraction']:.2f} (>= {cfg['hp_fraction_min']}) "
        + ("both met" if high else "not both met")
    )


def published_msi(ctx: ToolContext, sample_id: str) -> dict[str, Any] | None:
    path = ctx.processed("tcga_msi.parquet")
    if not path.is_file():
        return None
    frame = pd.read_parquet(path, filters=[("sample_id", "==", sample_id)])
    if frame.empty:
        return None
    row = frame.iloc[0]
    return {
        "status": row["msi_published"],
        "raw": row["msi_status_raw"],
        "subtype_table": row["subtype_table"],
        "source_doi": row["source_doi"],
    }


def compute_context(ctx: ToolContext, sample_id: str) -> dict[str, Any]:
    cohort = cohort_of(sample_id)
    row = sample_row(ctx, sample_id)
    calls = sample_calls(ctx, sample_id)
    ref = reference.load_reference(ctx)
    terr = territory(ctx, territory_name(ctx, sample_id))
    coding = terr if terr.name != "genome" else territory(ctx, "exome")
    inside = terr.mask(calls)
    snvs = calls[inside & (calls["kind"] == "SNV")]
    indels = calls[inside & calls["kind"].isin(["INS", "DEL"])]
    channels, mismatches = snv_channels(ref, snvs)
    counts = spectrum(channels)
    n_snvs = int(counts.sum())
    if cohort == "pcawg":
        tmb = nonsyn_tmb(calls)
        tmb_note = "PCAWG nonsynonymous calls / 30 Mb"
    else:
        tmb = float(row["tmb_per_mb"]) if pd.notna(row.get("tmb_per_mb")) else nonsyn_tmb(calls)
        tmb_note = (
            "MC3 PASS nonsynonymous / 30 Mb" if cohort == "tcga" else "MSK-CHORD TMB_NONSYNONYMOUS"
        )
    feats = msi_features(ref, calls, coding, tmb)
    pole: bool | None = None
    if "HGVSp_Short" in calls.columns:
        pole_calls = calls.assign(FILTER=calls["FILTER"] if "FILTER" in calls.columns else "PASS")
        pole_calls["FILTER"] = pole_calls["FILTER"].fillna("PASS")
        pole = sample_id in pole_exo_samples(pole_calls.assign(sample=sample_id), "sample")
    published = published_msi(ctx, sample_id) if cohort == "tcga" else None
    mut_call, mut_reason = mutation_msi_call(feats)
    msi = {
        "status": published["status"] if published else mut_call,
        "source": "tcga_published" if published else ("mutation_based" if mut_call else None),
        "published": published,
        "mutation_based": {"call": mut_call, "reason": mut_reason, **feats},
        **({"msk_msi_type": present(row.get("msi_type"))} if cohort == "msk_chord" else {}),
    }
    bg = settings()["background"]
    return {
        "status": "found",
        "sample_id": sample_id,
        "cohort": cohort,
        "cancer_type": row.get("cancer_type") or row.get("histology") or row.get("project_code"),
        "territory": {"name": terr.name, "bp": terr.bp, "basis": terr.basis},
        "n_calls": len(calls),
        "n_snvs": n_snvs,
        "n_indels": len(indels),
        "n_reference_mismatches": mismatches,
        "tmb_per_mb": tmb,
        "tmb_definition": tmb_note,
        "spectrum_channels": SPECTRUM_ORDER,
        "spectrum": counts.tolist(),
        "spectrum_usable": n_snvs >= int(bg["min_snvs_spectrum"]),
        "rate_usable": n_snvs >= int(bg["min_snvs_rate"]),
        "features": {
            **named_features(counts),
            "indel_hp_fraction": feats["hp_fraction"],
            "pole_exo_mutation": pole,
        },
        "msi": msi,
        "evidence": [],
    }


def tool_version(ctx: ToolContext, sample_id: str) -> str:
    table = COHORTS[cohort_of(sample_id)][0]
    path = ctx.processed(f"{table}.parquet")
    stamp = f"{path.stat().st_size}-{int(path.stat().st_mtime)}" if path.is_file() else "missing"
    return (
        f"{TOOL}/{CODE_VERSION}+{reference.data_version(ctx)}+{gencode.data_version(ctx)}"
        f"+table:{stamp}+settings:{settings_hash()}"
    )


def tumour_context(ctx: ToolContext, sample_id: str) -> ToolResult:
    """Burden, 96-channel spectrum, named features and MSI of one sample."""
    cohort = cohort_of(sample_id)
    sources = [cohort, *(["tcga_msi"] if cohort == "tcga" else [])]
    return run_tool(
        ctx,
        TOOL,
        tool_version(ctx, sample_id),
        {"sample_id": sample_id},
        lambda: compute_context(ctx, sample_id),
        extra_sources=sources,
    )


def channel_names() -> tuple[str, ...]:
    return CHANNELS
