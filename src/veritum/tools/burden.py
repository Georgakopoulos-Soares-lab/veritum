"""Gene-level cumulative disruption, v1 (`gene_burden`), built from AVI scores.

An additive approximation of a continuum model of gene disruption (decided 2026-11-07):

- components: every liftover-`ok` call of the sample in the gene window (the GENCODE v46 gene
  body together with the gene TSS +/- `window`, default 100 kb; coding and noncoding), each
  with its AVI percentile (`avi_score`), plus the gene's consensus copy number (lifted segments
  overlapping the gene body, `ingest/copynumber.py`);
- `aggregate_score` = sum of AVI percentiles - 0.5 x number of scored hits ("excess over
  null": a random SNV's genome-wide percentile is uniform, mean 0.5);
  `aggregation_method = "avi_percentile_excess_v1"`;
- also stored: number of scored hits, number without an AVI score (`not_covered`), the largest
  single AVI percentile, copy number and the IntOGen role (tumor suppressor / oncogene).

AlphaMissense is not added separately (AVI already includes it). The score is computed and
stored but not shown in reports until it passes the T2 validation (templates set
`show_gene_burden_score: false`); the per-gene hit list is shown.

v1 covers PCAWG open-WGS donors (calls genome-wide and consensus copy number); other samples
are `not_covered`.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any, Protocol

import numpy as np
import pandas as pd
import pyarrow.dataset as ds

from veritum.ingest.copynumber import SegmentIndex
from veritum.schemas.evidence import BurdenComponent, GeneBurden, Variant
from veritum.tools import avi
from veritum.tools.base import ToolContext, ToolError, ToolResult, run_tool
from veritum.tools.variants import VariantQuery

TOOL = "gene_burden"
CODE_VERSION = "1"
AGGREGATION_METHOD = "avi_percentile_excess_v1"
DEFAULT_WINDOW = 100_000
NULL_MEAN = 0.5
CALL_COLUMNS = ["chrom_38", "start_38", "end_38", "ref_38", "alt_38", "Variant_Classification"]
CODING = frozenset(
    {
        "Missense_Mutation",
        "Nonsense_Mutation",
        "Silent",
        "Frame_Shift_Del",
        "Frame_Shift_Ins",
        "In_Frame_Del",
        "In_Frame_Ins",
        "Nonstop_Mutation",
        "Start_Codon_SNP",
        "Start_Codon_Del",
        "Start_Codon_Ins",
        "Stop_Codon_Del",
        "Stop_Codon_Ins",
        "Translation_Start_Site",
    }
)
SPLICE = frozenset({"Splice_Site", "Splice_Region"})
UTR = frozenset({"3'UTR", "5'UTR", "De_novo_Start_InFrame", "De_novo_Start_OutOfFrame"})
# IntOGen role -> GeneBurden role.
ROLE_MAP = {"LoF": "tumour_suppressor", "activating": "oncogene", "ambiguous": "ambiguous"}


# --------------------------------------------------------------------------- pure functions


def burden_window(start: int, end: int, tss: int, window: int = DEFAULT_WINDOW) -> tuple[int, int]:
    """Gene body together with TSS +/- window (1-based closed)."""
    return min(start, tss - window), max(end, tss + window)


def excess_over_null(percentiles: Iterable[float]) -> float:
    """Sum of AVI percentiles minus NULL_MEAN per scored hit (0 for no hits)."""
    values = [float(p) for p in percentiles]
    return float(sum(values) - NULL_MEAN * len(values))


def region_type(variant_classification: str, in_promoter: bool) -> str:
    """MAF class (+ GENCODE v46 promoter overlap) -> schema RegionType."""
    if variant_classification in CODING:
        return "coding"
    if variant_classification in SPLICE:
        return "splice"
    if variant_classification in UTR:
        return "utr"
    if in_promoter:
        return "promoter"
    if variant_classification == "Intron":
        return "intronic"
    if variant_classification == "IGR":
        return "intergenic"
    return "other"


def summarise(percentiles: Sequence[float | None]) -> dict[str, Any]:
    """n_hits (scored), n_not_covered, max percentile and the v1 aggregate."""
    scored = [p for p in percentiles if p is not None]
    return {
        "n_hits": len(scored),
        "n_not_covered": len(percentiles) - len(scored),
        "max_avi_percentile": max(scored) if scored else None,
        "aggregate_score": excess_over_null(scored),
        "aggregation_method": AGGREGATION_METHOD,
    }


# --------------------------------------------------------------------------- data access


class CallSource(Protocol):
    version: str

    def calls(self, sample_id: str) -> pd.DataFrame:
        """liftover-ok calls of one sample (CALL_COLUMNS), empty if none."""
        ...


@dataclass
class FrameCalls:
    """Calls from an in-memory table with a `Donor_ID` column."""

    frame: pd.DataFrame
    version: str = "frame"
    _by: dict[str, pd.DataFrame] = field(default_factory=dict, repr=False)

    def __post_init__(self) -> None:
        for donor, sub in self.frame.groupby("Donor_ID", sort=False):
            self._by[str(donor)] = sub.sort_values("start_38").reset_index(drop=True)

    def calls(self, sample_id: str) -> pd.DataFrame:
        return self._by.get(sample_id, pd.DataFrame(columns=CALL_COLUMNS))


def read_pcawg_calls(path: Path, donor_ids: Sequence[str]) -> pd.DataFrame:
    """liftover-ok PCAWG calls of the given donors (Donor_ID + CALL_COLUMNS)."""
    table = ds.dataset(path).to_table(
        columns=["Donor_ID", *CALL_COLUMNS],
        filter=ds.field("Donor_ID").isin(list(donor_ids)) & (ds.field("liftover_status") == "ok"),
    )
    return table.to_pandas()


@dataclass
class PcawgCalls:
    """Calls of one donor at a time from data/processed/pcawg_mutations.parquet."""

    path: Path
    version: str = "pcawg_mutations"

    def calls(self, sample_id: str) -> pd.DataFrame:
        return _donor_calls(self.path, sample_id)


@lru_cache(maxsize=4)
def _donor_calls(path: Path, donor: str) -> pd.DataFrame:
    return read_pcawg_calls(path, [donor]).sort_values("start_38").reset_index(drop=True)


def window_calls(calls: pd.DataFrame, chrom: str, lo: int, hi: int) -> pd.DataFrame:
    """Calls starting in [lo, hi] on `chrom`."""
    if calls.empty:
        return calls
    sub = calls[calls["chrom_38"] == chrom]
    pos = sub["start_38"].to_numpy(np.int64)
    return sub[(pos >= lo) & (pos <= hi)]


def gene_row(genes: pd.DataFrame, gene: str) -> pd.Series:
    """One v46 gene by Ensembl ID (with or without version) or unique symbol."""
    if gene.startswith("ENSG"):
        rows = genes[genes["gene_id"] == gene.split(".")[0]]
    else:
        rows = genes[genes["gene_name"] == gene]
    if rows.empty:
        raise ToolError(f"{gene} is not a GENCODE v46 basic gene")
    if len(rows) > 1:
        raise ToolError(f"{gene} names {len(rows)} v46 genes; use the Ensembl gene ID")
    return rows.iloc[0]


# --------------------------------------------------------------------------- tool


@dataclass
class BurdenData:
    """Inputs `gene_burden` reads; versions go into the tool version."""

    genes: pd.DataFrame  # v46: gene_id, gene_name, chrom, start, end, tss
    calls: CallSource
    segments: SegmentIndex
    in_promoter: Callable[[str, np.ndarray, np.ndarray], np.ndarray]
    role_lookup: Callable[[str], ToolResult | None]
    version: str = "data"


@dataclass(frozen=True)
class BurdenResult:
    call: ToolResult
    components: list[tuple[VariantQuery, str, ToolResult]]  # variant, region type, AVI call
    role: ToolResult | None

    @property
    def outputs(self) -> dict[str, Any]:
        return self.call.outputs

    def tool_results(self) -> list[ToolResult]:
        """Every tool call the burden cites (for a report's tool_calls)."""
        out = [r for _, _, r in self.components]
        if self.role is not None:
            out.append(self.role)
        out.append(self.call)
        return out

    def to_model(self) -> GeneBurden | None:
        """The schema's GeneBurden, or None when there is nothing to list (no calls in the
        window and no copy number). Components whose alleles the schema cannot hold (MAF indels
        with `-`) are counted in the reason; none of them has an AVI score."""
        out = self.outputs
        if out["status"] != "found":
            raise ToolError(f"gene_burden is {out['status']}: {out.get('reason')}")
        components: list[BurdenComponent] = []
        skipped = 0
        for variant, rtype, result in self.components:
            if "-" in (variant.ref, variant.alt) or not set(variant.ref + variant.alt) <= set(
                "ACGT"
            ):
                skipped += 1
                continue
            found = result.status == "found"
            components.append(
                BurdenComponent(
                    element=Variant(
                        chrom=variant.chrom, pos=variant.pos, ref=variant.ref, alt=variant.alt
                    ),
                    region_type=rtype,
                    impact_score=result.outputs["avi_percentile"] if found else None,
                    impact_basis="predicted" if found else "none",
                    tool_call_id=result.call.id,
                )
            )
        if out["copy_number"] is not None:
            components.append(
                BurdenComponent(
                    element="copy_number",
                    region_type=None,
                    impact_score=None,
                    impact_basis="measured",
                    tool_call_id=self.call.call.id,
                )
            )
        if not components:
            return None
        role = None
        if self.role is not None and self.role.status == "found":
            role = ROLE_MAP.get(str(self.role.outputs.get("role")))
        reason = (
            f"{out['n_hits']} call(s) with an AVI score and {out['n_not_covered']} without, in the "
            f"gene body and TSS +/- {out['window'] // 1000} kb"
            + (f"; {skipped} indel(s) not listed (alleles)" if skipped else "")
            + "."
        )
        return GeneBurden(
            sample_id=out["sample_id"],
            gene=out["gene_name"],
            components=components,
            copy_number=out["copy_number"],
            aggregate_score=out["aggregate_score"],
            aggregation_method=out["aggregation_method"],
            aggregate_tool_call_id=self.call.call.id,
            measured_expression_z=None,
            expression_tool_call_id=None,
            role=role,
            role_tool_call_id=self.role.call.id if role is not None and self.role else None,
            reason=reason,
        )


def tool_version(data: BurdenData) -> str:
    return f"{TOOL}/{CODE_VERSION}+{avi.tool_version()}+{data.version}"


def gene_burden(
    ctx: ToolContext,
    sample_id: str,
    gene: str,
    data: BurdenData,
    window: int = DEFAULT_WINDOW,
    avi_backend: avi.AtlasBackend | None = None,
) -> BurdenResult:
    """Cumulative disruption v1 of `gene` (v46 Ensembl ID or symbol) in one PCAWG donor."""
    inputs: dict[str, Any] = {"sample_id": sample_id, "gene": gene, "window": window}
    version = tool_version(data)
    if sample_id not in data.segments.donors:
        reason = (
            f"{sample_id} is not a PCAWG open-WGS donor with consensus copy number; "
            "gene burden v1 needs genome-wide calls and copy number"
        )
        result = run_tool(ctx, TOOL, version, inputs, lambda: _not_covered(sample_id, gene, reason))
        return BurdenResult(result, [], None)
    try:
        g = gene_row(data.genes, gene)
    except ToolError as exc:
        # An older or retired symbol (e.g. C20orf194) or an ambiguous one is
        # not_covered with the reason, not an error the agent has to recover from
        reason = f"{exc}; gene burden v1 needs one GENCODE v46 basic gene"
        result = run_tool(ctx, TOOL, version, inputs, lambda: _not_covered(sample_id, gene, reason))
        return BurdenResult(result, [], None)
    chrom, start, end, tss = str(g["chrom"]), int(g["start"]), int(g["end"]), int(g["tss"])
    lo, hi = burden_window(start, end, tss, window)
    calls = window_calls(data.calls.calls(sample_id), chrom, lo, hi)
    promoter = data.in_promoter(
        chrom, calls["start_38"].to_numpy(np.int64), calls["end_38"].to_numpy(np.int64)
    )
    components: list[tuple[VariantQuery, str, ToolResult]] = []
    for row, in_prom in zip(calls.itertuples(index=False), promoter, strict=True):
        variant = VariantQuery(
            chrom=row.chrom_38, pos=int(row.start_38), ref=row.ref_38, alt=row.alt_38
        )
        rtype = region_type(str(row.Variant_Classification), bool(in_prom))
        components.append((variant, rtype, avi.avi_score(ctx, variant, backend=avi_backend)))
    cn = data.segments.gene_copy_number(sample_id, chrom, start, end)
    role = data.role_lookup(str(g["gene_name"]))
    role_name = role.outputs.get("role") if role is not None and role.status == "found" else None

    def compute() -> dict[str, Any]:
        percentiles = [
            r.outputs["avi_percentile"] if r.status == "found" else None for _, _, r in components
        ]
        return {
            "status": "found",
            "sample_id": sample_id,
            "gene_id": str(g["gene_id"]),
            "gene_name": str(g["gene_name"]),
            "window": window,
            "region": {"chrom": chrom, "start": lo, "end": hi},
            "components": [
                {
                    "variant": avi.atlas_label(v),
                    "region_type": rt,
                    "avi_status": r.status,
                    "avi_percentile": r.outputs.get("avi_percentile"),
                }
                for v, rt, r in components
            ],
            **summarise(percentiles),
            **cn,
            "intogen_role": role_name,
            "role": ROLE_MAP.get(str(role_name)) if role_name else None,
            "show_score_in_reports": False,
            "evidence": [],
        }

    result = run_tool(ctx, TOOL, version, inputs, compute)
    return BurdenResult(result, components, role)


def _not_covered(sample_id: str, gene: str, reason: str) -> dict[str, Any]:
    return {"status": "not_covered", "sample_id": sample_id, "gene": gene, "reason": reason}


# --------------------------------------------------------------------------- T2 table


def pair_windows(
    pairs: pd.DataFrame, genes: pd.DataFrame, window: int = DEFAULT_WINDOW
) -> pd.DataFrame:
    """Pairs (donor_id, gene_id) with their v46 burden window (lo, hi); genes not in v46 drop."""
    g = genes.drop_duplicates("gene_id").set_index("gene_id")[["chrom", "start", "end", "tss"]]
    out = pairs[["donor_id", "gene_id"]].join(g, on="gene_id", how="inner")
    out["lo"] = np.minimum(out["start"], out["tss"] - window)
    out["hi"] = np.maximum(out["end"], out["tss"] + window)
    return out


def window_call_table(
    pairs: pd.DataFrame, genes: pd.DataFrame, calls: pd.DataFrame, window: int = DEFAULT_WINDOW
) -> pd.DataFrame:
    """Every (pair, call) with the call in the pair's burden window: the AVI input for the T2
    burden table."""
    win = pair_windows(pairs, genes, window)
    source = FrameCalls(calls)
    parts = []
    for (donor, chrom), sub in win.groupby(["donor_id", "chrom"], sort=False):
        c = source.calls(str(donor))
        c = c[c["chrom_38"] == chrom]
        if c.empty:
            continue
        pos = c["start_38"].to_numpy(np.int64)
        a = np.searchsorted(pos, sub["lo"].to_numpy(np.int64), side="left")
        b = np.searchsorted(pos, sub["hi"].to_numpy(np.int64), side="right")
        for gene_id, i, j in zip(sub["gene_id"], a, b, strict=True):
            if j > i:
                hit = c.iloc[i:j].copy()
                hit.insert(0, "gene_id", gene_id)
                hit.insert(0, "donor_id", donor)
                parts.append(hit)
    if not parts:
        return pd.DataFrame(columns=["donor_id", "gene_id", *CALL_COLUMNS])
    return pd.concat(parts, ignore_index=True)


def load_burden_data(ctx: ToolContext, donor_ids: Sequence[str] | None = None) -> BurdenData:
    """BurdenData from data/processed (all PCAWG calls of `donor_ids` loaded into memory, or
    one donor at a time when None)."""
    from veritum.ingest.copynumber import SEGMENTS, load_segments
    from veritum.tools import gencode
    from veritum.tools.intogen import intogen_driver

    genes = pd.read_parquet(gencode.tables_dir(ctx) / "genes.parquet")
    mutations = ctx.processed("pcawg_mutations.parquet")
    calls: CallSource
    if donor_ids is None:
        calls = PcawgCalls(mutations)
    else:
        calls = FrameCalls(read_pcawg_calls(mutations, donor_ids))
    roles: dict[str, ToolResult] = {}

    def role_lookup(symbol: str) -> ToolResult:
        if symbol not in roles:
            roles[symbol] = intogen_driver(ctx, symbol)
        return roles[symbol]

    source, rel = SEGMENTS.split("/", 1)
    version = f"cn:{ctx.data_version(source, rel)}+genes:{gencode.data_version(ctx)}"
    return BurdenData(
        genes=genes,
        calls=calls,
        segments=SegmentIndex(load_segments(ctx.data_dir)),
        in_promoter=gencode.load_annotation(ctx).in_promoter,
        role_lookup=role_lookup,
        version=version,
    )


TABLE_COLUMNS = [
    "donor_id",
    "gene_id",
    "gene_name",
    "pair_type",
    "expression_z",
    "aggregate_score",
    "n_hits",
    "n_not_covered",
    "max_avi_percentile",
    "copy_number",
    "cn_join",
    "intogen_role",
    "is_tsg",
    "burden_tool_call_id",
    "reason",
]


def burden_table(
    ctx: ToolContext,
    pairs: pd.DataFrame,
    data: BurdenData,
    window: int = DEFAULT_WINDOW,
    avi_backend: avi.AtlasBackend | None = None,
    log: Callable[[str], None] = print,
    progress_every: int = 10_000,
) -> pd.DataFrame:
    """One row per T2 expression pair (gene-donor): burden v1 outputs, measured expression z
    (the pair's z-score), copy number and whether IntOGen calls the gene a tumor suppressor.
    No modeling here."""
    in_v46 = set(data.genes["gene_id"])
    rows = []
    for i, pair in enumerate(pairs.itertuples(index=False), 1):
        base = {
            "donor_id": pair.donor_id,
            "gene_id": pair.gene_id,
            "gene_name": pair.gene_name,
            "pair_type": pair.pair_type,
            "expression_z": float(pair.zscore),
        }
        if pair.gene_id not in in_v46:
            rows.append({**base, "reason": "gene not in GENCODE v46 basic (no gene body or TSS)"})
            continue
        res = gene_burden(ctx, str(pair.donor_id), str(pair.gene_id), data, window, avi_backend)
        out = res.outputs
        if out["status"] != "found":
            rows.append({**base, "burden_tool_call_id": res.call.call.id, "reason": out["reason"]})
            continue
        rows.append(
            {
                **base,
                "aggregate_score": out["aggregate_score"],
                "n_hits": out["n_hits"],
                "n_not_covered": out["n_not_covered"],
                "max_avi_percentile": out["max_avi_percentile"],
                "copy_number": out["copy_number"],
                "cn_join": out["cn_join"],
                "intogen_role": out["intogen_role"],
                "is_tsg": out["role"] == "tumour_suppressor",
                "burden_tool_call_id": res.call.call.id,
                "reason": None,
            }
        )
        if i % progress_every == 0:
            log(f"{i}/{len(pairs)} pairs")
    table = pd.DataFrame.from_records(rows, columns=TABLE_COLUMNS)
    for col in ("aggregate_score", "max_avi_percentile", "copy_number"):
        table[col] = pd.to_numeric(table[col], errors="coerce")
    for col in ("n_hits", "n_not_covered"):
        table[col] = table[col].astype("Int64")
    table["is_tsg"] = table["is_tsg"].astype("boolean")
    return table


def table_report(table: pd.DataFrame) -> dict[str, Any]:
    scored = table[table["aggregate_score"].notna()]
    return {
        "pairs": len(table),
        "pairs_with_burden": len(scored),
        "pairs_without_burden": int(table["aggregate_score"].isna().sum()),
        "pairs_with_hits": int((scored["n_hits"] > 0).sum()),
        "pairs_with_not_covered_calls": int((scored["n_not_covered"] > 0).sum()),
        "scored_hits": int(scored["n_hits"].sum()),
        "not_covered_calls": int(scored["n_not_covered"].sum()),
        "pairs_tsg": int(scored["is_tsg"].fillna(False).sum()),
        "pairs_missing_copy_number": int(scored["copy_number"].isna().sum()),
        "per_pair_type": {
            str(k): {
                "pairs": len(v),
                "with_hits": int((v["n_hits"] > 0).sum()),
                "median_aggregate_score_with_hits": (
                    float(v.loc[v["n_hits"] > 0, "aggregate_score"].median())
                    if (v["n_hits"] > 0).any()
                    else None
                ),
            }
            for k, v in scored.groupby("pair_type")
        },
    }
