"""Expected hits by chance (`selection_background(sample_id, gene)`).

Decision 3: two models, both reported.
- (b) context-aware, primary: for every possible SNV in the gene (coding: the canonical CDS;
  noncoding: the burden window of a T2 gene), its rate under the sample's own 96-channel
  spectrum = n_snvs x p(channel) / sites with that trinucleotide in the sample's territory;
  expected = the sum over possible SNVs whose impact is at or above the threshold.
- (a) simple, sensitivity check and fallback: n_snvs / (3 x territory bp) per possible SNV,
  summed the same way (gene length x mutation rate x share above the threshold).
(b) needs `min_snvs_spectrum` SNVs, (a) `min_snvs_rate` (tools/selection.yaml).

Impact of a possible SNV: AlphaMissense pathogenicity where AlphaMissense scores it (missense),
else its AlphaGenome AVI percentile from the Atlas saturation (region) query. The per-gene
table of all possible SNVs is cached under data/processed/avi/saturation/ (AlphaGenome outputs
stay in data/processed/avi/). Observed: the sample's SNVs in the gene at or above the threshold
(same table). Indels are counted separately: expected = the sample's indel rate x gene length.
p-value: Poisson upper tail P(X >= observed). Impact itself is never changed here.
"""

from __future__ import annotations

import datetime as dt
import math
import re
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

import numpy as np
import pandas as pd

from veritum.tools import alphamissense, gencode, reference
from veritum.tools.base import ToolContext, ToolError, ToolResult, run_tool
from veritum.tools.context import (
    cohort_of,
    sample_calls,
    settings,
    settings_hash,
    territory,
    tumour_context,
)
from veritum.tools.spectrum import BASES, rates, site_channels

TOOL = "selection_background"
CODE_VERSION = "2"
REGIONS = ("coding", "window")
WINDOW = 100_000  # burden window: gene body together with TSS +/- 100 kb


def poisson_sf(k: int, lam: float) -> float:
    """P(X >= k) for X ~ Poisson(lam)."""
    if k <= 0:
        return 1.0
    if lam <= 0:
        return 0.0
    term = math.exp(-lam + k * math.log(lam) - math.lgamma(k + 1))
    total, i = 0.0, k
    while True:
        total += term
        i += 1
        term *= lam / i
        if (term < total * 1e-17 and i > lam) or i > k + 100_000:
            break
    return min(1.0, total)


# --------------------------------------------------------------------------- gene tables


class AtlasRegion(Protocol):
    def query_interval(
        self, interval: Any, *, requested_scorers: Any, progress_bar: bool = ...
    ) -> Any: ...


@dataclass
class GeneRegion:
    gene_id: str
    gene_name: str
    chrom: str
    segments: list[tuple[int, int]]  # closed, merged

    @property
    def length(self) -> int:
        return sum(e - s + 1 for s, e in self.segments)


def gene_at(ctx: ToolContext, chrom: str, pos: int, flank: int = 2) -> str | None:
    """Ensembl ID of the canonical CDS that contains (or is within `flank` bp of) a position;
    for MAF symbols that GENCODE v46 no longer uses (e.g. GPR98, now ADGRV1)."""
    cds = gencode.cds_table(ctx)
    hits = cds[
        (cds["chrom"] == chrom) & (cds["start"] - flank <= pos) & (cds["end"] + flank >= pos)
    ]
    ids = sorted(set(hits["gene_id"]))
    return ids[0] if len(ids) == 1 else None


def resolve_gene(
    ctx: ToolContext, symbol: str | None, chrom: str, pos: int
) -> tuple[str | None, str | None]:
    """(v46 gene, basis) for a MAF symbol: the symbol itself when GENCODE v46 has a canonical
    CDS for it (basis "symbol"), else the single canonical CDS at the position (basis
    "position"); (None, None) when neither works."""
    cds = gencode.cds_table(ctx)
    if symbol and bool((cds["gene_name"] == symbol).any()):
        return symbol, "symbol"
    found = gene_at(ctx, chrom, pos)
    return (found, "position") if found else (None, None)


def coding_region(ctx: ToolContext, gene: str) -> GeneRegion:
    cds = gencode.cds_table(ctx)
    rows = cds[(cds["gene_id"] == gene) | (cds["gene_name"] == gene)]
    if rows.empty:
        raise ToolError(f"{gene} has no canonical protein-coding CDS in GENCODE v46")
    gene_id = str(rows["gene_id"].iloc[0])
    rows = rows[rows["gene_id"] == gene_id]
    return GeneRegion(
        gene_id,
        str(rows["gene_name"].iloc[0]),
        str(rows["chrom"].iloc[0]),
        gencode.merge_intervals(rows["start"], rows["end"]),
    )


def t2_genes(ctx: ToolContext) -> set[str]:
    folder = ctx.processed("t2")
    out: set[str] = set()
    for path in folder.glob("*.parquet") if folder.is_dir() else []:
        cols = pd.read_parquet(path).columns
        for col in ("gene_id", "gene_name"):
            if col in cols:
                out.update(pd.read_parquet(path, columns=[col])[col].dropna().astype(str))
    return out


def window_region(ctx: ToolContext, gene: str) -> GeneRegion:
    """Noncoding part of the burden window (gene body with TSS +/- 100 kb, minus the CDS)."""
    coding = coding_region(ctx, gene)
    genes = pd.read_parquet(gencode.tables_dir(ctx) / "genes.parquet")
    g = genes[genes["gene_id"] == coding.gene_id].iloc[0]
    lo = max(1, min(int(g["start"]), int(g["tss"]) - WINDOW))
    hi = max(int(g["end"]), int(g["tss"]) + WINDOW)
    pieces, cur = [], lo
    for s, e in coding.segments:
        if s > cur:
            pieces.append((cur, s - 1))
        cur = max(cur, e + 1)
    if cur <= hi:
        pieces.append((cur, hi))
    return GeneRegion(coding.gene_id, coding.gene_name, coding.chrom, pieces)


def table_path(ctx: ToolContext, region: GeneRegion, kind: str) -> Path:
    am = ctx.data_sha("alphamissense", alphamissense.RAW)[:8]
    tag = f"{reference.data_version(ctx)}.{gencode.data_version(ctx)}.am{am}"
    tag = re.sub(r"[^A-Za-z0-9._-]", "_", tag)
    return ctx.processed(f"avi/saturation/{region.gene_id}.{kind}.{tag}.parquet")


def _atlas_scores(
    client: AtlasRegion, chrom: str, start: int, end: int, attempts: int = 5
) -> dict[tuple[int, str], float]:
    """(pos, alt) -> AVI percentile (the Atlas CDF quantile) for all SNVs in start..end."""
    from alphagenome.data import genome

    for attempt in range(attempts):
        try:
            res = client.query_interval(
                genome.Interval(chrom, start - 1, end),
                requested_scorers=["AVI_SCORE"],
                progress_bar=False,
            )
            break
        except Exception:
            if attempt == attempts - 1:
                raise
            time.sleep(2.0 * 2**attempt)
    adata = res["AVI_SCORE"]
    out: dict[tuple[int, str], float] = {}
    quant = np.ravel(adata.layers["quantiles"])
    for label, q in zip(adata.obs["variant"].astype(str), quant, strict=True):
        _, pos, change = label.split(":")
        out[(int(pos), change.split(">")[1])] = float(q)
    return out


def build_gene_table(
    ctx: ToolContext, region: GeneRegion, atlas: AtlasRegion | None, use_alphamissense: bool = True
) -> pd.DataFrame:
    """All possible SNVs of a region: pos, ref, alt, channel, am, avi."""
    ref = reference.load_reference(ctx)
    frames = []
    for s, e in region.segments:
        codes = ref.codes(region.chrom, s - 1, e + 1)
        alts, chans = site_channels(codes)
        pos = np.repeat(np.arange(s, e + 1), 3)
        ref_codes = np.repeat(codes[1:-1], 3)
        frames.append(
            pd.DataFrame(
                {
                    "pos": pos.astype(np.int64),
                    "ref": [BASES[c] if c < 4 else "N" for c in ref_codes],
                    "alt": [BASES[c] for c in alts.ravel()],
                    "channel": chans.ravel(),
                }
            )
        )
    table = pd.concat(frames, ignore_index=True)
    table = table[table["ref"] != "N"].reset_index(drop=True)
    am: dict[tuple[int, str], float] = {}
    if use_alphamissense:
        lo, hi = region.segments[0][0], region.segments[-1][1]
        rows = alphamissense.lookup_region(ctx, region.chrom, lo, hi).to_pandas()
        am = {
            (int(p), str(a)): float(v)
            for p, a, v in zip(rows["POS"], rows["ALT"], rows["am_pathogenicity"], strict=True)
        }
    avi: dict[tuple[int, str], float] = {}
    if atlas is not None:
        for s, e in region.segments:
            avi.update(_atlas_scores(atlas, region.chrom, s, e))
    keys = list(zip(table["pos"].tolist(), table["alt"].tolist(), strict=True))
    table["am"] = [am.get(k, np.nan) for k in keys]
    table["avi"] = [avi.get(k, np.nan) for k in keys]
    return table


def default_atlas() -> AtlasRegion:
    from veritum.tools.avi import default_backend

    client = default_backend()._client()
    return client  # type: ignore[return-value]


def gene_table(
    ctx: ToolContext,
    region: GeneRegion,
    kind: str,
    atlas: Callable[[], AtlasRegion] | None = default_atlas,
) -> pd.DataFrame:
    path = table_path(ctx, region, kind)
    if path.is_file():
        return pd.read_parquet(path)
    table = build_gene_table(
        ctx, region, atlas() if atlas else None, use_alphamissense=(kind == "coding")
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    table.attrs["avi_retrieved"] = dt.datetime.now(dt.UTC).isoformat()
    table.to_parquet(path, index=False)
    return table


def high_impact(table: pd.DataFrame) -> np.ndarray:
    cfg = settings()["impact"]
    am, avi = table["am"].to_numpy(), table["avi"].to_numpy()
    return np.asarray(
        np.where(
            ~np.isnan(am),
            am >= cfg["alphamissense_min"],
            np.where(~np.isnan(avi), avi >= cfg["avi_percentile_min"], False),
        ),
        dtype=bool,
    )


def impact_of(table: pd.DataFrame, pos: int, alt: str) -> dict[str, Any] | None:
    row = table[(table["pos"] == pos) & (table["alt"] == alt)]
    if row.empty:
        return None
    r = row.iloc[0]
    if not np.isnan(r["am"]):
        return {
            "source": "AlphaMissense",
            "score": float(r["am"]),
            "high": bool(r["am"] >= settings()["impact"]["alphamissense_min"]),
        }
    if not np.isnan(r["avi"]):
        return {
            "source": "AVI percentile",
            "score": float(r["avi"]),
            "high": bool(r["avi"] >= settings()["impact"]["avi_percentile_min"]),
        }
    return {"source": None, "score": None, "high": False}


# --------------------------------------------------------------------------- models


def background(
    context: dict[str, Any],
    terr_bp: int,
    opportunities: np.ndarray,
    table: pd.DataFrame,
    calls: pd.DataFrame,
    region: GeneRegion,
) -> dict[str, Any]:
    """Both models' expectations, observed counts and p-values for one gene in one sample."""
    bg = settings()["background"]
    n = int(context["n_snvs"])
    above = high_impact(table)
    n_above = int(above.sum())
    starts = np.array([s for s, _ in region.segments])
    ends = np.array([e for _, e in region.segments])

    def in_region(pos: np.ndarray) -> np.ndarray:
        i = np.searchsorted(starts, pos, side="right") - 1
        ok = i >= 0
        out = np.zeros(len(pos), dtype=bool)
        out[ok] = pos[ok] <= ends[i[ok]]
        return out

    mine = calls[calls["chrom"] == region.chrom]
    snvs = mine[(mine["kind"] == "SNV") & in_region(mine["start"].to_numpy())]
    hit_rows = snvs.merge(
        table.assign(high=above), left_on=["start", "alt"], right_on=["pos", "alt"], how="left"
    )
    hits = hit_rows[hit_rows["high"].fillna(False).astype(bool)]
    observed = len(hits)
    hit_list = [
        {
            "variant": f"{region.chrom}:{int(r.start)}:{r.ref_x}>{r.alt}",
            "am": None if np.isnan(r.am) else float(r.am),
            "avi_percentile": None if np.isnan(r.avi) else float(r.avi),
        }
        for r in hits.itertuples()
    ]
    out: dict[str, Any] = {
        "observed": observed,
        "observed_snvs_in_gene": len(snvs),
        "observed_hits": hit_list,
    }
    if n >= int(bg["min_snvs_spectrum"]):
        r = rates(
            np.array(context["spectrum"]), opportunities, n, float(bg["spectrum_pseudocount"])
        )
        chans = table["channel"].to_numpy()
        ok = above & (chans >= 0)
        expected_b = float(r[chans[ok]].sum())
        out["model_b"] = {
            "available": True,
            "expected": expected_b,
            "p": poisson_sf(observed, expected_b),
        }
    else:
        out["model_b"] = {
            "available": False,
            "reason": f"{n} SNVs in the territory (< {bg['min_snvs_spectrum']} for a spectrum)",
        }
    if n >= int(bg["min_snvs_rate"]):
        expected_a = n * n_above / (3.0 * terr_bp)
        out["model_a"] = {
            "available": True,
            "expected": expected_a,
            "p": poisson_sf(observed, expected_a),
        }
    else:
        out["model_a"] = {
            "available": False,
            "reason": f"{n} SNVs in the territory (< {bg['min_snvs_rate']})",
        }
    out["model_used"] = (
        "b" if out["model_b"]["available"] else ("a" if out["model_a"]["available"] else None)
    )
    indels = mine[
        mine["kind"].isin(["INS", "DEL"])
        & (in_region(mine["start"].to_numpy()) | in_region(mine["end"].to_numpy()))
    ]
    n_ind = int(context["n_indels"])
    exp_ind = n_ind / terr_bp * region.length
    out["indel"] = {
        "observed": len(indels),
        "expected": exp_ind,
        "p": poisson_sf(len(indels), exp_ind),
        "sample_indels_in_territory": n_ind,
    }
    out["n_possible_snvs"] = len(table)
    out["n_possible_above"] = n_above
    out["n_unscored"] = int((table["am"].isna() & table["avi"].isna()).sum())
    return out


def compute(
    ctx: ToolContext,
    sample_id: str,
    gene: str,
    region_kind: str,
    atlas: Callable[[], AtlasRegion] | None,
) -> dict[str, Any]:
    if region_kind not in REGIONS:
        raise ToolError(f"region must be one of {REGIONS}")
    ctx_result = tumour_context(ctx, sample_id)
    context = ctx_result.outputs
    region = coding_region(ctx, gene) if region_kind == "coding" else window_region(ctx, gene)
    base: dict[str, Any] = {
        "sample_id": sample_id,
        "gene_id": region.gene_id,
        "gene_name": region.gene_name,
        "region": region_kind,
        "context_tool_call_id": ctx_result.call.id,
    }
    if region_kind == "window":
        if cohort_of(sample_id) != "pcawg":
            return {
                **base,
                "status": "not_covered",
                "reason": "noncoding windows need whole-genome calls (PCAWG)",
                "evidence": [],
            }
        if region.gene_id not in t2_genes(ctx) and region.gene_name not in t2_genes(ctx):
            return {
                **base,
                "status": "not_covered",
                "reason": "noncoding windows only for genes in the T2 sets",
                "evidence": [],
            }
    terr = territory(ctx, context["territory"]["name"])
    if (
        not terr.contains(region.chrom, np.array([s for s, _ in region.segments])).any()
        and terr.name != "genome"
    ):
        return {
            **base,
            "status": "not_covered",
            "reason": f"{region.gene_name} is outside the sample's territory ({terr.name})",
            "evidence": [],
        }
    table = gene_table(ctx, region, region_kind, atlas)
    calls = sample_calls(ctx, sample_id)
    result = background(context, terr.bp, terr.opportunities, table, calls, region)
    cfg = settings()["impact"]
    return {
        **base,
        "status": "found",
        "territory": context["territory"],
        "region_bp": region.length,
        "thresholds": {
            "alphamissense_min": cfg["alphamissense_min"],
            "avi_percentile_min": cfg["avi_percentile_min"],
        },
        "n_snvs_sample": context["n_snvs"],
        "background_expected": result[f"model_{result['model_used']}"]["expected"]
        if result["model_used"]
        else None,
        **result,
        "evidence": [],
    }


def selection_background(
    ctx: ToolContext,
    sample_id: str,
    gene: str,
    region: str = "coding",
    atlas: Callable[[], AtlasRegion] | None = default_atlas,
) -> ToolResult:
    """Expected and observed high-impact hits in a gene for one sample, under both background
    models, with Poisson p-values; indels separately."""
    cohort = cohort_of(sample_id)
    version = (
        f"{TOOL}/{CODE_VERSION}+{reference.data_version(ctx)}+{gencode.data_version(ctx)}"
        f"+settings:{settings_hash()}"
    )
    return run_tool(
        ctx,
        TOOL,
        version,
        {"sample_id": sample_id, "gene": gene, "region": region},
        lambda: compute(ctx, sample_id, gene, region, atlas),
        extra_sources=[cohort, *(["tcga_msi"] if cohort == "tcga" else [])],
    )
