"""AlphaGenome variant-effect predictions (evidence type: predicted).

`alphagenome_score` scores one GRCh38 variant with AlphaGenome's recommended variant scorers
for RNA-seq (gene log fold change, alt vs ref), splicing (splice sites, splice-site usage,
splice junctions) and chromatin accessibility (DNase, ATAC) over a window centered on the
variant, and keeps the tracks of one tissue (UBERON / CL term). Two backends sit behind the
same function and produce the same tidy score table:

- `api`: the AlphaGenome API (key `ALPHAGENOME_API_KEY` from the environment or `.env`), with a
  requests-per-minute limit and retries with exponential backoff;
- `local` (optional; not used for the reported results, which all used `api`): the released
  model and weights (`alphagenome_research`, JAX on GPU), which you download yourself under
  AlphaGenome's own terms; set `ALPHAGENOME_CHECKPOINT` and `ALPHAGENOME_REFERENCE_DIR`.

The tool version contains the backend and its model version, so cached outputs of the two are
never mixed. AlphaGenome outputs may not be used to train models; they stay under `cache/`,
`runs/` and `data/processed/alphagenome/` (all gitignored).
"""

from __future__ import annotations

import importlib.metadata
import os
import time
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field
from functools import cache
from importlib.resources import files
from pathlib import Path
from typing import Any, Protocol

import pandas as pd
import yaml

from veritum.tools.base import ToolContext, ToolError, ToolResult, evidence_draft, run_tool
from veritum.tools.variants import VariantQuery

TOOL = "alphagenome_score"
CODE_VERSION = "2"  # 2: splice-site scores for protein-coding genes only (as the API)
# AlphaGenome's recommended scorers (variant_scorers.RECOMMENDED_VARIANT_SCORERS) we request.
SCORERS = ("RNA_SEQ", "SPLICE_SITES", "SPLICE_SITE_USAGE", "SPLICE_JUNCTIONS", "DNASE", "ATAC")
TISSUE_OUTPUTS = ("RNA_SEQ", "SPLICE_SITE_USAGE", "SPLICE_JUNCTIONS")
ACCESSIBILITY_OUTPUTS = ("DNASE", "ATAC")
# The API scores splice sites and splice-site usage for protein-coding genes only; the
# released local code scores every overlapping gene. Tool outputs keep protein-coding genes
# for both backends (stored batch rows keep all genes).
PROTEIN_CODING_ONLY = ("SPLICE_SITES", "SPLICE_SITE_USAGE")
SEQUENCE_LENGTHS = (2**14, 2**17, 2**19, 2**20)
DEFAULT_SEQUENCE_LENGTH = 2**20  # 1,048,576 bp, the length AlphaGenome recommends for variants
API_MODEL = "ALL_FOLDS"
SYSTEMS = ("pcawg", "tcga", "oncotree")
# Columns of the tidy score table we keep (tidy_scores names, junction columns lower-cased).
SCORE_COLUMNS = (
    "variant_id",
    "scored_interval",
    "gene_id",
    "gene_name",
    "gene_type",
    "gene_strand",
    "junction_start",
    "junction_end",
    "output_type",
    "variant_scorer",
    "track_name",
    "track_strand",
    "ontology_curie",
    "biosample_name",
    "raw_score",
    "quantile_score",
)


# --------------------------------------------------------------------------- variants


def variant_key(variant: VariantQuery) -> str:
    """Stable key `chrom:pos:ref:alt` (MAF-style alleles) used by the batch files."""
    return f"{variant.chrom}:{variant.pos}:{variant.ref}:{variant.alt}"


def ag_alleles(variant: VariantQuery) -> tuple[int, str, str]:
    """MAF-style (pos, ref, alt) -> AlphaGenome (position, reference_bases, alternate_bases).

    AlphaGenome takes 1-based `position` of the first reference base and allows an empty
    allele. A MAF insertion's `pos` is the base before the inserted sequence, so AlphaGenome's
    position (where the empty reference "starts") is `pos + 1`.
    """
    ref = "" if variant.ref == "-" else variant.ref
    alt = "" if variant.alt == "-" else variant.alt
    return (variant.pos + 1 if not ref else variant.pos), ref, alt


# --------------------------------------------------------------------------- backends


class ScoringModel(Protocol):
    """The part of AlphaGenome's DnaModel interface we use (API client and local model)."""

    def score_variant(
        self, interval: Any, variant: Any, variant_scorers: Sequence[Any] = ()
    ) -> list[Any]: ...


class Backend(Protocol):
    name: str

    def model_version(self) -> str: ...

    def score(self, variant: VariantQuery, sequence_length: int) -> pd.DataFrame: ...


def _package_version(name: str) -> str:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return "not-installed"


def tidy_frame(scores: Sequence[Any]) -> pd.DataFrame:
    """AlphaGenome AnnData scores -> our tidy table (SCORE_COLUMNS)."""
    from alphagenome.models import variant_scorers

    df = variant_scorers.tidy_scores(list(scores))
    if df is None or df.empty:
        return pd.DataFrame(columns=list(SCORE_COLUMNS))
    df = df.rename(columns={"junction_Start": "junction_start", "junction_End": "junction_end"})
    for col in SCORE_COLUMNS:
        if col not in df.columns:
            df[col] = None
    out = df.loc[:, list(SCORE_COLUMNS)].copy()
    for col in ("junction_start", "junction_end"):
        out[col] = pd.to_numeric(out[col], errors="coerce").astype("Int64")
    for col in ("raw_score", "quantile_score"):
        out[col] = pd.to_numeric(out[col], errors="coerce").astype("float64")
    text = [
        c
        for c in SCORE_COLUMNS
        if c not in ("junction_start", "junction_end", "raw_score", "quantile_score")
    ]
    for col in text:
        out[col] = out[col].astype("string")
    return out.reset_index(drop=True)


def score_with_model(
    model: ScoringModel, variant: VariantQuery, sequence_length: int
) -> pd.DataFrame:
    """Score one variant with any DnaModel (API client, local model or a test double)."""
    from alphagenome.data import genome
    from alphagenome.models import variant_scorers

    if sequence_length not in SEQUENCE_LENGTHS:
        raise ToolError(f"sequence_length must be one of {SEQUENCE_LENGTHS}")
    position, ref, alt = ag_alleles(variant)
    ag_variant = genome.Variant(variant.chrom, position, ref, alt)
    interval = ag_variant.reference_interval.resize(sequence_length)
    scorers = [variant_scorers.RECOMMENDED_VARIANT_SCORERS[name] for name in SCORERS]
    return tidy_frame(model.score_variant(interval, ag_variant, scorers))


def load_api_key(env_file: Path = Path(".env")) -> str:
    """ALPHAGENOME_API_KEY from the environment, else from `.env`. Never printed or logged."""
    key = os.environ.get("ALPHAGENOME_API_KEY")
    if not key and env_file.is_file():
        for line in env_file.read_text(encoding="utf-8").splitlines():
            name, _, value = line.partition("=")
            if name.strip() == "ALPHAGENOME_API_KEY":
                key = value.strip().strip("'\"")
    if not key:
        raise ToolError("ALPHAGENOME_API_KEY is not set (environment or .env)")
    return key


RETRYABLE = ("RESOURCE_EXHAUSTED", "UNAVAILABLE", "DEADLINE_EXCEEDED", "ABORTED", "INTERNAL")


def _retryable(exc: Exception) -> bool:
    code = getattr(exc, "code", None)
    if callable(code):
        try:
            return getattr(code(), "name", "") in RETRYABLE
        except Exception:  # a code() that fails is not a gRPC status we know
            return False
    return False


@dataclass
class ApiBackend:
    """AlphaGenome API. `requests_per_minute` spaces calls; retryable gRPC errors back off
    exponentially (`initial_backoff` * 2**attempt seconds, capped at `max_backoff`)."""

    requests_per_minute: float = 60.0
    max_attempts: int = 6
    initial_backoff: float = 2.0
    max_backoff: float = 120.0
    model: ScoringModel | None = None
    sleep: Callable[[float], None] = time.sleep
    clock: Callable[[], float] = time.monotonic
    name: str = "api"
    _last_call: float | None = field(default=None, repr=False)

    def _client(self) -> ScoringModel:
        if self.model is None:
            from alphagenome.models import dna_client

            self.model = dna_client.create(
                load_api_key(), model_version=dna_client.ModelVersion[API_MODEL]
            )
        return self.model

    def model_version(self) -> str:
        return f"AlphaGenome API {API_MODEL} (alphagenome client {_package_version('alphagenome')})"

    def _wait(self) -> None:
        if self.requests_per_minute <= 0:
            return
        gap = 60.0 / self.requests_per_minute
        if self._last_call is not None:
            remaining = self._last_call + gap - self.clock()
            if remaining > 0:
                self.sleep(remaining)
        self._last_call = self.clock()

    def score(self, variant: VariantQuery, sequence_length: int) -> pd.DataFrame:
        model = self._client()
        for attempt in range(self.max_attempts):
            self._wait()
            try:
                return score_with_model(model, variant, sequence_length)
            except Exception as exc:
                if not _retryable(exc) or attempt == self.max_attempts - 1:
                    raise
                self.sleep(min(self.initial_backoff * 2**attempt, self.max_backoff))
        raise ToolError("unreachable")  # pragma: no cover


# Reference files AlphaGenome's local model reads (its default organism settings, as https
# copies of the same objects), downloaded once into a reference directory.
LOCAL_REFERENCE = {
    "fasta_path": "reference/gencode/hg38/GRCh38.p13.genome.fa",
    "gtf_feather_path": "reference/gencode/hg38/gencode.v46.annotation.gtf.gz.feather",
    "pas_feather_path": "reference/exon/hg38/polyadb_human_v3_exon3_contiguous_gtfv46.feather",
    "splice_site_starts_feather_path": (
        "reference/gencode/hg38/gencode.v46.splice_sites_starts.feather"
    ),
    "splice_site_ends_feather_path": "reference/gencode/hg38/gencode.v46.splice_sites_ends.feather",
    "calibration_path": "data/hg38/calibration_scores.pb",
}


def weights_id(checkpoint: Path) -> str:
    """A version label for a weights directory: the Hugging Face snapshot (commit) or the
    Kaggle model version, read from the path the downloaders create."""
    parts = checkpoint.resolve().parts
    if "snapshots" in parts:
        i = parts.index("snapshots")
        repo = parts[i - 1].removeprefix("models--").replace("--", "/")
        return f"huggingface:{repo}@{parts[i + 1]}"
    if "jax" in parts:  # kagglehub: .../models/google/alphagenome/jax/all_folds/<version>
        j = parts.index("jax")
        return "kaggle:" + "/".join(parts[j - 2 : j + 3])
    return f"checkpoint:{checkpoint.name}"


@dataclass
class LocalBackend:
    """The released AlphaGenome model on a local GPU (`alphagenome_research`, JAX).

    `checkpoint` is a downloaded weights directory; `reference_dir` holds
    the LOCAL_REFERENCE files. `model` can be injected (tests use a mock).
    """

    checkpoint: Path | None = None
    reference_dir: Path | None = None
    weights: str | None = None  # version label; default: derived from `checkpoint`
    model: ScoringModel | None = None
    name: str = "local"

    def model_version(self) -> str:
        label = self.weights or (weights_id(self.checkpoint) if self.checkpoint else "unknown")
        return (
            f"AlphaGenome weights {label} (alphagenome_research "
            f"{_package_version('alphagenome_research')}, alphagenome "
            f"{_package_version('alphagenome')})"
        )

    def _load(self) -> ScoringModel:
        if self.model is not None:
            return self.model
        if self.checkpoint is None or self.reference_dir is None:
            raise ToolError("the local backend needs --checkpoint and --reference-dir")
        try:
            from alphagenome.models import dna_client
            from alphagenome_research.model import dna_model
        except ImportError as exc:  # not a project dependency; installed separately
            raise ToolError("alphagenome_research is not installed") from exc
        settings = dna_model.OrganismSettings(
            **{k: str(self.reference_dir / rel) for k, rel in LOCAL_REFERENCE.items()}
        )
        self.model = dna_model.create(
            str(self.checkpoint),
            organism_settings={dna_client.Organism.HOMO_SAPIENS: settings},
        )
        return self.model

    def score(self, variant: VariantQuery, sequence_length: int) -> pd.DataFrame:
        return score_with_model(self._load(), variant, sequence_length)


_BACKENDS: dict[str, Backend] = {}


def get_backend(backend: str | Backend) -> Backend:
    """A named backend (one shared instance per process) or the object itself."""
    if not isinstance(backend, str):
        return backend
    if backend not in _BACKENDS:
        if backend == "api":
            _BACKENDS[backend] = ApiBackend()
        elif backend == "local":
            _BACKENDS[backend] = LocalBackend(
                checkpoint=_env_path("ALPHAGENOME_CHECKPOINT"),
                reference_dir=_env_path("ALPHAGENOME_REFERENCE_DIR"),
            )
        else:
            raise ToolError(f"unknown AlphaGenome backend {backend!r} (api or local)")
    return _BACKENDS[backend]


def _env_path(name: str) -> Path | None:
    value = os.environ.get(name)
    return Path(value) if value else None


# --------------------------------------------------------------------------- tissues


@cache
def tissue_map() -> dict[str, dict[str, list[str]]]:
    text = (files("veritum.tools") / "tissues.yaml").read_text(encoding="utf-8")
    raw = yaml.safe_load(text)
    return {system: {str(k): list(v or []) for k, v in raw[system].items()} for system in SYSTEMS}


@dataclass(frozen=True)
class TissueChoice:
    cancer_type: str
    system: str | None
    terms: tuple[str, ...]  # priority order; terms[0] is the tissue

    @property
    def tissue(self) -> str | None:
        return self.terms[0] if self.terms else None


def tissue_for_cancer_type(cancer_type: str) -> TissueChoice:
    """PCAWG histology, TCGA code or OncoTree code -> AlphaGenome ontology terms."""
    mapping = tissue_map()
    for system in SYSTEMS:
        if cancer_type in mapping[system]:
            return TissueChoice(cancer_type, system, tuple(mapping[system][cancer_type]))
    return TissueChoice(cancer_type, None, ())


def unmatched_types(observed: dict[str, set[str]]) -> dict[str, list[str]]:
    mapping = tissue_map()
    return {s: sorted(t for t in types if not mapping[s].get(t)) for s, types in observed.items()}


def accessibility_term(terms: Iterable[str], available: set[str]) -> str | None:
    """First term with a DNase or ATAC track (`available`: terms that have one)."""
    return next((t for t in terms if t in available), None)


def check_tissue_map(metadata: pd.DataFrame) -> list[dict[str, Any]]:
    """Every mapped term against the model's track metadata (columns output_type,
    ontology_curie, biosample_name): one row per (system, cancer type)."""
    has: dict[str, set[str]] = {
        out: set(metadata.loc[metadata["output_type"] == out, "ontology_curie"].dropna())
        for out in (*TISSUE_OUTPUTS, *ACCESSIBILITY_OUTPUTS)
    }
    names = (
        metadata.dropna(subset=["ontology_curie"])
        .drop_duplicates("ontology_curie")
        .set_index("ontology_curie")["biosample_name"]
        .to_dict()
    )
    access = has["DNASE"] | has["ATAC"]
    rows = []
    for system, types in tissue_map().items():
        for cancer_type, terms in types.items():
            tissue = terms[0] if terms else None
            acc = accessibility_term(terms, access)
            rows.append(
                {
                    "system": system,
                    "cancer_type": cancer_type,
                    "tissue": tissue,
                    "tissue_name": names.get(tissue) if tissue else None,
                    "missing_tracks": [o for o in TISSUE_OUTPUTS if tissue not in has[o]]
                    if tissue
                    else list(TISSUE_OUTPUTS),
                    "accessibility_tissue": acc,
                    "accessibility_name": names.get(acc) if acc else None,
                }
            )
    return rows


# --------------------------------------------------------------------------- summary


def protein_coding_splicing(scores: pd.DataFrame) -> pd.DataFrame:
    """Drop SPLICE_SITES / SPLICE_SITE_USAGE rows of genes that are not protein-coding, so
    both backends score the same genes (the API does this server-side)."""
    other_gene = scores["output_type"].isin(PROTEIN_CODING_ONLY) & (
        scores["gene_type"] != "protein_coding"
    ).fillna(True)
    return scores[~other_gene]


def filter_tissue(scores: pd.DataFrame, tissue: str, accessibility: str | None) -> pd.DataFrame:
    """Rows of one tissue: its RNA-seq / splice usage / junction tracks, the accessibility
    term's DNase / ATAC tracks, and the tissue-independent SPLICE_SITES tracks; splice-site
    scores of protein-coding genes only."""
    scores = protein_coding_splicing(scores)
    out = scores["output_type"]
    curie = scores["ontology_curie"]
    keep = (out == "SPLICE_SITES") | (out.isin(TISSUE_OUTPUTS) & (curie == tissue))
    if accessibility is not None:
        keep |= out.isin(ACCESSIBILITY_OUTPUTS) & (curie == accessibility)
    return scores[keep.fillna(False)].reset_index(drop=True)


def _num(value: Any) -> float | None:
    return None if value is None or pd.isna(value) else round(float(value), 6)


def _track_rows(frame: pd.DataFrame) -> list[dict[str, Any]]:
    return [
        {
            "track_name": str(r.track_name),
            "track_strand": None if pd.isna(r.track_strand) else str(r.track_strand),
            "raw_score": _num(r.raw_score),
            "quantile_score": _num(r.quantile_score),
            **(
                {"junction_start": int(r.junction_start), "junction_end": int(r.junction_end)}
                if "junction_start" in frame.columns and not pd.isna(r.junction_start)
                else {}
            ),
        }
        for r in frame.itertuples()
    ]


def _abs_max(frame: pd.DataFrame, column: str) -> float | None:
    values = frame[column].dropna()
    return None if values.empty else float(values.abs().max())


def _per_gene(frame: pd.DataFrame, gene: str | None) -> list[dict[str, Any]]:
    genes: list[dict[str, Any]] = []
    for (gene_id, gene_name), sub in frame.groupby(["gene_id", "gene_name"], sort=False):
        raw = sub["raw_score"].dropna()
        genes.append(
            {
                "gene_id": str(gene_id),
                "gene_name": str(gene_name),
                "gene_type": _first(sub, "gene_type"),
                "mean_raw_score": _num(raw.mean()) if not raw.empty else None,
                "max_abs_raw_score": _num(_abs_max(sub, "raw_score")),
                "max_abs_quantile_score": _num(_abs_max(sub, "quantile_score")),
                "tracks": _track_rows(sub),
                "is_query_gene": gene is not None and gene in (gene_id, gene_name),
            }
        )
    genes.sort(
        key=lambda g: (
            not g["is_query_gene"],
            -(g["max_abs_quantile_score"] or 0.0),
            -(g["max_abs_raw_score"] or 0.0),
            g["gene_name"],
        )
    )
    return genes


def summarise(
    scores: pd.DataFrame,
    tissue: str,
    accessibility: str | None,
    gene: str | None,
    model_version: str,
    max_genes: int = 25,
) -> dict[str, Any]:
    """Tool outputs (status found) from one variant's tidy scores, for one tissue."""
    rows = filter_tissue(scores, tissue, accessibility)
    by = {out: rows[rows["output_type"] == out] for out in (*SCORERS,)}
    tissue_name = _first(by["RNA_SEQ"], "biosample_name") or _first(
        by["SPLICE_SITE_USAGE"], "biosample_name"
    )
    expression = _per_gene(by["RNA_SEQ"], gene)
    splicing = {
        out.lower(): _per_gene(by[out], gene)[:max_genes]
        for out in ("SPLICE_SITES", "SPLICE_SITE_USAGE", "SPLICE_JUNCTIONS")
    }
    acc_rows = pd.concat([by["DNASE"], by["ATAC"]])
    accessibility_out = (
        {
            "tissue": accessibility,
            "tissue_name": _first(acc_rows, "biosample_name"),
            "tracks": [
                {"output_type": str(r.output_type), **t}
                for r, t in zip(acc_rows.itertuples(), _track_rows(acc_rows), strict=True)
            ],
        }
        if accessibility is not None and not acc_rows.empty
        else None
    )
    outputs: dict[str, Any] = {
        "status": "found",
        "tissue": tissue,
        "tissue_name": tissue_name,
        "scored_interval": _first(rows, "scored_interval") or _first(scores, "scored_interval"),
        "scorers": list(SCORERS),
        "model_version": model_version,
        "expression": expression[:max_genes],
        "n_genes_in_window": len(expression),
        "splicing": splicing,
        "accessibility": accessibility_out,
        "notes": [],
    }
    if accessibility is None or acc_rows.empty:
        outputs["notes"].append(
            "no DNase/ATAC track for this tissue or its fall-backs: accessibility not scored"
        )
    if by["RNA_SEQ"].empty:
        outputs["notes"].append("no RNA-seq gene scores (no gene in the window or tissue track)")
    outputs["evidence"] = _evidence(outputs, gene, model_version)
    return outputs


def _first(frame: pd.DataFrame, column: str) -> str | None:
    values = frame[column].dropna() if column in frame.columns else pd.Series(dtype=object)
    return None if values.empty else str(values.iloc[0])


def _pick(genes: list[dict[str, Any]], gene: str | None) -> dict[str, Any] | None:
    if not genes:
        return None
    if gene is not None:
        return next((g for g in genes if g["is_query_gene"]), None)
    return genes[0]


def _evidence(
    outputs: dict[str, Any], gene: str | None, model_version: str
) -> list[dict[str, Any]]:
    tissue, name = outputs["tissue"], outputs["tissue_name"] or outputs["tissue"]
    mv = f"{model_version}; scorers {','.join(SCORERS)}"
    items = []
    top = _pick(outputs["expression"], gene)
    if top is not None and top["mean_raw_score"] is not None:
        items.append(
            evidence_draft(
                "AlphaGenome",
                f"{top['gene_id']}:RNA_SEQ:{tissue}",
                "predicted",
                f"AlphaGenome RNA-seq log fold change (alt vs ref) for {top['gene_name']} in "
                f"{name}: mean {top['mean_raw_score']:+.4f} over {len(top['tracks'])} track(s), "
                f"max |quantile| {top['max_abs_quantile_score']}",
                value=top["mean_raw_score"],
                unit="log fold change, alt vs ref (RNA-seq)",
                model_version=mv,
                tissue=tissue,
            )
        )
    for scorer, genes in outputs["splicing"].items():
        hit = _pick(genes, gene)
        if hit is None or hit["max_abs_raw_score"] is None:
            continue
        items.append(
            evidence_draft(
                "AlphaGenome",
                f"{hit['gene_id']}:{scorer.upper()}"
                + ("" if scorer == "splice_sites" else f":{tissue}"),
                "predicted",
                f"AlphaGenome {scorer.replace('_', ' ')} score for {hit['gene_name']}"
                + ("" if scorer == "splice_sites" else f" in {name}")
                + f": max |score| {hit['max_abs_raw_score']}, max |quantile| "
                f"{hit['max_abs_quantile_score']}",
                value=hit["max_abs_raw_score"],
                unit=f"AlphaGenome {scorer} variant score (max absolute over tracks)",
                model_version=mv,
                tissue=None if scorer == "splice_sites" else tissue,
            )
        )
    acc = outputs["accessibility"]
    if acc is not None and acc["tracks"]:
        best = max(acc["tracks"], key=lambda t: abs(t["raw_score"] or 0.0))
        items.append(
            evidence_draft(
                "AlphaGenome",
                f"{best['output_type']}:{best['track_name']}",
                "predicted",
                f"AlphaGenome {best['output_type']} accessibility change at the variant in "
                f"{acc['tissue_name'] or acc['tissue']}: {best['raw_score']} "
                f"(quantile {best['quantile_score']})",
                value=best["raw_score"],
                unit="difference of log2 summed signal, 501 bp around the variant, alt vs ref",
                model_version=mv,
                tissue=acc["tissue"],
            )
        )
    return items


# --------------------------------------------------------------------------- tool


def score_outputs(
    backend: Backend,
    variant: VariantQuery,
    tissue: str,
    accessibility: str | None,
    gene: str | None,
    liftover_status: str,
    sequence_length: int,
    scores: pd.DataFrame | None = None,
) -> dict[str, Any]:
    """Outputs for one variant and tissue (the computation behind `alphagenome_score`).
    `scores` (a stored tidy table for this variant) skips the model call."""
    base: dict[str, Any] = {
        "query": variant.label(),
        "backend": backend.name,
        "sequence_length": sequence_length,
    }
    if liftover_status != "ok":
        return {
            **base,
            "status": "not_covered",
            "reason": f"liftover_status is {liftover_status!r}; only 'ok' GRCh38 calls are scored",
            "evidence": [],
        }
    table = scores if scores is not None else backend.score(variant, sequence_length)
    if not table["ontology_curie"].isin([tissue, accessibility]).any():
        return {
            **base,
            "status": "not_covered",
            "reason": (
                f"AlphaGenome returned no track for {tissue} at this variant (a term without "
                "tracks, or no gene in the scored window and no accessibility track)"
            ),
            "evidence": [],
        }
    out = summarise(table, tissue, accessibility, gene, backend.model_version())
    return {**base, **out}


def release_source(backend: Backend) -> str:
    """The release (tools/releases.yaml) behind a backend: the hosted API, or the published
    weights (local model, and stored scores from it)."""
    return "alphagenome_api" if backend.name == "api" else "alphagenome_weights"


def tool_version(backend: Backend, sequence_length: int) -> str:
    return f"{TOOL}/{CODE_VERSION}+{backend.name}:{backend.model_version()}+L{sequence_length}"


def tool_inputs(
    variant: VariantQuery,
    tissue: str,
    accessibility_tissue: str | None,
    gene: str | None,
    backend: str,
    liftover_status: str,
    sequence_length: int,
) -> dict[str, Any]:
    return {
        "variant": variant.model_dump(),
        "tissue": tissue,
        "accessibility_tissue": accessibility_tissue,
        "gene": gene,
        "backend": backend,
        "liftover_status": liftover_status,
        "sequence_length": sequence_length,
    }


def alphagenome_score(
    ctx: ToolContext,
    variant: VariantQuery,
    tissue: str,
    gene: str | None = None,
    backend: str | Backend = "api",
    accessibility_tissue: str | None = None,
    liftover_status: str = "ok",
    sequence_length: int = DEFAULT_SEQUENCE_LENGTH,
) -> ToolResult:
    """AlphaGenome predictions for one variant in one tissue (UBERON / CL term).

    `accessibility_tissue` defaults to `tissue`; `gene` puts that gene first and picks it for
    the evidence items. Calls whose liftover status is not `ok` are not_covered.
    """
    be = get_backend(backend)
    acc = accessibility_tissue or tissue
    return run_tool(
        ctx,
        TOOL,
        tool_version(be, sequence_length),
        tool_inputs(variant, tissue, acc, gene, be.name, liftover_status, sequence_length),
        lambda: score_outputs(be, variant, tissue, acc, gene, liftover_status, sequence_length),
        model_version=be.model_version(),
        extra_sources=[release_source(be)],
    )
