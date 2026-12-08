"""`veritum alphagenome ...`: tissue map check and single scores. Heavy imports happen inside
the commands."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Annotated

import pandas as pd
import typer

from veritum import paths
from veritum.tools.alphagenome import (
    DEFAULT_SEQUENCE_LENGTH,
    ApiBackend,
    Backend,
    LocalBackend,
)
from veritum.tools.base import ToolContext

alphagenome_app = typer.Typer(
    help="AlphaGenome scoring: tissue map check and single scores.",
    no_args_is_help=True,
)
DataDir = Annotated[Path, typer.Option(help="Data directory (gitignored).")]
DEFAULT_DATA_DIR = paths.data_dir()  # configs/paths.yaml or $VERITUM_DATA_DIR
AG_DIR = "processed/alphagenome"


def make_backend(
    backend: str,
    requests_per_minute: float = 60.0,
    checkpoint: Path | None = None,
    reference_dir: Path | None = None,
    weights: str | None = None,
) -> Backend:
    if backend == "api":
        return ApiBackend(requests_per_minute=requests_per_minute)
    if backend == "local":
        return LocalBackend(checkpoint=checkpoint, reference_dir=reference_dir, weights=weights)
    if backend == "mock":
        from veritum.tools.alphagenome_mock import MockModel

        return LocalBackend(model=MockModel(), weights="mock", name="mock")
    raise typer.BadParameter(f"backend must be api, local or mock, not {backend!r}")


Checkpoint = Annotated[
    Path | None, typer.Option(help="local: downloaded AlphaGenome weights directory.")
]
ReferenceDir = Annotated[
    Path | None, typer.Option(help="local: directory with the AlphaGenome reference files.")
]
Weights = Annotated[
    str | None, typer.Option(help="local: weights version label (default: from --checkpoint).")
]
Rpm = Annotated[float, typer.Option(help="api: requests per minute.")]
Length = Annotated[int, typer.Option(help="Sequence length (bp) centered on the variant.")]


@alphagenome_app.command("tissues")
def tissues(data_dir: DataDir = DEFAULT_DATA_DIR) -> None:
    """Check tools/tissues.yaml against the model's track metadata (API) and list unmatched
    cancer types. Saves the metadata to data/processed/alphagenome/track_metadata.parquet."""
    from alphagenome.models import dna_client

    from veritum.tools.alphagenome import check_tissue_map, load_api_key, unmatched_types

    model = dna_client.create(load_api_key())
    meta = model.output_metadata()
    frames = []
    for out in ("RNA_SEQ", "SPLICE_SITE_USAGE", "SPLICE_JUNCTIONS", "DNASE", "ATAC"):
        df = getattr(meta, out.lower())
        frames.append(
            df[["name", "ontology_curie", "biosample_name", "biosample_type"]].assign(
                output_type=out
            )
        )
    tracks = pd.concat(frames, ignore_index=True)
    path = data_dir / AG_DIR / "track_metadata.parquet"
    path.parent.mkdir(parents=True, exist_ok=True)
    tracks.to_parquet(path, index=False)
    rows = check_tissue_map(tracks)
    bad = [r for r in rows if r["tissue"] and r["missing_tracks"]]
    no_acc = [r for r in rows if r["tissue"] and not r["accessibility_tissue"]]
    for r in rows:
        typer.echo(
            f"{r['system']:9} {r['cancer_type']:20} {r['tissue'] or '-':15} "
            f"{r['tissue_name'] or '-':32} acc={r['accessibility_tissue'] or '-'}"
        )
    observed = {
        "tcga": set(pd.read_parquet(data_dir / "processed/tcga_samples.parquet")["cancer_type"]),
        "pcawg": set(pd.read_parquet(data_dir / "processed/pcawg_donors.parquet")["histology"]),
    }
    cleaned = {k: {str(t) for t in v if isinstance(t, str) and t} for k, v in observed.items()}
    for system, types in unmatched_types(cleaned).items():
        typer.echo(f"unmatched {system} types ({len(types)}): {', '.join(types) or 'none'}")
    typer.echo(f"mapped terms missing RNA-seq/splicing tracks: {len(bad)}")
    typer.echo(
        "types with no accessibility track: "
        + (", ".join(f"{r['system']}:{r['cancer_type']}" for r in no_acc) or "none")
    )
    if bad:
        raise typer.Exit(1)


@alphagenome_app.command("score")
def score(
    chrom: str,
    pos: int,
    ref: str,
    alt: str,
    tissue: Annotated[str | None, typer.Option(help="UBERON / CL term.")] = None,
    cancer_type: Annotated[str | None, typer.Option(help="Map a cancer type to a tissue.")] = None,
    gene: Annotated[str | None, typer.Option()] = None,
    backend: Annotated[str, typer.Option(help="api, local or mock")] = "api",
    sequence_length: Length = DEFAULT_SEQUENCE_LENGTH,
    data_dir: DataDir = DEFAULT_DATA_DIR,
) -> None:
    """Score one variant (MAF-style GRCh38 alleles) and print the tool outputs as JSON."""
    from veritum.tools.alphagenome import alphagenome_score, tissue_for_cancer_type
    from veritum.tools.variants import VariantQuery

    acc = None
    if tissue is None:
        if cancer_type is None:
            raise typer.BadParameter("give --tissue or --cancer-type")
        choice = tissue_for_cancer_type(cancer_type)
        if choice.tissue is None:
            raise typer.BadParameter(f"no tissue mapped for {cancer_type}")
        tissue = choice.tissue
        acc = _accessibility(data_dir, choice.terms)
    result = alphagenome_score(
        ToolContext(data_dir=data_dir),
        VariantQuery(chrom=chrom, pos=pos, ref=ref, alt=alt, gene=gene),
        tissue,
        gene=gene,
        backend=make_backend(backend),
        accessibility_tissue=acc,
        sequence_length=sequence_length,
    )
    typer.echo(json.dumps({"tool_call_id": result.call.id, **result.outputs}, indent=2))


def _accessibility(data_dir: Path, terms: tuple[str, ...]) -> str | None:
    path = data_dir / AG_DIR / "track_metadata.parquet"
    if not path.is_file():
        return terms[0] if terms else None
    meta = pd.read_parquet(path)
    have = set(meta.loc[meta["output_type"].isin(["DNASE", "ATAC"]), "ontology_curie"])
    return next((t for t in terms if t in have), terms[0] if terms else None)
