"""A deterministic stand-in for AlphaGenome's DnaModel, for tests and offline dry runs
(`veritum alphagenome score --backend mock`). Its scores are a hash of the variant, not
predictions; they are labeled "mock" in the tool version and never reach a released report."""

from __future__ import annotations

import hashlib
from typing import Any

import numpy as np
import pandas as pd


class MockModel:
    """A deterministic stand-in for AlphaGenome's DnaModel (tests, local code path).

    Returns, for every scorer, AnnData scores shaped like the real ones: gene-centric scorers
    get one row per gene (two genes) and two tracks per tissue term; center-mask scorers one
    row; values are a hash of the variant, so reruns are identical."""

    def __init__(self, terms: tuple[str, ...] = ("UBERON:0002107", "CL:0000236")) -> None:
        self.terms = terms
        self.calls = 0

    def score_variant(
        self, interval: Any, variant: Any, variant_scorers: Any = (), **_: Any
    ) -> list[Any]:
        import anndata

        self.calls += 1
        seed = int(hashlib.sha256(str(variant).encode()).hexdigest()[:8], 16)
        rng = np.random.default_rng(seed)
        out = []
        for scorer in variant_scorers:
            name = scorer.requested_output.name
            gene_centric = name in (
                "RNA_SEQ",
                "SPLICE_SITES",
                "SPLICE_SITE_USAGE",
                "SPLICE_JUNCTIONS",
            )
            if name == "SPLICE_SITES":
                var = pd.DataFrame({"name": ["donor", "acceptor"], "strand": ["+", "+"]})
            else:
                var = pd.DataFrame(
                    {
                        "name": [f"{t} {name.lower()} {k}" for t in self.terms for k in (1, 2)],
                        "strand": ["."] * (2 * len(self.terms)),
                        "ontology_curie": [t for t in self.terms for _ in (1, 2)],
                        "biosample_name": [f"biosample {t}" for t in self.terms for _ in (1, 2)],
                    }
                )
            if gene_centric:
                obs = pd.DataFrame(
                    {
                        "gene_id": ["ENSG00000000001.1", "ENSG00000000002.1"],
                        "strand": ["+", "+"],
                        "gene_name": ["GENEA", "GENEB"],
                        "gene_type": ["protein_coding", "protein_coding"],
                    }
                )
                if name == "SPLICE_JUNCTIONS":
                    obs["junction_Start"] = [100, 200]
                    obs["junction_End"] = [150, 260]
            else:
                obs = pd.DataFrame()
            n_obs = max(len(obs), 1)
            x = rng.normal(0, 0.5, size=(n_obs, len(var))).astype(np.float32)
            var.index = [str(v) for v in range(len(var))]
            obs.index = [str(v) for v in range(len(obs))]
            adata = anndata.AnnData(X=x, obs=obs if len(obs) else None, var=var)
            adata.layers["quantiles"] = np.tanh(x)
            adata.uns["interval"] = interval
            adata.uns["variant"] = variant
            adata.uns["variant_scorer"] = scorer
            out.append(adata)
        return out
