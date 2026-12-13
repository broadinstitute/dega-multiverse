"""A small synthetic spatial dataset for tests, examples and ``env check --smoke``.

Cells sit on a square of tissue split into vertical bands (the "regions", the
ground-truth domains). Each region has its own mix of cell types, and each cell
type its own marker genes, so clustering finds cell types and spatial methods
find regions.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
from scipy import sparse

if TYPE_CHECKING:
    from anndata import AnnData


def make_dataset(
    n_cells: int = 3000,
    n_genes: int = 200,
    n_regions: int = 4,
    n_types: int = 6,
    side_um: float = 1000.0,
    seed: int = 0,
) -> AnnData:
    """Integer counts in ``X``, µm coordinates in ``obsm["spatial"]``, and
    ``obs["cell_type"]``, ``obs["region"]`` and ``obs["cluster"]`` (cell type, as a
    stand-in for an existing clustering)."""
    from anndata import AnnData

    rng = np.random.default_rng(seed)
    xy = rng.uniform(0, side_um, size=(n_cells, 2))
    region = np.minimum((xy[:, 0] / side_um * n_regions).astype(int), n_regions - 1)

    # each region favors a few cell types
    mix = rng.dirichlet(np.full(n_types, 0.4), size=n_regions)
    cell_type = np.array([rng.choice(n_types, p=mix[r]) for r in region])

    # each type has marker genes; a shared background for everything else
    base = rng.gamma(0.6, 0.4, size=n_genes)
    profiles = np.tile(base, (n_types, 1))
    markers_per_type = max(3, n_genes // (n_types * 3))
    for t in range(n_types):
        markers = rng.choice(n_genes, size=markers_per_type, replace=False)
        profiles[t, markers] += rng.gamma(4.0, 1.5, size=markers_per_type)
    # a regional signal, so spatial methods have something beyond cell types
    regional = rng.gamma(0.5, 0.5, size=(n_regions, n_genes))
    library = rng.lognormal(mean=np.log(150), sigma=0.3, size=n_cells)
    means = profiles[cell_type] + 0.5 * regional[region]
    means = means / means.sum(axis=1, keepdims=True) * library[:, None]
    counts = rng.poisson(means).astype(np.float32)

    names = [f"cell_{i:05d}" for i in range(n_cells)]
    obs = pd.DataFrame(
        {
            "cell_type": pd.Categorical([f"type_{t}" for t in cell_type]),
            "region": pd.Categorical([f"region_{r}" for r in region]),
        },
        index=names,
    )
    obs["cluster"] = obs["cell_type"].cat.rename_categories(lambda c: c.replace("type_", ""))
    var = pd.DataFrame(index=[f"gene_{g:04d}" for g in range(n_genes)])
    return AnnData(X=sparse.csr_matrix(counts), obs=obs, var=var, obsm={"spatial": xy})
