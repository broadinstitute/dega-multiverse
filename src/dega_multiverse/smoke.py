"""Smoke runs: every analysis of the plan on a small, contiguous spatial crop.

``mv.run(smoke=True)`` runs the plan in ``<workdir>/smoke``, its own multiverse
whose input is the ``n`` elements nearest the tissue's median point (a square
window, so spatial neighborhoods stay intact, unlike a random sample), with each
method's ``[smoke]`` parameter overrides (fewer epochs, smaller grids).
"""

from __future__ import annotations

import shutil
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from anndata import AnnData

    from dega_multiverse.plan import Multiverse

SMOKE_DIR = "smoke"
SMOKE_N = 2000


def spatial_crop(adata: AnnData, n: int = SMOKE_N) -> AnnData:
    """The ``n`` elements nearest the median point by Chebyshev distance (a square window)."""
    if adata.n_obs <= n:
        return adata.copy()
    xy = np.asarray(adata.obsm["spatial"], dtype=float)[:, :2]
    center = np.median(xy, axis=0)
    distance = np.abs(xy - center).max(axis=1)
    keep = np.sort(np.argpartition(distance, n - 1)[:n])
    return adata[keep].copy()


def smoke_multiverse(mv: Multiverse, n: int = SMOKE_N) -> Multiverse:
    """The smoke multiverse of ``mv`` (made or refreshed), with the same plan."""
    import anndata

    from dega_multiverse.input import prepare

    info = mv.input_info
    crop = spatial_crop(anndata.read_h5ad(mv.input_path), n)
    smoke = prepare(
        crop,
        mv.workdir / SMOKE_DIR,
        obs_columns=info.get("obs_columns", []),
        element_type=info.get("element_type", "cell"),
        um_per_unit=1.0,  # the input is already in µm
        provenance=f"smoke crop: {crop.n_obs} elements nearest the median point of input {mv.input_hash[:12]}",
        overwrite=True,
    )
    if mv.plan_path.exists():
        shutil.copyfile(mv.plan_path, smoke.plan_path)
    return smoke
