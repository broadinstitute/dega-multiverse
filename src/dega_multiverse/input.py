"""Prepare the one input of a multiverse: validate it, write it minimal, hash it.

Every analysis of a multiverse reads the same ``input/input.h5ad``: raw integer
counts (CSR), element centroids in µm (``obsm["spatial"]``), and only the obs
columns that some method needs. The file is kept minimal (plain string names,
categorical obs columns, no nullable dtypes) so that the older anndata versions
pinned in some method environments can read it. ``input.json`` records its
content hash and how it was made.
"""

from __future__ import annotations

import hashlib
import os
import sys
from collections.abc import Sequence
from importlib import metadata
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd
from scipy import sparse

from dega_multiverse.utils import atomic_write_json, now_iso, read_json, sha256_file

if TYPE_CHECKING:
    from anndata import AnnData

    from dega_multiverse.plan import Multiverse

INPUT_DIR = "input"
INPUT_H5AD = "input.h5ad"
INPUT_JSON = "input.json"
ELEMENT_TYPES = ("cell", "bin", "hextile")


def build_input(
    adata: AnnData,
    *,
    counts_layer: str | None = None,
    spatial_key: str = "spatial",
    um_per_unit: float = 1.0,
    obs_columns: Sequence[str] = (),
    element_type: str = "cell",
) -> AnnData:
    """The minimal, validated AnnData that every analysis reads.

    Raises:
        ValueError: if the counts are not non-negative integers, the names are
            not unique, the coordinates are missing or not finite, or an obs
            column is missing.
    """
    from anndata import AnnData

    if element_type not in ELEMENT_TYPES:
        raise ValueError(f"element_type must be one of {ELEMENT_TYPES}, not {element_type!r}")
    if not um_per_unit or um_per_unit <= 0:
        raise ValueError("um_per_unit must be a positive number (µm per coordinate unit)")

    if counts_layer is None:
        matrix = adata.X
        source = "X"
    else:
        if counts_layer not in adata.layers:
            raise ValueError(f"no layer {counts_layer!r}; layers: {list(adata.layers)}")
        matrix = adata.layers[counts_layer]
        source = f"layers[{counts_layer!r}]"
    if matrix is None:
        raise ValueError("the AnnData has no X; pass counts_layer=")
    counts = sparse.csr_matrix(matrix, dtype=np.float32)
    counts.sum_duplicates()
    data = counts.data
    if data.size and (not np.all(np.isfinite(data)) or data.min() < 0):
        raise ValueError(f"{source} must hold non-negative counts")
    if data.size and not np.all(data == np.round(data)):
        raise ValueError(
            f"{source} must hold raw integer counts, but has non-integer values "
            "(normalized or log-transformed?); pass counts_layer= for the raw counts"
        )

    obs_names = pd.Index(adata.obs_names.astype(str))
    var_names = pd.Index(adata.var_names.astype(str))
    if not obs_names.is_unique:
        raise ValueError("obs_names must be unique (they must match the DegaFiles element ids)")
    if not var_names.is_unique:
        raise ValueError("var_names must be unique")

    if spatial_key not in adata.obsm:
        raise ValueError(f"no obsm[{spatial_key!r}] with element centroids; obsm: {list(adata.obsm)}")
    xy = np.asarray(adata.obsm[spatial_key], dtype=float)
    if xy.ndim != 2 or xy.shape[1] < 2:
        raise ValueError(f"obsm[{spatial_key!r}] must have two columns (x, y)")
    xy = xy[:, :2]
    if not np.all(np.isfinite(xy)):
        raise ValueError(f"obsm[{spatial_key!r}] has missing or infinite coordinates")

    obs = pd.DataFrame(index=obs_names)
    for column in obs_columns:
        if column not in adata.obs:
            raise ValueError(f"no obs column {column!r}")
        values = adata.obs[column]
        strings = values.astype(object).where(values.notna(), None)
        strings = strings.map(lambda v: None if v is None else str(v))
        obs[column] = pd.Categorical(strings.to_numpy())

    obsm = {"spatial": xy * float(um_per_unit)}
    if float(um_per_unit) != 1.0:
        obsm["spatial_px"] = xy.copy()

    return AnnData(
        X=counts,
        obs=obs,
        var=pd.DataFrame(index=var_names),
        obsm=obsm,
        uns={"dega_multiverse": {"um_per_unit": float(um_per_unit), "element_type": element_type}},
    )


def input_hash(adata: AnnData, obs_columns: Sequence[str] = ()) -> str:
    """A content hash of the counts, names, coordinates and declared obs columns."""
    digest = hashlib.sha256()
    counts = sparse.csr_matrix(adata.X, dtype=np.float32)
    digest.update(np.asarray(counts.shape, dtype=np.int64).tobytes())
    digest.update(counts.indptr.astype(np.int64).tobytes())
    digest.update(counts.indices.astype(np.int64).tobytes())
    digest.update(counts.data.astype(np.float32).tobytes())
    digest.update("\0".join(adata.obs_names.astype(str)).encode() + b"\1")
    digest.update("\0".join(adata.var_names.astype(str)).encode() + b"\1")
    digest.update(np.ascontiguousarray(adata.obsm["spatial"], dtype=np.float64).tobytes())
    for column in obs_columns:
        values = adata.obs[column]
        text = "\0".join("\x00nan" if pd.isna(v) else str(v) for v in values)
        digest.update(column.encode() + b"\1" + text.encode() + b"\1")
    return digest.hexdigest()


def prepare(
    adata: AnnData | str | os.PathLike,
    workdir: str | os.PathLike,
    *,
    counts_layer: str | None = None,
    spatial_key: str = "spatial",
    um_per_unit: float = 1.0,
    obs_columns: Sequence[str] = (),
    element_type: str = "cell",
    degafiles: str | None = None,
    cell_name_prefix: str | None = None,
    provenance: str | None = None,
    overwrite: bool = False,
) -> Multiverse:
    """Prepare the input of a multiverse in ``workdir`` and return the multiverse.

    Args:
        adata: The dataset (an AnnData, or the path of an ``.h5ad``).
        workdir: The work folder. Its ``input/`` gets ``input.h5ad`` and ``input.json``.
        counts_layer: The layer with raw integer counts (default: ``X``).
        spatial_key: The ``obsm`` key of the element centroids.
        um_per_unit: µm per coordinate unit (e.g. µm per pixel). The input stores µm.
        obs_columns: obs columns some method needs (e.g. a cell-cluster column
            for hextile niches, or a column to import with the ``labels`` method).
        element_type: ``"cell"``, ``"bin"`` or ``"hextile"``.
        degafiles: The dataset's DegaFiles ``base_url``, so Celldega views of the
            results open on the same elements.
        cell_name_prefix: The dataset prefix of the obs names, if any.
        provenance: Where the AnnData came from, in a sentence or two. dega-multiverse
            cannot record code that ran before ``prepare``, so say it here.
        overwrite: Replace a different input already in ``workdir``. Every
            analysis of the old input becomes stale.

    Returns:
        The :class:`~dega_multiverse.Multiverse` of ``workdir``.

    Raises:
        FileExistsError: if ``workdir`` holds a different input and ``overwrite`` is False.
    """
    import anndata

    from dega_multiverse import __version__
    from dega_multiverse.plan import Multiverse

    source = None
    if isinstance(adata, str | os.PathLike):
        path = Path(adata).expanduser().resolve()
        source = {"path": str(path), "sha256": sha256_file(path)}
        adata = anndata.read_h5ad(path)

    obs_columns = list(obs_columns)
    built = build_input(
        adata,
        counts_layer=counts_layer,
        spatial_key=spatial_key,
        um_per_unit=um_per_unit,
        obs_columns=obs_columns,
        element_type=element_type,
    )
    digest = input_hash(built, obs_columns)

    workdir = Path(workdir).expanduser().resolve()
    input_dir = workdir / INPUT_DIR
    existing = read_json(input_dir / INPUT_JSON)
    if existing and existing.get("input_hash") == digest and (input_dir / INPUT_H5AD).exists():
        return Multiverse(workdir)
    if existing and not overwrite:
        raise FileExistsError(
            f"{workdir} already holds a different input (hash {existing.get('input_hash', '?')[:12]}, "
            f"this one {digest[:12]}). A multiverse keeps one input: use another work folder, "
            "or overwrite=True, which makes its analyses stale."
        )

    built.uns["dega_multiverse"]["input_hash"] = digest
    input_dir.mkdir(parents=True, exist_ok=True)
    tmp = input_dir / f".{INPUT_H5AD}.tmp"
    built.write_h5ad(tmp)
    os.replace(tmp, input_dir / INPUT_H5AD)

    info: dict[str, Any] = {
        "input_hash": digest,
        "n_elements": int(built.n_obs),
        "n_genes": int(built.n_vars),
        "element_type": element_type,
        "um_per_unit": float(um_per_unit),
        "obs_columns": obs_columns,
        "created": now_iso(),
        "source": source,
        "prepare_args": {
            "counts_layer": counts_layer,
            "spatial_key": spatial_key,
            "um_per_unit": float(um_per_unit),
            "obs_columns": obs_columns,
            "element_type": element_type,
        },
        "provenance": provenance,
        "degafiles": {"base_url": degafiles, "cell_name_prefix": cell_name_prefix},
        "versions": {
            "dega_multiverse": __version__,
            "anndata": metadata.version("anndata"),
            "python": sys.version.split()[0],
        },
    }
    atomic_write_json(input_dir / INPUT_JSON, info)
    return Multiverse(workdir)
