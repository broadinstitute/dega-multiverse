"""dega-multiverse adapter: Points2Regions, with cells as synthetic points.

Each cell becomes one point per count of the selected genes, at the cell's
position; Points2Regions clusters the points and each cell takes its points'
label (they share one pixel, so one label; checked, with a majority vote as the
fallback).
"""

import numpy as np

import dmv_helper

ctx = dmv_helper.start()

import points2regions  # noqa: E402 - after start(), so argument errors come fast
import points2regions._points2regions as p2r_impl  # noqa: E402
import scanpy as sc  # noqa: E402
import scipy.sparse as sp  # noqa: E402
from anndata import AnnData  # noqa: E402

adata = ctx.load_input()
xy_cells = np.asarray(adata.obsm["spatial"], dtype=np.float64)[:, :2]
counts = sp.csr_matrix(adata.X)
INT32_MAX = np.iinfo(np.int32).max


def int32_indices(m):
    """``m`` with int32 indices when they fit (scikit-learn's KMeans refuses int64 ones).

    Returns:
        The matrix (changed in place) and whether it was downcast.
    """
    if m.indices.dtype == np.int32 and m.indptr.dtype == np.int32:
        return m, False
    if m.nnz > INT32_MAX or max(m.shape) > INT32_MAX:
        raise RuntimeError(f"the feature matrix has {m.nnz} entries, too many for scikit-learn's KMeans (int32 indices)")
    m.indices = m.indices.astype(np.int32)
    m.indptr = m.indptr.astype(np.int32)
    return m, True


class _Int32Sparse:
    """``scipy.sparse`` as Points2Regions' module sees it, with ``vstack`` giving int32 indices.

    ``Points2Regions._cluster`` stacks the pixel features with ``sp.vstack`` and
    fits MiniBatchKMeans, which accepts only int32 indices. Some scipy releases
    give the stack int64 indices (the reference run failed this way); scipy
    1.17 downcasts by itself, so this is a guard. Only the points2regions module
    is affected, not scipy.
    """

    downcasts = 0

    def __getattr__(self, name):
        return getattr(sp, name)

    def vstack(self, blocks, *args, **kwargs):
        stacked, changed = int32_indices(sp.vstack(blocks, *args, **kwargs))
        _Int32Sparse.downcasts += int(changed)
        return stacked


p2r_impl.sp = _Int32Sparse()


def hvg(params):
    """The genes whose counts become points: the top highly variable genes, or every gene."""
    n_top = int(params["n_top_genes"] or 0)
    if not 0 < n_top < adata.n_vars:
        return np.arange(adata.n_vars)
    a = AnnData(X=counts.astype(np.float32))
    sc.pp.normalize_total(a, target_sum=1e4)
    sc.pp.log1p(a)
    sc.pp.highly_variable_genes(a, n_top_genes=n_top)  # flavor "seurat", as in the leiden adapter
    return np.flatnonzero(a.var["highly_variable"].to_numpy())


def make_points(genes, notes):
    """One point per count: (xy, gene label, points per cell), cell by cell."""
    sub = counts[:, genes].tocsr()
    sub.sum_duplicates()
    values = sub.data
    if (values < 0).any():
        raise ValueError("X has negative values; Points2Regions needs counts")
    reps = np.rint(values).astype(np.int64)
    if not np.array_equal(reps, values):
        notes.append("X is not integer: counts were rounded to make points")
    rows = np.repeat(np.arange(sub.shape[0]), np.diff(sub.indptr))
    per_cell = np.bincount(rows, weights=reps, minlength=sub.shape[0]).astype(np.int64)
    cell_of_point = np.repeat(rows, reps)  # sorted by cell: a cell's points are contiguous
    gene_of_point = np.repeat(sub.indices.astype(np.int32), reps)
    return xy_cells[cell_of_point].astype(np.float32), gene_of_point, per_cell


def features(genes, params):
    """Points2Regions with its features extracted (the expensive, cluster-independent part)."""
    notes = []
    xy, labels, per_cell = make_points(genes, notes)
    if len(xy) == 0:
        raise RuntimeError("no counts in the selected genes")
    width = float(params["pixel_width"])
    smoothing = float(params["smoothing_um"]) / width  # upstream: in pixels
    model = points2regions.Points2Regions(xy, labels, pixel_width=width, pixel_smoothing=smoothing)
    del xy, labels
    result = model._results["id"]
    dtype = str(result["features"].indices.dtype)
    result["features"], changed = int32_indices(result["features"])  # kmeans.predict sees these too
    return {
        "model": model,
        "per_cell": per_cell,
        "notes": notes,
        "info": {
            "n_points": int(per_cell.sum()),
            "n_genes_used": int(len(genes)),
            "n_pixels": int(result["features"].shape[0]),
            "features_nnz": int(result["features"].nnz),
            "features_index_dtype": dtype,
            "features_downcast_int32": changed,
            "pixel_smoothing": smoothing,
        },
    }


def cell_labels(per_marker, per_cell):
    """Each cell's label from its points' labels: (labels, cells whose points disagree).

    A cell's points share one position, so one pixel and one label; that is
    checked, with a majority vote as the fallback. Label -1 (a background pixel,
    below ``min_num_pts_per_pixel``) leaves the cell unlabeled.
    """
    has = per_cell > 0
    starts = np.concatenate([[0], np.cumsum(per_cell)[:-1]])[has]
    first = per_marker[starts]
    mixed = 0
    if not np.array_equal(per_marker, np.repeat(first, per_cell[has])):
        cells = np.repeat(np.arange(int(has.sum())), per_cell[has])
        codes, index = np.unique(per_marker, return_inverse=True)
        table = sp.csr_matrix((np.ones(len(cells)), (cells, index)), shape=(int(has.sum()), len(codes)))
        first = codes[np.asarray(table.argmax(axis=1)).ravel()]
        mixed = int((np.diff(table.indptr) > 1).sum())
    labels = np.full(len(per_cell), None, dtype=object)
    keep = first >= 0
    labels[np.flatnonzero(has)[keep]] = first[keep]
    return labels, mixed


def run_one(analysis):
    p = analysis.params
    genes = ctx.cached(analysis, "hvg", lambda: hvg(p))
    feat = ctx.cached(analysis, "features", lambda: features(genes, p))
    model, per_cell = feat["model"], feat["per_cell"]
    extra = {}

    def cluster(num_clusters):
        k = int(num_clusters)
        if k < 2:
            raise ValueError(f"num_clusters must be at least 2, not {k}")
        _Int32Sparse.downcasts = 0
        model.fit(num_clusters=k, seed=int(p["seed"]))
        labels, mixed = cell_labels(model.predict("marker"), per_cell)
        extra.update(cells_with_mixed_point_labels=mixed, vstack_downcasts=_Int32Sparse.downcasts)
        return labels

    labels, info = ctx.search_n_labels(analysis, cluster)
    analysis.notes.extend(feat["notes"])
    if extra["cells_with_mixed_point_labels"]:
        analysis.notes.append(f"{extra['cells_with_mixed_point_labels']} cells' points had different labels: majority vote")
    if feat["info"]["features_downcast_int32"] or extra["vstack_downcasts"]:
        analysis.notes.append("feature matrix indices downcast from int64 to int32 for MiniBatchKMeans")
    n_top = int(p["n_top_genes"] or 0)
    if 0 < n_top < adata.n_vars:
        analysis.notes.append(f"cells as synthetic points: one per count of the top {n_top} highly variable genes (scanpy seurat flavor), at the cell's position")
    else:
        analysis.notes.append("cells as synthetic points: one per count of every gene, at the cell's position")
    analysis.notes.append(
        f"smoothing_um={p['smoothing_um']:g} µm with pixel_width={p['pixel_width']:g} µm: "
        f"upstream pixel_smoothing={feat['info']['pixel_smoothing']:g} pixels"
    )
    unlabeled = int((per_cell == 0).sum())
    ctx.write_labels(
        analysis,
        labels,
        info=info,
        unlabeled_reason="no counts in the selected genes (no points)" if unlabeled else None,
        **feat["info"],
        **extra,
        inertia=float(model.inertia) if model.inertia is not None else None,
    )


raise SystemExit(ctx.run(run_one))
