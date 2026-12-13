"""dega-multiverse adapter: SpaGCN on square bins of cells.

Cells are summed into ``bin_um`` bins (SpaGCN's dense n x n matrices don't fit
for ~100k cells); SpaGCN runs on the bins as in its tutorial and each cell
takes its bin's domain. The label-count search reruns only the clustering
(Louvain initialization, DEC training, refinement) for each resolution; the
bins, the graph (l) and the PCA are computed once.
"""

import contextlib
import io
import os
import random
import re
import time

import numpy as np
import pandas as pd

import dmv_helper

ctx = dmv_helper.start()
os.environ.setdefault("MPLBACKEND", "Agg")  # SpaGCN imports matplotlib.pyplot

import torch  # noqa: E402 - after start(), so argument errors come fast

ctx.set_torch_threads()

import scanpy as sc  # noqa: E402
import scipy.sparse as sp  # noqa: E402
import SpaGCN as spg  # noqa: E402
from anndata import AnnData  # noqa: E402
from sklearn.decomposition import PCA  # noqa: E402
from SpaGCN.models import simple_GC_DEC  # noqa: E402

adata = ctx.load_input()
xy = np.asarray(adata.obsm["spatial"], dtype=float)[:, :2]
counts = sp.csr_matrix(adata.X, dtype=np.float32)
REFINE_NEIGHBORS = {"square": 4, "hexagon": 6}  # as spg.refine
N_NEAREST = 1 + max(REFINE_NEIGHBORS.values())


def quiet(fn, *args, **kwargs):
    """Call an upstream function without its prints in the log: (result, printed text)."""
    buffer = io.StringIO()
    with contextlib.redirect_stdout(buffer):
        result = fn(*args, **kwargs)
    return result, buffer.getvalue()


def make_bins(params):
    """The elements (bins, or cells when bin_um = 0), preprocessed as in the SpaGCN tutorial."""
    size = float(params["bin_um"])
    if size > 0:
        bins = dmv_helper.bin_elements(xy, size)
        X, index, coords, per_bin = bins.aggregate(counts), bins.index, bins.center, bins.counts
        names = bins.names
    else:
        X, index, coords = counts.copy(), np.arange(len(xy)), xy
        per_bin, names = np.ones(len(xy), dtype=np.int64), adata.obs_names.to_numpy(dtype=str)
    n = X.shape[0]
    if n > int(params["max_bins"]):
        raise RuntimeError(
            f"{n} elements is more than max_bins={params['max_bins']}: SpaGCN's dense n x n "
            f"matrices would take {4 * n * n / 1e9:.1f} GB each; raise bin_um (or max_bins)"
        )
    a = AnnData(X=sp.csr_matrix(X, dtype=np.float32))
    a.var_names = adata.var_names.astype(str)
    a.var_names_make_unique()
    n_genes = a.n_vars
    spg.prefilter_genes(a, min_cells=int(params["min_cells"]))  # tutorial: min_cells=3
    spg.prefilter_specialgenes(a)  # drops ERCC* and MT-* genes
    # tutorial: sc.pp.normalize_per_cell(adata), which scales to the median total
    # but drops elements without counts; normalize_total scales the same, keeping them
    sc.pp.normalize_total(a)
    sc.pp.log1p(a)
    return {
        "X": a.X,
        "index": index,
        "coords": np.asarray(coords, dtype=float),
        "names": names,
        "per_bin": per_bin,
        "n_genes_in": int(n_genes),
        "n_genes_used": int(a.n_vars),
        "n_empty": int((np.asarray(X.sum(axis=1)).ravel() == 0).sum()),
    }


def nearest_elements(adj, k=N_NEAREST, chunk=512):
    """Each element's k nearest elements (itself first), in the order spg.refine sorts them.

    spg.refine sorts each row of the distance matrix with pandas'
    ``sort_values`` (numpy quicksort argsort); the same argsort here gives the
    same neighbours, ties included, once instead of at every resolution.
    """
    n = adj.shape[0]
    k = min(k, n)
    out = np.empty((n, k), dtype=np.int64)
    for start in range(0, n, chunk):
        out[start : start + chunk] = np.argsort(adj[start : start + chunk], axis=1, kind="quicksort")[:, :k]
    return out


def make_graph(elements, params):
    """l from p (spg.search_l), the Gaussian kernel SpaGCN.train builds, and the refinement neighbours."""
    coords = elements["coords"].astype(np.float32)
    adj, _ = quiet(spg.calculate_adj_matrix, x=coords[:, 0], y=coords[:, 1], histology=False)
    p = float(params["p"])
    length, printed = quiet(spg.search_l, p, adj, start=0.01, end=1000, tol=0.01, max_run=100)
    if length is None:
        last = printed.strip().splitlines()[-1] if printed.strip() else ""
        raise RuntimeError(f"spg.search_l found no l for p={p}: {last}")
    length = float(length)  # SpaGCN's l: the kernel width, in µm
    p_found = float(spg.calculate_p(adj, length))
    nearest = nearest_elements(adj)
    # SpaGCN.train: adj_exp = np.exp(-1 * (adj**2) / (2 * (l**2))), done in place
    np.square(adj, out=adj)
    adj *= -1
    adj /= 2 * (length**2)
    np.exp(adj, out=adj)
    return {"l": length, "p_found": p_found, "adj_exp": adj, "nearest": nearest}


def make_pca(elements, params):
    """SpaGCN.train's PCA of the dense matrix.

    The tutorial seeds numpy right before ``train``, whose first step is this PCA,
    so ``random_state=seed`` gives the same embedding.
    """
    X = elements["X"].toarray()
    n = min(int(params["num_pcs"]), *X.shape)
    pca = PCA(n_components=n, random_state=int(params["seed"]))
    pca.fit(X)
    return np.asarray(pca.transform(X), dtype=np.float32), n


def refine(pred, nearest, shape):
    """spg.refine's rule, vectorized: an element takes the label held by more than
    half of its ``k`` nearest neighbours when fewer than half share its own label
    (k = 4 for "square", 6 for "hexagon"; the element itself is among the k + 1)."""
    k = REFINE_NEIGHBORS[shape]
    nb = pred[nearest[:, : k + 1]]
    own = (nb == pred[:, None]).sum(axis=1)
    support = (nb[:, :, None] == nb[:, None, :]).sum(axis=2)
    best = support.argmax(axis=1)
    rows = np.arange(len(pred))
    change = (own < k / 2) & (support[rows, best] > k / 2)
    out = pred.copy()
    out[change] = nb[rows, best][change]
    return out


def train(embed, adj_exp, res, params):
    """One SpaGCN fit and predict at resolution ``res``, seeded as in the tutorial.

    Same calls as ``SpaGCN.train`` / ``SpaGCN.predict`` (simple_GC_DEC, Adam,
    Louvain initialization on the convolved features with 10 neighbours), with
    the PCA and the kernel computed once instead of for every resolution.
    """
    seed = int(params["seed"])
    random.seed(seed)
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = simple_GC_DEC(embed.shape[1], embed.shape[1])
    adj_t = torch.from_numpy(adj_exp)  # no copy: SpaGCN wraps it with torch.FloatTensor
    _, printed = quiet(
        model.fit,
        embed,
        adj_t,
        lr=float(params["lr"]),
        max_epochs=int(params["max_epochs"]),
        weight_decay=0,
        opt="admin",
        init_spa=True,
        init="louvain",
        n_neighbors=10,
        n_clusters=None,
        res=float(res),
        tol=float(params["tol"]),
    )
    with torch.no_grad():
        _, q = model.predict(embed, adj_t)
    pred = torch.argmax(q, dim=1).cpu().numpy()
    stopped = re.search(r"Total epoch:\s*(\d+)", printed)
    return pred, {
        "n_louvain_init": int(model.n_clusters),
        "epochs": int(stopped.group(1)) + 1 if stopped else int(params["max_epochs"]),
        "converged": bool(stopped),
    }


def run_one(analysis):
    p = analysis.params
    shape = str(p["refine"])
    if shape not in (*REFINE_NEIGHBORS, "none"):
        raise ValueError(f"refine must be one of {[*REFINE_NEIGHBORS, 'none']}, not {shape!r}")
    elements = ctx.cached(analysis, "bins", lambda: make_bins(p))
    graph = ctx.cached(analysis, "graph", lambda: make_graph(elements, p))
    embed, n_pcs = ctx.cached(analysis, "pca", lambda: make_pca(elements, p))
    tried = {}

    def cluster(res):
        res = float(res)
        ctx.progress(analysis, f"train res={res:.4g}")
        start = time.time()
        pred, info = train(embed, graph["adj_exp"], res, p)
        refined = pred if shape == "none" else refine(pred, graph["nearest"], shape)
        tried[res] = {
            **info,
            "seconds": round(time.time() - start, 1),
            "n_labels_unrefined": int(len(np.unique(pred))),
            "n_refined": int((refined != pred).sum()),
            "pred": pred,
            "refined": refined,
        }
        print(f"[spagcn] res={res:.5g}: {info['n_louvain_init']} Louvain clusters, {tried[res]['n_labels_unrefined']} "
              f"after {info['epochs']} epochs, {len(np.unique(refined))} after refinement ({tried[res]['seconds']} s)", flush=True)
        return refined[elements["index"]]  # each cell takes its bin's label

    labels, info = ctx.search_n_labels(analysis, cluster)
    chosen = tried[float(info["search_value"])]

    size = float(p["bin_um"])
    notes = analysis.notes
    if size > 0:
        notes.append(f"runs on {size:g} µm square bins (summed counts, at the squares' centres); each cell takes its bin's label")
    notes.append("no histology image: the graph uses positions only (calculate_adj_matrix histology=False)")
    notes.append("normalize_total (median scaling) instead of the tutorial's normalize_per_cell, which drops elements without counts")
    if elements["n_empty"]:
        notes.append(f"{elements['n_empty']} bins have no counts after the gene filters (kept, all zeros)")
    if n_pcs < int(p["num_pcs"]):
        notes.append(f"num_pcs lowered to {n_pcs} (the matrix is {elements['X'].shape[0]} x {elements['X'].shape[1]})")
    notes.append("PCA and the kernel exp(-d^2/2l^2) computed once and shared by every resolution (SpaGCN.train recomputes them; same values)")
    if info["count_mode"] == "search":
        notes.append("n_labels: bisection over res, each step a full fit and refinement, counted after refinement (instead of spg.search_res)")
    if shape != "none":
        notes.append(f"refinement: spg.refine's rule (shape {shape!r}), vectorized with the same neighbours")
    if not chosen["converged"]:
        notes.append(f"training stopped at max_epochs={p['max_epochs']} before the tolerance was reached")

    table = pd.DataFrame(
        {
            "bin": elements["names"],
            "x": elements["coords"][:, 0],
            "y": elements["coords"][:, 1],
            "n_cells": elements["per_bin"],
            "label": chosen["refined"].astype(str),
            "label_unrefined": chosen["pred"].astype(str),
        }
    )
    table.to_parquet(analysis.out_dir / "bins.parquet", index=False)
    counts_per_bin = np.asarray(elements["per_bin"])
    ctx.write_labels(
        analysis,
        labels,
        info=info,
        extras={"bins": {"file": "bins.parquet", "kind": "table"}},
        bin_um=size,
        n_bins=int(len(counts_per_bin)),
        median_cells_per_bin=float(np.median(counts_per_bin)),
        n_genes_used=elements["n_genes_used"],
        n_pcs=n_pcs,
        l=graph["l"],
        p_found=graph["p_found"],
        res=float(info["search_value"]),
        n_louvain_init=chosen["n_louvain_init"],
        n_labels_unrefined=chosen["n_labels_unrefined"],
        n_bins_refined=chosen["n_refined"],
        epochs=chosen["epochs"],
        converged=chosen["converged"],
        fit_seconds=chosen["seconds"],
    )


raise SystemExit(ctx.run(run_one))
