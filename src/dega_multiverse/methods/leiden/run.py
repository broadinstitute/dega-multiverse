"""dega-multiverse adapter: Leiden clustering with scanpy."""

import numpy as np

import dmv_helper

ctx = dmv_helper.start()

import scanpy as sc  # noqa: E402 - after start(), so argument errors come fast
from anndata import AnnData  # noqa: E402

sc.settings.n_jobs = ctx.threads
adata = ctx.load_input()


def pca(params):
    a = adata.copy()
    sc.pp.normalize_total(a, target_sum=float(params["target_sum"]))
    sc.pp.log1p(a)
    n_top = int(params["n_top_genes"] or 0)
    if 0 < n_top < a.n_vars:
        sc.pp.highly_variable_genes(a, n_top_genes=n_top)
        a = a[:, a.var["highly_variable"].to_numpy()].copy()
    if params["scale"]:
        sc.pp.scale(a, max_value=10)
    n_comps = max(2, min(int(params["n_comps"]), a.n_vars - 1, a.n_obs - 1))
    sc.pp.pca(a, n_comps=n_comps, random_state=0)
    return np.asarray(a.obsm["X_pca"], dtype=np.float32)


def neighbors(pcs, params):
    a = AnnData(obsm={"X_pca": pcs}, obs={"_": np.zeros(pcs.shape[0])})
    n = max(2, min(int(params["n_neighbors"]), pcs.shape[0] - 1))
    ctx.neighbors(a, n_neighbors=n, use_rep="X_pca", random_state=0)
    return a.obsp["connectivities"].tocsr()


def run_one(analysis):
    p = analysis.params
    pcs = ctx.cached(analysis, "pca", lambda: pca(p))
    conn = ctx.cached(analysis, "neighbors", lambda: neighbors(pcs, p))

    def cluster(resolution):
        a = AnnData(obs={"_": np.zeros(conn.shape[0])})
        sc.tl.leiden(
            a,
            resolution=float(resolution),
            adjacency=conn,
            flavor="igraph",
            n_iterations=2,
            directed=False,
            random_state=int(p["seed"]),
            key_added="leiden",
        )
        return a.obs["leiden"].to_numpy()

    labels, info = ctx.search_n_labels(analysis, cluster)
    ctx.write_labels(analysis, labels, info=info, n_pcs=int(pcs.shape[1]))


raise SystemExit(ctx.run(run_one))
