"""dega-multiverse adapter: hextile niches with Celldega."""

import numpy as np
import pandas as pd

import dmv_helper

ctx = dmv_helper.start()

import celldega as dega  # noqa: E402
import geopandas as gpd  # noqa: E402
import scanpy as sc  # noqa: E402
from anndata import AnnData  # noqa: E402

adata = ctx.load_input()
xy = np.asarray(adata.obsm["spatial"], dtype=float)


def compose(params):
    """Hexagons, their composition of the category, and each cell's hexagon."""
    category = params["category"]
    hexes = dega.nbhd.generate_hextile(adata, diameter=float(params["diameter"]))
    nbp = dega.nbhd.calc_nbhd_by_pop(adata, hexes, category=category, min_cells=int(params["min_cells"]))
    points = gpd.GeoDataFrame(geometry=gpd.points_from_xy(xy[:, 0], xy[:, 1]), index=adata.obs_names.astype(str))
    joined = points.sjoin(hexes[["name", "geometry"]].reset_index(drop=True), how="left", predicate="within")
    membership = joined.loc[~joined.index.duplicated(keep="first"), "name"].reindex(points.index)
    return {
        "X": np.asarray(nbp.X, dtype=np.float32),
        "hexes": np.asarray(nbp.obs_names.astype(str)),
        "membership": membership.to_numpy(dtype=object),
        "n_hexes_total": int(len(hexes)),
    }


def run_one(analysis):
    p = analysis.params
    comp = ctx.cached(analysis, "compose", lambda: compose(p))
    X = comp["X"]
    if X.shape[0] < 3:
        raise RuntimeError(f"only {X.shape[0]} hexagons have at least {p['min_cells']} cells; lower diameter or min_cells")

    def pca():
        n = max(1, min(int(p["n_comps"]), X.shape[1] - 1, X.shape[0] - 1))
        a = AnnData(X=X.copy())
        sc.pp.pca(a, n_comps=n, random_state=0)
        return np.asarray(a.obsm["X_pca"], dtype=np.float32)

    pcs = ctx.cached(analysis, "pca", pca)

    def neighbors():
        a = AnnData(obsm={"X_pca": pcs}, obs={"_": np.zeros(pcs.shape[0])})
        ctx.neighbors(a, n_neighbors=max(2, min(int(p["n_neighbors"]), pcs.shape[0] - 1)), use_rep="X_pca", random_state=0)
        return a.obsp["connectivities"].tocsr()

    conn = ctx.cached(analysis, "neighbors", neighbors)

    membership = pd.Series(comp["membership"], index=adata.obs_names.astype(str))

    def cluster(resolution):
        a = AnnData(obs={"_": np.zeros(conn.shape[0])})
        sc.tl.leiden(a, resolution=float(resolution), adjacency=conn, flavor="igraph", n_iterations=2,
                     directed=False, random_state=int(p["seed"]), key_added="niche")
        # labels are counted on cells (what is written), not on hexagons
        return membership.map(pd.Series(a.obs["niche"].to_numpy(), index=comp["hexes"]))

    cell_labels, info = ctx.search_n_labels(analysis, cluster)
    ctx.write_labels(
        analysis,
        cell_labels,
        info=info,
        unlabeled_reason=f"outside the hexagons with at least {p['min_cells']} cells",
        n_hexes=int(X.shape[0]),
        n_hexes_total=comp["n_hexes_total"],
    )


raise SystemExit(ctx.run(run_one))
