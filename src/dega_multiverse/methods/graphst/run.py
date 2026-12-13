"""dega-multiverse adapter: GraphST on cells, CPU only.

Stages: ``train`` (GraphST's preprocessing, a sparse spatial kNN graph and GraphST's
own training loop) -> ``pca`` of the embedding (persisted) -> ``neighbors`` (kNN graph)
-> ``leiden`` -> ``refine`` (spatial majority vote). An n_labels target is met by
searching the Leiden resolution; the training is never repeated for it.
"""

import importlib
import time
import warnings
from functools import cache

import numpy as np
import pandas as pd

import dmv_helper

ctx = dmv_helper.start()

# GraphST.train's tqdm bar has no description: report it as "train epochs".
ctx.capture_tqdm("train epochs")

import scanpy as sc  # noqa: E402 - after start(), so argument errors come fast
import scipy.sparse as sp  # noqa: E402
import torch  # noqa: E402

ctx.set_torch_threads()

import torch.nn.functional as F  # noqa: E402
from anndata import AnnData  # noqa: E402
from GraphST.GraphST import GraphST  # noqa: E402
from GraphST.model import Encoder_sparse  # noqa: E402
from GraphST.preprocess import add_contrastive_label, fix_seed, preprocess_adj_sparse  # noqa: E402
from scipy.spatial import cKDTree  # noqa: E402
from sklearn.decomposition import PCA  # noqa: E402

# preprocess_adj_sparse builds its tensor with the legacy torch.sparse.FloatTensor.
warnings.filterwarnings("ignore", message=r"torch\.sparse\.SparseTensor", category=UserWarning)

graphst_module = importlib.import_module("GraphST.GraphST")
sc.settings.n_jobs = ctx.threads
adata = ctx.load_input()
xy = np.asarray(adata.obsm["spatial"], dtype=float)[:, :2]
n_cells = adata.n_obs

# GraphST 1.1.1's own values of our parameters: GraphST(...) defaults, and the values
# clustering(method="leiden") and search_res() hard-code. Others go in run.json notes.
UPSTREAM = {
    "n_top_genes": 3000,
    "n_spatial_neighbors": 3,
    "epochs": 600,
    "learning_rate": 0.001,
    "weight_decay": 0.0,
    "dim_output": 64,
    "alpha": 10.0,
    "beta": 1.0,
    "seed": 41,
    "n_pcs": 20,
    "n_neighbors": 50,
    "cluster_seed": 0,
    "refine_radius": 50,
}


# -- training --------------------------------------------------------------------------------


@cache
def nearest_cells(k):
    """Each cell's ``k`` nearest other cells by Euclidean distance (KD-tree), nearest first.

    The cell itself is dropped by index, so cells at duplicate positions are handled
    (GraphST's KNN code takes the first neighbour returned to be the cell itself).
    """
    k = max(1, min(int(k), n_cells - 1))
    _, idx = cKDTree(xy).query(xy, k=k + 1, workers=ctx.threads)
    idx = np.asarray(idx).reshape(n_cells, k + 1)
    others = idx != np.arange(n_cells)[:, None]
    order = np.argsort(~others, axis=1, kind="stable")
    return np.take_along_axis(idx, order, axis=1)[:, :k]


def features(n_top_genes):
    """GraphST's preprocess() and get_feature(), with ``n_top_genes`` as a parameter.

    seurat_v3 HVGs of the counts, then normalize_total(1e4), log1p, and
    scale(zero_center=False, max_value=10) of the HVGs. Scaling is per gene, so scaling
    only the HVGs gives GraphST's values without a dense copy of every gene.
    Returns the dense cells x genes float32 matrix and whether HVGs were selected.
    """
    a = AnnData(
        X=sp.csr_matrix(adata.X, dtype=np.float32, copy=True),
        obs=pd.DataFrame(index=adata.obs_names),
        var=pd.DataFrame(index=adata.var_names),
    )
    n_top = int(n_top_genes or 0)
    use_hvg = 0 < n_top < a.n_vars  # otherwise every gene, as there is nothing to select
    if use_hvg:
        sc.pp.highly_variable_genes(a, flavor="seurat_v3", n_top_genes=n_top)
        keep = a.var["highly_variable"].to_numpy()
    sc.pp.normalize_total(a, target_sum=1e4)
    sc.pp.log1p(a)
    if use_hvg:
        a = a[:, keep].copy()
    sc.pp.scale(a, zero_center=False, max_value=10)
    X = a.X.toarray() if sp.issparse(a.X) else a.X
    return np.ascontiguousarray(X, dtype=np.float32), use_hvg


def spatial_graphs(k):
    """GraphST's construct_interaction_KNN(n_neighbors=k), as sparse matrices.

    Returns ``adj``, the symmetrised 0/1 kNN graph that GraphST normalises for the GCN,
    and ``graph_neigh``, the directed kNN graph plus the identity, the readout mask
    that GraphST.__init__ makes dense (``graph_neigh + np.eye(n)``).
    """
    nbrs = nearest_cells(k)
    rows = np.repeat(np.arange(n_cells), nbrs.shape[1])
    ones = np.ones(rows.size, dtype=np.float32)
    interaction = sp.csr_matrix((ones, (rows, nbrs.ravel())), shape=(n_cells, n_cells))
    adj = interaction.maximum(interaction.T).tocsr()  # adj + adj.T, then values > 1 set to 1
    graph_neigh = (interaction + sp.eye(n_cells, dtype=np.float32, format="csr")).tocoo()
    return adj, graph_neigh


def torch_sparse(matrix):
    coo = matrix.tocoo()
    indices = torch.from_numpy(np.vstack([coo.row, coo.col]).astype(np.int64))
    values = torch.from_numpy(coo.data.astype(np.float32))
    return torch.sparse_coo_tensor(indices, values, coo.shape).coalesce()


class SparseAvgReadout(torch.nn.Module):
    """GraphST's AvgReadout for a sparse mask, which it cannot take (torch cannot expand a
    sparse row sum): the mean embedding of each cell's neighbourhood, L2-normalised."""

    def forward(self, emb, mask=None):
        vsum = torch.sparse.mm(mask, emb)
        row_sum = torch.sparse.sum(mask, dim=1).to_dense().unsqueeze(1)
        return F.normalize(vsum / row_sum, p=2, dim=1)


class SparseEncoder(Encoder_sparse):
    """GraphST's Encoder_sparse (same weights, initialisation and forward) with the sparse readout."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.read = SparseAvgReadout()


class SparseGraphST(GraphST):
    """GraphST with its own train(), on sparse matrices.

    GraphST.__init__ is not called: even on its sparse path (datatype "Stereo" or
    "Slide") it allocates dense n x n arrays (construct_interaction_KNN's
    np.zeros([n, n]), then graph_neigh + np.eye(n)), about 100 GB each at 112k cells.
    This sets what __init__ sets for datatype="Stereo" without deconvolution.
    """

    def __init__(self, feat, adj, graph_neigh, params):
        n = feat.shape[0]
        self.adata = AnnData(obs=pd.DataFrame(index=pd.RangeIndex(n).astype(str)))
        self.device = torch.device("cpu")
        self.learning_rate = float(params["learning_rate"])
        self.weight_decay = float(params["weight_decay"])
        self.epochs = int(params["epochs"])
        self.random_seed = int(params["seed"])
        self.alpha = float(params["alpha"])
        self.beta = float(params["beta"])
        self.deconvolution = False
        self.datatype = "Stereo"
        # get_feature() draws one permutation for feat_a, which train() redraws every
        # epoch. Draw it too, so the random stream matches GraphST's.
        np.random.permutation(n)
        add_contrastive_label(self.adata)
        self.features = torch.from_numpy(feat)
        self.features_a = self.features
        self.label_CSL = torch.FloatTensor(self.adata.obsm["label_CSL"])
        self.adj = preprocess_adj_sparse(adj)  # D^-1/2 (A + I) D^-1/2, a sparse tensor
        self.graph_neigh = torch_sparse(graph_neigh)
        self.dim_input = feat.shape[1]
        self.dim_output = int(params["dim_output"])

    def train(self):
        """GraphST.train() as is; it builds Encoder_sparse, swapped here for SparseEncoder."""
        upstream = graphst_module.Encoder_sparse
        graphst_module.Encoder_sparse = SparseEncoder
        try:
            return super().train()
        finally:
            graphst_module.Encoder_sparse = upstream


def train(params):
    """Preprocess, build the graph and train; returns the embedding and training facts."""
    fix_seed(int(params["seed"]))  # random, numpy and torch, as GraphST.__init__ does
    feat, use_hvg = features(params["n_top_genes"])
    adj, graph_neigh = spatial_graphs(params["n_spatial_neighbors"])
    model = SparseGraphST(feat, adj, graph_neigh, params)
    del feat  # model.features shares its memory
    out = model.train()
    # GraphST's "emb": the decoder's reconstruction (cells x genes), L2-normalised per cell
    emb = np.ascontiguousarray(out.obsm["emb"], dtype=np.float32)
    loss_feat = model.loss_feat.item()
    loss_csl = model.loss_sl_1.item() + model.loss_sl_2.item()
    return {
        "emb": emb,
        "n_genes": int(model.dim_input),
        "hvg": bool(use_hvg),
        "n_edges": int(adj.nnz // 2),
        "loss": model.alpha * loss_feat + model.beta * loss_csl,
        "loss_reconstruction": loss_feat,
        "loss_contrastive": loss_csl,
    }


# -- clustering ------------------------------------------------------------------------------


def pca(emb, n_pcs):
    """GraphST's clustering(): PCA(n_components=20, random_state=42) of the embedding."""
    n = max(1, min(int(n_pcs), emb.shape[1], emb.shape[0]))
    return PCA(n_components=n, random_state=42).fit_transform(emb).astype(np.float32)


def knn_graph(pcs, n_neighbors):
    """GraphST's search_res(): sc.pp.neighbors(n_neighbors=50) on the PCA (scanpy defaults)."""
    a = AnnData(obsm={"emb_pca": pcs}, obs=pd.DataFrame(index=adata.obs_names))
    ctx.neighbors(a, n_neighbors=max(2, min(int(n_neighbors), n_cells - 1)), use_rep="emb_pca")
    return a.obsp["connectivities"].tocsr()


def leiden(conn, resolution, seed):
    a = AnnData(obs=pd.DataFrame(index=adata.obs_names))
    sc.tl.leiden(
        a,
        resolution=float(resolution),
        adjacency=conn,
        flavor="igraph",
        n_iterations=2,
        directed=False,
        random_state=int(seed),
        key_added="leiden",
    )
    return a.obs["leiden"].astype(str).to_numpy()


def refine_labels(labels, radius, chunk=16384):
    """GraphST's refine_label() without its dense distance matrix.

    Each cell takes the most common label among its ``radius`` nearest other cells; a
    tie goes to the label met first going outward, as GraphST's
    ``max(neigh_type, key=neigh_type.count)`` does.
    """
    nbrs = nearest_cells(radius)
    codes, uniques = pd.factorize(np.asarray(labels))
    k = len(uniques)
    r = nbrs.shape[1]
    best = np.empty(n_cells, dtype=np.int64)
    for start in range(0, n_cells, chunk):
        neigh = codes[nbrs[start : start + chunk]]
        m = neigh.shape[0]
        rows = np.arange(m)
        counts = np.bincount((rows[:, None] * k + neigh).ravel(), minlength=m * k).reshape(m, k)
        first = np.full((m, k), r, dtype=np.int64)
        for j in range(r - 1, -1, -1):  # last write wins: the nearest position of each label
            first[rows, neigh[:, j]] = j
        best[start : start + chunk] = np.argmax(counts * (r + 1) - first, axis=1)
    return np.asarray(uniques, dtype=object)[best]


# -- one analysis ----------------------------------------------------------------------------


def deviations(params, info, trained):
    """Every difference from GraphST 1.1.1's defaults, for run.json notes."""
    k = int(params["n_spatial_neighbors"])
    notes = [
        f"spatial graph: sparse {k}-NN of cells, as on GraphST's Stereo-seq/Slide-seq path "
        "(datatype='Stereo'), for any input; built as sparse matrices, with GraphST's "
        "readout computed on the sparse mask, because GraphST's own code allocates dense "
        "n x n arrays (and its default 10X path a dense distance matrix)",
        "clustering: Leiden (scanpy flavor='igraph', n_iterations=2) on the PCA of the "
        "embedding instead of R mclust (EEE), which uv cannot install; GraphST's own Leiden "
        "option runs leidenalg until convergence (n_iterations=-1), too slow at 100k cells",
    ]
    value = info.get("search_value")
    if info.get("n_labels_target") is not None:
        notes.append(
            f"resolution {value:g} from the n_labels={info['n_labels_target']} search "
            "(geometric bisection between 0.01 and 5; GraphST scans 3.0 down to 0.1 in steps "
            "of 0.01 and counts labels before refinement, here they are counted after it)"
        )
    else:
        notes.append(
            f"resolution {float(value):g} as given, without an n_labels target "
            "(GraphST always searches the resolution for n_clusters, default 7)"
        )
    if params["refine"]:
        notes.append(
            f"refinement: majority vote over the {int(params['refine_radius'])} nearest cells "
            "found by KD-tree (GraphST's refine_label rule without its dense distance matrix); "
            "on by default here, as in the 112k-cell reference run, while GraphST's "
            "clustering() defaults to refinement=False"
        )
    if not trained["hvg"]:
        notes.append(
            f"every gene used ({trained['n_genes']}): n_top_genes={params['n_top_genes']} "
            "selects nothing from this panel (GraphST takes 3000 seurat_v3 HVGs)"
        )
    for name, default in UPSTREAM.items():
        if float(params[name]) != float(default):
            notes.append(f"{name}={params[name]} (GraphST default {default})")
    return notes


def run_one(analysis):
    p = analysis.params

    def reduce():
        # training runs only when the persisted PCA is not in the cache
        trained = ctx.cached(analysis, "train", lambda: train(p))
        meta = {k: v for k, v in trained.items() if k != "emb"}
        meta["embedding_dim"] = int(trained["emb"].shape[1])
        return {"pcs": pca(trained["emb"], p["n_pcs"]), "train": meta}

    reduced = ctx.cached(analysis, "pca", reduce)
    pcs, trained = reduced["pcs"], reduced["train"]
    conn = ctx.cached(analysis, "neighbors", lambda: knn_graph(pcs, p["n_neighbors"]))

    frac = float(p.get("min_label_frac") or 0.0)
    seconds = {"leiden": 0.0, "refine": 0.0}
    unrefined = {}

    def cluster(resolution):
        start = time.time()
        labels = leiden(conn, resolution, p["cluster_seed"])
        seconds["leiden"] += time.time() - start
        unrefined[resolution] = dmv_helper.count_labels(labels, frac)
        if p["refine"]:
            start = time.time()
            labels = refine_labels(labels, p["refine_radius"])
            seconds["refine"] += time.time() - start
        return labels

    labels, info = ctx.search_n_labels(analysis, cluster)
    for stage in ("leiden", "refine") if p["refine"] else ("leiden",):
        analysis.stages[stage] = {
            "seconds": round(seconds[stage], 3),
            "source": "computed",  # every resolution tried, summed
            "key": ctx.stage_key(analysis, stage),
        }
    analysis.notes.extend(deviations(p, info, trained))

    np.save(analysis.out_dir / "emb_pca.npy", pcs)  # rows in input element order
    ctx.write_labels(
        analysis,
        labels,
        info=info,
        extras={"emb_pca": {"file": "emb_pca.npy", "kind": "obsm"}},
        graph=f"sparse spatial {int(p['n_spatial_neighbors'])}-NN (GraphST datatype='Stereo' path)",
        n_graph_edges=trained["n_edges"],
        device="cpu",
        n_genes_used=trained["n_genes"],
        hvg_selected=trained["hvg"],
        train_epochs=int(p["epochs"]),
        train_loss=trained["loss"],
        train_loss_reconstruction=trained["loss_reconstruction"],
        train_loss_contrastive=trained["loss_contrastive"],
        embedding_dim=trained["embedding_dim"],
        n_pcs=int(pcs.shape[1]),
        clustering={
            "algorithm": "leiden",
            "flavor": "igraph",
            "n_iterations": 2,
            "n_neighbors": int(p["n_neighbors"]),
            "random_state": int(p["cluster_seed"]),
        },
        refined=bool(p["refine"]),
        n_labels_unrefined=unrefined.get(info.get("search_value")),
    )


raise SystemExit(ctx.run(run_one))
