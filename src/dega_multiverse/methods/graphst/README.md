# graphst

[GraphST](https://github.com/JinmiaoChenLab/GraphST) 1.1.1 (Long et al. 2023, Nat Commun
14:1155) learns a cell embedding with a graph autoencoder over a spatial kNN graph, trained
with a reconstruction loss and a self-supervised contrastive loss. Spatial domains are clusters
of that embedding. This adapter runs it on single cells at about 100k cells, CPU only
(Python 3.11, torch 2.9.1).

## What the adapter does

Stages (in `method.toml`), with the parameters each depends on:

1. **`train`** (shared in memory by the job's analyses). Its parameters are `n_top_genes`,
   `n_spatial_neighbors`, `epochs`, `learning_rate`, `weight_decay`, `dim_output`, `alpha`,
   `beta` and `seed`. The steps:
   - GraphST's preprocessing: seurat_v3 HVGs of the counts, then `normalize_total(1e4)`,
     `log1p` and `scale(zero_center=False, max_value=10)`;
   - the sparse 3-NN spatial graph;
   - **GraphST's own `GraphST.train()`**, unchanged: 600 epochs of Adam on
     `alpha·MSE + beta·(BCE + BCE)`, a fresh feature permutation every epoch, then the
     L2-normalised reconstruction as the embedding (`emb`, cells × genes).

   This is the expensive part: about 54 min at 112k cells. It runs once for all the
   clustering settings that share these parameters, and later runs load it from the cache.
2. **`pca`** (`n_pcs`; persisted): `PCA(n_components=20, random_state=42)` of the embedding, as in
   GraphST's `clustering()`.
3. **`neighbors`** (`n_neighbors`): `sc.pp.neighbors(n_neighbors=50)` on the PCA, as in
   GraphST's `search_res()`.
4. **`leiden`** (`resolution`, `cluster_seed`, and the `n_labels` policy, since a target sets
   the resolution): scanpy Leiden, `flavor="igraph"`, `n_iterations=2`.
5. **`refine`** (`refine`, `refine_radius`): each cell takes the most common label among its
   50 nearest cells, as in GraphST's `refine_label()`.

Analyses that share the `train` parameters run in one job, so training happens once and
the job then clusters for every analysis.

An `n_labels` target is met by a geometric bisection over `resolution` in [0.01, 5]. Each
step reruns Leiden and the refinement, never training. The labels are counted after
refinement, as spec §8.5 requires. `run.json` records the trace.

**Checked against upstream.** On 800 synthetic cells × 3,500 genes with GraphST's defaults,
the adapter's 20-PC embedding is bit-identical to upstream `GraphST(adata,
datatype="Stereo").train()` followed by the same PCA (max |difference| 0.0), and so is the
final loss. On the same Leiden labels, the KD-tree refinement gives exactly the labels of
upstream `refine_label(radius=50)`. Upstream can only run there because 800 cells fit its
dense arrays.

## Parameters

| parameter | default | GraphST | stage | meaning |
|---|---|---|---|---|
| `n_top_genes` | 3000 | 3000 | train | seurat_v3 HVGs; `0`, or at least the number of genes: every gene |
| `n_spatial_neighbors` | 3 | 3 | train | k of the spatial kNN graph |
| `epochs` | 600 | 600 | train | training epochs |
| `learning_rate` | 0.001 | 0.001 | train | Adam learning rate |
| `weight_decay` | 0.0 | 0.0 | train | Adam weight decay |
| `dim_output` | 64 | 64 | train | width of the GCN hidden layer |
| `alpha` | 10 | 10 | train | weight of the reconstruction loss |
| `beta` | 1 | 1 | train | weight of the two contrastive losses |
| `seed` | 41 | `random_seed=41` | train | seeds `random`, numpy and torch (`fix_seed`) |
| `n_pcs` | 20 | 20 (hard-coded) | pca | PCs of the embedding |
| `n_neighbors` | 50 | 50 (hard-coded) | neighbors | kNN of the Leiden graph |
| `resolution` | 1.0 | searched | leiden | used as given without an `n_labels` target |
| `cluster_seed` | 0 | `random_state=0` (hard-coded) | leiden | Leiden's random state |
| `refine` | true | `refinement=False` | refine | spatial majority vote |
| `refine_radius` | 50 | `radius=50` | refine | neighbours in the vote |

Smoke runs use `epochs = 100`.

The preset `graphst_defaults` sets `refine = false`, which makes every parameter match
GraphST's function defaults.

**Why `seed` and `cluster_seed` are separate.**
- GraphST keeps them apart too. `random_seed` (41) fixes training, and the clustering seed is
  hard-coded: `random_state=0` for Leiden, 2020 for mclust.
- `seed` has to be a `train` parameter, because it sets the weight initialisation and the
  per-epoch permutations.
- If Leiden also used `seed`, then varying only the clustering randomness would retrain:
  54 min per value at 112k cells.
- With two parameters, `mv.sweep(..., seeds=[...])` measures end-to-end variability, which
  is dominated by training. A sweep over `cluster_seed` measures Leiden's variability on one
  trained embedding, at no training cost.

## Adaptations, and why

Each of these is also written to `run.json` `notes`, together with any parameter that
differs from GraphST's default.

- **Sparse spatial graph for cells.** GraphST's default (10X Visium) path builds a dense
  n × n distance matrix. Its Stereo-seq / Slide-seq path (`datatype="Stereo"`) uses a 3-NN
  graph and a sparse GCN adjacency, so the adapter uses that path for every input.

  Even that path still allocates dense n × n arrays, about 100 GB each at 112k cells:
  - `construct_interaction_KNN` fills `np.zeros([n, n])`;
  - `GraphST.__init__` makes the readout mask `graph_neigh + np.eye(n)` dense.

  So the adapter builds the same graphs as scipy sparse matrices. It sets what `__init__`
  sets (a subclass that does not call it), and normalises the adjacency with GraphST's own
  `preprocess_adj_sparse`. `train()` runs as is.

  GraphST's `AvgReadout` cannot take a sparse mask: torch cannot `expand` a sparse row sum.
  So during `train()` the adapter swaps `Encoder_sparse` in GraphST's module for a subclass
  whose readout computes the same neighbourhood mean, then L2 normalisation, with
  `torch.sparse.mm`. The swap is undone afterwards. The weights, their initialisation and
  the forward pass are GraphST's.

  The comparison above shows the results are unchanged.
- **Self in the kNN graph.** GraphST takes the first neighbour returned to be the cell
  itself. With duplicate positions, that is not always true. The adapter drops the cell by
  index.
- **Preprocessing.** GraphST's own steps, with `n_top_genes` as a parameter. HVGs are skipped
  when `n_top_genes` is 0 or not below the number of genes, as on targeted panels. The smoke
  data has only 200 genes. Scaling runs after subsetting to the HVGs, which gives the same
  values (it is per gene) without a dense copy of every gene. The adapter also draws
  GraphST's initial `feat_a` permutation, so the random stream matches upstream's.
- **Leiden instead of R mclust.** GraphST's default clustering is mclust (EEE) through rpy2,
  and uv cannot install R. Its own `method="leiden"` option is used instead: PCA 20, a 50-NN
  graph, and Leiden.

  Leiden runs with scanpy's `flavor="igraph"` and `n_iterations=2`. leidenalg's
  run-to-convergence default (`n_iterations=-1`) did not finish one resolution in 14 minutes
  on 112k cells (spec §15). The igraph flavor needs an undirected graph.

  Results therefore differ from the published GraphST numbers, which use mclust.
- **Resolution search.** GraphST scans the resolution from 3.0 down to 0.1 in steps of 0.01
  and stops at the first exact count, before refinement; it fails when no step gives that
  count. The adapter uses the framework's bisection for consistency with the other methods.
  It counts labels after refinement and ignores labels below `min_label_frac` (default 0.5%
  of cells). When the target can't be reached, it keeps the closest count and records why.
- **Refinement without a dense distance matrix.** GraphST's `refine_label` sorts a dense
  n × n distance matrix. The adapter queries the 50 nearest cells from a KD-tree and takes a
  majority vote with the same tie rule: the label met first going outward. It is on by
  default, as in the 112k-cell reference run, while GraphST's `clustering()` defaults to
  `refinement=False`.
- **CPU only.** torch comes from the PyTorch CPU index: `torch==2.9.1+cpu` on Linux, the plain
  build on macOS. The environment check asserts `torch.version.cuda is None`.

## Outputs

- `labels.parquet`: one label per cell, with arbitrary ids (Leiden cluster ids after
  refinement).
- `run.json`: the usual fields, plus:
  - `graph`, `n_graph_edges`, `device`;
  - `n_genes_used`, `hvg_selected`, `embedding_dim`, `n_pcs`;
  - `train_epochs`, `train_loss` (final, `alpha·MSE + beta·BCE`), `train_loss_reconstruction`,
    `train_loss_contrastive`;
  - `clustering` (algorithm, flavor, iterations, neighbours, random state), `refined`;
  - `n_labels_unrefined`: the count at the chosen resolution before refinement.

  `stages` gives the seconds and the source (`computed`, `shared` or `cache`) of `train`,
  `pca` and `neighbors`. `leiden` and `refine` sum the seconds over every resolution the
  search tried.
- Extra `emb_pca`: the 20-PC embedding (`emb_pca.npy`, float32, rows in input element order).
  `collect()` adds it as `obsm["<analysis>_emb_pca"]`.

Training progress goes to `progress.json` as the step `train epochs` (epoch n of `epochs`).
GraphST's own tqdm bar is reported through `ctx.capture_tqdm()`, named through `TQDM_DESC`.

## Environment

`requirements.main.in` lists what GraphST imports, because its PyPI metadata declares only
`requests`:
- torch, scanpy, POT (imported at import time), scipy, scikit-learn and tqdm;
- scikit-misc, which scanpy's seurat_v3 HVG flavor needs;
- igraph, for Leiden.

It also pins `scipy<2`: GraphST imports `scipy.sparse.csc` and `scipy.sparse.csr`, module
paths deprecated for removal in SciPy 2.0.

Regenerate the lock with `dega-multiverse env lock graphst`.

## Resources

The reference run (spec §14) was on L2_12: 112,312 cells, 10,000 genes, 16 threads, CPU.
It took 54 min of training and 9 min of clustering, with a peak RSS of 12.3 GB. Hence
`memory_gb = 12.3` and `runtime_s_per_100k = 3370`. The reference's 9 min of clustering was
GraphST's descending resolution scan; the bisection usually needs fewer Leiden runs.

Measured with this adapter on synthetic data (4,000 genes, 3,000 HVGs, 16 threads on a
10-core Mac):

| cells | time per epoch | peak RSS |
|---|---|---|
| 20k | 1.0 s | 1.7 GB |
| 40k | 2.1 s | 3.2 GB |

That is linear: about 6 s per epoch and about 8.5 GB at 112k cells. `memory_gb` keeps the
reference value, which leaves headroom.

## Known limits

- **Training is the cost:** about 1 h for 600 epochs at 112k cells on 16 CPU threads.
  There is no GPU path in this adapter.
- **Memory** grows with cells × HVGs. Training holds several dense cells × 3,000 float32
  tensors: the features, the reconstruction and their gradients.
- **What is cached.** GraphST's `emb` is the cells × HVGs reconstruction, float32: about
  1.35 GB at 112k cells with 3,000 HVGs. The stage cache therefore keeps the 20-PC projection
  (the persisted `pca` stage, about 9 MB at 112k cells), whose key covers every training
  parameter. Training is still shared in memory within a job; only a change of `n_pcs`
  (fixed at 20 by GraphST) retrains.
- **Not the published method.** No mclust, and Leiden stops after 2 iterations, so labels
  differ from GraphST runs with mclust.
- **Neighbours above 4,096 cells** are approximate: scanpy uses pynndescent there, as
  GraphST's `search_res` does.
- **Spatial domain identification only.** GraphST's scRNA-seq integration and deconvolution
  (`train_map`, `deconvolution=True`) are not supported.
- **Deprecated APIs.** GraphST builds its sparse tensor with the deprecated
  `torch.sparse.FloatTensor` constructor; its warning is silenced. A future torch could
  remove that constructor, so check it before raising the torch pin.

## License

GraphST's wheel ships an **AGPL-3.0** `LICENSE.md`, while its PyPI metadata says MIT. The
adapter installs GraphST from PyPI and imports it, and copies no GraphST source. It does
subclass `GraphST` and `Encoder_sparse`, swaps `Encoder_sparse` in GraphST's module while
`train()` runs, and reimplements the readout and refinement computations.

Whether this makes `run.py` subject to the AGPL is a question for the dega-multiverse
maintainers, given that dega-multiverse has its own academic license.
