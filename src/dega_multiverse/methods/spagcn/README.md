# spagcn

[SpaGCN](https://github.com/jianhuupenn/SpaGCN) 1.2.7 (Python 3.11, torch 2.11 CPU),
Hu et al. 2021, *Nat Methods* 18:1342-1351.

## What it does

1. **Graph.** SpaGCN weights every pair of spots by `exp(-d² / 2l²)`, where `d`
   is their distance. `l` is chosen so that the neighbourhood contributes a share
   `p` of each spot's expression (`search_l`).
2. **Embedding.** It applies one graph-convolution layer to the PCA of the
   log-normalized expression.
3. **Initialization.** It initializes clusters by Louvain at resolution `res` on
   the convolved features.
4. **Training.** It trains deep embedded clustering (DEC): a KL loss to a
   sharpened target distribution, with Adam.
5. **Assignment.** Each spot gets its most probable cluster.
6. **Refinement** (optional). A spot moves to the label held by more than half of
   its 4 (square) or 6 (hexagon) nearest neighbours when fewer than half share
   its own.

## How it runs here

- **Bins, not cells.** SpaGCN holds dense n × n matrices: about 50 GB per matrix
  for 112k cells. So cells are summed into `bin_um` squares with
  `dmv_helper.bin_elements`, and SpaGCN runs on the bins, each at its square's
  centre. Each cell takes its bin's label.
  - `run.json` records `n_bins` and `median_cells_per_bin`; the reference had
    16,159 bins with a median of 7 cells.
  - `bins.parquet` holds each bin's centre, cell count, label and unrefined label.
  - `bin_um = 0` runs on cells, for small data only.
  - More than `max_bins` elements (30,000) is refused, because each n × n float32
    matrix takes 4n² bytes.

Stages, none persisted (the n × n matrices take GBs; bins and PCA are quick):

| stage | parameters | result |
|---|---|---|
| `bins` | `bin_um`, `max_bins`, `min_cells` | binned counts, filtered, normalized and logged |
| `graph` | `p` | distances → `l` (`spg.search_l`) → kernel; the refinement neighbours |
| `pca` | `num_pcs`, `seed` | the PCA embedding |
| `cluster` | `res`, `lr`, `max_epochs`, `tol`, `refine`, `seed` | Louvain init, DEC training, refinement |

Analyses with the same bins share a job. The graph is computed once per `p`
and the PCA once per seed; every resolution reuses them.

## Parameters

| parameter | default | meaning |
|---|---|---|
| `bin_um` | 20.0 | µm, bin side (`scale_param`); 0 means cells |
| `max_bins` | 30000 | refuse more elements than this |
| `min_cells` | 3 | `prefilter_genes`: keep genes counted in at least this many bins |
| `p` | 0.5 | `search_l`: share of expression from the neighbourhood |
| `num_pcs` | 50 | PCA components (`SpaGCN.train` default) |
| `res` | 0.4 | Louvain resolution of the initial clusters (`SpaGCN.train` default), used directly when there is no target |
| `lr`, `max_epochs`, `tol` | 0.05, 200, 0.005 | the tutorial's values; `SpaGCN.train`'s defaults are 0.005, 2000 and 1e-3 |
| `refine` | "square" | "square" (4 neighbours, a grid of bins), "hexagon" (6, Visium) or "none" |
| `seed` | 100 | seeds `random`, numpy and torch before each fit (the tutorial's r_seed, t_seed and n_seed) |

Presets: `tutorial` and `reference_l2_12` (`res` 0.25 gave 10 domains on L2_12).

## The label-count target

`n_labels` is met by `ctx.search_n_labels` with `mode = "search"`: geometric
bisection over `res` in [0.01, 3], up to 15 steps (plus one at a bound when the
target isn't reached), with the same trace format as the other methods.

- **Each step is a full fit at that resolution.** That means Louvain
  initialization, DEC training for up to `max_epochs`, prediction and
  refinement.
- **Counted after refinement**, on cells (spec section 8.5).
- **Reseeded at every step**, so a resolution gives the same labels whatever the
  search path.

How this differs from upstream `spg.search_res`, which:

- steps `res` from a start (0.7 in the tutorial) by 0.1, halving the step when
  it overshoots;
- trains only 20 epochs per step and counts before refinement;
- then needs a separate 200-epoch fit, whose count can differ.

Section 8.5 asks the search to rerun only the last stage, without retraining.
In SpaGCN the clustering *is* the training: the Louvain clusters at `res` start
the DEC, so there is no resolution-free trained model to reuse. Everything that
doesn't depend on `res` is computed once: the bins, `l`, the kernel, the PCA and
the refinement neighbours.

`run.json` records:

- the fit: `l`, `p_found`, `res`, `n_pcs`, `n_genes_used`;
- the training: `n_louvain_init`, `n_labels_unrefined`, `n_bins_refined`,
  `epochs`, `converged`.

## Adaptations from upstream, and why

- **Bins** (above). The reference used 20 µm bins.
- **No histology image.** The graph uses positions only
  (`calculate_adj_matrix(..., histology=False)`).
- **Preprocessing as in the tutorial, with one change.**
  - The steps: `prefilter_genes(min_cells=3)` on bins, then
    `prefilter_specialgenes` (drops `ERCC*` and `MT-*`), then normalize, then
    `log1p`. All genes are kept: the tutorial selects no HVGs.
  - The change: `sc.pp.normalize_total` (scaling to the median total) instead of
    `sc.pp.normalize_per_cell`. They scale identically, but `normalize_per_cell`
    drops elements without counts, which would misalign the expression with the
    distance matrix.
- **Dense matrix for the PCA.** `SpaGCN.train` calls `adata.X.A` on sparse
  input, and scipy removed `.A` in 1.14, so it fails with the locked scipy 1.17
  (checked). The adapter computes the same PCA on the dense matrix.
- **PCA and kernel computed once, not per resolution.**
  - `SpaGCN.train` recomputes the PCA and the n × n kernel at every call. The
    adapter calls SpaGCN's own model (`SpaGCN.models.simple_GC_DEC`) with the
    arguments `SpaGCN.train` passes, and computes the PCA and kernel once.
  - The PCA uses `random_state=seed`. That equals the tutorial's
    `np.random.seed(seed)` right before `train`, whose first step is the PCA.
  - The kernel is computed in place, and handed to torch without a copy
    (`torch.from_numpy`; SpaGCN's `torch.FloatTensor(...)` shares memory). So
    one n × n float32 matrix serves the whole training.
  - The prediction runs under `torch.no_grad()` (same values).
  - Checked against `SpaGCN().train(); predict()` on the smoke data: the same
    `l`, kernel, embedding and labels, bit for bit, at two resolutions.
- **Refinement, vectorized.**
  - `spg.refine` sorts each row of the n × n distance matrix with pandas, in a
    Python loop, at every call. The adapter sorts once, with the same numpy
    quicksort argsort, so it finds the same neighbours, ties included. It then
    applies the same rule to all bins at once.
  - Checked against `spg.refine` for both shapes, on random and block labels:
    identical on the smoke data and on 16,354 bins. At that size `spg.refine`
    takes 17-27 s per call, and the adapter about 5 ms after a one-time sort in
    the `graph` stage.
  - Distances are between bin centres. The tutorial uses array coordinates for
    refinement and pixel coordinates for the graph; here both are the bin
    centres, in µm.

## Pins

- `louvain==0.8.2`, `igraph` 0.11.
  - Why louvain: SpaGCN's default and tutorial initialization (`init="louvain"`)
    calls `sc.tl.louvain`, which needs the louvain package.
  - Why 0.8.2: wheels exist for 0.8.1 (igraph < 0.11) and 0.8.2 (igraph < 0.12),
    and 0.8.2 lets igraph be 0.11.
- `setuptools<82`. louvain imports `pkg_resources`, which setuptools 82
  removed. torch 2.11 also asks for `setuptools<82`; the pin keeps that true if
  torch changes.
- `torch==2.11.0` from the PyTorch CPU index (`torch==2.11.0+cpu` on Linux). The
  env check asserts `torch.version.cuda is None`.

## Measured

- **Reference** (spec section 14, L2_12, 112,312 cells, 16,159 bins, 16 threads):
  192 s, 4.7 GB, with `search_res` → 0.25 for 10 domains.
- **Synthetic, this adapter** (`dega_multiverse.synthetic`, 4 vertical regions;
  macOS arm64, 8 threads):

  | data | bins | labels | runtime | peak RSS | ARI vs region |
  |---|---|---|---|---|---|
  | smoke, 2,000 cells (50 µm bins) | 396 | 4 (res 0.4) | 4 s | 0.7 GB | 0.997 |
  | smoke crop of 3,000 cells, `n_labels=4` | 287 | 4 (1 step) | 4 s | 0.7 GB | 0.91 |
  | same, `n_labels=7` | 287 | 7 (5 steps) | 4 s | 0.7 GB | 0.78 |
  | 2,000 cells, `bin_um=0` (cells), hexagon | 2,000 | 8 (res 0.4) | 7 s | 0.6 GB | 0.52 |
  | 112,000 cells, 2,000 genes, 2.55 mm square, 20 µm bins, `n_labels=10` | 16,354 (median 7 cells) | 10 (4 steps, res 0.51) | 156 s | 3.7 GB | 0.59 (10 labels for 4 regions; 9 lie inside one region) |

  At the 112,000-cell scale, the `graph` stage took 44 s (`search_l`, and sorting
  the refinement neighbours). The four fits took about 110 s together, at 50 to
  200 epochs each.

## Known limits

- **Memory grows with the square of the bin count;** time grows with bins² ×
  epochs × search steps. Halving `bin_um` multiplies the bins by about 4 and the
  matrices by about 16.
- **Bins are the resolution limit.** A bin straddling a domain boundary gives all
  its cells one label.
- **The search assumes more clusters at higher resolution.** Louvain counts are
  only roughly monotonic in `res`, and DEC can empty clusters, so a target can be
  missed. The closest count is then kept and noted, as for every search.
- **Unmaintained dependencies.** `prefilter_specialgenes` matches human
  mitochondrial names (`MT-`) only, as upstream. louvain is unmaintained (its
  authors point to leidenalg).

## License

SpaGCN is MIT licensed (its License file keeps the template line
"Copyright (c) [year] [fullname]"). The adapter imports the package, copies none
of its code, and calls `SpaGCN.models.simple_GC_DEC` as `SpaGCN.train` does.
The refinement rule is reimplemented from `spg.refine`'s behaviour.

Regenerate the lock with `dega-multiverse env lock spagcn`.
