# gaston

GASTON (gaston-spatial 0.0.3, Python 3.11, torch 2.7.1 on CPU) learns a
topographic map of the tissue: the **isodepth**, a 1-D coordinate `d(x, y)` given
by a small neural network, together with a second network `h(d)` that predicts
the expression (GLM-PCA factors) from the isodepth alone. Segmented linear
regression of the factors along the isodepth (dynamic programming over isodepth
buckets) then splits the tissue into **layers**: contiguous isodepth ranges,
ordered from the lowest isodepth to the highest.

Chitra U, Arnold BJ, Sarkar H, et al. (2025) *Mapping the topography of spatial
gene expression with interpretable deep learning.* Nat Methods,
doi:10.1038/s41592-024-02503-3. GLM-PCA: Townes FW et al. (2019) Genome Biol 20:295.

## What the adapter does

Three stages, as in GASTON's tutorials (`docs/notebooks/tutorials/`), on square
bins of cells:

1. **`glmpca`** (persisted): bin the cells into `bin_um` squares with
   `dmv_helper.bin_elements` and sum their counts; keep the `n_genes` genes with
   the most counts (the tutorials' `np.argsort(np.sum(counts_mat, axis=0))[-num_genes:]`);
   run `glmpca.glmpca(Y.T, glmpca_dims, fam="poi", penalty=..., ctl={"maxIter", "eps", "optimizeTheta": True})`.
2. **`train`** (persisted): z-score the bin coordinates and the factors with
   `neural_net.load_rescale_input_data`, then `neural_net.train(...)` (Adam,
   full batch) once per restart; keep the restart with the lowest final loss
   (`neural_net.get_loss`, the criterion of `process_NN_output.process_files`).
   Then **orient** it: if the isodepth's correlation across bins with the
   *linear expression axis* is negative, flip its sign (see below). The persisted
   model is the oriented one, so the layers, the per-cell isodepth and the label
   order all follow.
3. **`layers`**: `dp_related.get_isodepth_labels(model, A, S, num_layers, num_buckets)`
   on the z-scored factors and coordinates, as in the tutorials. Every cell takes
   its bin's layer.

The isodepth is also evaluated at **each cell's own position**, z-scored with the
mean and scale of the training coordinates, and written as an obs extra
(`isodepth.parquet`; `collect()` adds it as `obs["<analysis>_isodepth"]`).

Analyses that share the GLM-PCA parameters run in one job: GLM-PCA once, training
once per architecture/epochs/restarts/seed, and then only the cheap layer step for
each `num_layers` or `n_labels` target. A sweep over `n_labels` therefore costs
one training. Both expensive stages are cached between jobs and runs.

`n_labels` targets are met exactly (`[n_labels] mode = "exact"`): the target is
passed as `num_layers`. Without a target the `num_layers` parameter is used.

## Parameters

| parameter | default | stage | meaning |
|---|---|---|---|
| `bin_um` | 20 | glmpca | side of the square bins in µm (`scale_param`); 0 runs on every element (no binning: only for small inputs, since GLM-PCA is dense) |
| `n_genes` | 5000 | glmpca | genes with the most counts used for GLM-PCA; 0 uses every gene |
| `glmpca_dims` | 20 | glmpca | GLM-PCA factors (the tutorials suggest "2 × number of clusters") |
| `glmpca_penalty` | 5 | glmpca | L2 penalty on the factors |
| `glmpca_iters` | 30 | glmpca | `ctl["maxIter"]` |
| `glmpca_eps` | 1e-4 | glmpca | `ctl["eps"]`, the relative deviance change for convergence |
| `glmpca_seed` | 0 | glmpca | numpy seed for GLM-PCA's random start |
| `hidden_isodepth` | [100, 100] | train | hidden layers of the isodepth network |
| `hidden_expression` | [100, 100] | train | hidden layers of the expression network |
| `epochs` | 50000 | train | Adam epochs per restart (full batch, lr 1e-3) |
| `restarts` | 3 | train | trainings from seeds `seed*restarts + 0 … restarts-1`; the lowest final loss is kept |
| `seed` | 0 | train | see `restarts`; also seeds `random`, numpy and torch at the start of each analysis |
| `num_layers` | 10 | layers | number of layers (set by an `n_labels` target) |
| `num_buckets` | 50 | layers | isodepth buckets of the segmentation (`get_isodepth_labels` default) |

Presets: `reference` (the defaults, from the reference run below) and `tutorial`
(the tutorials' [20, 20] networks, 10,000 epochs × 30 restarts, and the Xenium
tutorial's GLM-PCA: 20 dims of the top 10,000 genes, penalty 1).

## Adaptations, and why

The reference run on L2_12 (112,312 cells, 10,000 genes; spec section 14) used
the defaults above. Every analysis also lists its deviations in `run.json` `notes`.

| | GASTON default / tutorials | here | why |
|---|---|---|---|
| units | spots or cells | 20 µm bins of cells (16,159 on L2_12, median 7 cells); cells take their bin's layer | GLM-PCA works on a dense genes × units matrix and keeps several copies of it; 5,000 genes × 112k cells is 4.5 GB a copy and roughly 7× the work of the bins. Bins keep GLM-PCA at 19 min and 6 GB |
| bin coordinates | (spot centres) | **centroids** of each bin's cells, not grid centres | the summed counts were measured where the cells are, and in partly filled bins at the tissue edge the grid centre can be up to 0.7 × `bin_um` from them. Centroids also keep the training coordinates inside the area where the per-cell isodepth is evaluated, so edge cells aren't extrapolated beyond the trained range |
| GLM-PCA genes | top 10,000–30,000 by total count | top 5,000 by total count (stable sort for ties) | runtime is linear in genes |
| GLM-PCA dims, penalty | 8 or 20 dims; penalty 1, 10 or 20 (glmpca default 1) | 20 dims, penalty 5 | 20 = 2 × 10 layers, the tutorials' rule; a larger penalty keeps GLM-PCA stable on summed counts (the tutorials: "may need to increase if this is too small") |
| GLM-PCA control | maxIter 30, eps 1e-4 (glmpca default maxIter 1000) | as the tutorials | |
| GLM-PCA seed | unseeded | `glmpca_seed` (0) | reproducible, and independent of `seed` so seed sweeps share one GLM-PCA |
| networks | [20, 20] and [20, 20] | [100, 100] and [100, 100] | the reference: a whole brain section has more structure than the tutorials' crops |
| epochs × restarts | 10,000 × 30 (Xenium: 100,000–200,000 epochs) | 50,000 × 3 | the reference: 53 min of training on 16 threads |
| optimizer | Adam in the tutorials (`train()` defaults to SGD) | Adam, lr 1e-3 | as the tutorials |
| restart seeds | 0–29 | `seed*restarts + r` | disjoint for different `seed` values, so a seed sweep never reuses a restart; seed 0 gives 0, 1, 2 like the tutorials |
| best restart | `process_files` reloads checkpoints from disk and compares `get_loss` | the same criterion, in memory; no checkpoint files | no disk traffic; also avoids `torch.load` of pickled models, which torch ≥ 2.6 refuses by default |
| number of layers | chosen by kneedle on the log-likelihood curve (`model_selection.plot_ll_curve`) | `num_layers` or the `n_labels` target | methods are compared at matched granularity (spec section 8.5) |
| isodepth scale | rescaled to µm with `isodepth_scaling.adjust_isodepth` | network output on z-scored coordinates | rescaling needs per-dataset quantiles and pairwise distances |
| isodepth direction | the sign the network happened to learn, flipped by hand per dataset in the tutorials | oriented to correlate positively with the linear expression axis across bins (`isodepth_orientation = "linear_axis"`) | the learned sign is arbitrary, so seeds could give the same layers in reverse order. The axis depends only on the GLM-PCA and the coordinates, never on training, and its sign follows a fixed convention. The flip negates the isodepth network's output layer and the expression network's input weights, so predictions and the loss are unchanged |

**The linear expression axis.** Regress the z-scored GLM-PCA factors on the
z-scored bin coordinates by least squares, which gives a 2 × dims coefficient
matrix. Its top left singular vector is the spatial direction along which
expression changes most linearly. Its sign points toward increasing x, or toward
increasing y when its x-component is below 0.1 in absolute value (within about 6°
of vertical). So analyses with different GLM-PCA settings share the convention:
roughly, the isodepth increases along the tissue's main expression gradient,
toward +x. A factor-based rule was tried first: orient to correlate positively
with GLM-PCA factor 1. It failed on the smoke data, where factor 1 varies
non-monotonically along the layers (|r| 0.24–0.40) and one of six seeds came out
reversed. The axis correlates with every seed's isodepth at |r| 0.86–0.97.
| device | CUDA if available | CPU only (PyTorch CPU wheels; `env check` asserts `torch.version.cuda is None`) | the project runs on CPU |

## Outputs

- `labels.parquet`: layers `"0"` … `"L-1"`; `run.json` has `label_order = "ordered"`
  and `label_categories` in isodepth order (layer 0 has the lowest isodepth).
- `isodepth.parquet` (obs extra): `element`, `isodepth` (float32) for every cell.
- `run.json` fields from this adapter: `unit`, `bin_um`, `n_bins`, `n_bins_used`,
  `cells_per_bin`, `glmpca` (genes, dims, penalty, max_iter, eps, seed, iterations
  run, first and last deviance), `train` (architecture, optimizer, lr, epochs,
  restart seeds and final losses, best restart, its loss), `isodepth_orientation`
  (`"linear_axis"`), `isodepth_axis` (the axis's unit direction in z-scored x, y),
  `isodepth_axis_corr` (the trained isodepth's correlation with the axis across
  bins, before orientation; negative means flipped), `isodepth_flipped`, `num_layers`,
  `num_buckets`, `layer_isodepth` (isodepth range of each layer over the bins),
  `isodepth_range_cells`, `n_cells_unlabeled_empty_bins`.

## Environment

`requirements.main.in` pins `gaston-spatial==0.0.3`, `torch==2.7.1` (CPU index:
`2.7.1+cpu` on Linux, the plain build on macOS), `glmpca==0.1.0` with
`statsmodels` (glmpca imports it but declares no dependencies) and `kneed==0.8.5`
(imported by `gaston.model_selection`, undeclared by gaston-spatial; 0.8.5 is the
version in GASTON's `environment.yml`). gaston-spatial declares `jupyterlab`,
`seaborn` and `matplotlib` as runtime dependencies, so the lock has about 140
packages, most of them jupyterlab's; the adapter uses none of them except
matplotlib, which `gaston.dp_related` imports at module level (`MPLBACKEND=Agg`
is set). Regenerate the lock with `dega-multiverse env lock gaston`.

## Resources

Reference (L2_12, 112,312 cells, 16,159 bins, 16 threads, CPU): 19 min GLM-PCA +
53 min training, 6.0 GB peak RSS. Both scale with the number of bins (the tissue
area at a given `bin_um`) rather than with cells; GLM-PCA also scales with
`n_genes` × `glmpca_dims` × `glmpca_iters`, and training with `epochs` ×
`restarts`. `[resources] threads = 4`: on macOS arm64 the reference-sized network
trains at 23.8 ms/epoch with 1 thread, 16.7 with 4, 17.6 with 8 and 17.0 with 16
(about 42 min for 50,000 × 3), and GLM-PCA is mostly single-threaded numpy.

The smoke run (`[smoke]`: 50 µm bins, 100 genes, 8 dims, 10 GLM-PCA iterations,
2,000 epochs × 1 restart) takes about 10 s on 2,000 synthetic cells.

## Known limits

- **Direction.** The orientation is deterministic. It makes analyses agree as
  long as the isodepth correlates clearly with the linear expression axis, which
  holds for roughly parallel layers. On the synthetic smoke data (vertical bands)
  all six training seeds agreed: pairwise per-cell isodepth r = +0.63 to +0.99,
  |r| with the axis 0.86–0.97. Curved, concentric or folded layers (cortex arcs,
  cerebellar folds) can correlate weakly with any straight axis. Then the sign is
  weakly determined and a seed can come out reversed (its layer `k` matching layer
  `L-1-k` of the others). When |`isodepth_axis_corr`| < 0.3, `run.json` gets a note
  saying so. Also check `isodepth_axis`: when the axis is about vertical (near the
  0.1 x-tolerance), analyses with different GLM-PCA settings may pick opposite
  sign conventions.
- **Layers follow bins.** Layer boundaries are staircases at `bin_um` resolution;
  only the per-cell isodepth is continuous.
- **Empty bins.** Bins with no counts in the selected genes can't enter GLM-PCA;
  their cells stay unlabeled (`unlabeled_reason`). Genes with no counts are dropped.
- **Layer count.** `num_layers` can't exceed the number of non-empty isodepth
  buckets (at most `num_buckets`); larger values fail with a clear error. Layers
  holding less than `min_label_frac` of the cells don't count towards
  `n_labels_achieved`, so a target can be missed (`target_reached: false`).
- **No model selection.** The kneedle choice of the number of layers is not
  offered (no `native` mode); `kneed` is installed only because gaston imports it.
- **Dense GLM-PCA.** Memory is several copies of `n_genes` × units × 8 bytes, so
  `bin_um = 0` on a large input does not fit.
- **Few restarts.** 3 restarts instead of the tutorials' 30 makes the isodepth more
  dependent on `seed`; the seed's effect is part of what a multiverse measures.
- **Reproducibility.** Results are deterministic for a given lock, thread count
  and platform, but torch training can differ across platforms and thread counts.

## License

GASTON is BSD 3-Clause licensed (Copyright (c) 2023, Princeton University); glmpca
is LGPL-3.0-or-later. The adapter installs both from PyPI and calls them; it
copies and patches no upstream code.
