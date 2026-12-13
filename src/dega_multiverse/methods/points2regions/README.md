# points2regions

[Points2Regions](https://github.com/wahlby-lab/Points2Regions) 0.0.6 (Python 3.11),
Andersson et al. 2024, *Cytometry A* 105:677-687.

## What it does

Points2Regions clusters categorical points (originally decoded mRNA molecules):

1. It rasterizes the points on a grid of `pixel_width` and counts each category
   per pixel.
2. It adds the counts of three coarser grids, up to `pixel_width × pixel_smoothing`,
   weighted by inverse distance.
3. It takes `log1p` of the counts and L1-normalizes each pixel.
4. It runs MiniBatchKMeans with `1.5 × num_clusters` centres, then merges the
   centres into `num_clusters` by complete-linkage clustering (cosine).
5. Each point takes its pixel's cluster.

## How it runs here

The input is cells × genes, so **cells become synthetic points**: one point per
count of the selected genes, at the cell's position (`obsm["spatial"]`, µm),
labeled by gene. Points2Regions runs on those points, and each cell takes the
label of its points.

Stages:

| stage | parameters | result |
|---|---|---|
| `hvg` (persisted) | `n_top_genes` | the selected gene indices |
| `features` | `pixel_width`, `smoothing_um` | the points and the fitted rasters (in memory) |
| `cluster` | `num_clusters`, `seed` | MiniBatchKMeans and the merge |

A sweep over `num_clusters × seed` with the same genes and rasters runs as one
job, and extracts the features once.

`n_labels` targets are exact: the target becomes `num_clusters`. The count can
still fall short of the target, and `target_reached` in `run.json` then says so.
This happens when the merge yields fewer clusters, or when a cluster holds less
than `min_label_frac` of the cells.

## Parameters

| parameter | default | meaning |
|---|---|---|
| `n_top_genes` | 2000 | genes that become points: the top highly variable genes; 0 (or at least the number of genes) means every gene |
| `pixel_width` | 1.0 | µm, the finest raster |
| `smoothing_um` | 100.0 | µm, the coarsest raster; upstream `pixel_smoothing = smoothing_um / pixel_width` (`scale_param`) |
| `num_clusters` | 10 | regions |
| `seed` | 42 | MiniBatchKMeans seed (the `fit` default) |

Presets: `reference_l2_12` (the dega-domains reference run) and `all_genes`
(targeted panels).

## Adaptations from upstream, and why

- **Cells as points.** Points2Regions expects transcript coordinates; the
  multiverse input is a count matrix. One point per count at the cell's position
  keeps each cell's expression, weighted by depth, as the method sees molecules.
- **Gene selection.**
  - What: the top 2,000 highly variable genes, using scanpy 1.11.5
    `highly_variable_genes` (seurat flavor) after `normalize_total(1e4)` and
    `log1p`.
  - Why fewer genes: it cuts the number of points, and so the time and memory,
    and drops uninformative genes.
  - Why scanpy: the leiden adapter uses the same code with the same pins, so both
    methods see the same genes. A lighter numpy reimplementation could drift from
    scanpy's selection.
  - The reference run used 2,000 HVGs.
- **Smoothing in µm.**
  - Upstream `pixel_smoothing` counts pixels. Here `smoothing_um` is in µm, and
    the adapter passes `pixel_smoothing = smoothing_um / pixel_width`.
  - So the spatial scale stays the same when `pixel_width` changes, and it can be
    the method's `scale_param`.
  - The defaults, 1 µm and 100 µm, are the reference run's.
- **Labels back to cells.**
  - A cell's points share one position, so they fall in one pixel and get one
    label.
  - The adapter checks this for every run, and falls back to a majority vote if
    it fails.
  - `run.json` records `cells_with_mixed_point_labels`. It was 0 in every test.
  - With the locked scipy 1.17.1, `predict("marker")` is in input point order
    (checked against each point's pixel).
- **int32 indices for MiniBatchKMeans.**
  - The problem: scikit-learn 1.9.1's KMeans refuses sparse input with int64
    indices. The reference run hit this and wrapped `scipy.sparse.vstack`, which
    `Points2Regions._cluster` uses to stack the pixel features.
  - It does not occur with the locked versions. scipy 1.17.1's `vstack`
    downcasts int64 indices by itself. On a reference-scale synthetic section
    (112,000 cells, 2,000 genes, 17.6M points, 215M feature nonzeros), the
    features already have int32 indices.
  - Two guards remain, as no-ops:
    - a `vstack` wrapper, set only on the `points2regions._points2regions`
      module's `sp` name (scipy itself is not patched);
    - a downcast of the extracted feature matrix, which `kmeans.predict` also
      sees, so wrapping `vstack` alone would not cover it.
  - `run.json` records `features_index_dtype`, `features_downcast_int32` and
    `vstack_downcasts`. Above 2^31 nonzeros the run fails with a clear error.
- **Not exposed.** `min_num_pts_per_pixel` keeps its upstream default of 0, so no
  pixel is background.
- **Unlabeled cells.** Cells without counts in the selected genes have no points
  and stay unlabeled (`unlabeled_reason`).

`run.json` also records `n_points`, `n_genes_used`, `n_pixels`, `features_nnz`,
`pixel_smoothing` and the k-means `inertia`.

## Measured

- **Reference** (spec section 14, L2_12, 112,312 cells × 10,000 genes, 16
  threads): 41 s, 6.5 GB.
- **Synthetic, this adapter** (`dega_multiverse.synthetic`, 4 vertical regions;
  macOS arm64, 4 threads):

  | data | labels | runtime | peak RSS | ARI vs region |
  |---|---|---|---|---|
  | smoke, 2,000 cells | 10 (default) | 0.3 s | 0.36 GB | 0.66 (every label inside one region) |
  | smoke crop of 3,000 cells, `n_labels=4` | 4 (exact) | 0.3 s | 0.35 GB | 0.85 |
  | 112,000 cells, 2,000 genes, 2.55 mm square | 10 | 38 s | 4.4 GB | 0.81 |

## Known limits

- **Memory and time grow with the total counts.** There is one point per count,
  and upstream builds a points × genes matrix and loops over the points in
  Python (`attribute_matrix`). Deep data or `n_top_genes = 0` on a large panel
  makes many points.
- **Neighbourhoods come only from the smoothing.** With 1 µm pixels, a pixel
  usually holds one cell.
- **Features are not persisted.** The rasters are large, so they are recomputed
  in each job. A job with several (`pixel_width`, `smoothing_um`) settings keeps
  every fitted model in memory.
- **Labels are arbitrary ids.**

## License

Points2Regions is MIT licensed (Copyright (c) 2023 axanderssonuu). The adapter
imports the package and copies none of its code; it only replaces the module's
`sp` reference, as described above.

Regenerate the lock with `dega-multiverse env lock points2regions`.
