# leiden

Leiden clustering with scanpy 1.11.5 (Python 3.11): normalize_total → log1p →
highly variable genes → optional scaling → PCA → kNN graph → Leiden (igraph
flavor, 2 iterations).

Stages: `pca` (persisted in the stage cache), `neighbors`, `leiden`. A sweep over
`n_neighbors × resolution × seed` with the same PCA settings runs as one job:
PCA once, one graph per `n_neighbors`, then Leiden for each resolution and seed.

`n_labels` targets are met by geometric bisection over `resolution` in
[0.01, 5]; the trace is recorded in `run.json`.

Presets: `scanpy_defaults`, `all_genes` (targeted panels).

Regenerate the lock with `dega-multiverse env lock leiden`.
