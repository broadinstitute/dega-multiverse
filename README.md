# dega-multiverse

Run many analyses of one spatial dataset in an organized way, with full provenance, and hand the results
to [Celldega](https://github.com/broadinstitute/celldega) to compare.

> **Status: early prototype (0.1.0.dev0).** The core works end to end. Every adapter builds its
> environment and passes a smoke run on synthetic data (macOS arm64, CPU); none has been run on real
> data or built on Linux yet. The design is in [dega-multiverse_spec.md](dega-multiverse_spec.md).

## Methods

| method | what it does | units | label count |
|---|---|---|---|
| `leiden` | Leiden on a kNN graph of PCA (scanpy); the reference for parameter sweeps | cells | search (resolution) |
| `hextile` | niches: hexagons clustered by cell-category composition (Celldega 0.30.0) | hexagons → cells | search (resolution) |
| `points2regions` | Points2Regions 0.0.6: k-means of smoothed gene-count rasters | cells as points | exact |
| `spagcn` | SpaGCN 1.2.7: graph-convolutional clustering, refined | 20 µm bins → cells | search (resolution) |
| `graphst` | GraphST 1.1.1: contrastive graph embedding, Leiden instead of mclust, refined | cells | search (resolution) |
| `gaston` | GASTON 0.0.3: layers along a learned isodepth (ordered labels, isodepth extra) | 20 µm bins → cells | exact |
| `spatialfusion` | SpatialFusion 0.3.0, RNA only: scGPT embeddings → AE + GCN → Leiden (two environments, downloads the scGPT checkpoint) | cells | search (resolution) |
| `labels` | imports an existing obs column as an analysis | cells | — |

Each adapter's README lists every adaptation from its upstream defaults, and every analysis records
them in its provenance.

## Why "multiverse"

A *multiverse analysis* (Steegen et al., 2016) runs the same data through every reasonable set of analysis
choices and reports the whole set of results, not the single result of one arbitrary path. Each set of
choices is a universe: the same entity, in a different hypothetical universe of data analysis.

dega-multiverse brings the idea to spatial omics. One dataset, such as a tissue section, stays fixed. Each
universe is one analysis of it:

- **A different algorithm:** for example, the spatial-domain methods SpaGCN, GraphST, GASTON,
  Points2Regions and SpatialFusion, or hextile niches.
- **The same algorithm with different parameters:** for example, Leiden clustering across numbers of
  neighbors, resolutions and random seeds.

New algorithms join the multiverse over time as adapters, without changes to the core. Celldega handles
the common task of comparing the outcomes of the different universes:

- which labels overlap,
- the consensus across universes,
- where the universes dispute that consensus,
- visual exploration, with a Yearbook portrait per universe and a Clustergram of their overlap.

> Steegen, S., Tuerlinckx, F., Gelman, A., & Vanpaemel, W. (2016). Increasing transparency through a
> multiverse analysis. *Perspectives on Psychological Science*, 11(5), 702–712.
> https://doi.org/10.1177/1745691616658637

## What it does

- **Prepare one dataset and record its content hash,** so every universe sees identical input.
- **Run each method in its own uv environment.** dega-multiverse builds and caches these environments
  from committed lock files.
- **Run parameter sweeps,** over parameters and seeds. Universes share the expensive steps, such as PCA
  or a trained embedding.
- **Match label counts (optional):** tune methods to a similar number of labels, for example 10 domains
  each, or sweep several methods over label counts to see where they agree most.
- **Run in the background:** jobs are detached, so a notebook kernel restart doesn't stop them, and a
  live progress widget shows them in the notebook.
- **Collect** every universe into one AnnData, with its provenance, ready for Celldega.

## Usage

```python
import dega_multiverse as dmv

mv = dmv.prepare(adata, workdir="runs/section_1", um_per_unit=1.0, obs_columns=["cell_type"],
                 provenance="QC'd cells of section 1")
mv.sweep("leiden", grid={"n_neighbors": [10, 15, 30], "resolution": [0.5, 1, 2]}, seeds=[0, 1, 2])
mv.add("leiden", name="leiden_k10", n_labels=10)      # bisection over resolution
mv.add("hextile", diameter=100, category="cell_type")  # niches from hexagon composition
mv.add("labels", name="annotation", column="cell_type")

job = mv.run(max_memory_gb=110)   # returns at once; shows a progress widget
dmv.monitor("runs/section_1")     # reattach after a kernel restart
adata = mv.collect(adata=adata)   # one label column per universe, plus provenance
print(dmv.describe(adata))        # a methods paragraph
```

Then compare the universes in Celldega: `dega.set.concat_sets`, `calc_overlap`, `match_colors`,
`calc_dispute`, and a multiverse `Yearbook` with one portrait per universe
(`multiverse=dmv.universes(adata)`, which titles each one). Pass `dmv.provenance(adata, name)` as the
`provenance=` of each `SetCollection`. Examples:

- [examples/Broad-Allen_Dev-Mouse-Brain_E15.5_Domain_Multiverse.ipynb](examples/Broad-Allen_Dev-Mouse-Brain_E15.5_Domain_Multiverse.ipynb):
  eight domain methods on one public Xenium section of the developing mouse brain, their consensus
  neighborhoods, and a multiverse Yearbook linked to a Clustergram of the domains' overlaps and gene
  signatures.
- [examples/Broad-Allen_Dev-Mouse-Brain_E15.5_Domain_Multiverse_Viz.ipynb](examples/Broad-Allen_Dev-Mouse-Brain_E15.5_Domain_Multiverse_Viz.ipynb):
  the Celldega exploration alone, read from that multiverse's work folder. It runs no method and
  downloads no dataset.
- [examples/leiden_sweep_synthetic.py](examples/leiden_sweep_synthetic.py): a Leiden sweep on
  synthetic data.

From a terminal:

```bash
dega-multiverse methods
dega-multiverse prepare section_1.h5ad runs/section_1 --obs-columns cell_type
dega-multiverse sweep runs/section_1 leiden --grid n_neighbors=10,15,30 resolution=0.5,1,2 --seeds 0,1,2
dega-multiverse run runs/section_1 --watch
dega-multiverse collect runs/section_1 runs/section_1/multiverse.h5ad
```

`$DEGA_MULTIVERSE_HOME` (default `~/.cache/dega-multiverse`) holds the environments, caches and job
state. Keep it on local disk.

**Reproducible environments without containers.** Each method's environment is built by uv from a
committed lock with hashes for every file, on an exact Python version (e.g. 3.11.13). kNN graphs are
built single-threaded, because pynndescent's graph changes with the thread count.

## Development

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -e ".[dev]"
.venv/bin/pytest                      # unit tests (a test method runs in this interpreter)
.venv/bin/pytest -m integration       # builds every method's environment and smoke-runs it (network, ~10 GB)
.venv/bin/dega-multiverse env check leiden --smoke
```

Add a method with `dega-multiverse method new <name>`, then `env lock` and `env check --smoke`. Methods
outside this repository are found through `$DEGA_MULTIVERSE_METHODS_PATH` or the
`dega_multiverse.methods` entry point.

## dega-multiverse and Celldega

| dega-multiverse | Celldega |
|---|---|
| Prepares the input, manages environments, runs universes, monitors jobs | Compares universes: overlap, consensus, dispute, matching colors |
| Writes one AnnData: a label column per universe and its provenance | Reads those columns, with no dependency on dega-multiverse |
| Doesn't depend on Celldega (methods that use it pin it in their own environment) | Visualizes them: Landscape, Yearbook, Clustergram |

## License

Academic Software License, © 2026 The Broad Institute, Inc. See [LICENSE.txt](LICENSE.txt). Commercial
entities: please contact partnering@broadinstitute.org for licensing opportunities.
