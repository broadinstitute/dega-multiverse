# dega-domains: design and requirements

Draft, 2026-12-12. A starting brief for building `dega-domains`. Where the design below turns out to be wrong
in practice, change it and record why.

## 1. Goal

Make multi-method spatial-domain analysis turn-key. In a few calls, a user should be able to:

1. Prepare one section's data once.
2. Run several spatial-domain algorithms on it. Each runs in its own isolated environment, as a
   background job, and its results are saved in an organized layout.
3. Combine all results into one AnnData: one domain column per method plus each method's extra outputs.
4. Compare the methods with Celldega's `SetCollection` (domain × domain overlap, gene signatures per
   domain) and derive consensus domains.

It must be easy to add another algorithm later, when one is needed or requested, without changing the core.

The library automates work that was done by hand for one section of StrataMap E15.5 mouse brain data
(section `L2_12`, 112,312 cells). That work used five external methods, each in its own uv environment,
plus a comparison notebook. Section 12 lists the files.

## 2. Decisions already made

- **A separate library, not part of Celldega.** It is named `dega-domains` (import name `dega_domains`;
  the name is free on PyPI). Method adapters churn quickly: upstream breakage, re-pinning, new methods.
  They need their own release cycle, CI and issue tracker. Celldega can later expose it through an extra
  (`celldega[domains]`) or a thin `dega.domains` namespace that imports it lazily.
- **dega-domains depends on Celldega** and uses its set operations for the comparison.
- **dega-domains owns the environments.** Each method runs in its own uv environment, and dega-domains
  creates, caches, checks and reuses these environments. The adapters never install anything.
- **The boundary with Celldega is the AnnData layout** (section 5.3). Celldega reads obs columns and
  doesn't need to know dega-domains exists.

## 3. Scope

**v0.1 (in scope)**
- Input preparation and validation for a single section.
- An adapter format and a registry of adapters.
- Ports of the five existing external methods, plus a Leiden adapter and a hextile-niche adapter.
- uv environment management.
- A local background executor with a memory budget, caching and resume.
- `collect()` into one AnnData; `compare()` and `consensus()` on top of Celldega.
- A Python API and a CLI.
- A smoke-test mode for every adapter.

**Not in v0.1 (but keep the design open for them)**
- GPU-specific builds beyond picking CPU vs CUDA wheels; Slurm or cloud-batch executors.
- Containers, for methods that need R or other system libraries.
- Pooling and matching across sections (cohorts).
- Visualization: that stays in Celldega (Landscape, Clustergram).

## 4. Architecture

```
prepare_input(adata) ─► <workdir>/input/input.h5ad (+ input.json: hash, provenance)
                              │
run(methods) ── for each method: env manager (uv) ─► job (subprocess, detached)
                              │                           │
                              │          adapter run.py in its own env reads input.h5ad,
                              │          writes labels.parquet + run.json (+ extras)
                              ▼
collect() ─► one AnnData: obs["domain_<m>"], obsm["X_<m>"], obs extras, uns["domain_methods"]
                              │
compare() ─► Celldega SetCollection: membership, IoU overlap, signatures
consensus() ─► obs["consensus"] + groups (+ optional polygons)
```

Components:
- `dega_domains.input`: prepare and validate the input; hash it.
- `dega_domains.registry`: discover adapters (built in, user folders, entry points).
- `dega_domains.envs`: build, check, list and prune uv environments.
- `dega_domains.runner`: job queue, executors, status, caching.
- `dega_domains.collect`: merge outputs into one AnnData.
- `dega_domains.compare`: SetCollection construction, overlap, signatures, consensus.
- `dega_domains.cli`: the `dega-domains` command.

## 5. Data contracts

### 5.1 Input (`<workdir>/input/input.h5ad`)
- `X`: **raw integer counts**, cells × genes (CSR). The source can be `X` or a layer; validate that the
  values are non-negative integers.
- `obsm["spatial"]`: cell centroids in **µm**. The caller states the unit or scale factor; store
  `uns["dega_domains"]["um_per_unit"]`. Keep the original coordinates too, e.g. `obsm["spatial_px"]`, if the
  section's Celldega files (DegaFiles) are in image pixels.
- `obs_names`: unique, stable cell ids that match the section's DegaFiles, so results can be drawn in a
  Landscape.
- Optional obs columns that in-process methods need (e.g. a cell-cluster column for hextile niches).
- `input.json`: a content hash of X, obs_names, var_names and spatial; the number of cells and genes;
  the source; the creation time. **Save the code or function call that built the input.** In the run
  this design comes from, it wasn't saved and is now a reproducibility gap.

### 5.2 Adapter outputs (`<workdir>/methods/<method>/`)
- `labels.parquet`: columns `cell` (input `obs_names`) and `domain` (string). Every input cell should
  appear; cells a method cannot label get null. Hextile niches, for example, leave cells in sparse
  hexagons unlabeled.
- `run.json`, with at least: `method`, `adapter_version`, `params` (as resolved), `n_domains` (achieved),
  `domain_sizes_cells`, `n_cells_input`, `n_cells_labeled`, `unit` (cells or bins, plus bin size),
  `label_order` (`"arbitrary"` or `"ordered"`; GASTON's labels are ordered by isodepth), `runtime_s`,
  `timings_s` (per step), `peak_rss_gb` (including child processes), `threads`, `python`, `versions`
  (key packages), `torch_cuda`, `seed`, `date`, `notes` (any deviations from the package defaults).
  The existing scripts already write most of these fields; reuse them.
- Extras, declared in `method.toml`: per-cell continuous values (GASTON `isodepth`), per-cell embeddings
  (GraphST, 20 PCs, as `.npy` plus the cell order), bin tables (SpaGCN and GASTON bins), unrefined labels.
- `status.json` (written by the runner), `params.json` (input to the adapter), `log.txt`.

### 5.3 Combined AnnData (output of `collect()`)
This is the layout already used in this project (`data/domain_comparison/L2_12_domains.h5ad`):
- `obs["domain_<method>"]`: categorical string labels, one column per method (lowercase method name).
- `obs["<method>_<extra>"]`: continuous per-cell extras, e.g. `obs["gaston_isodepth"]`.
- `obsm["X_<method>"]`: embeddings, e.g. `obsm["X_graphst"]`.
- `uns["domain_methods"][<method>]`: that method's `run.json`. anndata 0.12 writes the nested dicts fine.
- `uns["consensus"]`: `groups` (consensus id → list of `method::domain`) and the settings, once
  `consensus()` has run; `obs["consensus"]` holds the labels.
- The counts are optional: `collect(adata=...)` adds the columns to a given AnnData (for example the
  analysis AnnData with all genes). Otherwise it returns an AnnData with only obs and obsm.

### 5.4 Work folder layout
```
<workdir>/
  input/        input.h5ad  input.json  build_input.py (or the recorded call)
  methods/<method>/  params.json  status.json  log.txt  labels.parquet  run.json  extras/...
  combined/     domains.h5ad  domain_sets.h5mu  consensus_polygons.parquet (optional)
```
`$DEGA_DOMAINS_HOME` (default `~/.cache/dega-domains`) holds `envs/`, `assets/` (model weights,
reference tables) and `cache/<method>/` (expensive intermediates). It must be on **local disk**: see
section 11.

## 6. Method adapters

### 6.1 Folder
```
methods/<name>/
  method.toml
  requirements.in            # constraints written by a person; comment why each pin exists
  requirements.cpu.lock      # generated by `uv pip compile`; one lock per accelerator (cpu, cu121, ...)
  run.py                     # implements the contract; never imports dega_domains
  README.md                  # what the method does, every adaptation, known limits
```

### 6.2 `method.toml` (draft schema)
```toml
[method]
name = "spagcn"
display_name = "SpaGCN"
upstream = "https://github.com/jianhuupenn/SpaGCN"
upstream_version = "1.2.7"
adapter_version = "0.1.0"
kind = "uv"                      # "uv" | "inprocess" | "labels" ; later "container"

[env]                            # one table per environment; SpatialFusion has two (main + scgpt)
python = "3.11"
indexes = { cpu = "https://download.pytorch.org/whl/cpu" }
check = "import torch, SpaGCN; assert torch.version.cuda is None"

[resources]
memory_gb = 8                    # used by the scheduler; measured value plus some headroom
threads = 16
gpu = "none"                     # "none" | "optional" | "required"

[params]                         # defaults; user overrides are merged and validated
n_domains = 10
bin_um = 20.0
p = 0.5
seed = 100

[smoke]                          # overrides for the small smoke run
max_cells = 2000

[outputs.extras]
bins = { file = "bins.parquet", kind = "table" }
# gaston: isodepth = { file = "isodepth.parquet", kind = "obs" }
# graphst: emb = { file = "emb_pca.npy", kind = "obsm", order = "labels" }

[[assets]]                       # optional downloads: url, sha256, target; allow placing them manually
```

### 6.3 `run.py` interface
`<env>/bin/python -u run.py --input <input.h5ad> --params <params.json> --out <method dir> --cache <cache dir> [--smoke]`

- The runner puts a small standalone helper module on `PYTHONPATH`; it depends only on the standard
  library and pandas. It provides: thread caps (`OMP/MKL/OPENBLAS/NUMBA_NUM_THREADS`, and
  `torch.set_num_threads` if torch is present), writing `labels.parquet` and `run.json`, peak RSS
  including children (`getrusage`), and step timers.
- Each adapter maps the common `n_domains` parameter onto its method: `num_clusters`, `num_layers`, or a
  Leiden resolution scan. It reports the number of domains actually achieved.
- Adapters cache expensive intermediates in `--cache`, keyed by the input hash and the relevant
  parameters (GLM-PCA, the GraphST embedding, scGPT embeddings).

### 6.4 Adapter kinds
- `uv`: its own environment (all external methods).
- `inprocess`: runs in dega-domains' own environment with Celldega and scanpy (hextile niches,
  Leiden on the section).
- `labels`: imports an existing obs column as a "method" (e.g. global Leiden clusters, or a manual
  annotation drawn in a Landscape).
- `container`: reserved for methods that need R or other system libraries.

### 6.5 Adding a method
Provide `dega-domains method new <name>`, which creates the adapter folder from a template. A new
adapter must pass `env check` and the smoke run before it is accepted. Third-party adapter packages
register through an entry point (`dega_domains.methods`), and local adapter folders can be added with
`DEGA_DOMAINS_METHODS_PATH`.

## 7. Environment management (owned by dega-domains)

- **Getting uv:** depend on the `uv` PyPI package and call `uv.find_uv_bin()`, with a minimum uv version.
  No separate install is needed.
- **Build:** `uv venv --python <v> --managed-python <tmp>`, then `uv pip sync` from the lock file for the
  current accelerator, with the declared indexes. Then run the `check` command, write a `.ready` marker,
  and rename the folder into place atomically.
- **Cache key:** `envs/<method>-<env>-<accel>-<hash>`, where the hash covers the lock file, the Python
  version, the platform and the uv minor version. A different lock file means a new environment; old ones
  are removed by `env prune`.
- **Concurrency:** a file lock per environment, so two jobs never build the same one. A failed build
  never gets a `.ready` marker.
- **Accelerator:** auto-detect (`nvidia-smi`), allow an override, and record it in `run.json`.
- **Re-pinning:** `dega-domains env lock <method>` runs `uv pip compile requirements.in` (for maintainers).
  The locks are committed.
- **Assets:** downloaded once into `assets/` and verified by sha256. Manual placement must also work
  (e.g. the scGPT checkpoint comes from Google Drive, which fails for scripts often enough to matter).
- **Size:** the six environments of the five methods here are about 6 GB together (gaston 1.9 GB, spatialfusion 1.8 GB,
  spatialfusion-scgpt 1.6 GB, graphst 0.3 GB, spagcn 0.2 GB, points2regions 0.2 GB). uv's package cache
  makes rebuilds mostly local copies.
- CLI: `env build [methods]`, `env check [methods]` (import check plus smoke run), `env list`,
  `env prune`, `env lock <method>`.

## 8. Running jobs

- **Must not block the kernel and must survive a kernel restart.** `run(..., detach=True)` starts a small
  supervisor process (`dega-domains supervise <workdir>`) in its own session. The supervisor owns the
  queue and starts each method as a subprocess. All state lives in `status.json` files; `status()` only
  reads them.
- **Status values:** `queued`, `building_env`, `running`, `done`, `failed`, `cached`, `cancelled`. Each
  status records the PID, start and end times, the exit code and the tail of the log.
- **Local executor with a memory budget:** start queued jobs while the sum of their declared `memory_gb`
  fits within `max_memory_gb`, and their threads fit within the CPU count. For example, on 123 GB and
  32 CPUs, SpatialFusion (about 105 GB) runs alone while the small methods run side by side. Re-check the
  memory actually free before each start.
- **Caching and resume:** skip a method when `done` outputs exist for the same input hash, resolved
  parameters, adapter version and lock-file hash. `run()` after a crash only re-runs what is missing.
  Provide `force=[methods]`.
- **Failure handling:** one method failing never stops the others. Errors must clearly say whether the
  environment build or the method itself failed, and point to the log.
- **Smoke mode:** `run(..., smoke=True)` uses `[smoke]` overrides and a reproducible 2,000-cell subsample,
  writing to a separate work folder.
- **Later:** Slurm and cloud-batch executors behind the same interface, and a way to export the adapters
  as Snakemake or Nextflow steps.

## 9. Combining and comparing

### 9.1 `collect(workdir, adata=None, methods=None)`
Builds the layout from section 5.3, with labels reindexed to `adata.obs_names`. It reports cells
missing per method. An importer, `import_legacy(...)`, reads the existing `data/domain_methods/L2_12/`
outputs (`<method>_domains.parquet` + `<method>_run.json`), so that the validation in section 13 can work
without re-running anything.

### 9.2 `compare(adata, methods=None)`
Uses Celldega (0.29.0 API; this runs in 1.6 s for 78 domains from 8 methods on 112k cells × 3,000 genes):
```python
sets = dega.concat_sets(
    [dega.SetCollection(adata=adata, set_col=f"domain_{m}", name=m) for m in methods], names=methods
)  # set names "method::domain"
sets.calc_overlap(metric="iou", key="overlap")              # sets.relations["overlap"], domain x domain
sets.calc_signature(adata, modality_name="expression", aggregate="mean", normalization="log1p_cpm")
```
A `SetCollection.from_obs(adata, columns)` constructor would be a good upstream addition to Celldega.
Until then, wrap it in dega-domains.

### 9.3 `consensus(sets, adata, ...)`
Port the algorithm from `dev/nb_src/6.0_Domain_Comparison.py` (section 3):
1. Distance = 1 − IoU between all domains (diagonal 0). Average-linkage tree, cut at distance
   `1 − min_group_iou` (default `min_group_iou = 0.25`). Domains of one method share no cells, so a group
   usually holds at most one domain per method.
2. Every voting method votes for each cell: the group that the cell's domain belongs to. A cell gets the
   group with at least `min_agree` of the votes (default 0.5); otherwise it is `mixed`.
3. Groups with fewer than `min_consensus_cells` cells (default 1,000) become `mixed`. Groups are named
   `CD1`, `CD2`, … by size.
4. Return the labels and `groups`, and write `obs["consensus"]` and `uns["consensus"]`.

Requirements:
- Separate the methods that **vote** (`voters=`) from the methods that are **compared**. Whether
  non-spatial Leiden and a second hextile scale should vote is an open question (section 14).
- Optional `consensus_polygons(...)`: give each hexagon of a grid (Celldega `generate_hextile`, 100 µm)
  its most common consensus label, then dissolve per label into a GeoDataFrame in µm. Hexagons where
  `mixed` wins should become an explicit `mixed` polygon rather than a gap (see section 14).

On L2_12 with 8 methods (78 domains), the current settings give 11 consensus domains of 1,587 to 20,799
cells; 11,614 cells (10.3%) are `mixed`.

## 10. API and CLI (sketch)

```python
import dega_domains as dd

dd.prepare_input(adata, workdir="runs/L2_12", counts_layer=None, spatial_key="spatial", um_per_unit=1.0)
run = dd.run("runs/L2_12", methods=["spagcn", "graphst", "gaston", "points2regions", "spatialfusion"],
             params={"n_domains": 10, "spagcn": {"bin_um": 20}}, max_memory_gb=110, detach=True)
run.status()                 # table: method, state, runtime, peak memory, log tail
run.wait(); run.logs("graphst")
adata = dd.collect("runs/L2_12", adata=adata)
sets = dd.compare(adata)
dd.consensus(sets, adata, min_group_iou=0.25, min_agree=0.5, min_consensus_cells=1000)
```

```
dega-domains methods                         # list available adapters with resources
dega-domains env build|check|list|prune|lock
dega-domains input prepare <h5ad> --out runs/L2_12 [--counts-layer ...] [--um-per-unit ...]
dega-domains run runs/L2_12 --methods spagcn,graphst --max-memory-gb 110 [--smoke] [--force m1,m2]
dega-domains status runs/L2_12
dega-domains collect runs/L2_12 [--adata cells.h5ad] --out runs/L2_12/combined/domains.h5ad
```

## 11. Initial methods (port these)

The reference implementations are the run scripts in
`/home/jovyan/workbench/nf_stratamap_mouse_brain/domain_methods/<Method>/`. Each folder's README records
the exact install commands, parameters and every deviation from the package defaults, and its
`requirements*.txt` is a `uv pip freeze` of the environment used. Measured on L2_12 (112,312 cells,
10,000 genes), 16 threads, CPU only, 32 CPUs and 123 GB RAM:

| adapter | upstream | python | unit | runtime | peak RSS | key adaptations |
|---|---|---|---|---|---|---|
| points2regions | Points2Regions 0.0.6 | 3.11 | cells as synthetic points (one per count of 2,000 HVGs, at the centroid) | 41 s | 6.5 GB | pixel 1 µm, smoothing 100 µm; wraps `sp.vstack` so MiniBatchKMeans gets int32 indices |
| spagcn | SpaGCN 1.2.7 | 3.11 | 20 µm bins (16,159; median 7 cells) | 192 s | 4.7 GB | dense n×n does not fit for cells (~50 GB per matrix); `search_l(p=0.5)`, `search_res` → 0.25; refine shape `square` |
| graphst | GraphST 1.1.1 | 3.11 | cells | 54 min train + 9 min clustering | 12.3 GB | sparse spatial graph (3-NN, Stereo path); Leiden (igraph flavor, descending resolution scan) instead of R mclust; KD-tree refinement (50 NN); embedding cache |
| gaston | gaston-spatial 0.0.3 | 3.11 | 20 µm bins | 19 min GLM-PCA + 53 min training | 6.0 GB | GLM-PCA 20 dims of the top 5,000 genes (penalty 5), cached; [100,100] network, 50,000 epochs × 3 restarts (lowest loss); 10 layers; isodepth also evaluated per cell; needs undeclared `kneed` |
| spatialfusion | SpatialFusion 0.3.0 | 3.10 (two envs) | cells | 69 min (scGPT 67 min) | **103.5 GB** (scGPT step) | RNA-only; scGPT whole-human embeddings of 1:1 mouse→human orthologs (MGI table; 3,768 genes, 68% of counts); packaged AE + RNA GCN (30-NN); Leiden res 0.13 by bisection; torch 2.2.1 + PyPI dgl 2.1.0; CPU `map_location` for the checkpoint |
| hextile | Celldega `nbhd` | inprocess | hexagons (100 and 200 µm) | seconds | small | `generate_hextile` → `calc_nbhd_by_pop` over a cell-cluster column (`min_cells=10`) → PCA 15 → neighbors 15 → Leiden res 0.3 (igraph, `n_iterations=2`); cells take their hexagon's niche. Parameter: diameter |
| leiden | scanpy / existing labels | labels or inprocess | cells | — | — | expression-only baseline, no spatial information; here the global `leiden_0.5` column |

Notes:
- Every method here was given `n_domains = 10`. The labels are arbitrary ids, except GASTON's, which are
  ordered by isodepth.
- SpatialFusion's scGPT step keeps all tokenized cells in memory. **Embed in chunks of cells** in the
  adapter, so larger sections don't run out of memory. A 2,000-cell test ran in 104 s.
- The SpatialFusion scGPT environment also needs a git checkout (`microsoft/zero-shot-scfoundation`
  v0.1.1) and SpatialFusion's `workflows/unimodal-embeddings/scripts/`, plus two assets: the scGPT
  whole-human checkpoint and the MGI `HOM_MouseHumanSequence.rpt` table. Model these as assets and env
  setup steps.
- Check each upstream license before copying or patching upstream code into an adapter.

## 12. Pitfalls already hit (build them in)

- **scanpy 1.11.5 with pynndescent ≥ 0.7:** `sc.pp.neighbors` fails on ≥ 8,192 observations with
  `'csr_array' object has no attribute 'getnnz'`. Pin `pynndescent==0.5.13` and `umap-learn==0.5.12` in
  every environment that calls `sc.pp.neighbors`.
- **louvain:** wheels exist only for `louvain==0.8.1`, which needs `python-igraph<0.11` (SpaGCN).
- **Dense n × n matrices** (SpaGCN, GraphST's default graph) do not fit for about 100k cells: bin the
  cells, or use sparse graphs. Make the bin size a declared parameter, and choose bins automatically
  above a cell-count threshold.
- **leidenalg with `n_iterations=-1`** (GraphST's default clustering) did not finish one resolution in
  14 minutes on 112k cells. Use `flavor="igraph", n_iterations=2`.
- **R-only steps** (GraphST's mclust) cannot be installed by uv. Replace them and record it in `notes`,
  or use a container later.
- **Torch on CPU:** install from the PyTorch CPU index and assert `torch.version.cuda is None`. Some
  checkpoints hold GPU tensors and need `map_location="cpu"`.
- **Thread caps:** set the BLAS and numba variables before importing numpy, and set torch threads.
  Without caps, parallel jobs oversubscribe the CPUs.
- **Peak memory** must include child processes: SpatialFusion's scGPT step runs as a subprocess.
- **Storage:** `/home/jovyan/workbench` is an s3fs mount. Small files, symlinks and directory listings are
  slow or unreliable there, so keep `$DEGA_DOMAINS_HOME` (envs, caches, assets) on local disk. Putting
  the repository's working tree on the mount is fine, but push it to a remote, because local disk is lost
  with the VM.
- **Cell ids:** keep `obs_names` identical to the DegaFiles cell names, so Landscape views can show
  the results.

## 13. Milestones and acceptance criteria

1. **Skeleton:** the package (`pyproject.toml`, depending on `uv`, `anndata`, `pandas`, `celldega`), the
   contracts, the adapter loader and the CLI. *Done when* `dega-domains methods` lists the adapters and
   `prepare_input` validates the counts and µm coordinates and writes `input.json` with its hash.
2. **Environments:** build, check, list, prune and lock. *Done when* all environments build on a fresh CPU
   VM from the committed locks, and `env check` passes.
3. **Adapters:** port the five scripts, plus hextile and leiden. *Done when* a smoke run of every adapter
   on a 2,000-cell L2_12 subsample succeeds, and each `run.json` has all required fields.
4. **Runner:** a detached supervisor, the memory budget, status, caching and resume. *Done when* killing
   the Python kernel does not stop a run, a second `run()` is all `cached`, and changing one parameter
   re-runs only that method.
5. **Collect, compare and consensus.** *Done when* `import_legacy` + `collect` on
   `/home/jovyan/workbench/nf_stratamap_mouse_brain/data/domain_methods/L2_12/` reproduces every
   `obs["domain_*"]` column of `data/domain_comparison/L2_12_domains.h5ad` exactly, and `consensus()`
   reproduces its `obs["consensus"]` and `uns["consensus"]["groups"]` exactly.
6. **Full re-run on L2_12** (about 3 hours of compute in total): report the adjusted Rand index of each
   method against the existing labels. Expect 1.0 where the seeds and locks are identical. Explain any
   value clearly below that, e.g. thread non-determinism in torch.
7. **Integration:** switch the project's `6.0_Domain_Comparison` notebook to `dd.run` (all cached) →
   `dd.collect` → `dd.compare` → `dd.consensus`. The notebook is built from
   `dev/nb_src/6.0_Domain_Comparison.py` with `dev/mknb.py` and run with `dev/run_nb.sh`. The notebooks
   are also edited by hand in Jupyter: **diff the `.ipynb` against its source before rebuilding**, and copy
   any hand edits into the source. Keep notebook text concise and focused on the method.
8. **Later:** public CI on a synthetic or public dataset (do not commit StrataMap data), docs, a PyPI
   release, Slurm and cloud-batch executors, containers, cohort pooling, and `SetCollection.from_obs`
   upstream in Celldega.

## 14. Open questions

- **Who votes in the consensus?** On L2_12, mixed cells come from methods disagreeing along domain
  borders. In mixed cells, Leiden (non-spatial) sides with the leading group 15% of the time, Hextile200
  18%, GraphST 61% and SpatialFusion 58%. Dropping Leiden and Hextile200 from the vote cuts mixed cells
  from 10.3% to 3.7%. A good default might be: compare everything, but by default exclude non-spatial
  methods and duplicate scales from the vote.
- **Mixed hexagons in the polygons:** draw them as a grey `mixed` polygon instead of leaving gaps.
  Currently 117 of 1,047 hexagons are dropped.
- **Cohorts:** per-section ids are not comparable across sections. Prefix sets with the section, and
  decide how to match domains across sections, or whether to run methods on the cohort jointly.
- **Repository location:** suggested as its own git repository, e.g. `/home/jovyan/workbench/dega_domains`,
  pushed to a remote.
- **The `n_domains` policy:** a fixed target for every method (as here), versus each method's own model
  selection, recorded in `run.json`.

## 15. Reference material on this workbench

All paths are under `/home/jovyan/workbench/nf_stratamap_mouse_brain/`:
- `domain_methods/README.md`: overview of the five runs (table of settings, runtimes, memory).
- `domain_methods/<Method>/`: `run_<method>.py`, `README.md`, `requirements*.txt`, logs;
  `SpatialFusion/scgpt_embed.py`.
- `data/domain_methods/L2_12_input.h5ad`: the input used (112,312 cells × 10,000 genes, raw counts,
  `obsm["spatial"]` in µm, `obsm["spatial_px"]`; `uns["note"]` describes it).
- `data/domain_methods/L2_12/`: outputs of the five methods (`<method>_domains.parquet`,
  `<method>_run.json`, extras).
- `data/domain_comparison/`: `L2_12_domains.h5ad` (the combined AnnData, section 5.3),
  `L2_12_domain_sets.h5mu` (SetCollection with IoU), `L2_12_consensus_domains.parquet` (polygons).
- `dev/nb_src/6.0_Domain_Comparison.py`: current comparison and consensus code (Celldega 0.29.0).
- `dev/nb_src/4.0_NeighborhoodCollection.py`: the hextile niche settings.
- `PLAN.md`: project notes; section 2 describes where the per-section AnnDatas (10,000 genes) and the
  QC'd cells come from.
- Jupyter kernel: `~/.local/share/rwb/venv` (Celldega 0.29.0, anndata 0.12.19, scanpy 1.11.5).
  Existing method environments: `~/.local/share/uv-envs/<method>` (local disk, lost with the VM).
  uv 0.13.9 is installed.
