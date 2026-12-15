# dega-multiverse: design and requirements

Draft 2, 2026-12-12. It replaces `dega-domains_spec.md` (draft 1, kept for reference) and widens it from
spatial domains to any comparison of analyses of one dataset. Where the design below turns out to be
wrong in practice, change it and record why.

**Implementation status (0.1.0.dev0, 2026-12-12).** Milestones 1–3 have a first implementation in
`src/dega_multiverse/`: `prepare`, the plan (`add`, `sweep`, presets, multi-method sweeps), the
environments (universal locks, build, check, list, prune), the supervisor, stages and the stage cache,
smoke runs, `collect` with label QC, `provenance`, `describe`, the progress widget and the CLI. The
adapters are `leiden`, `hextile` (Celldega 0.30.0), `labels` and the five domain adapters of milestone 4
(`points2regions`, `spagcn`, `graphst`, `gaston`, `spatialfusion`, section 14). Each passes `env check
--smoke` on macOS arm64; none has been built on Linux or run on L2_12 yet, so the rest of milestone 4's
acceptance (and milestones 5–7) is open. Section 19 lists what the SACCELERATOR paper added to this
design.

## 1. Goal

**One dataset, many analyses.** A user should be able to do the following in a few calls:

1. Prepare one dataset once. This input never changes afterwards.
2. Declare the analyses to compare: **different algorithms** (SpaGCN, GraphST, GASTON, …), or **one
   algorithm across parameters and seeds** (Leiden over `n_neighbors` × `resolution` × seed).
3. Run them. Each method runs in its own isolated uv environment, as background jobs that a notebook can
   monitor with a live progress widget. Results are cached and saved in an organized layout.
4. Collect every result into one AnnData: a label column per analysis, each analysis's extra outputs,
   and full provenance.
5. Hand the AnnData to Celldega, which compares the analyses (overlap, matching colors, consensus,
   dispute) and lets the user explore them visually (a Yearbook portrait per analysis, a Clustergram of
   their overlap).

The name comes from *multiverse analysis*: run one dataset through every reasonable set of analysis
choices and see which results hold up. Each analysis is a universe: the same entity, in a different
hypothetical universe of data analysis. In Celldega's terms (`src/celldega/viz/ROADMAP.md`),
dega-multiverse dresses one dataset in many outfits. The result is a cohort of analyses of one dataset.
New algorithms join the multiverse over time, and Celldega handles the common task of comparing the
outcomes of the universes. The README cites the paper:

> Steegen, S., Tuerlinckx, F., Gelman, A., & Vanpaemel, W. (2016). Increasing transparency through a
> multiverse analysis. *Perspectives on Psychological Science*, 11(5), 702–712.
> https://doi.org/10.1177/1745691616658637

Adding a method, or a new kind of sweep, must not require changes to the core.

The library automates work done by hand on one section of the StrataMap E15.5 mouse brain data
(section `L2_12`, 112,312 cells): five external spatial-domain methods, each in its own uv environment,
plus a comparison notebook. Those methods are the first adapters (section 14). A Leiden parameter sweep
is the first end-to-end use (section 16, milestone 3). Section 18 lists the reference files.

## 2. Decisions already made

- **A separate library, not part of Celldega:** `dega-multiverse`, imported as `dega_multiverse`, used
  as `import dega_multiverse as dmv`. The name was free on PyPI on 2026-12-12. Method adapters churn
  quickly (upstream breakage, re-pinning, new methods), so they need their own release cycle, CI and
  issue tracker.
- **dega-multiverse ends at `collect()`.** Comparison, consensus, dispute, colors and views belong to
  Celldega. **The boundary is the AnnData layout** (section 6.3): Celldega reads obs columns and `uns`,
  and doesn't need to know that dega-multiverse exists.
- **No hard dependency on Celldega.**
  - Celldega pulls in spatialdata, rasterio, geopandas and anywidget front ends, and it requires
    Python 3.11–3.12.
  - A method that uses Celldega (hextile niches) pins it in its own environment, like any other method.
  - Celldega can later expose this library through an extra (`celldega[multiverse]`) without a circular
    dependency.
- **dega-multiverse owns the environments.** Each method runs in its own uv environment, and
  dega-multiverse creates, caches, checks and reuses them. Adapters never install anything.
- **The dataset is fixed.** One prepared input has one content hash. Preprocessing (HVG count,
  normalization, PCA dimensions) is part of each analysis and recorded in its parameters; the input is
  raw counts.
- **The output of an analysis is per-element categorical labels plus declared extras.** Celldega's set
  tools compare exactly that. It covers clusterings, spatial domains, niches and cell typing. Comparing
  continuous outputs, such as embeddings, is later.

## 3. Vocabulary

| Term | Meaning |
|---|---|
| **multiverse** | A work folder: one prepared input and the analyses run on it. |
| **analysis** (a universe) | A named method plus its resolved parameters, e.g. `graphst`, `hextile_100`, `leiden_nn15_res1_s0`. One label column in the output. User-facing docs may call it a universe; the API and file layout say "analysis". |
| **sweep** | A generator of analyses: one method over parameter axes (a grid or a list) and seeds. |
| **method** (adapter) | The code, environments and defaults that run analyses (`methods/<name>/`). |
| **stage** | One step of a method (e.g. `pca`, `neighbors`, `leiden`). Analyses that share earlier stages share their results. |
| **job** | One process the runner starts: one method, one environment, one or more analyses that share stages. |
| **element** | What gets labeled: cells, or bins or hextiles (`element_type`). |

## 4. Scope

**v0.1 (in scope)**
- Preparing and validating the input for one dataset.
- An adapter format, a registry of adapters, and stages shared across analyses.
- Declaring analyses: one at a time, sweeps over parameters and seeds, and an optional target number of
  labels.
- Adapters: a staged Leiden adapter, a hextile-niche adapter, ports of the five external domain methods,
  and `labels` imports.
- uv environment management.
- A detached supervisor per machine, with a memory and thread budget, caching and resume.
- A live progress widget for notebooks, and a text status for terminals.
- `collect()` into one AnnData with provenance; `provenance()` and `describe()` helpers.
- A Python API and a CLI.
- A smoke-test mode for every adapter.

**Not in v0.1 (but keep the design open for them)**
- GPU-specific builds beyond picking CPU or CUDA wheels; Slurm or cloud-batch executors.
- Containers, for methods that need R or other system libraries.
- Cohorts: the same analyses over many datasets.
- Analyses that depend on other analyses' outputs (e.g. hextile niches over each Leiden resolution).
- Comparing continuous outputs (embeddings, isodepth).
- Comparison, consensus and visualization: those are Celldega's (section 12).

## 5. Architecture

```
prepare(adata) ─► <workdir>/input/input.h5ad (+ input.json: hash, provenance)
                          │
add() / sweep() ─► <workdir>/multiverse.toml (the declared analyses)
                          │
run() ─► machine supervisor ─► env manager (uv) ─► jobs (detached subprocesses)
           │  budget, queue, state              │
           │                       adapter run.py in its own env: stages shared
           │                       across the job's analyses; writes labels.parquet
           │                       + run.json (+ extras) per analysis
           ▼
monitor() ─► progress widget (notebook) / status --watch (terminal)
                          │
collect() ─► one AnnData: obs[<prefix><analysis>], obsm, uns["dega_multiverse"]
                          │
Celldega 0.30 ─► SetCollection, concat_sets, calc_overlap, Clustergram, cut_tree,
                 match_colors, calc_dispute, Yearbook (section 12)
```

Components:
- `dega_multiverse.input`: prepare, validate and hash the input; record its provenance.
- `dega_multiverse.registry`: find adapters (built in, user folders, entry points).
- `dega_multiverse.plan`: `add()`, `sweep()`, analysis naming, `multiverse.toml`.
- `dega_multiverse.envs`: build, check, list, prune and lock uv environments.
- `dega_multiverse.runner`: the supervisor, job grouping, budget, state, caching, resume.
- `dega_multiverse.monitor`: the progress widget and the text status.
- `dega_multiverse.collect`: merge outputs into one AnnData; `provenance()`, `describe()`,
  `import_legacy()`.
- `dega_multiverse.cli`: the `dega-multiverse` command.

## 6. Data contracts

### 6.1 Input (`<workdir>/input/input.h5ad`)
- **`X`:** raw integer counts, elements × genes (CSR). The source can be `X` or a layer; check that the
  values are non-negative integers.
- **`obsm["spatial"]`:** element centroids in **µm**.
  - The caller states the unit or scale factor; store it as `uns["dega_multiverse"]["um_per_unit"]`.
  - If the dataset's DegaFiles are in image pixels, also keep the original coordinates, e.g.
    `obsm["spatial_px"]`.
- **`obs_names`:** unique, stable element ids that match the dataset's DegaFiles, so results can be drawn
  in a Landscape or Yearbook.
- **`element_type`:** `cell` (default), `bin` or `hextile`, stored in `uns`. Celldega's
  `SetCollection(element_type=...)` uses the same values. The ROADMAP plans domains computed on hextiles
  from raw transcripts.
- **Optional obs columns that some methods need** (e.g. a cell-cluster column for hextile niches).
  - Declare them with `prepare(obs_columns=[...])`; they are part of the input hash.
  - Leave everything else out.
- **Keep the file minimal.** Use plain string `obs_names`/`var_names` and no nullable or exotic dtypes:
  method environments may have old anndata versions (section 15).
- **`input.json`:**
  - a content hash of X, `obs_names`, `var_names`, `spatial` and the declared obs columns;
  - the number of elements and genes, and the element type;
  - the creation time;
  - the source path with its file hash;
  - the arguments `prepare()` was called with;
  - the free-text `provenance=` the caller gives. `prepare()` can't record code that ran before it: in
    the original L2_12 run that code was not saved, a reproducibility gap. Say where the AnnData came
    from.

### 6.2 Analysis outputs (`<workdir>/analyses/<analysis>/`)
- **`labels.parquet`:** columns `element` (input `obs_names`) and `label` (string).
  - Every input element should appear.
  - Elements that an analysis cannot label get null: hextile niches, for example, leave cells in sparse
    hexagons unlabeled.
- **`run.json`, with at least:**
  - identity: `analysis`, `method`, `adapter_hash`, `lock_hash`;
  - parameters: `params` (as resolved), `sweep` and `coords` (when made by a sweep), `seed`;
  - label counts: `n_labels_target`, `n_labels_achieved`, `count_mode`, `search_trace` (section 8.5),
    and `label_sizes`;
  - coverage: `n_elements_input`, `n_elements_labeled`, `unlabeled_reason`;
  - units: `element_type`, plus bin or hextile size where the method works on bins;
  - `label_order`: `"arbitrary"`, or `"ordered"` (GASTON's labels are ordered by isodepth);
  - cost: `runtime_s`, `timings_s` (per stage), `peak_rss_gb` (including child processes), `threads`;
  - environment: `python`, `versions` (key packages), `accelerator`, `torch_cuda`;
  - `date`;
  - `notes`: every deviation from the package defaults.

  The existing scripts already write most of these fields; reuse them.
- **Extras, declared in `method.toml`:**
  - per-element continuous values (GASTON `isodepth`);
  - per-element embeddings (GraphST, 20 PCs, as `.npy` plus the element order);
  - bin tables (SpaGCN and GASTON bins);
  - unrefined labels.
- **Also:** `params.json` (input to the adapter), and `status.json` and `log.txt` (copied from the live
  state when the job ends; section 10.2).

### 6.3 Combined AnnData (output of `collect()`)
- **`obs[f"{prefix}{analysis}"]`:** categorical string labels, one column per analysis.
  - Ordered categorical when `label_order == "ordered"`.
  - `prefix` defaults to `""`. `prefix="domain_"` reproduces the layout of
    `data/domain_comparison/L2_12_domains.h5ad`.
  - Celldega's Yearbook matches a source named `graphst` to an obs column `graphst` or
    `domain_graphst`.
- **`obs[f"{prefix}{analysis}_{extra}"]`:** continuous per-element extras, e.g.
  `obs["domain_gaston_isodepth"]`.
- **`obsm[f"X_{analysis}"]`:** embeddings, e.g. `obsm["X_graphst"]`.
- **`uns["dega_multiverse"]`:** provenance (section 6.4). anndata 0.12 writes nested dicts fine.
- **No colors (`*_colors`).** Celldega's `match_colors` writes those.
- **Counts are optional.** `collect(adata=...)` adds the columns to a given AnnData (for example the
  analysis AnnData with all genes), reindexed to its `obs_names`, and reports elements missing per
  analysis. Otherwise it returns an AnnData with only obs, obsm and uns.

### 6.4 Provenance (`uns["dega_multiverse"]`)
What Celldega, a paper's methods section, or a later reader needs, without access to the work folder:
- **Top level:**
  - `version`, `date`, `workdir`, `input_hash`, `element_type`, `um_per_unit`;
  - `input`: the contents of `input.json`;
  - `machine`: CPUs, RAM, accelerator (also recorded per analysis, since analyses may run on different
    machines);
  - `degafiles`: `base_url` and `cell_name_prefix`, if given at `prepare()`, so a Landscape or
    Yearbook opens on the same cells;
  - `prefix`: the obs column prefix used.
- **`sweeps[<sweep>]`:** `method` and `axes` (parameter → list of values). Celldega could lay out
  Yearbook portraits on these axes (section 12.3).
- **`analyses[<analysis>]`:** the analysis's `run.json`, plus the following.
  - Identity:
    - `obs_column`;
    - `display_name`;
    - `description` (one line, for portrait titles, tooltips and Clerk);
    - upstream `url`, `version` and `citation`.
  - `spatial`: whether the method uses spatial positions. Leiden on expression does not.
  - `scale_um`: e.g. the hexagon diameter.
  - `extras`: the obs and obsm keys that `collect()` added.

  `spatial` and `scale_um` let the notebook pick which analyses vote in Celldega's `calc_dispute`
  (section 17).

Helpers:
- `dmv.provenance(adata, analysis)` returns the dict to pass as
  `dega.SetCollection(..., provenance=...)`.
- `dmv.describe(adata, analyses=None)` writes a methods paragraph in markdown from the provenance (method,
  version, parameters, deviations, label counts). Use it in a paper, or as a `Matrix(description=...)`,
  which Clerk reads.

### 6.5 Work folder and home
```
<workdir>/
  multiverse.toml     the declared analyses and sweeps (section 9.1)
  input/              input.h5ad  input.json
  analyses/<analysis>/  params.json  status.json  log.txt  labels.parquet  run.json  extras/...
  combined/           multiverse.h5ad (collect output)
```
- **`$DEGA_MULTIVERSE_HOME`** (default `~/.cache/dega-multiverse`) holds:
  - `envs/`;
  - `assets/` (model weights, reference tables);
  - `cache/<method>/<stage>/` (persisted stage results);
  - `state/` (live job state, section 10.2);
  - `queue/`;
  - `supervisor.lock` and `supervisor.log`.
- It must be on **local disk** (section 15).

## 7. Analysis names

- **From a sweep:** the method name plus each axis that varies, with short names declared in
  `method.toml` (`n_neighbors = "nn"`, `resolution = "res"`, seed `s`): `leiden_nn15_res1_s0`. Fixed
  parameters are not in the name.
- **Explicit:** `add(..., name=...)`, or a sweep's `name_format=`.
- **Allowed characters:** letters, digits, `_`, `.` and `-`.
  - Never `::`: Celldega names sets `<source>::<set>`.
  - Names must be unique within a multiverse.

## 8. Methods (adapters)

### 8.1 Folder
```
methods/<name>/
  method.toml
  requirements.<env>.in       # constraints written by a person; comment why each pin exists
  requirements.<env>.<accel>.lock   # from `uv pip compile --universal`; one per env and accelerator
  run.py                      # implements the contract; never imports dega_multiverse
  README.md                   # what the method does, every adaptation, known limits
constraints/base.in           # shared by every adapter (section 9)
```

### 8.2 `method.toml` (draft schema)
```toml
[method]
name = "leiden"
display_name = "Leiden (scanpy)"
upstream = "https://github.com/scverse/scanpy"
upstream_version = "1.11.5"
citation = "Traag, Waltman & van Eck 2019, doi:10.1038/s41598-019-41695-z"
description = "Expression-only Leiden clustering of the kNN graph of PCA embeddings"
kind = "uv"                      # "uv" | "labels" ; later "container"
spatial = false                  # does the method use spatial positions?
platforms = ["linux-x86_64", "macos-arm64"]

[envs.main]                      # one table per environment; SpatialFusion has main + scgpt
python = "3.11.13"               # the exact version: uv builds every environment with it
indexes = { cpu = "https://download.pytorch.org/whl/cpu" }   # if torch is needed
check = "import scanpy, leidenalg"

[resources]
memory_gb = 4                    # at 100k cells; scaled by cell count (section 10.1)
memory_base_gb = 0               # fixed cost on top (a model, a second process)
runtime_s_per_100k_cells = 120   # expected runtime, for the ETA and budget; measured
threads = 8
gpu = "none"                     # "none" | "optional" | "required"

[params]                         # defaults; user overrides are merged and validated
n_top_genes = 2000
n_comps = 50
n_neighbors = 15
resolution = 1.0
seed = 0

[params.short]                   # short names for analysis names (section 7)
n_neighbors = "nn"
resolution = "res"

[[stages]]                       # in order; each lists the params it depends on
name = "pca"
params = ["n_top_genes", "n_comps"]
persist = true                   # cache the result in $DEGA_MULTIVERSE_HOME/cache
[[stages]]
name = "neighbors"
params = ["n_neighbors"]
[[stages]]
name = "leiden"
params = ["resolution", "seed"]

[n_labels]                       # how the optional label-count target is met (section 8.5)
mode = "search"                  # "exact" | "search" | "native"
search_param = "resolution"
bounds = [0.01, 5.0]
increasing = true                # more labels as the parameter grows

[smoke]                          # overrides for the small smoke run
max_cells = 2000

[outputs.extras]
# gaston:  isodepth = { file = "isodepth.parquet", kind = "obs" }
# graphst: emb = { file = "emb_pca.npy", kind = "obsm", order = "labels" }
# spagcn:  bins = { file = "bins.parquet", kind = "table" }

[[assets]]                       # files that are not packages (section 9): name, url, sha256,
                                 # unpack, file, files, manual

[presets.scanpy_defaults]        # named parameter sets, each with its source (section 19)
source = "scanpy 1.11 function defaults"
params = { n_comps = 50, n_neighbors = 15, resolution = 1.0 }
```

**Presets.** `mv.add(method, preset="...")` and `mv.sweep(..., preset="...")` start from a named
parameter set. Each preset records where its values come from (the authors' tutorial, a paper's
supplement), and the analysis records the preset's name. Adapted from SACCELERATOR's per-method config
files, which cite their source.

### 8.3 `run.py` interface
```
<env>/bin/python -u run.py --input <input.h5ad> --analyses <analyses.json> --out <job dir> \
    --cache <cache dir> [--env <name>=<python> ...] [--smoke]
```
- **`analyses.json`:** a list of `{analysis, params}`, one per analysis in the job. The adapter writes
  `<job dir>/<analysis>/labels.parquet`, `run.json` and the extras for each one.
- **Methods with several environments** get the other environments' Python paths through `--env`
  (SpatialFusion's scGPT step).
- **The helper module.** The runner puts a small standalone helper on `PYTHONPATH`. It depends only on the
  standard library, pandas and pyarrow, and provides:
  - **thread caps:** `OMP/MKL/OPENBLAS/NUMBA_NUM_THREADS`, set before numpy is imported, and
    `torch.set_num_threads` if torch is present;
  - **`load_input()`;**
  - **writers** for `labels.parquet` and `run.json`;
  - **peak RSS including children** (`getrusage`);
  - **stage timers;**
  - **`stage_cache(stage, key)`;**
  - **`progress(analysis, step, done, total, **info)`:** atomic and rate-limited to about once a second;
  - **`capture_tqdm()`:** reports upstream tqdm bars as progress without patching the method (GraphST
    epochs, GASTON epochs × restarts, scGPT chunks);
  - **`asset(name)`:** the path of a declared asset (section 9);
  - **`bin_elements(xy, size)`:** square bins for methods that cannot run on every cell (SpaGCN, GASTON):
    bin index per element, centres and centroids, `aggregate(X)` to sum counts per bin, and
    `to_elements(labels)` to give each cell its bin's label.
  - **`neighbors(adata, **kwargs)`:** `sc.pp.neighbors` with `KNN_THREADS = 1` numba thread. Above 4,096
    cells scanpy uses pynndescent, whose graph depends on the thread count: on 46,691 cells (the
    SpatialFusion tutorial data), 5,222 of 834,750 kNN entries differed between 1 and 10 threads, while
    each thread count alone repeats exactly.
    So the graph, and every label made from it, no longer depends on how many threads a job was given.
    leiden, hextile, graphst and spatialfusion build their kNN graphs with it.

### 8.4 Stages and shared intermediates
- **Why stages.** A sweep of 27 Leiden analyses must not load the 112k × 10k input 27 times, or redo PCA
  27 times.
- **Grouping into jobs.** Adapters declare their stages and the parameters each depends on. The runner
  groups the analyses of one method that share their first stage's key into **one job**, which is one
  process. It splits a group above `max_analyses_per_job`.
- **Inside a job,** the adapter walks the stage keys and keeps intermediates in memory. The helper orders
  the job's analyses by their stage parameters, so analyses sharing a result are adjacent, and keeps only
  the latest result of each stage: a sweep over `smoothing_um` or `n_neighbors` holds one model or graph
  at a time, as the planner's memory budget assumes.
- **Memory that grows faster than cells** (SpaGCN's n × n matrices grow with bins², that is with tissue
  area and bin size) is budgeted linearly for now; an adapter-declared memory model is a later option.
- **Between jobs and runs,** stages marked `persist = true` are cached at
  `cache/<method>/<stage>/<key>/`. The key is the input hash plus the parameters of that stage and every
  stage before it, plus the adapter hash. Persist the expensive ones:
  - Leiden's PCA;
  - GASTON's GLM-PCA;
  - GraphST's trained embedding: its 54 min of training run once for every clustering setting;
  - SpatialFusion's scGPT embeddings.
- **Adapters without stages** get one job per analysis.

### 8.5 Optional label-count target
- **Purpose.** Comparing algorithms is fairest at matched granularity: on L2_12 every method was given
  10 domains. A sweep that varies resolution on purpose sets no target.
- **How to set it.** `n_labels=<int>` on `add()` or `sweep()` sets a target. `n_labels="native"` (the
  default for methods with their own model selection) lets the method choose.
- **`[n_labels]` in `method.toml` declares how the target is met:**
  - `exact`: the method takes the number directly. Points2Regions `num_clusters` and GASTON
    `num_layers` work this way.
  - `search`: the method searches its declared parameter by bisection within bounds. This covers
    SpaGCN's resolution (`search_res`), and the Leiden resolution of GraphST, SpatialFusion, hextile and
    leiden.
  - `native`: the method chooses its own number.
- **Search only the last stage.** The search reruns only the stage that the parameter belongs to; it
  never retrains.
- **Policy parameters:**
  - `n_labels_tol` (default 0);
  - `min_label_frac` (default 0.005): labels with fewer elements than this share don't count, so tiny
    Leiden fragments don't count as domains.
- **What counts.** The count is taken on the elements written (cells), after any refinement step and
  after bin or hexagon labels are given back to cells; unlabeled cells don't count. Bin-based methods
  (SpaGCN, GASTON, hextile) therefore apply `min_label_frac` to cells, not bins. `run.json` records the target, the
  count achieved, `count_mode`, and `search_trace` (each parameter value tried and the count it gave).
- **Sweeps and targets combine.** For example, a sweep over `n_neighbors` with `n_labels=10` compares
  graph choices at matched granularity.

### 8.6 Adapter kinds
- **`uv`:** its own environment and lock (every method in v0.1, including leiden and hextile).
- **`labels`:** imports an existing obs column as an analysis (e.g. the global `leiden_0.5` column, or a
  manual annotation drawn in a Landscape). No environment.
- **`container`:** reserved for methods that need R or other system libraries.

There is no in-process kind: every analysis runs in an environment with a lock, so results can be
reproduced, and the core stays light.

### 8.7 Adding a method
- **Template.** `dega-multiverse method new <name>` creates the adapter folder from a template.
- **Acceptance.** A new adapter must pass `env check` and the smoke run before it is accepted.
- **Discovery.** Third-party adapter packages register through an entry point (`dega_multiverse.methods`).
  Local adapter folders can be added with `DEGA_MULTIVERSE_METHODS_PATH`.
- **Licenses.** Check each upstream license before copying or patching upstream code into an adapter.

## 9. Environment management (owned by dega-multiverse)

- **Getting uv:** depend on the `uv` PyPI package and call `uv.find_uv_bin()`, with a minimum uv
  version. No separate install is needed.
- **Locks:**
  - Compile with `uv pip compile --universal` (`dega-multiverse env lock <method>`, for maintainers).
    Locks are committed: one per environment and accelerator.
  - Without `--universal`, a lock fits only the platform it was made on. Development is on macOS, and
    runs are on Linux.
  - Every `requirements.<env>.in` includes `constraints/base.in`: `pyarrow`, `pynndescent==0.5.13`,
    `umap-learn==0.5.12` (section 15), and the anndata floor that can read the input.
  - Locks are compiled with `--generate-hashes`, so `uv pip sync` installs only the exact wheels and
    sdists that were locked; a file that changes on an index fails the build instead of installing.
  - `python` in `method.toml` is an exact version (`3.11.13`; `3.10.22` for SpatialFusion, whose dgl
    needs 3.10). uv's managed Pythons make that version available on every platform, so environments
    differ by platform and accelerator only.
- **Platforms:** `platforms` in `method.toml`. On an unsupported platform, `env build` skips the method
  with a clear message (e.g. SpatialFusion's dgl 2.1.0 is Linux only).
- **Build:**
  1. Take the per-environment file lock.
  2. Build **in place** at the final path: `uv venv --python <v> --managed-python`, then `uv pip sync`
     from the lock for the current accelerator, with the declared indexes.
  3. Run the `check` command.
  4. Write a `.ready` marker last.
  5. If the build fails, delete the folder.

  Don't build in a temporary folder and rename it: a venv isn't relocatable, because console-script
  shebangs and `activate` hold absolute paths.
- **Cache key:** `envs/<method>-<env>-<accel>-<hash>`, where the hash covers the lock file, the Python
  version and the platform.
  - Not the uv version: upgrading uv shouldn't rebuild about 6 GB of environments.
  - A different lock means a new environment. `env prune` removes old ones.
- **Concurrency:** two jobs never build the same environment (the file lock). A failed build never gets a
  `.ready` marker.
- **Accelerator:** auto-detect (`nvidia-smi`), allow an override, and record it in `run.json`.
- **Assets** (`[[assets]]`, implemented): fetched once into `assets/<method>/<name>/` when the method's
  environments are built, under a file lock, and shared by every run.
  - `url` (+ `sha256`, recommended) downloads; `unpack = true` unpacks an archive and strips a single top
    folder (tar members that would escape the folder are refused). Source checkouts pinned to a tag or
    commit are GitHub archives with `unpack = true`.
  - Without `url`, the asset is placed by hand: the build fails with the method's `manual` instructions
    and the exact folder to use until the `files` it lists exist. The scGPT checkpoint comes from Google
    Drive, which fails for scripts often enough to matter.
  - Adapters get paths with `ctx.asset(name)`; `run.json` records each asset used, with its url and the
    sha256 of what was downloaded (also for files that change upstream, such as the MGI ortholog table).
- **Check:** `env check` runs the import check, reads a real `input.h5ad` written by `prepare()`, and runs
  the smoke analysis.
- **Size:** the eight environments of 0.1.0.dev0 are about 8 GB together (macOS arm64, CPU builds;
  the scGPT checkpoint and ortholog table add 0.2 GB of assets):

  | environment | size |
  |---|---|
  | spatialfusion-scgpt | 1.33 GB |
  | hextile | 1.20 GB |
  | spatialfusion | 1.10 GB |
  | spagcn | 1.06 GB |
  | graphst | 1.04 GB |
  | gaston | 0.99 GB (half of it jupyterlab, a declared dependency of gaston-spatial) |
  | points2regions | 0.65 GB |
  | leiden | 0.63 GB |

  uv's package cache makes rebuilds mostly local copies.
- **CLI:** `env build [methods]`, `env check [methods]`, `env list`, `env prune`, `env lock <method>`.
- **One Python per lock.** `uv pip compile --universal --python-version 3.11` resolves for Python 3.11
  *and later*, and by default forks entries for 3.12 and 3.13. Locks use `--fork-strategy fewest`, which
  keeps the versions that the declared Python gets and drops the forks (checked: identical 3.11 versions
  for leiden and hextile, about 15% shorter locks). uv treats an existing lock as preferences, so a
  strategy change only takes effect on a fresh lock.
- **Torch indexes are per accelerator.** `indexes = { cpu = "https://download.pytorch.org/whl/cpu" }`
  is used for the cpu lock and its builds only. The universal lock then holds `torch==X+cpu` for Linux
  x86_64 (no CUDA libraries) and the plain build for macOS. A future `cuda` lock names its own index.
- **Later: a conda backend (pixi) for R and conda-only methods.** Many spatial methods are R packages
  (BayesSpace, BASS, DR.SC, PRECAST) or need conda-only libraries. SACCELERATOR runs them through
  per-method conda environments. A second environment kind, `kind = "pixi"`, with a `pixi.lock` per
  method, would keep the same contract: `run.py` (or `run.R` with a small R helper) reads `input.h5ad`
  and writes `labels.parquet` and `run.json`.

## 10. Running jobs

### 10.1 Declaring and running analyses
- **Declaring.**
  - `mv.add(method, name=None, n_labels=None, **params)` declares one analysis.
  - `mv.sweep(method, grid={...} | cases=[{...}, ...], seeds=None, n_labels=None, **fixed)` declares a
    sweep.
  - Both validate parameters against `method.toml` and write `multiverse.toml`, so the CLI can rerun
    the same plan.
  - A sweep larger than `max_analyses` (default 200) needs `confirm=True`.
  - **Several methods in one sweep:** `mv.sweep(["spagcn", "graphst", "gaston"], n_labels=[5, 7, 9, 11])`
    declares every method at every label count, named `<method>_k<n>`. In Celldega, the agreement
    across methods at each `k` shows the granularity at which they agree most. SACCELERATOR chooses the
    number of clusters this way.
- **Running.** `mv.run(analyses=None, force=None, smoke=False, max_memory_gb=None, detach=True)`:
  1. groups the analyses into jobs (section 8.4);
  2. skips the cached ones;
  3. submits the rest to the machine's supervisor, starting the supervisor if none is running;
  4. returns a `Job` handle at once.
- **Memory estimates** scale with input size: `memory_base_gb + memory_gb × n_elements / 100,000`
  (`memory_base_gb`, default 0, covers fixed costs such as a model checkpoint or a second process),
  unless the adapter declares a better model. Each run records the measured peak, so the estimates can be corrected.

### 10.2 The supervisor (one per machine)
- **Must not block the kernel, and must survive a kernel restart.**
  - `dega-multiverse supervise` runs in its own session, as the one supervisor of the machine:
    `$DEGA_MULTIVERSE_HOME/supervisor.lock` holds its PID.
  - It takes jobs from every work folder. Memory is a machine resource: two multiverses, or later a
    cohort, share one budget.
  - It survives kernel restarts but not VM restarts. After a VM restart, `run()` resumes what is missing.
- **The budget:**
  - Start queued jobs while the sum of their memory estimates fits within `max_memory_gb`, and their
    threads fit within the CPU count. On 123 GB and 32 CPUs, for example, SpatialFusion (about 105 GB)
    runs alone, while the small methods run side by side.
  - Recheck the memory actually free before each start.
  - The budget belongs to the supervisor: `run(max_memory_gb=...)` sets it when starting one, and warns
    if a running supervisor has another.
- **Live state on local disk:**
  - Each analysis's `status.json`, `progress.json` and `log.txt` live in
    `$DEGA_MULTIVERSE_HOME/state/<workdir hash>/<analysis>/`, and adapters write their outputs there.
  - When a job ends, the runner copies each analysis's folder to `<workdir>/analyses/<analysis>/`.
    Only then does the status become `done`.
  - The reason: a work folder on the s3fs mount is too slow for frequent small writes and polling.
  - `status()` and the widget only read these files.
- **Status values:** `queued`, `building_env`, `running`, `done`, `failed`, `cached`, `cancelled`. Each
  status records the job, the PID, start and end times, the exit code and the tail of the log.
- **Cancelling:** `job.cancel(analysis)` stops a job's process. It cancels the job's other analyses too,
  and says so.

### 10.3 Caching, resume and failures
- **Caching:** skip an analysis when `done` outputs exist for the same input hash, resolved parameters,
  adapter hash (all files of the adapter folder) and lock hash. A hash replaces a version number that a
  person must remember to bump.
- **Resume:** `run()` after a crash reruns only what is missing. `force=[analyses]` reruns some anyway.
  Changing one resolution in a sweep reruns only that Leiden stage: the PCA and neighbors come from the
  stage cache.
- **Failures:**
  - One analysis or job failing never stops the others.
  - Errors say whether the environment build or the method failed, and point to the log.
  - In a multi-analysis job, an analysis that raises is marked `failed`, and the adapter continues with
    the others where it can.

### 10.4 Smoke mode
- `run(..., smoke=True)` uses the `[smoke]` overrides on a reproducible **contiguous spatial crop** of
  about 2,000 cells, and writes to a separate work folder.
- Don't use a random sample: it spreads the cells out, so neighbor graphs, 20 µm bins, 100 µm smoothing
  and hexagons stop meaning anything.

## 11. Monitoring

- **The notebook widget.** `job = mv.run(...)` shows a live widget in the notebook. After a kernel
  restart, `dmv.monitor(workdir)` shows it again.
  - It is an **anywidget** with its JavaScript inline (no npm build), so it renders in Jupyter, VS Code
    and marimo.
  - A background thread reads the state files every 2 s and updates the widget. It never blocks the
    kernel, and it stops when every analysis has ended or the widget closes.
- **What the widget shows:**
  - **One horizontal bar per analysis,** grouped by sweep and colored by status. The bar is the
    reported progress. Without reports, it is elapsed time against the expected runtime
    (`runtime_s_per_100k_cells`), shown as an estimate.
  - **Each bar's label:** the current step (`train 31,000/50,000 · restart 2/3`), elapsed time and ETA,
    and peak RSS against the memory estimate.
  - **A header:** memory and threads in use against the budget, and how many analyses are queued,
    running, done and failed.
  - **On click:** the log tail and the error summary (environment build or method).
  - **When every analysis has ended:** a small bar chart of the labels achieved per analysis (with the
    target, if any) and of the runtime.
- **Without a widget.**
  - `job.status()` returns a DataFrame: analysis, status, step, progress, runtime, peak memory, labels,
    log tail.
  - `job.wait()` blocks until all analyses end, and `job.logs(analysis)` returns an analysis's log.
  - `dega-multiverse status <workdir> --watch` draws the same bars as text, for a terminal over SSH.

## 12. Collecting, and the handoff to Celldega

### 12.1 `collect(workdir, adata=None, analyses=None, prefix="")`
- Builds the layout of section 6.3, with labels reindexed to `adata.obs_names`, and the provenance of
  section 6.4.
- Reports elements missing per analysis, and analyses not yet done.
- Writes `combined/multiverse.h5ad` when `out=` is given.
- **Label QC per analysis** (`analyses[<name>]["qc"]`): checks that need no other analysis.
  - `smoothness_entropy`: the mean entropy (bits) of the labels of each element's 6 nearest spatial
    neighbors. 0 means every neighborhood is pure; lower is spatially smoother. This is SACCELERATOR's
    "SE" metric.
  - `max_label_frac`: the largest label's share. SACCELERATOR drops clusterings where one cluster holds
    more than 90% of cells.
  - `labeled_frac`: the share of elements with a label.

  Metrics that compare analyses (ARI, NMI, CHAOS, PAS) belong in Celldega.

### 12.2 `import_legacy(...)`
- Reads the existing `data/domain_methods/L2_12/` outputs (`<method>_domains.parquet` and
  `<method>_run.json`) into `analyses/<method>/`.
- This lets milestone 5 work without rerunning anything.

### 12.3 What Celldega does with it (Celldega 0.30)
Celldega 0.30.0 is on PyPI (released 2026-12-15) and has the comparison tools of PR #399:
`celldega.set` has `concat_sets`, `calc_overlap`, `calc_signature`, `match_colors` and `calc_dispute`.
In 0.30 these are module functions; 0.29's methods on `SetCollection` are gone.

```python
import celldega as dega, dega_multiverse as dmv

adata = dmv.collect("runs/L2_12", adata=adata, prefix="domain_")
names = ["spagcn", "graphst", "gaston", "points2regions", "spatialfusion", "hextile_100"]
sets = dega.set.concat_sets(
    [dega.SetCollection(adata, set_col=f"domain_{n}", name=n, provenance=dmv.provenance(adata, n))
     for n in names]
)                                                     # set names "<analysis>::<label>"
dega.set.calc_overlap(sets)                           # sets.relations["overlap"], IoU
overlap = sets.add_relation_modality("overlap")       # clusterable sets x sets
mat = dega.clust.Matrix(overlap, row_entity="cell_cluster", col_entity="cell_cluster")
mat.cluster()                                         # groups of matching sets: mat.cut_tree(...)
dega.set.calc_signature(sets, adata, modality_name="expression", normalization="log1p_cpm")

# with a consensus column adata.obs["consensus"] built from those groups:
consensus = dega.SetCollection(adata, set_col="consensus")
dega.set.match_colors(sets, consensus, adata=adata, key_added="consensus")
voters = dega.set.concat_sets([...])                  # only the analyses that should vote
dega.set.calc_dispute(voters, consensus, adata=adata) # adata.obs["dispute"], e.g. "3/8"
dega.viz.Yearbook(base_url=degafiles_url, adata=adata,
                  color=[f"domain_{n}" for n in names] + ["consensus", "dispute"])
```

**Titles for portraits.** `dmv.universes(adata, analyses=None)` returns `{title: obs_column}` for a
multiverse Yearbook (`Yearbook(..., multiverse=dmv.universes(adata))`). The title is the method's
`display_name`; analyses of one method add the parameters that differ between them (sweep coordinates
when every analysis has them), e.g. `Hextile niches (Celldega) · diameter=100`, and the analysis name
if titles would still repeat.

**Choosing voters.** `calc_dispute` is the per-cell voting: every source stacked into the collection
votes, except the reference. To choose voters, stack only those analyses. `spatial` and `scale_um` in the
provenance let the notebook pick them, e.g. spatial methods at one scale (section 17).

**Sweeps go the same way.** Over seeds, `calc_dispute` measures per-cell stability. Over resolutions,
`match_colors(sets, reference="leiden_res1", adata=adata)` colors every resolution's clusters after the
clusters they best match at resolution 1.

### 12.4 Suggestions for Celldega (not dega-multiverse's work)
- **Keep each source's provenance in `concat_sets`** (e.g. `uns["sources"][label]`). Today it keeps only
  `set_cols`, so the comparison `.h5mu` loses where each set came from.
- **Lay Yearbook portraits out by sweep axes:** rows by `n_neighbors`, columns by `resolution`, from
  `uns["dega_multiverse"]["sweeps"]`. This extends the ROADMAP's "both axes".
- **A function that turns the groups from `cut_tree` into a cell-level consensus column.** That column is
  the `reference` of `calc_dispute` and `match_colors`. Build it with a `mixed` category and a minimum
  size, as `dev/nb_src/6.0_Domain_Comparison.py` (section 3) does.
- **Pairing in `calc_dispute`:** it pairs sets one to one by IoU. A tree-cut group that holds two
  analyses' sets of one method would count the second as disputing; it could take group membership
  directly.
- **`SetCollection.from_obs(adata, columns)`:** a shortcut for the list comprehension above.
- **Consensus polygons:** each hexagon of a grid (`nbhd.generate_hextile`, 100 µm) gets its most common
  consensus label, then the hexagons are dissolved per label. Draw `mixed` hexagons as an explicit
  polygon rather than a gap: currently 117 of 1,047 are dropped.
- **From SACCELERATOR (section 19):**
  - partition-level agreement (ARI, NMI) beside set-level IoU, as a source × source matrix for a
    Clustergram;
  - a helper that selects the consensus inputs: the block of mutually concordant analyses from
    hierarchical clustering of pairwise ARI, at most one configuration per method (the one with the
    lowest smoothness entropy), and no analysis whose largest label holds more than 90% of elements;
  - other consensus algorithms besides tree-cut groups (latent class analysis, K-modes, weighted
    co-association), with a per-cell uncertainty like `calc_dispute`;
  - leave-one-out validation: the consensus of all but one analysis as a pseudo ground truth for the
    one left out;
  - recording expert assessments (scores, comments) per analysis in a Yearbook, kept with the
    provenance.

## 13. API and CLI (sketch)

```python
import dega_multiverse as dmv

mv = dmv.prepare(adata, workdir="runs/L2_12", counts_layer=None, spatial_key="spatial",
                 um_per_unit=1.0, obs_columns=["leiden_0.5"],
                 degafiles="https://…/L2_12/degafiles",
                 provenance="QC'd cells from PLAN.md section 2; 10,000 genes")
mv = dmv.open("runs/L2_12")                     # later sessions

mv.add("graphst", n_labels=10)
mv.add("spagcn", n_labels=10, bin_um=20)
mv.add("hextile", name="hextile_100", diameter=100, category="leiden_0.5")
mv.add("labels", name="leiden_global", column="leiden_0.5")
mv.sweep("leiden", grid={"n_neighbors": [10, 15, 30], "resolution": [0.5, 1, 2]}, seeds=[0, 1, 2])

job = mv.run(max_memory_gb=110)                 # detached; shows the progress widget
dmv.monitor("runs/L2_12")                       # re-attach after a kernel restart
job.status(); job.wait(); job.logs("graphst"); job.cancel("graphst")

adata = mv.collect(adata=adata, prefix="domain_")
dmv.provenance(adata, "graphst"); dmv.describe(adata)
```

```
dega-multiverse methods                          # adapters, with resources and platforms
dega-multiverse env build|check|list|prune|lock
dega-multiverse prepare <h5ad> --out runs/L2_12 [--counts-layer ...] [--um-per-unit ...]
dega-multiverse run runs/L2_12 [--analyses a,b] [--max-memory-gb 110] [--smoke] [--force a,b]
dega-multiverse status runs/L2_12 [--watch]
dega-multiverse collect runs/L2_12 [--adata cells.h5ad] [--prefix domain_] --out runs/L2_12/combined/multiverse.h5ad
dega-multiverse method new <name>
```

## 14. First adapters (port these)

- **leiden** (new, the reference adapter for sweeps):
  - a scanpy environment with stages normalize/HVG/PCA (persisted) → neighbors → leiden, using
    `flavor="igraph"`, `n_iterations=2` (section 15);
  - parameters: `n_top_genes`, `n_comps`, `n_neighbors`, `resolution`, `seed`;
  - `spatial = false`.
- **hextile** (now a `uv` adapter):
  - its environment pins `celldega` and `scanpy`;
  - stages: `nbhd.generate_hextile(adata, diameter)` → `nbhd.calc_nbhd_by_pop(adata, hexes,
    category, min_cells=10)` → PCA 15 → neighbors 15 → Leiden at resolution 0.3 (igraph,
    `n_iterations=2`);
  - cells take their hexagon's niche; cells in hexagons below `min_cells` stay unlabeled;
  - parameters: `diameter`, `category`;
  - `spatial = true`, `scale_um = diameter`.
- **labels:** imports an obs column. The expression-only baseline here is the global `leiden_0.5`.

The reference implementations of the five external methods are the run scripts in
`/home/jovyan/workbench/nf_stratamap_mouse_brain/domain_methods/<Method>/`. Each folder's README records
the exact install commands, parameters and every deviation from the package defaults, and its
`requirements*.txt` is a `uv pip freeze` of the environment used. They were measured on L2_12 (112,312
cells, 10,000 genes) with 16 threads, CPU only, on a machine with 32 CPUs and 123 GB RAM:

| adapter | upstream | python | unit | runtime | peak RSS | label count | key adaptations |
|---|---|---|---|---|---|---|---|
| points2regions | Points2Regions 0.0.6 | 3.11 | cells as synthetic points (one per count of 2,000 HVGs, at the centroid) | 41 s | 6.5 GB | exact (`num_clusters`) | pixel 1 µm, smoothing 100 µm; wraps `sp.vstack` so MiniBatchKMeans gets int32 indices |
| spagcn | SpaGCN 1.2.7 | 3.11 | 20 µm bins (16,159; median 7 cells) | 192 s | 4.7 GB | search (`search_res`) | dense n×n does not fit for cells (~50 GB per matrix); `search_l(p=0.5)`, `search_res` → 0.25; refine shape `square` |
| graphst | GraphST 1.1.1 | 3.11 | cells | 54 min train + 9 min clustering | 12.3 GB | search (Leiden res.) | sparse spatial graph (3-NN, Stereo path); Leiden (igraph flavor, descending resolution scan) instead of R mclust; KD-tree refinement (50 NN); stages: train (persisted) → cluster |
| gaston | gaston-spatial 0.0.3 | 3.11 | 20 µm bins | 19 min GLM-PCA + 53 min training | 6.0 GB | exact (`num_layers`) | GLM-PCA 20 dims of the top 5,000 genes (penalty 5), persisted; [100,100] network, 50,000 epochs × 3 restarts (lowest loss); 10 layers; isodepth also evaluated per cell; needs undeclared `kneed` |
| spatialfusion | SpatialFusion 0.3.0 | 3.10 (two envs) | cells | 69 min (scGPT 67 min) | **103.5 GB** (scGPT step) | search (Leiden res. by bisection) | RNA-only; scGPT whole-human embeddings of 1:1 mouse→human orthologs (MGI table; 3,768 genes, 68% of counts), persisted; packaged AE + RNA GCN (30-NN); Leiden res 0.13; torch 2.2.1 + PyPI dgl 2.1.0 (Linux only); CPU `map_location` for the checkpoint |

Notes:
- **Label counts.** Every method here was given 10 domains. The labels are arbitrary ids, except
  GASTON's, which are ordered by isodepth.
- **SpatialFusion memory.** Its scGPT step keeps all tokenized cells in memory. **Embed in chunks of
  cells** in the adapter, so larger sections don't run out of memory. A 2,000-cell test ran in 104 s.
- **SpatialFusion setup.** The scGPT environment also needs:
  - a git checkout of `microsoft/zero-shot-scfoundation` v0.1.1;
  - SpatialFusion's `workflows/unimodal-embeddings/scripts/`;
  - two assets: the scGPT whole-human checkpoint, and the MGI `HOM_MouseHumanSequence.rpt` table.

  Model these as assets and environment setup steps.

**As built (0.1.0.dev0, 2026-12-12).** Written from the upstream packages and the table above; the
reference run scripts were not available. What differs from the reference, or was found on the way:
- **points2regions:** the int32 problem no longer occurs with the locked scipy 1.17.1 (`vstack` downcasts
  by itself, also at reference scale); the guards stay, as no-ops that `run.json` reports if they fire.
  A synthetic 112k-cell run took 38 s and 4.4 GB.
- **spagcn:** `louvain==0.8.2` (allows igraph 0.11) and `setuptools<82` (louvain imports
  `pkg_resources`); a dense PCA input, because upstream calls `.A`, which scipy removed. The PCA and the
  kernel are computed once, not at every resolution of the search; labels are bit-identical to
  `SpaGCN.train()/predict()` on the smoke data. Synthetic 112k cells (16,354 bins): 156 s, 3.7 GB.
- **graphst:** GraphST's "sparse" Stereo path still allocates dense n × n arrays (about 100 GB each at
  112k cells); the adapter builds the same graph with scipy sparse matrices and runs upstream's
  `train()` unchanged (one readout class swapped for a `torch.sparse.mm` version). The embedding is
  bit-identical to upstream on 800 cells. A separate `cluster_seed` keeps Leiden seed sweeps from
  retraining; the cache keeps the 20-PC projection (about 9 MB) instead of the reconstruction (1.35 GB).
  **License:** the 1.1.1 wheel ships an AGPL-3.0 `LICENSE.md` while its PyPI metadata says MIT; the
  adapter copies no upstream code but subclasses it. To be decided before distribution.
- **gaston:** glmpca imports the undeclared `statsmodels`; torch 2.7.1 (numpy 2). A separate
  `glmpca_seed` lets training-seed sweeps share one GLM-PCA. The isodepth sign is fixed along a linear
  spatial axis computed from the GLM-PCA and the coordinates, so seeds give layers in the same order
  (all 6 seeds tested); `run.json` notes when the orientation is weak (curved layers).
- **spatialfusion:** `import dgl` (2.1.0) loads graphbolt, which has binaries only for torch 2.0–2.2.1,
  hence torch 2.2.1 in main; the scgpt environment uses torch 2.3.0 with torchtext 0.18. The checkpoint
  comes from pinned Google Drive links (three assets). **The checkpoint is loaded as SpatialFusion's own
  workflow loads it** (`scgpt_load = "upstream"`, 2026-12-13): zero-shot-scfoundation's partial load
  leaves scGPT's 24 attention input projections at their `set_seed(42)` initialization. The authors'
  tutorial logs show this load on GPU, and the pretrained AE fits only such embeddings (RNA
  reconstruction R² 0.91, against 0.02 for a fully loaded checkpoint and −0.02 for seed 0), so the earlier
  full load fed SpatialFusion inputs it was not trained on. The reference run used the same
  zero-shot-scfoundation path, so it should match. On SpatialFusion's tutorial data the adapter's
  embeddings equal upstream's (max abs difference 2.1e-7). `run.py` pins the sha256 of the seed-42
  attention weights and records the AE fit (`fusion.ae_rna_reconstruction_r2`) in every `run.json`.
  scGPT embeds in chunks (default 10,000 cells; identical embeddings for any chunk size). A separate
  `scgpt_seed` keeps Leiden seed sweeps from recomputing scGPT. Smoke runs replace scGPT with PCA
  (`use_scgpt = false`), because synthetic genes have no orthologs.

**Later: a SACCELERATOR bridge adapter.** SACCELERATOR (MIT-0 licensed) wraps 24 spatial-clustering
methods behind one command-line contract: TSV coordinates, features and observations, an MTX matrix, and
an optional neighbor graph in; `domains.tsv` (a `label` column) and an optional `embedding.tsv` out.
`--n_clusters` and `--seed` are standard arguments. A single `saccelerator` adapter could do the
following:
1. convert `input.h5ad` to their files;
2. build the method's conda environment from their `.yml` (needs the pixi backend of section 9);
3. run their script;
4. read `domains.tsv` back.

This would give access to their methods without porting each one; methods used often would still get
native adapters, with stages.

## 15. Pitfalls already hit (build them in)

- **scanpy 1.11.5 with pynndescent ≥ 0.7:** `sc.pp.neighbors` fails on ≥ 8,192 observations with
  `'csr_array' object has no attribute 'getnnz'`. Pin `pynndescent==0.5.13` and `umap-learn==0.5.12`
  (in `constraints/base.in`).
- **louvain:** wheels exist only for `louvain==0.8.1`, which needs `python-igraph<0.11` (SpaGCN).
- **Dense n × n matrices** (SpaGCN, GraphST's default graph) don't fit for about 100k cells. Bin the
  cells, or use sparse graphs. Make the bin size a declared parameter, and choose bins automatically above
  a cell-count threshold.
- **leidenalg with `n_iterations=-1`** (GraphST's default clustering) did not finish one resolution in
  14 minutes on 112k cells. Use `flavor="igraph", n_iterations=2`.
- **R-only steps** (GraphST's mclust) cannot be installed by uv. Replace them and record it in `notes`, or
  use a container later.
- **Torch on CPU:** install from the PyTorch CPU index and assert `torch.version.cuda is None`. Some
  checkpoints hold GPU tensors and need `map_location="cpu"`.
- **Thread caps:** set the BLAS and numba variables before importing numpy, and set torch threads.
  Without caps, parallel jobs oversubscribe the CPUs.
- **kNN graphs depend on threads:** pynndescent (scanpy above 4,096 cells) gives a different graph with
  a different numba thread count. Build kNN graphs single-threaded (`ctx.neighbors`, section 8.3).
- **Peak memory** must include child processes: SpatialFusion's scGPT step runs as a subprocess.
- **Storage:** `/home/jovyan/workbench` is an s3fs mount, where small files, symlinks and directory
  listings are slow or unreliable.
  - Keep `$DEGA_MULTIVERSE_HOME` (environments, caches, assets, live state) on local disk.
  - Work folders and the repository can live on the mount. Push the repository to a remote, because local
    disk is lost with the VM.
- **Cell ids:** keep `obs_names` identical to the DegaFiles cell names, so Landscape and Yearbook views
  can show the results.
- **Old anndata in method environments** may fail to read an h5ad written by anndata 0.12 (nullable
  strings, newer encodings). Keep `input.h5ad` minimal (section 6.1), and have `env check` read a real one.
- **Locks for one platform:** `uv pip compile` without `--universal` gives a lock that fits only the
  platform it ran on (macOS during development, Linux on the VM).
- **Venvs are not relocatable:** console scripts and `activate` hold absolute paths, so never move an
  environment after building it.
- **`::` in names:** Celldega separates sources from sets with `::`, so analysis names must not contain
  it.

## 16. Milestones and acceptance criteria

1. **Skeleton:**
   - the package (`pyproject.toml`, depending on `uv`, `anndata`, `pandas`, `pyarrow`, `filelock`,
     `psutil`, `anywidget`);
   - the contracts, the adapter loader, `add()` / `sweep()` / `multiverse.toml`, and the CLI.

   *Done when:*
   - `dega-multiverse methods` lists the adapters;
   - `prepare()` validates the counts and µm coordinates, writes `input.json` with its hash and
     provenance, and an old-anndata environment can read its `input.h5ad`.
2. **Environments:** build, check, list, prune and lock, with universal locks. *Done when:*
   - all environments of the supported platform build on a fresh CPU VM from the committed locks, and
     `env check` passes;
   - on macOS, Linux-only methods are skipped with a clear message.
3. **A Leiden sweep, end to end:**
   - the staged leiden adapter, sweeps with seeds, the supervisor and budget, state, caching, the
     widget, `collect`, provenance and `describe`;
   - a notebook that hands off to Celldega 0.30: a Yearbook portrait per analysis, `match_colors` over
     resolutions, `calc_dispute` over seeds.

   *Done when:*
   - killing the Python kernel doesn't stop a run, and `dmv.monitor` re-attaches;
   - a second `run()` is all `cached`;
   - changing one resolution reruns only that Leiden stage;
   - the PCA is computed once for the whole sweep.
4. **Domain adapters:** port the five scripts, plus hextile, with stages and the `[n_labels]` modes of
   section 14. *Done when:*
   - every adapter passes `env check` and a smoke run on a 2,000-cell spatial crop of L2_12;
   - each `run.json` has every required field.
5. **Legacy check:** `import_legacy` + `collect(prefix="domain_")` on
   `/home/jovyan/workbench/nf_stratamap_mouse_brain/data/domain_methods/L2_12/` reproduce every
   `obs["domain_*"]` column of `data/domain_comparison/L2_12_domains.h5ad` exactly.
6. **Full rerun on L2_12** (about 3 hours of compute in total):
   - report the adjusted Rand index of each method against the existing labels;
   - expect 1.0 where seeds and locks are identical;
   - explain any value clearly below that, e.g. thread non-determinism in torch.
7. **Integration:** switch the project's `6.0_Domain_Comparison` notebook to `dmv.open` → `run` (all
   cached) → `collect`, then the Celldega 0.30 calls of section 12.3.
   - Its consensus must still reproduce `obs["consensus"]` and `uns["consensus"]["groups"]` of
     `L2_12_domains.h5ad` exactly.
   - The notebook is built from `dev/nb_src/6.0_Domain_Comparison.py` with `dev/mknb.py`, and run with
     `dev/run_nb.sh`.
   - The notebooks are also edited by hand in Jupyter: **diff the `.ipynb` against its source before
     rebuilding**, and copy any hand edits into the source.
   - Keep notebook text concise and focused on the method.
8. **Later:**
   - public CI on a synthetic or public dataset (do not commit StrataMap data), docs, a PyPI release.
     The public datasets of SACCELERATOR's benchmark are candidates for a public end-to-end check;
   - Slurm and cloud-batch executors, containers;
   - cohorts, analyses that depend on other analyses, comparing continuous outputs;
   - a hextile diameter sweep, e.g. `mv.sweep("hextile", grid={"diameter": [50, 100, 200]},
     category=...)`. `sweep()` already accepts it (`hextile_d50`, `hextile_d100`, `hextile_d200`); run it
     end to end, and add it to an example and the tests;
   - the Celldega suggestions of section 12.4.

## 17. Open questions

- **Who votes in `calc_dispute`?** On L2_12, mixed cells come from methods disagreeing along domain
  borders.
  - In mixed cells, Leiden (non-spatial) sides with the leading group 15% of the time, Hextile200 18%,
    GraphST 61% and SpatialFusion 58%.
  - Dropping Leiden and Hextile200 from the vote cut mixed cells from 10.3% to 3.7%. This was measured
    with the 6.0 notebook's voting.
  - A good default might be: compare everything, but leave non-spatial analyses and duplicate scales out
    of the vote. With `spatial` and `scale_um` in the provenance, a helper could select those voters.
    Should that helper be in dega-multiverse or in Celldega?
- **How big can a multiverse get before Celldega's views struggle?** For example, 27 Leiden analyses of
  about 20 clusters each make a 540 × 540 overlap Clustergram and 27 Yearbook portraits; the ROADMAP plans
  paging. Is `max_analyses = 200` the right guard?
- **Cohorts:**
  - Run the same analyses over many datasets, sharing the environments and the machine supervisor.
  - Prefix `obs_names` with `"<dataset>_"`, as Celldega's `cell_name_prefix` expects.
  - Decide how to match labels across datasets, or whether to run methods on the cohort jointly.
- **Analyses that depend on analyses:** e.g. hextile niches over each Leiden resolution, which needs a
  small dependency graph between analyses.
- **Elements that are not cells:** preparing hextile- or bin-level input straight from transcripts, as the
  ROADMAP plans for dispute per hextile.
- **Repository location:** suggested as its own git repository, e.g.
  `/home/jovyan/workbench/dega_multiverse`, pushed to a remote.

## 18. Reference material

On the workbench, all paths are under `/home/jovyan/workbench/nf_stratamap_mouse_brain/`:
- `domain_methods/README.md`: overview of the five runs (a table of settings, runtimes and memory).
- `domain_methods/<Method>/`: `run_<method>.py`, `README.md`, `requirements*.txt`, logs;
  `SpatialFusion/scgpt_embed.py`.
- `data/domain_methods/L2_12_input.h5ad`: the input used. It has 112,312 cells × 10,000 genes, raw
  counts, `obsm["spatial"]` in µm and `obsm["spatial_px"]`; `uns["note"]` describes it.
- `data/domain_methods/L2_12/`: outputs of the five methods (`<method>_domains.parquet`,
  `<method>_run.json`, extras).
- `data/domain_comparison/`:
  - `L2_12_domains.h5ad`: the combined AnnData;
  - `L2_12_domain_sets.h5mu`: the SetCollection with IoU, from Celldega 0.29;
  - `L2_12_consensus_domains.parquet`: polygons.
- `dev/nb_src/6.0_Domain_Comparison.py`: current comparison and consensus code (Celldega 0.29.0). Its
  comparison took 1.6 s for 78 domains from 8 methods on 112k cells × 3,000 genes.
- `dev/nb_src/4.0_NeighborhoodCollection.py`: the hextile niche settings.
- `PLAN.md`: project notes. Section 2 describes where the per-section AnnDatas (10,000 genes) and the QC'd
  cells come from.
- Jupyter kernel: `~/.local/share/rwb/venv` (Celldega 0.29.0, anndata 0.12.19, scanpy 1.11.5).
- Existing method environments: `~/.local/share/uv-envs/<method>` (local disk, lost with the VM). uv
  0.13.9 is installed.

Celldega, branch `clerk_named_clustergrams` (PR #399, version 0.30.0a1):
- `src/celldega/set/compare.py`: `concat_sets`, `calc_overlap`, `match_colors`, `calc_dispute`.
- `src/celldega/set/collection.py`: `SetCollection` (with `provenance=`, `source=` and
  `element_type=`).
- `src/celldega/clust/matrix.py`: `Matrix.cluster`, `Matrix.cut_tree`.
- `src/celldega/nbhd/hextile.py`, `src/celldega/nbhd/neighborhoods.py`: `generate_hextile`,
  `calc_nbhd_by_pop`.
- `docs/python/set/api.md`: consensus sets across Yearbook portraits, matching colors, dispute.
- `docs/examples/brief_notebooks/SetCollection_Compare_Clusterings.ipynb`: comparing two clusterings,
  and groups from `concat_sets`.
- `src/celldega/viz/ROADMAP.md`: group photos and portraits, and the comparison → cohort workflow.
- `CHANGELOG.md` [0.30.0]: the module-function API (a breaking change from 0.29).

## 19. Related work: SACCELERATOR (Sun et al. 2026)

> Sun et al. "Beyond benchmarking: an expert-guided consensus approach to spatially aware clustering."
> *Nature Methods* 23, 1814–1826 (2026). https://doi.org/10.1038/s41592-026-03194-8. Code (MIT-0):
> SACCELERATOR.

**Overlap.** Both projects run many clustering methods on one dataset and build a consensus. They share:
- **Method contract:** a modular adapter per method, behind one interface.
- **Environments:** pinned per method (conda for them, uv for us).
- **Parameters:** stored with their source.
- **Cluster counts:** a binary search over resolution to reach a target number.
- **Cost:** runtime and memory recorded per run.
- **Disagreement:** a per-cell measure of how much methods disagree (their cross-method entropy, our
  `calc_dispute` in Celldega).
- **Similarity:** a method × method similarity heatmap (Celldega's IoU Clustergram).
- **Expert in the loop:** expert review of the results, which Celldega's interactive views support.

Their key finding supports the multiverse framing: **differences between parameter configurations of
one method can exceed differences between methods.** A sweep is as important as a method comparison.

**Where we differ:**
- **Running:** notebook-native detached jobs with a live widget, where they use Snakemake/SLURM
  pipelines.
- **Scope:** one dataset per multiverse, with stage sharing within a method.
- **Provenance:** carried in the AnnData.
- **Comparison:** set-level, with Celldega's views on the same cells.

**Adopted here:**
- parameter presets with sources (section 8.2);
- multi-method sweeps over `n_labels` to choose the granularity (section 10.1);
- smoothness entropy and the largest label's share recorded per analysis (section 12.1);
- trying the search bounds when bisection cannot reach the target.

**Proposed:**
- a pixi/conda backend for R methods (section 9);
- a SACCELERATOR bridge adapter (section 14);
- the Celldega additions of section 12.4: ARI/NMI, selecting consensus inputs, other consensus
  algorithms, leave-one-out validation, expert assessments;
- public benchmark data for CI (section 16).
