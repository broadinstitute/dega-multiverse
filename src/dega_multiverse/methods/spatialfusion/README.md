# spatialfusion

SpatialFusion 0.3.0 (Yates et al. 2026), RNA only, on CPU. For each cell:

1. **Genes to human.** Mouse genes are mapped to human 1:1 orthologs with the MGI
   table (the scGPT vocabulary is human gene symbols).
2. **scGPT.** Each cell gets a whole-human scGPT embedding (512 dimensions),
   made as SpatialFusion's own workflow makes it, including how that workflow
   loads the checkpoint (see "The scGPT checkpoint is loaded as upstream loads
   it" below: this matters).
3. **SpatialFusion.** SpatialFusion's pretrained paired autoencoder (RNA branch)
   turns it into a 64-dimensional latent. The RNA-only GCN then runs on a 30-NN
   spatial graph and gives a 10-dimensional embedding.
4. **Clustering.** The result is scanpy's kNN graph of that embedding, then Leiden
   (igraph flavor, 2 iterations). The resolution is searched by bisection when an
   `n_labels` target is set.

This follows the upstream RNA-only tutorial (`tutorials/embed-rna-only.ipynb`)
and the scGPT step of its unimodal-embeddings workflow. The reference run on
L2_12 did the same (spec section 14).

**Checked against upstream** on SpatialFusion's own tutorial data (Zenodo
17594071: 46,691 cells of a Xenium 5K human ovarian cancer crop):

- On a 2,000-cell crop, this adapter's scGPT embeddings equal those of upstream's
  own scGPT step (`run_embed_scGPT` of `unimodal-embeddings.py`, run unchanged
  through zero-shot-scfoundation v0.1.1 on CPU): max abs difference 2.1e-7,
  cosine 1.000000 for every cell. The attention weights it runs with are equal to
  upstream's, tensor for tensor. It took 17.5 s and 1.2 GB; upstream's step took
  123 s and 2.5 GB.
- Run end to end through dega-multiverse with the `tutorial` preset, it gives
  the tutorial notebook's clusters (section "Checks").

## Stages

| stage | parameters | persisted | what |
|---|---|---|---|
| `scgpt` | `species`, `use_scgpt`, `min_gene_counts`, `n_hvg`, `n_bins`, `max_seq_len`, `scgpt_seed` | yes | orthologs and scGPT embeddings (67 of the reference's 69 min) |
| `fusion` | `spatial_k` | yes | AE + GCN embedding (seconds) |
| `neighbors` | `n_neighbors` | no | kNN graph of the 10-d embedding |
| `leiden` | `resolution`, `seed` | no | Leiden, searched for `n_labels` |

A sweep over resolution, seed, `n_neighbors` or `spatial_k` computes scGPT once.
`chunk_size` and `scgpt_batch_size` change memory and speed but not the
embeddings, so they are in no stage key.

The 10-d SpatialFusion embedding is written as an extra (`embedding.parquet`,
obsm). `collect()` adds it as `obsm["<analysis>_embedding"]`.

## Two environments and a subprocess

| env | Python | key packages | why separate |
|---|---|---|---|
| `main` | 3.10 | spatialfusion 0.3.0, torch 2.2.1, dgl 2.1.0, scanpy 1.11.5 | the PyPI dgl 2.1.0 works only with torch ≤ 2.2.1 |
| `scgpt` | 3.10 | scgpt 0.2.4, torch 2.3.0, torchtext 0.18.0 | scGPT needs torchtext, whose last release is built for torch 2.3.0 |

`run.py` runs in `main`. For the `scgpt` stage it does four things:

1. It maps the genes and writes the counts (CSR, human symbols) to `counts.h5ad`
   in a temporary folder inside the job folder, on local disk.
2. It runs `scgpt_embed.py` with the `scgpt` Python (`ctx.envs["scgpt"]`).
3. It forwards the script's `[progress] done total` lines as progress, and its
   other output to the job log.
4. It reads the embeddings back from `embedding.npy`, plus `info.json`.

The folder is deleted afterwards. `scgpt_embed.py` imports neither
dega_multiverse nor dmv_helper. The peak RSS of the subprocess is in `run.json`,
as `peak_rss_gb.children` and `rna_embedding.scgpt.peak_rss_gb`.

The `check` of the `scgpt` environment is `scgpt_embed.selftest()`. It runs
without the checkpoint, which is fetched after the build, and tests:

- that the imports work and torch is a CPU build;
- the vocabulary and tokenizer;
- scGPT's binning;
- both ways of loading the checkpoint (`scgpt_load`): the renaming of flash-attn
  keys, and that the upstream load leaves the attention input projections at an
  initialization the seed reproduces;
- a forward pass of a tiny random scGPT model.

## Adaptations from upstream, and why

**The scGPT step: scGPT's own API instead of zero-shot-scfoundation.**

The reference ran SpatialFusion's `unimodal-embeddings.py`, which calls
microsoft/zero-shot-scfoundation v0.1.1 (`InputData.preprocess_data`, then
`scGPT_instance.tokenize_data` and `extract_embeddings`). `scgpt_embed.py` does
the same steps with the same defaults, but calls scGPT's own functions. That
removes a git checkout and SpatialFusion's script, so there are no source-archive
assets.

The steps, in order:

1. Keep the genes in the vocabulary.
2. Drop genes with fewer than 3 counts.
3. Select 1,200 seurat_v3 HVGs on raw counts.
4. Bin each cell, using scGPT's `Preprocessor`: normalize_total 1e4, log1p, then
   51 quantile bins of the non-zero values, with random tie-breaking.
5. Tokenize the non-zero genes after `<cls>` (cls value 0), with `tokenize_batch`
   and `pad_batch`, up to 1,200 tokens.
6. Take the transformer's `<cls>` output (`TransformerModel._encode`).
7. L2-normalize it.

What differs:

- **Chunks.** The script embeds `chunk_size` cells at a time (default 10,000), so
  memory no longer grows with the number of cells. Every step after gene
  selection is per cell, so this changes nothing in the results. Tested on 4,000
  cells: chunk 4,000 with batch 16 gave the same embeddings as chunk 700 with
  batch 64, bit for bit (max abs difference 0.0).
- **`torch.no_grad()` is really on.** zero-shot-scfoundation writes
  `with torch.no_grad() and torch.cuda.amp.autocast(...)`. That expression keeps
  only the autocast context, so autograd stayed on. With no_grad on, PyTorch's
  inference fast path also skips padded tokens.
- **Batches by length.** Cells are batched by token count within a chunk. The
  padding mask hides the padding either way.
- **Left out:**
  - the MLM and MVC outputs;
  - the per-batch gene-order permutation. scGPT has no positional encoding, and
    the permutation keeps `<cls>` first, so the `<cls>` output doesn't change;
  - the `out.npz` and `adata_obs.csv` dumps;
  - autocast, which is CUDA only.
- **Seed.** `scgpt_seed` (default 42, as upstream) is set once, before the model
  is built, as upstream does. It fixes the attention weights of the upstream load
  (next section) and the random tie-breaking of the binning. It is a separate
  parameter from `seed`, the Leiden seed, so a Leiden seed sweep doesn't recompute
  scGPT. With `scgpt_load = "upstream"`, leave it at 42.
- **Long cells.** A cell with more expressed genes than `max_seq_len - 1` is
  subsampled at random by scGPT's `pad_batch`, as upstream. Upstream draws those
  numbers after binning every cell; this adapter draws them per chunk and then
  restores the binning's random state, so the other cells bin exactly as
  upstream, but the genes kept for such a cell can differ. `run.json` counts
  them (`rna_embedding.scgpt.n_cells_truncated`; 0 on the tutorial data).

**The scGPT checkpoint is loaded as upstream loads it (`scgpt_load = "upstream"`).**

- **What upstream does.** The whole-human checkpoint was saved with flash-attn
  layers, whose attention input projections are named `Wqkv` (24 tensors, a
  weight and a bias for each of the 12 layers). Without flash-attn, scGPT 0.2.4
  builds PyTorch attention layers, which call them `in_proj_*`.
  zero-shot-scfoundation loads with `load_state_dict`, which fails on the names;
  its "Loading partial model params" fallback then skips 34 tensors: the 24
  input projections and 10 of the unused classification head. The input
  projections keep the model's initialization, which `set_seed(42)` fixes.
  SpatialFusion's Docker image for its workflow installs no flash-attn, and the
  saved outputs of its tutorial notebooks show the authors' own run on GPU
  logging `Loading partial model params` and `Cannot load
  transformer_encoder.layers.0.self_attn.in_proj_weight`.
- **Why it matters.** SpatialFusion's pretrained AE and GCN were trained on
  embeddings made this way, and only on those. The AE's reconstruction of the
  RNA embedding (R², on 2,000 tutorial cells; a 64-PC PCA of the same embeddings
  reaches 0.86 to 0.98):

  | scGPT embeddings | AE R² |
  |---|---|
  | loaded as upstream, seed 42 | 0.911 |
  | every weight loaded (`scgpt_load = "full"`) | 0.021 |
  | loaded as upstream, seed 0 | −0.017 |

  Fully loaded embeddings differ a lot from upstream's: cosine 0.61 per cell
  (median). The AE cannot represent them, so SpatialFusion's embedding of them
  means little. The version of this adapter before 2026-12-13 loaded every
  weight; its SpatialFusion labels were not SpatialFusion's.
- **`scgpt_load = "full"`** loads every weight with scGPT's `load_pretrained`
  (renaming the flash-attn keys), as `scgpt.tasks.embed_data` does. That is the
  scGPT model as published, but not what SpatialFusion's models expect.
  `run.json` notes it.
- **Guards.**
  - With the upstream load and seed 42, `run.py` checks the sha256 of the
    attention weights against the value upstream's code gives (scGPT 0.2.4, torch
    2.3.0). A different value fails the job: another torch build may initialize
    differently.
  - Every run records the AE's R² on its embeddings
    (`fusion.ae_rna_reconstruction_r2` in `run.json`) and notes when it is below
    0.5.

**Orthologs.**

- **The source.** The reference mapped mouse genes to human 1:1 orthologs from
  MGI's `HOM_MouseHumanSequence.rpt` (3,768 genes and 68% of counts kept on
  L2_12).
- **What counts as 1:1 here.** A homology class with exactly one mouse and one
  human gene, and a symbol that heads only one such class. A few human symbols,
  such as SYCP3, head several "1:1" classes. They are dropped so that the mapping
  is a bijection.
- **Recorded.** The counts kept are in `run.json`, under `rna_embedding.genes`.
- **Human data.** Use `species = "human"` to skip the mapping.

**SpatialFusion step:**

- **The API.** It is upstream's `run_full_embedding` with
  `combine_mode="z2"`, `z_he=None`, the packaged `spatialfusion-ae-uni-scgpt.pt`
  and `spatialfusion-rna-gcn-uni-scgpt.pt`, `k=spatial_k` (30) and
  `device="cpu"`. Upstream passes the device as `map_location` to every
  `torch.load`.
- **The weights.** They ship in the wheel, so they are not an asset.
- **Determinism.** The step is deterministic: eval mode, no dropout, no node
  masking.
- **A quirk, kept.** Upstream standardizes the x and y coordinates separately
  before building the kNN graph. For an elongated section, this makes neighbours
  along the long axis count closer than they are.

**Clustering.** The tutorial's settings: `sc.pp.neighbors` defaults (15 NN) and
`sc.tl.leiden(flavor="igraph", n_iterations=2)`. The tutorial uses resolution
0.07, the default here. The reference found 0.13 for 10 domains on L2_12. Both
are presets: `tutorial` and `l2_12_reference`.

**Environments:**

- **torch 2.2.1, not SpatialFusion's `cpu` extra.** The extra asks for
  torch ≥ 2.3. dgl 2.1.0 is the last dgl on PyPI, and its wheels carry torch
  libraries only for torch 2.0.0 to 2.2.1: tensoradapter, graphbolt and
  dgl_sparse. `import dgl` loads graphbolt through `dgl.distributed`, so newer
  torch fails at import. This comes from the wheel's contents and dgl's import
  chain; torch 2.3+ was not installed to confirm it.
- **Wheels on macOS.** PyPI has dgl 2.1.0 wheels for macOS arm64 (cp38 to
  cp312), so both environments build there too. They were built and checked on
  macOS arm64.
- **Dependencies upstream doesn't declare:**
  - `pydantic`: dgl's graphbolt imports it;
  - `ipython`: `scgpt.utils` imports it, and the upstream Dockerfile installs it
    too;
  - `datasets>=2.15,<3` and `huggingface-hub<1`: datasets < 2.15 needs
    `pyarrow.PyExtensionType`, which recent pyarrow has dropped.
- **scGPT's unused dependencies.** scvi-tools, scib, cell-gears and orbax are
  installed anyway, because uv cannot drop declared dependencies.
- **`DGLBACKEND=pytorch`.** It is set before dgl is imported; otherwise dgl
  writes `~/.dgl/config.json`.
- **Python 3.10** in both environments, as in the reference.

**Smoke runs.** The synthetic genes (`gene_0000`, …) have no orthologs, so
`[smoke]` sets `use_scgpt = false`. A PCA of log-normalized counts stands in for
scGPT:

- it is zero-padded to the AE's input width (512), and the AE zeroes the constant
  columns after standardizing;
- its rows are L2-normalized;
- `notes` in `run.json` say so.

The AE, GCN, neighbours and Leiden path is still tested. The labels are not
SpatialFusion's.

## Setup: assets

`dega-multiverse env build spatialfusion` fetches four assets into
`~/.cache/dega-multiverse/assets/spatialfusion/<name>/`:

| asset | file | source | sha256 |
|---|---|---|---|
| `mgi_orthologs` | `HOM_MouseHumanSequence.rpt` (15 MB) | https://www.informatics.jax.org/downloads/reports/HOM_MouseHumanSequence.rpt | not pinned (see below) |
| `scgpt_human_args` | `args.json` | scGPT whole-human checkpoint, Google Drive | pinned |
| `scgpt_human_vocab` | `vocab.json` | same | pinned |
| `scgpt_human_model` | `best_model.pt` (205 MB) | same | pinned |

**The MGI table changes over time.** MGI regenerates the report, so no sha256 is
pinned. dega-multiverse records the sha256 of the copy it downloaded, in the
asset's `.ready`. `run.json` records it under `rna_embedding.genes.mgi_table`
and in `assets`. The copy is kept until its folder is deleted.

Deleting and fetching it again can change the mapping. The stage cache does not
notice, because asset hashes are not in stage keys. After fetching it again, use
`force=` or clear `cache/spatialfusion/scgpt/`.

**The scGPT checkpoint.** Its files come from the whole-human folder of the
scGPT README:
https://drive.google.com/drive/folders/1oWh_-ZRdhtoGQ2Fw24HP41FgLoomVo-y

They are fetched through direct, unauthenticated `drive.usercontent.google.com`
URLs, one asset per file. That worked when the adapter was written. Google Drive
refuses scripts at times (quotas, interstitial pages). If the download fails, or
the sha256 differs:

1. download `args.json`, `vocab.json` and `best_model.pt` from the folder above,
   in a browser;
2. put each in its asset folder (`.../assets/spatialfusion/scgpt_human_args/args.json`,
   and so on);
3. run `dega-multiverse env build spatialfusion` again. Files placed by hand
   count as present.

`run.py` checks every asset file against its sha256 before using it, files placed
by hand included, and records what it used.

The smoke run does not use the checkpoint, but the framework fetches every asset
before any job, so `env check --smoke` downloads it as well.

## Parameters

| parameter | default | stage | meaning |
|---|---|---|---|
| `species` | `"mouse"` | scgpt | `"mouse"`: map to human 1:1 orthologs; `"human"`: symbols used as they are |
| `use_scgpt` | `true` | scgpt | `false`: PCA stand-in (smoke only) |
| `min_gene_counts` | 3 | scgpt | drop genes with fewer total counts (scGPT `filter_gene_by_counts`) |
| `n_hvg` | 1200 | scgpt | seurat_v3 HVGs given to scGPT; 0 keeps every gene |
| `n_bins` | 51 | scgpt | expression bins (the checkpoint's `n_bins`) |
| `max_seq_len` | 1200 | scgpt | tokens per cell, `<cls>` included; longer cells are subsampled as in scGPT |
| `scgpt_seed` | 42 | scgpt | set before the model is built: fixes the attention weights of the upstream load and the tie-breaking in binning (and the PCA stand-in); keep 42 with `scgpt_load = "upstream"` |
| `scgpt_load` | `"upstream"` | scgpt | `"upstream"`: load the checkpoint as SpatialFusion's workflow does (what its models expect); `"full"`: every weight |
| `chunk_size` | 10000 | none | cells binned, tokenized and embedded at a time (memory) |
| `scgpt_batch_size` | 16 | none | cells per forward pass (memory and speed, see below) |
| `spatial_k` | 30 | fusion | neighbours of SpatialFusion's spatial graph |
| `n_neighbors` | 15 | neighbors | kNN graph of the SpatialFusion embedding |
| `resolution` | 0.07 | leiden | Leiden resolution (the search parameter for `n_labels`, in [0.005, 3]) |
| `seed` | 0 | leiden | Leiden seed |

## Memory

**The reference.** Its 103.5 GB peak came from the scGPT step. That step
tokenized and padded every cell at once, then ran without `no_grad`.

**This adapter.** The memory of a job is the main process plus the scGPT
subprocess, which runs while the main process waits:

- **The main process.** It holds the input counts as float32 CSR, the mapped
  copy while it is written, and the embeddings: 2 KB per cell for scGPT, small
  for the rest. The total is about one to two times the size of the input's
  counts.
- **The scGPT subprocess:**
  - about 0.6 GB that doesn't depend on the data: Python, torch and the model;
  - the mapped counts and the HVG computation, roughly 3× the CSR of the mapped
    genes;
  - the 512-d embeddings, 2 KB per cell;
  - one chunk: its dense bins (`chunk_size` × 1,200 × 8 bytes, 96 MB at 10,000)
    and its tokens;
  - the activations of one batch. They depend on `scgpt_batch_size` and on the
    tokens per cell:

    | cells per batch | tokens per cell | peak RSS of the subprocess |
    |---|---|---|
    | 16 | ~80 | 0.7 GB |
    | 64 | ~80 | 1.5 GB |
    | 16 | 1,200 (worst case) | 2.9 GB |

    The worst case was measured on 192 cells in which every cell expresses all
    1,200 genes. A batch of 64 such cells would need about 4× more. So the
    default stays 16, upstream's value.

Measured on synthetic data with real mouse gene symbols (macOS arm64):

| cells | genes | tokens per cell (median) | main peak RSS | scGPT subprocess peak RSS |
|---|---|---|---|---|
| 3,000 | 1,800 | 73 | 0.48 GB | 0.86 GB |
| 20,000 | 3,000 | 49 | 1.03 GB | 1.18 GB |

**`memory_gb = 8` (at 100k cells)** is an estimate, not a measurement. It is
about 3 GB for the main process (the input counts of a 10k-gene panel and
copies), plus up to about 3 GB of activations for long cells at batch 16, plus
about 2 GB of per-cell data in the subprocess. The real peak on L2_12 should
replace it once measured; `run.json` records it.

## Runtime

**`runtime_s_per_100k = 3700`** is the reference's 69 min at 112k cells, scaled.
scGPT dominates it.

**What it depends on.** scGPT's cost depends mostly on tokens per cell, the
expressed HVGs: attention is quadratic in it. On this macOS machine, a shared
and loaded 10-core laptop:

| tokens per cell | time per cell | threads |
|---|---|---|
| ~50 | 6 ms | 10 |
| ~80 | 11–17 ms | 8–16 |
| 1,200 | 430 ms | 8 |

**Why no comparison.** The reference padded every cell to the longest cell and
kept autograd on, so it should be slower per cell than this adapter. But its
tokens per cell on L2_12 are not known here, so no comparison is claimed.

## Checks

**SpatialFusion's RNA-only tutorial, end to end** (2026-12-13, macOS arm64). The
tutorial's data (46,691 cells, 5,101 genes) went through `dmv.prepare` and this
adapter with the `tutorial` preset and `species = "human"`. Cluster sizes at
resolution 0.07, against those printed in the tutorial notebook:

| run | cluster sizes | AE R² |
|---|---|---|
| tutorial notebook (authors, GPU, fp16) | 14,794 · 12,379 · 11,163 · 6,903 · 1,452 | |
| this adapter, `scgpt_load = "upstream"` | 14,878 · 12,429 · 10,553 · 6,850 · 1,559 · 391 · 31 | 0.91 |
| this adapter, `scgpt_load = "full"` | 35,326 · 8,549 · 2,690 · 31 · 31 · 29 · 28 · 7 | 0.005 |

Leiden alone moves these sizes a lot: on the upstream embedding, seeds 0 to 4
give largest clusters from 14,635 to 21,312 cells. The tutorial's clusters fall
well within that range; the fully loaded ones do not. scGPT took 444 s (median 50
tokens per cell) and 1.26 GB; the whole analysis 468 s.

**What `run.json` records for every run:** the load, whether it matches
SpatialFusion's workflow (`rna_embedding.scgpt.weights`), the sha256 of the
attention weights, and the AE fit (`fusion.ae_rna_reconstruction_r2`), with a
note when it is below 0.5. On mouse data mapped through orthologs (L2_12), the AE
fit is the first thing to read: it says whether SpatialFusion's models can
represent the data at all.

## Known limits

- **What was tested.** SpatialFusion's tutorial data (above). Not yet run on
  L2_12 or other mouse data. Earlier, with the full load, on synthetic data
  with real mouse gene symbols: 3,000 cells (ARI against the true regions 0.79 at
  4 labels) and 20,000 cells (ARI 0.79 at 4 labels; 139 s in all, 116 s of
  it scGPT). The smoke run was also tested. All of it was on
  macOS arm64. On Linux x86_64, the lock resolves to wheels (checked with a uv
  dry run), but the environments were not built there.
- **Against the reference run on L2_12.** The reference made its scGPT embeddings
  with the same zero-shot-scfoundation path, so it should have loaded the
  checkpoint the same way (its log would show `Loading partial model params`).
  What can still differ:
  - the 1:1 ortholog rule, in detail;
  - floating point between Linux x86_64 and macOS arm64.
- **The authors ran scGPT on GPU** with fp16 autocast; this adapter runs it on CPU
  in fp32, so embeddings differ from theirs slightly (not from their code on
  CPU, which they equal).
- **A cell with no expressed HVG** gets the embedding of a lone `<cls>` token, the
  same for every such cell. `run.json` counts them
  (`rna_embedding.scgpt.n_cells_without_tokens`).
- **The models were trained on human tissue.** scGPT was pretrained on human
  cells. SpatialFusion's AE and GCN were trained on human tissue with paired H&E,
  so its niches are "pathology-informed" even in RNA-only mode. Mouse data gets
  there only through orthologs, and about a third of the counts are lost on
  L2_12.
- **Upstream's per-axis standardization** of the coordinates is kept (see above).
- **The environments are pinned to old releases:** dgl 2.1.0 with torch 2.2.1,
  and torchtext 0.18 with torch 2.3.0. The two environments take about 1.1 GB
  and 1.3 GB.

## Licenses

- **SpatialFusion:** MIT (© 2025 Broad Institute Spatial Foundation). The
  packaged AE and GCN checkpoints come with the wheel under the same license.
- **scGPT:** MIT (© 2022 suber, bowang-lab/scGPT). No adapter code is copied
  from scGPT; the adapter calls its package.
- **The scGPT whole-human checkpoint:** neither the scGPT README nor the Drive
  folder states separate terms for the weights. They are downloaded from the
  authors' link and not redistributed. They were trained on CELLxGENE Census
  data. Cite Cui et al. 2024 when using them.
- **zero-shot-scfoundation:** MIT (Microsoft). It is not used or copied; its
  steps are followed.
- **DGL:** Apache-2.0.
- **MGI data:** free to use, with a citation of MGI (Mouse Genome Informatics,
  The Jackson Laboratory, https://www.informatics.jax.org).

## Citation

- Yates J, Shavakhi M, Choueiri T, Camp SY, Van Allen EM, Uhler C. SpatialFusion:
  A lightweight multimodal framework for pathway-informed spatial niche mapping.
  bioRxiv 2026. doi:10.64898/2026.03.16.712056
- Cui H, Wang C, Maan H, et al. scGPT: toward building a foundation model for
  single-cell multi-omics using generative AI. Nat Methods 21, 1470–1480 (2024).

Regenerate the locks with `dega-multiverse env lock spatialfusion` (both
environments).
