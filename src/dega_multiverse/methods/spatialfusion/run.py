"""dega-multiverse adapter: SpatialFusion, RNA only.

Stages (method.toml):
  scgpt      mouse genes -> human 1:1 orthologs (MGI), then whole-human scGPT
             embeddings of every cell, computed by scgpt_embed.py in the `scgpt`
             environment (a subprocess; files exchanged in a temporary folder);
             persisted. With use_scgpt=false, a zero-padded PCA stands in.
  fusion     SpatialFusion's pretrained paired autoencoder (RNA branch, "z2") and
             RNA-only GCN on a spatial kNN graph (spatial_k neighbours); persisted.
  neighbors  kNN graph of the 10-dimensional SpatialFusion embedding.
  leiden     Leiden (igraph, n_iterations=2), searched over resolution for a target.
"""

import os

os.environ.setdefault("MPLBACKEND", "Agg")  # spatialfusion imports pyplot and seaborn
os.environ.setdefault("DGLBACKEND", "pytorch")  # else dgl writes ~/.dgl/config.json on first import

import collections  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import subprocess  # noqa: E402
import tempfile  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import dmv_helper  # noqa: E402

ctx = dmv_helper.start()

import scanpy as sc  # noqa: E402 - after start(), so argument errors come fast
import scipy.sparse as sp  # noqa: E402
import torch  # noqa: E402
from anndata import AnnData  # noqa: E402

ctx.set_torch_threads()
assert torch.version.cuda is None, f"expected a CPU build of torch, got CUDA {torch.version.cuda}"
sc.settings.n_jobs = ctx.threads
ctx.capture_tqdm()

HERE = Path(__file__).resolve().parent
# SpatialFusion's packaged checkpoints for RNA-only use (its embed-rna-only tutorial)
AE_CKPT = "checkpoint_dir_ae/spatialfusion-ae-uni-scgpt.pt"
GCN_CKPT = "checkpoint_dir_gcn/spatialfusion-rna-gcn-uni-scgpt.pt"
SCGPT_ASSETS = {
    "model_args": "scgpt_human_args",
    "vocab": "scgpt_human_vocab",
    "weights": "scgpt_human_model",
}
MOUSE_TAXON, HUMAN_TAXON = "10090", "9606"
# scGPT's attention input projections in scgpt_load="upstream" with scgpt_seed=42:
# the seeded initialization zero-shot-scfoundation's load leaves them at (scGPT
# 0.2.4, torch 2.3.0), sha256 over every layer. Checked equal, tensor for tensor,
# to the weights SpatialFusion's own workflow runs with. Its pretrained AE fits
# embeddings made with exactly these weights and no others (README): another seed
# or a torch build that initializes differently gives embeddings it can't represent.
UPSTREAM_SEED = 42
UPSTREAM_ATTENTION_SHA256 = "56971d2120d2931b51653145a7e78c5aefd77a5b6947f37131cd8d164372f4fd"
# Below this R^2 of the AE's RNA reconstruction, run.json warns (README "Checks")
AE_FIT_WARN = 0.5

adata = ctx.load_input()
names = adata.obs_names.astype(str)
genes = pd.Index(adata.var_names.astype(str))
xy = np.asarray(adata.obsm["spatial"], dtype=float)[:, :2]
counts = sp.csr_matrix(adata.X, dtype=np.float32)
del adata


# -- assets ------------------------------------------------------------------------------------


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        while chunk := fh.read(1 << 22):
            digest.update(chunk)
    return digest.hexdigest()


def checked_asset(name: str) -> tuple[Path, dict]:
    """An asset's path, after checking its file against the sha256 dega-multiverse
    knows (pinned in method.toml, or recorded when it downloaded the file).
    Files placed by hand are checked here too."""
    path = ctx.asset(name)
    actual = sha256_file(path)
    expected = (ctx.job.get("assets", {}).get(name) or {}).get("sha256")
    if expected and actual != expected:
        raise RuntimeError(
            f"asset {name!r} at {path} has sha256 {actual}, expected {expected}; "
            "replace it with the file method.toml names, or delete its folder so it is fetched again"
        )
    record = {"file": path.name, "sha256": actual, "url": ctx.assets_used.get(name, {}).get("url")}
    ctx.assets_used[name] = {**ctx.assets_used.get(name, {}), "sha256": actual, "checked": True}
    return path, record


# -- stage 1: scGPT embeddings -----------------------------------------------------------------


def mouse_to_human(table: Path) -> pd.Series:
    """Mouse symbol -> human symbol for 1:1 orthologs: MGI homology classes with
    exactly one mouse and one human gene, keeping only symbols that occur in one
    such class (a few human symbols, e.g. SYCP3, head several 1:1 classes)."""
    t = pd.read_csv(table, sep="\t", dtype=str, usecols=["DB Class Key", "NCBI Taxon ID", "Symbol"])
    mouse = t[t["NCBI Taxon ID"] == MOUSE_TAXON]
    human = t[t["NCBI Taxon ID"] == HUMAN_TAXON]
    n_mouse = mouse.groupby("DB Class Key").size()
    n_human = human.groupby("DB Class Key").size()
    one_to_one = n_mouse.index[n_mouse == 1].intersection(n_human.index[n_human == 1])
    m = mouse.set_index("DB Class Key").loc[one_to_one, "Symbol"]
    h = human.set_index("DB Class Key").loc[one_to_one, "Symbol"]
    mapping = pd.Series(h.to_numpy(), index=m.to_numpy())
    return mapping[~mapping.index.duplicated(keep=False) & ~mapping.duplicated(keep=False)]


def merge_genes(matrix, symbols: pd.Series) -> tuple:
    """Sum the columns that share a gene symbol (scGPT needs one column per gene)."""
    codes, uniques = pd.factorize(symbols)
    if len(uniques) == len(symbols):
        return sp.csr_matrix(matrix), pd.Index(uniques.astype(str))
    merge = sp.csr_matrix(
        (np.ones(len(codes), dtype=np.float32), (np.arange(len(codes)), codes)),
        shape=(len(codes), len(uniques)),
    )
    return sp.csr_matrix(matrix @ merge), pd.Index(uniques.astype(str))


def human_counts(p: dict) -> tuple:
    """Counts with human gene symbols: mouse genes through 1:1 orthologs, or the
    input as it is (species = "human")."""
    if p["species"] == "human":
        mapped, symbols = merge_genes(counts, pd.Series(genes))
        return (
            mapped,
            symbols,
            {"gene_mapping": "none (species = human)", "n_genes_input": len(genes)},
        )
    if p["species"] != "mouse":
        raise ValueError(f"species must be 'mouse' or 'human', not {p['species']!r}")
    table, record = checked_asset("mgi_orthologs")
    mapping = mouse_to_human(table)
    human = pd.Series(genes).map(mapping)
    keep = human.notna().to_numpy()
    if not keep.any():
        raise RuntimeError(
            f"none of the {len(genes)} genes (e.g. {list(genes[:3])}) has a 1:1 human ortholog in the MGI table; "
            "are they mouse gene symbols? Use species='human' for human symbols, or use_scgpt=false"
        )
    mapped, symbols = merge_genes(counts[:, keep], human[keep].reset_index(drop=True))
    total = float(counts.sum())
    info = {
        "gene_mapping": "mouse -> human 1:1 orthologs (MGI HOM_MouseHumanSequence.rpt)",
        "mgi_table": record,
        "n_one_to_one_pairs_in_table": int(len(mapping)),
        "n_genes_input": int(len(genes)),
        "n_genes_mapped": int(keep.sum()),
        "fraction_counts_kept": round(float(mapped.sum()) / total, 4) if total else None,
    }
    return mapped, symbols, info


def run_streaming(cmd: list[str], analysis) -> None:
    """Run the scGPT helper, echo its output into the job log, and report its
    ``[progress] done total`` lines as this analysis's progress."""
    print("[spatialfusion] $ " + " ".join(cmd), flush=True)
    tail: collections.deque = collections.deque(maxlen=40)
    proc = subprocess.Popen(
        cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1
    )
    assert proc.stdout is not None
    for line in proc.stdout:
        tail.append(line)
        print(line, end="", flush=True)
        if line.startswith("[progress]"):
            done, total = (int(x) for x in line.split()[1:3])
            ctx.progress(analysis, "scGPT embedding (cells)", done, total)
    code = proc.wait()
    if code != 0:
        raise RuntimeError(f"scgpt_embed.py failed with exit code {code}:\n{''.join(tail)}")


def scgpt_embedding(analysis, p: dict) -> dict:
    if p["scgpt_load"] not in ("upstream", "full"):
        raise ValueError(f"scgpt_load must be 'upstream' or 'full', not {p['scgpt_load']!r}")
    mapped, human_genes, genes_info = human_counts(p)
    files, records = {}, {}
    for arg, name in SCGPT_ASSETS.items():
        files[arg], records[name] = checked_asset(name)
    python = ctx.envs.get("scgpt")
    if not python:
        raise RuntimeError(
            "no Python for the scgpt environment (--env scgpt=...); run through dega-multiverse"
        )
    with tempfile.TemporaryDirectory(dir=ctx.out_dir, prefix=".scgpt-") as tmp:
        tmp = Path(tmp)
        AnnData(
            X=mapped, obs=pd.DataFrame(index=names), var=pd.DataFrame(index=human_genes)
        ).write_h5ad(tmp / "counts.h5ad")
        del mapped
        cmd = [
            python, "-u", str(HERE / "scgpt_embed.py"),
            "--counts", str(tmp / "counts.h5ad"),
            "--model-args", str(files["model_args"]),
            "--vocab", str(files["vocab"]),
            "--weights", str(files["weights"]),
            "--out", str(tmp / "embedding.npy"),
            "--info", str(tmp / "info.json"),
            "--min-gene-counts", str(int(p["min_gene_counts"])),
            "--n-hvg", str(int(p["n_hvg"])),
            "--n-bins", str(int(p["n_bins"])),
            "--max-seq-len", str(int(p["max_seq_len"])),
            "--seed", str(int(p["scgpt_seed"])),
            "--load", str(p["scgpt_load"]),
            "--chunk-size", str(int(p["chunk_size"])),
            "--batch-size", str(int(p["scgpt_batch_size"])),
            "--threads", str(ctx.threads),
        ]  # fmt: skip
        run_streaming(cmd, analysis)
        embedding = np.load(tmp / "embedding.npy")
        scgpt_info = json.loads((tmp / "info.json").read_text())
    if embedding.shape[0] != len(names):
        raise RuntimeError(
            f"scgpt_embed.py returned {embedding.shape[0]} rows for {len(names)} cells"
        )
    weights = scgpt_info["weights"]
    as_upstream = (
        p["scgpt_load"] == "upstream" and int(p["scgpt_seed"]) == UPSTREAM_SEED
    )
    if as_upstream and weights["attention_in_proj_sha256"] != UPSTREAM_ATTENTION_SHA256:
        raise RuntimeError(
            "the scgpt environment initialized scGPT's attention differently from SpatialFusion's "
            f"workflow (sha256 {weights['attention_in_proj_sha256']}, expected "
            f"{UPSTREAM_ATTENTION_SHA256}), so these embeddings are not the kind SpatialFusion's "
            "models were trained on; rebuild the environment from its lock (torch 2.3.0)"
        )
    weights["matches_spatialfusion_workflow"] = as_upstream
    info = {
        "source": "scGPT whole-human",
        "genes": genes_info,
        "scgpt": scgpt_info,
        "checkpoint": records,
    }
    return {"embedding": embedding.astype(np.float32), "info": info}


def rna_input_width() -> int:
    """The embedding width SpatialFusion's AE expects for RNA (scGPT's 512)."""
    from spatialfusion.utils.pkg_ckpt import resolve_pkg_ckpt

    state = torch.load(resolve_pkg_ckpt(AE_CKPT), map_location="cpu")
    return int(state["encoder2.model.0.weight"].shape[1])


def pca_stand_in(p: dict) -> dict:
    """A PCA of log-normalized counts in place of scGPT, zero-padded to the width the
    AE expects (the AE sets constant columns to 0 after standardizing), rows
    L2-normalized like scGPT's. Only for testing the rest of the pipeline."""
    width = rna_input_width()
    a = AnnData(X=counts.copy())
    sc.pp.normalize_total(a, target_sum=1e4)
    sc.pp.log1p(a)
    k = max(1, min(width, a.n_vars - 1, a.n_obs - 1))
    sc.pp.pca(a, n_comps=k, random_state=int(p["scgpt_seed"]))
    embedding = np.zeros((a.n_obs, width), dtype=np.float32)
    embedding[:, :k] = a.obsm["X_pca"]
    norms = np.linalg.norm(embedding, axis=1, keepdims=True)
    embedding /= np.where(norms > 0, norms, 1.0)
    return {
        "embedding": embedding,
        "info": {
            "source": "PCA stand-in (use_scgpt = false)",
            "embedding_dim": width,
            "n_pcs": k,
            "n_genes_used": a.n_vars,
        },
    }


# -- stage 2: SpatialFusion AE + GCN ------------------------------------------------------------


def fusion(embedding: np.ndarray, p: dict) -> dict:
    """SpatialFusion's run_full_embedding in RNA-only mode, on CPU.

    Inference only, in eval mode (no dropout, no node masking): deterministic,
    so the stage takes no seed. The checkpoints load with map_location="cpu"
    (device="cpu" is passed to upstream's torch.load calls).
    """
    from spatialfusion.embed.embed import AEInputs, run_full_embedding
    from spatialfusion.utils.pkg_ckpt import resolve_pkg_ckpt

    ae, gcn = resolve_pkg_ckpt(AE_CKPT), resolve_pkg_ckpt(GCN_CKPT)
    k = max(1, min(int(p["spatial_k"]), len(names) - 1))
    spatial = AnnData(obs=pd.DataFrame(index=names), obsm={"spatial": xy})
    z_rna = pd.DataFrame(embedding, index=names)
    out = run_full_embedding(
        ae_inputs_by_sample={"input": AEInputs(adata=spatial, z_he=None, z_rna=z_rna)},
        ae_model_path=ae,
        gcn_model_path=gcn,
        device="cpu",
        combine_mode="z2",  # RNA only
        spatial_key="spatial",
        celltype_key="celltypes",  # absent: upstream writes "unknown"
        k=k,
    )
    columns = [c for c in out.columns if not isinstance(c, str)]
    fused = out.set_index("cell_id").loc[names, columns].to_numpy(dtype=np.float32)
    r2 = ae_rna_fit(embedding, ae)
    info = {
        "ae_checkpoint": {"file": Path(ae).name, "sha256": sha256_file(Path(ae))},
        "gcn_checkpoint": {"file": Path(gcn).name, "sha256": sha256_file(Path(gcn))},
        "combine_mode": "z2",
        "ae_rna_reconstruction_r2": round(r2, 4),
        "spatial_k": k,
        "embedding_dim": int(fused.shape[1]),
    }
    return {"embedding": fused, "info": info}


def ae_rna_fit(embedding: np.ndarray, ae_path) -> float:
    """R^2 of the pretrained AE's reconstruction of the RNA embedding (encoder2 ->
    64-d latent -> decoder2), on the standardized input run_full_embedding feeds it.

    A check, not part of the method: the AE reconstructs embeddings like those it
    was trained on well (0.91 on the tutorial's data) and others not at all (about
    0 for a fully loaded scGPT or another scgpt_seed), so a low value says the
    SpatialFusion embedding is not meaningful for this input."""
    from spatialfusion.embed.embed import load_paired_ae, safe_standardize

    state = torch.load(ae_path, map_location="cpu")
    d1 = int(state["encoder1.model.0.weight"].shape[1])
    d2 = int(state["encoder2.model.0.weight"].shape[1])
    model = load_paired_ae(ae_path, d1, d2, device="cpu")
    x = safe_standardize(pd.DataFrame(embedding)).to_numpy(np.float32)
    sse = 0.0
    with torch.no_grad():
        for start in range(0, len(x), 50_000):
            batch = x[start : start + 50_000]
            rec = model(d2=torch.from_numpy(batch))["recon2"].numpy()
            sse += float(((batch - rec) ** 2).sum(dtype=np.float64))
    sst = float(((x - x.mean(axis=0)) ** 2).sum(dtype=np.float64))
    return 1.0 - sse / sst if sst > 0 else float("nan")


# -- stages 3 and 4: neighbours and Leiden -------------------------------------------------------


def neighbors(fused: np.ndarray, p: dict):
    a = AnnData(obsm={"X_sf": fused}, obs=pd.DataFrame(index=names))
    n = max(2, min(int(p["n_neighbors"]), fused.shape[0] - 1))
    ctx.neighbors(a, n_neighbors=n, use_rep="X_sf", random_state=0)
    return a.obsp["connectivities"].tocsr()


def run_one(analysis):
    p = analysis.params

    def embed():
        return scgpt_embedding(analysis, p) if p["use_scgpt"] else pca_stand_in(p)

    rna = ctx.cached(analysis, "scgpt", embed)
    fused = ctx.cached(analysis, "fusion", lambda: fusion(rna["embedding"], p))
    conn = ctx.cached(analysis, "neighbors", lambda: neighbors(fused["embedding"], p))

    def cluster(resolution):
        a = AnnData(obs=pd.DataFrame(index=names))
        sc.tl.leiden(
            a,
            resolution=float(resolution),
            adjacency=conn,
            flavor="igraph",
            n_iterations=2,
            directed=False,
            random_state=int(p["seed"]),
            key_added="leiden",
        )
        return a.obs["leiden"].to_numpy()

    labels, info = ctx.search_n_labels(analysis, cluster)

    emb = fused["embedding"]
    table = pd.DataFrame(emb, columns=[f"sf_{i}" for i in range(emb.shape[1])])
    table.insert(0, "element", np.asarray(names))
    table.to_parquet(analysis.out_dir / "embedding.parquet", index=False)

    notes = []
    if p["use_scgpt"] and p["scgpt_load"] == "full":
        notes.append(
            "scgpt_load=full: the whole scGPT checkpoint was loaded, unlike SpatialFusion's workflow; "
            "its pretrained models were not trained on such embeddings (README)"
        )
    elif p["use_scgpt"] and int(p["scgpt_seed"]) != UPSTREAM_SEED:
        notes.append(
            f"scgpt_seed={p['scgpt_seed']}: with scgpt_load=upstream the seed sets scGPT's attention "
            f"weights, and SpatialFusion's models fit only those of seed {UPSTREAM_SEED} (README)"
        )
    r2 = fused["info"].get("ae_rna_reconstruction_r2")
    if p["use_scgpt"] and r2 is not None and r2 < AE_FIT_WARN:
        notes.append(
            f"the pretrained AE reconstructs these scGPT embeddings poorly (R^2 {r2}, "
            f"below {AE_FIT_WARN}): SpatialFusion's embedding may not be meaningful for this input"
        )
    if not p["use_scgpt"]:
        notes.append(
            "use_scgpt=false: a zero-padded PCA of log-normalized counts replaced the scGPT embedding "
            "(tests the AE + GCN + Leiden path only; not SpatialFusion's method)"
        )
    ctx.write_labels(
        analysis,
        labels,
        info=info,
        extras={"embedding": {"file": "embedding.parquet", "kind": "obsm"}},
        notes=notes,
        rna_embedding=rna["info"],
        fusion=fused["info"],
    )


raise SystemExit(ctx.run(run_one))
