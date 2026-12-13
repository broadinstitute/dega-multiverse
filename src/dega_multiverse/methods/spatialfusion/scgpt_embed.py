"""scGPT whole-human cell embeddings for the spatialfusion adapter.

Runs in the adapter's ``scgpt`` environment as a subprocess of ``run.py`` (which
runs in ``main``). It never imports dega_multiverse.

What it does, following SpatialFusion's own scGPT step
(``workflows/unimodal-embeddings/scripts/unimodal-embeddings.py`` v0.3.0, which
calls zero-shot-scfoundation v0.1.1 ``InputData.preprocess_data`` and
``scGPT_instance.load_pretrained_model``/``tokenize_data``/``extract_embeddings``),
with scGPT's own functions (``Preprocessor``, ``tokenize_batch``, ``pad_batch``,
``TransformerModel``, ``load_pretrained``):

1. scGPT's ``set_seed``, then the model, loaded as ``--load`` says: ``upstream``
   (the default) loads the checkpoint as zero-shot-scfoundation does, so the
   attention input projections keep their seeded initialization, as in
   SpatialFusion's workflow; ``full`` loads every weight (README);
2. keep the genes in the scGPT vocabulary, then those with at least
   ``--min-gene-counts`` counts, then ``--n-hvg`` seurat_v3 highly variable genes
   (on raw counts, as scGPT's Preprocessor does);
3. per chunk of ``--chunk-size`` cells: normalize_total 1e4, log1p and per-cell
   quantile binning into ``--n-bins`` bins (scGPT's Preprocessor), tokenization of
   the non-zero genes after a <cls> token (at most ``--max-seq-len`` tokens), and
   the transformer's <cls> output for each cell, under ``torch.no_grad()``;
4. L2-normalize each cell's embedding, as zero-shot-scfoundation does.

Every step is per cell except the gene selection, so chunking changes nothing
but memory: only one chunk is binned and tokenized at a time.

Usage::

    python scgpt_embed.py --counts counts.h5ad --model-args args.json \\
        --vocab vocab.json --weights best_model.pt --out emb.npy --info info.json

Prints ``[progress] <done> <total>`` lines, which run.py reports as progress.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import resource
import sys
import time
import warnings

SPECIAL_TOKENS = ["<pad>", "<cls>", "<eoc>"]
# The parts of the model that compute the <cls> embedding: they must all load.
ENCODER_PREFIXES = ("encoder.", "value_encoder.", "transformer_encoder.")


def _quiet() -> None:
    warnings.filterwarnings("ignore", message="flash_attn is not installed")
    warnings.filterwarnings("ignore", message=".*flash-attn is not installed.*")
    warnings.filterwarnings("ignore", category=UserWarning, module="torchtext")
    warnings.filterwarnings("ignore", category=FutureWarning)
    warnings.filterwarnings("ignore", category=DeprecationWarning)
    warnings.filterwarnings(
        "ignore", message="The PyTorch API of nested tensors is in prototype stage"
    )


def _peak_rss_gb() -> float:
    scale = 1.0 if sys.platform == "darwin" else 1024.0  # macOS reports bytes, Linux KB
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * scale / 1e9, 3)


def load_vocab(path):
    """The scGPT vocabulary with its special tokens; unknown genes map to <pad>."""
    from scgpt.tokenizer import GeneVocab

    vocab = GeneVocab.from_file(path)
    for token in SPECIAL_TOKENS:
        if token not in vocab:
            vocab.append_token(token)
    vocab.set_default_index(vocab["<pad>"])
    return vocab


def build_model(config: dict, vocab, n_bins: int):
    """A TransformerModel shaped like the checkpoint's args.json, with PyTorch's
    attention (flash-attn is GPU-only), built with the arguments
    zero-shot-scfoundation v0.1.1 passes (``scGPT_instance.initialize_model``).

    The arguments matter beyond the shapes: in ``load = "upstream"`` the attention
    input projections keep their initialization, which depends on every module
    built before them (the vocabulary size included) and on the seed set before.
    With use_fast_transformer=True and no flash-attn, scGPT 0.2.4 builds exactly
    what use_fast_transformer=False builds, so False is passed (no warning).
    """
    from scgpt.model import TransformerModel

    return TransformerModel(
        ntoken=len(vocab),
        d_model=config["embsize"],
        nhead=config["nheads"],
        d_hid=config["d_hid"],
        nlayers=config["nlayers"],
        nlayers_cls=3,  # zero-shot's default; args.json's n_layers_cls (3) doesn't reach it
        n_cls=1,
        vocab=vocab,
        dropout=config["dropout"],
        pad_token=config["pad_token"],
        pad_value=config["pad_value"],
        do_mvc=True,
        do_dab=False,
        use_batch_labels=False,
        num_batch_labels=None,
        domain_spec_batchnorm=False,
        input_emb_style=config.get("input_emb_style", "continuous"),
        n_input_bins=int(n_bins),
        cell_emb_style="cls",
        mvc_decoder_style="inner product",
        ecs_threshold=0.3,
        explicit_zero_prob=False,
        use_fast_transformer=False,
        fast_transformer_backend="flash",
        pre_norm=False,
    )


def _in_proj_sha256(model) -> str:
    """sha256 of the attention input projections the model runs with (all layers)."""
    import hashlib

    digest = hashlib.sha256()
    for name, tensor in model.state_dict().items():
        if ".self_attn.in_proj_" in name:
            digest.update(name.encode())
            digest.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def load_weights(model, state: dict, mode: str = "upstream") -> dict:
    """Load the checkpoint into ``model`` and say what loaded.

    The checkpoint was trained with flash-attn, whose attention input projections
    are named ``Wqkv``; PyTorch's attention calls them ``in_proj_`` (24 tensors,
    a weight and a bias for each of the 12 layers).

    - ``"upstream"``: as zero-shot-scfoundation v0.1.1 loads it, which is how
      SpatialFusion's own workflow (and its tutorials, and the reference run) made
      the scGPT embeddings its models were trained on. Only the tensors whose name
      and shape match load; the 24 input projections keep the model's
      initialization (seeded before the model was built) and the unused cls
      decoder (10 tensors) stays out. Raises if anything else in the encoder fails
      to load, so a different checkpoint is not mistaken for this one.
    - ``"full"``: every tensor, the flash-attn names renamed, with scGPT's
      ``load_pretrained`` (as ``scgpt.tasks.embed_data`` does); raises if any
      encoder tensor is missing.
    """
    own = model.state_dict()
    if mode == "upstream":
        matched = {
            k: v for k, v in state.items() if k in own and tuple(v.shape) == tuple(own[k].shape)
        }
        missing = sorted(set(own) - set(matched))
        unexpected = [
            k for k in missing if k.startswith(ENCODER_PREFIXES) and ".self_attn.in_proj_" not in k
        ]
        if unexpected:
            raise RuntimeError(
                f"the checkpoint lacks encoder weights other than the attention input "
                f"projections: {unexpected[:5]} (and {max(0, len(unexpected) - 5)} more)"
            )
        own.update(matched)
        model.load_state_dict(own)
        loaded = list(matched)
        unused = sorted(set(state) - set(matched))
    elif mode == "full":
        from scgpt.utils import load_pretrained

        mapped = {k.replace("Wqkv.", "in_proj_"): v for k, v in state.items()}
        loaded = [
            k for k, v in mapped.items() if k in own and tuple(v.shape) == tuple(own[k].shape)
        ]
        missing = sorted(set(own) - set(loaded))
        unused = sorted(set(mapped) - set(loaded))
        load_pretrained(model, state, verbose=False)
        broken = [k for k in missing if k.startswith(ENCODER_PREFIXES)]
        if broken:
            raise RuntimeError(
                f"the checkpoint lacks encoder weights {broken[:5]} (and {max(0, len(broken) - 5)} more)"
            )
    else:
        raise ValueError(f"load must be 'upstream' or 'full', not {mode!r}")
    return {
        "load": mode,
        "n_loaded": len(loaded),
        "not_loaded": missing,
        "unused": unused,
        "attention_in_proj": (
            "seeded initialization (not in the checkpoint under these names)"
            if mode == "upstream"
            else "from the checkpoint"
        ),
        "attention_in_proj_sha256": _in_proj_sha256(model),
    }


def select_genes(adata, vocab, min_gene_counts: int, n_hvg: int) -> tuple:
    """Genes in the vocabulary, with enough counts, then seurat_v3 HVGs (in place)."""
    import numpy as np
    import scanpy as sc

    info = {"n_genes_input": int(adata.n_vars)}
    if not adata.var_names.is_unique:
        raise ValueError("gene names must be unique (sum the columns of duplicated genes first)")
    in_vocab = np.array([g in vocab for g in adata.var_names.astype(str)])
    info["n_genes_in_vocab"] = int(in_vocab.sum())
    if in_vocab.mean() < 0.5:
        print(
            f"[scgpt] only {in_vocab.sum()}/{adata.n_vars} genes are in the scGPT vocabulary",
            flush=True,
        )
    adata._inplace_subset_var(in_vocab)
    if min_gene_counts and min_gene_counts > 0:
        sc.pp.filter_genes(adata, min_counts=int(min_gene_counts))
    info["n_genes_after_count_filter"] = int(adata.n_vars)
    if adata.n_vars == 0:
        raise RuntimeError(
            "no genes left: none of the genes is in the scGPT vocabulary with enough counts"
        )
    if 0 < n_hvg < adata.n_vars:
        sc.pp.highly_variable_genes(adata, n_top_genes=int(n_hvg), flavor="seurat_v3", subset=True)
    info["n_genes_used"] = int(adata.n_vars)
    return adata, info


def bin_chunk(X, n_bins: int):
    """scGPT's Preprocessor on one chunk of raw counts: normalize_total 1e4, log1p,
    per-cell quantile bins of the non-zero values (zeros stay 0). Dense int64."""
    import numpy as np
    import scipy.sparse as sp
    from anndata import AnnData
    from scgpt import logger
    from scgpt.preprocess import Preprocessor

    if (sp.issparse(X) and X.nnz == 0) or (not sp.issparse(X) and not np.any(X)):
        return np.zeros(X.shape, dtype=np.int64)
    chunk = AnnData(X=X)
    level = logger.level
    logger.setLevel(logging.ERROR)  # one warning per all-zero cell otherwise
    try:
        Preprocessor(
            use_key="X",
            filter_gene_by_counts=False,
            filter_cell_by_counts=False,
            normalize_total=1e4,
            result_normed_key="X_normed",
            log1p=True,
            result_log1p_key="X_log1p",
            subset_hvg=False,
            binning=int(n_bins),
            result_binned_key="X_binned",
        )(chunk)
    finally:
        logger.setLevel(level)
    return np.asarray(chunk.layers["X_binned"])


def embed(args: argparse.Namespace) -> dict:
    import anndata
    import numpy as np
    import scipy.sparse as sp
    import torch
    from scgpt.tokenizer import pad_batch, tokenize_batch
    from scgpt.utils import set_seed

    torch.set_num_threads(max(1, int(args.threads)))
    assert torch.version.cuda is None, (
        f"expected a CPU build of torch, got CUDA {torch.version.cuda}"
    )
    t0 = time.time()

    with open(args.model_args) as fh:
        config = json.load(fh)
    vocab = load_vocab(args.vocab)
    pad_token, pad_value = config["pad_token"], config["pad_value"]
    max_len = int(args.max_seq_len or config.get("max_seq_len", 1200))

    adata = anndata.read_h5ad(args.counts)
    X = adata.X
    adata.X = (
        sp.csr_matrix(X, dtype=np.float32)
        if sp.issparse(X)
        else sp.csr_matrix(np.asarray(X, dtype=np.float32))
    )
    adata, info = select_genes(adata, vocab, args.min_gene_counts, args.n_hvg)
    genes = adata.var_names.astype(str).tolist()
    gene_ids = np.array(vocab(genes), dtype=int)
    counts = adata.X.tocsr()
    n = counts.shape[0]
    print(f"[scgpt] {n} cells, {len(genes)} genes ({info})", flush=True)

    # As zero-shot-scfoundation (initialize_model): scGPT's set_seed, then the
    # model. The seed fixes the initialization the attention input projections
    # keep in load="upstream" (torch's generator) and, as nothing in between draws
    # from numpy's, the random tie-breaking of the binning below (_digitize).
    set_seed(int(args.seed))
    model = build_model(config, vocab, args.n_bins)
    state = torch.load(args.weights, map_location="cpu")  # the file holds CUDA tensors
    info["weights"] = load_weights(model, state, args.load)
    del state
    model.eval()

    emb = np.zeros((n, int(config["embsize"])), dtype=np.float32)
    cls_id = vocab["<cls>"]
    pad_id = vocab[pad_token]
    lengths = np.zeros(n, dtype=np.int64)
    chunk_size = max(1, int(args.chunk_size))
    batch_size = max(1, int(args.batch_size))
    print(f"[progress] 0 {n}", flush=True)
    with torch.no_grad():
        for start in range(0, n, chunk_size):
            stop = min(start + chunk_size, n)
            binned = bin_chunk(counts[start:stop], args.n_bins)
            # pad_batch subsamples the genes of cells longer than max_seq_len with
            # np.random; upstream does that after binning every cell, so keep it
            # from shifting the binning of the next chunks (state restored below).
            binning_state = np.random.get_state()
            tokens = tokenize_batch(
                binned,
                gene_ids,
                return_pt=True,
                append_cls=True,
                include_zero_gene=False,
                cls_id=cls_id,
            )
            del binned
            sizes = np.array([len(t[0]) for t in tokens])
            lengths[start:stop] = sizes
            # Cells are independent in eval mode, so batching cells of similar
            # length only saves padding (the padding mask hides it anyway).
            order = np.argsort(sizes, kind="stable")
            for b in range(0, len(order), batch_size):
                rows = order[b : b + batch_size]
                padded = pad_batch(
                    [tokens[i] for i in rows],
                    max_len,
                    vocab,
                    pad_token,
                    pad_value,
                    cls_appended=True,
                )
                gene_tokens = padded["genes"]
                values = padded["values"].float()
                out = model._encode(
                    gene_tokens,
                    values,
                    src_key_padding_mask=gene_tokens.eq(pad_id),
                    batch_labels=None,
                )
                emb[start + rows] = out[:, 0, :].numpy()
            del tokens
            np.random.set_state(binning_state)
            print(f"[progress] {stop} {n}", flush=True)

    norms = np.linalg.norm(emb, axis=1, keepdims=True)
    emb = emb / np.where(norms > 0, norms, 1.0)
    np.save(args.out, emb.astype(np.float32))

    import scgpt

    info.update(
        n_cells=int(n),
        embedding_dim=int(emb.shape[1]),
        max_seq_len=max_len,
        n_bins=int(args.n_bins),
        seed=int(args.seed),
        load=args.load,
        chunk_size=chunk_size,
        batch_size=batch_size,
        n_cells_without_tokens=int((lengths <= 1).sum()),
        n_cells_truncated=int((lengths > max_len).sum()),
        tokens_per_cell_median=float(np.median(lengths)) if n else 0.0,
        tokens_per_cell_max=int(lengths.max()) if n else 0,
        seconds=round(time.time() - t0, 1),
        peak_rss_gb=_peak_rss_gb(),
        threads=int(torch.get_num_threads()),
        versions={
            "scgpt": scgpt.__version__,
            "torch": torch.__version__,
            "anndata": anndata.__version__,
        },
    )
    with open(args.info, "w") as fh:
        json.dump(info, fh, indent=2)
    print(f"[scgpt] done in {info['seconds']} s, peak RSS {info['peak_rss_gb']} GB", flush=True)
    return info


def selftest() -> None:
    """The env check: imports, a CPU torch, the tokenizer, scGPT's binning, the
    checkpoint key renaming and a forward pass of a tiny random scGPT model."""
    _quiet()
    import numpy as np
    import scipy.sparse as sp
    import torch
    import torchtext  # noqa: F401 - GeneVocab needs its C++ extension
    from scgpt.tokenizer import GeneVocab, pad_batch, tokenize_batch

    assert torch.version.cuda is None, (
        f"expected a CPU build of torch, got CUDA {torch.version.cuda}"
    )
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    vocab = GeneVocab([f"G{i}" for i in range(8)] + SPECIAL_TOKENS)
    vocab.set_default_index(vocab["<pad>"])
    genes = [f"G{i}" for i in range(6)]
    gene_ids = np.array(vocab(genes), dtype=int)
    counts = sp.csr_matrix(rng.poisson(1.0, size=(12, 6)).astype(np.float32))
    binned = bin_chunk(counts, 5)
    assert binned.shape == (12, 6) and binned.min() >= 0 and binned.max() <= 4, binned
    assert ((binned > 0) == (counts.toarray() > 0)).all()
    tokens = tokenize_batch(
        binned, gene_ids, append_cls=True, include_zero_gene=False, cls_id=vocab["<cls>"]
    )
    padded = pad_batch(tokens, 7, vocab, "<pad>", -2, cls_appended=True)
    config = {
        "embsize": 16,
        "nheads": 2,
        "d_hid": 16,
        "nlayers": 2,
        "n_layers_cls": 1,
        "dropout": 0.2,
        "pad_token": "<pad>",
        "pad_value": -2,
    }
    from scgpt.utils import set_seed

    model = build_model(config, vocab, 5).eval()
    # a checkpoint as flash-attn training writes it (Wqkv), loaded into fresh models
    state = {k.replace("in_proj_", "Wqkv."): v.clone() for k, v in model.state_dict().items()}
    fresh = build_model(config, vocab, 5).eval()
    report = load_weights(fresh, state, "full")
    assert not [k for k in report["not_loaded"] if k.startswith(ENCODER_PREFIXES)], report
    # upstream: the input projections keep the initialization, which the seed fixes
    seeded = []
    for _ in range(2):
        set_seed(7)
        m = build_model(config, vocab, 5).eval()
        r = load_weights(m, state, "upstream")
        assert all(".self_attn.in_proj_" in k for k in r["not_loaded"] if k.startswith(ENCODER_PREFIXES))
        assert sum(".self_attn.in_proj_" in k for k in r["not_loaded"]) == 2 * config["nlayers"], r
        seeded.append(m)
    assert seeded[0].state_dict().keys() == model.state_dict().keys()
    for k, v in seeded[0].state_dict().items():
        assert torch.equal(v, seeded[1].state_dict()[k]), k  # same seed, same weights
    w = "transformer_encoder.layers.0.self_attn.in_proj_weight"
    assert not torch.equal(seeded[0].state_dict()[w], model.state_dict()[w])
    with torch.no_grad():
        mask = padded["genes"].eq(vocab["<pad>"])
        a = model._encode(padded["genes"], padded["values"].float(), src_key_padding_mask=mask)
        b = fresh._encode(padded["genes"], padded["values"].float(), src_key_padding_mask=mask)
    assert a.shape == (12, padded["genes"].shape[1], 16)
    assert torch.allclose(a[:, 0], b[:, 0], atol=1e-5)
    import scgpt

    print(f"scgpt {scgpt.__version__}, torch {torch.__version__}: selftest ok")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "--counts", required=True, help="h5ad of raw counts; var_names are human gene symbols"
    )
    parser.add_argument("--model-args", required=True, help="args.json of the scGPT checkpoint")
    parser.add_argument("--vocab", required=True, help="vocab.json of the scGPT checkpoint")
    parser.add_argument("--weights", required=True, help="best_model.pt of the scGPT checkpoint")
    parser.add_argument(
        "--out", required=True, help="where to write the embeddings (.npy, cells x 512)"
    )
    parser.add_argument("--info", required=True, help="where to write what was done (.json)")
    parser.add_argument("--min-gene-counts", type=int, default=3)
    parser.add_argument("--n-hvg", type=int, default=1200)
    parser.add_argument("--n-bins", type=int, default=51)
    parser.add_argument("--max-seq-len", type=int, default=1200)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--load",
        choices=["upstream", "full"],
        default="upstream",
        help="upstream: as SpatialFusion's workflow loads the checkpoint (attention input "
        "projections keep their seeded initialization); full: every weight",
    )
    parser.add_argument("--chunk-size", type=int, default=10000)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--threads", type=int, default=int(os.environ.get("DMV_THREADS", 1)))
    args = parser.parse_args(argv)
    _quiet()
    embed(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
