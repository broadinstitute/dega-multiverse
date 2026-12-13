"""dega-multiverse adapter: GASTON isodepth layers (gaston-spatial 0.0.3).

Stages, as in GASTON's tutorials but on square bins of cells:

1. ``glmpca`` (persisted): bin the cells (counts summed), take the genes with the
   most counts and run GLM-PCA (``glmpca.glmpca``, Poisson) on the bins.
2. ``train`` (persisted): z-score the bin centroids and the GLM-PCA factors
   (``neural_net.load_rescale_input_data``) and train GASTON
   (``neural_net.train``, Adam, full batch) from several seeds; keep the restart
   with the lowest final loss (``neural_net.get_loss``), as
   ``process_NN_output.process_files`` does; then orient its isodepth to correlate
   positively with a linear expression axis (``orient``), so seeds agree on layer order.
3. ``layers``: ``dp_related.get_isodepth_labels`` splits the isodepth into
   ``num_layers`` layers by segmented regression; every cell takes its bin's layer.

The isodepth is also evaluated at every cell's own position, z-scored with the
training coordinates' mean and scale, and written as the ``isodepth`` obs extra.
"""

import os
import random
import re
import sys
from contextlib import redirect_stdout

import numpy as np
import pandas as pd

import dmv_helper

ctx = dmv_helper.start()
os.environ.setdefault("MPLBACKEND", "Agg")  # gaston.dp_related imports pyplot; never open a window

import scipy.sparse as sp  # noqa: E402
import torch  # noqa: E402
from gaston import dp_related, neural_net  # noqa: E402
from glmpca import glmpca  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402

ctx.set_torch_threads()
adata = ctx.load_input()
xy = np.asarray(adata.obsm["spatial"], dtype=np.float64)[:, :2]

OPTIMIZER = "adam"  # GASTON's tutorials (neural_net.train defaults to sgd)
LEARNING_RATE = 1e-3  # neural_net.train default


class _Lines:
    """A stdout replacement that hands each printed line to ``on_line``.

    GASTON and glmpca report progress only by printing ("epoch: 500",
    "Iteration: 3 | deviance=..."); ``on_line`` turns those into progress
    reports and returns whether to keep the line in the job log.
    """

    def __init__(self, stream, on_line):
        self.stream = stream
        self.on_line = on_line
        self.pending = ""

    def write(self, text):
        self.pending += text
        while "\n" in self.pending:
            line, self.pending = self.pending.split("\n", 1)
            if self.on_line(line):
                self.stream.write(line + "\n")
        return len(text)

    def flush(self):
        if self.pending and self.on_line(self.pending):
            self.stream.write(self.pending)
        self.pending = ""
        self.stream.flush()


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def make_units(bin_um):
    """The units GASTON runs on: square bins of cells (or the cells themselves when bin_um <= 0).

    Returns each cell's unit, the units' coordinates (bin centroids, µm), cells
    per unit and the summed counts (units x genes, CSR).
    """
    counts = sp.csr_matrix(adata.X)
    if bin_um <= 0:
        n = adata.n_obs
        return np.arange(n), xy.copy(), np.ones(n, dtype=np.int64), counts
    bins = dmv_helper.bin_elements(xy, bin_um)
    return np.asarray(bins.index), np.asarray(bins.centroid, dtype=np.float64), np.asarray(bins.counts), bins.aggregate(counts)


def glmpca_stage(analysis, p):
    unit, coords, n_cells, counts = make_units(float(p["bin_um"]))
    totals = np.asarray(counts.sum(axis=0)).ravel()
    # the tutorials: counts_mat[:, np.argsort(np.sum(counts_mat, axis=0))[-num_genes:]]
    # (a stable sort, so ties are broken the same way every time)
    order = np.argsort(totals, kind="stable")
    n_genes = int(p["n_genes"] or 0)
    genes = order[-n_genes:] if 0 < n_genes < len(order) else order
    genes = np.sort(genes[totals[genes] > 0])  # glmpca refuses all-zero genes
    sub = counts[:, genes]
    keep = np.asarray(sub.sum(axis=1)).ravel() > 0  # nor can it fit units without counts
    n_kept = int(keep.sum())
    dims = min(int(p["glmpca_dims"]), len(genes) - 1, n_kept - 1)
    if dims < 1:
        raise RuntimeError(f"too few genes ({len(genes)}) or units ({n_kept}) with counts for GLM-PCA")
    Y = sub[keep].toarray().T.astype(np.float64)  # genes x units, as the tutorials pass counts_mat.T
    max_iter = int(p["glmpca_iters"])

    def on_line(line):
        match = re.match(r"Iteration: (\d+)", line)
        if match:
            t = int(match.group(1))
            ctx.progress(analysis, "glmpca", t + 1, max_iter, iteration=t + 1)
            return t % 5 == 0
        return True

    print(f"[gaston] GLM-PCA: {dims} dims, {Y.shape[0]} genes x {Y.shape[1]} units, penalty {float(p['glmpca_penalty']):g}", flush=True)
    np.random.seed(int(p["glmpca_seed"]))  # glmpca starts from np.random.randn
    with redirect_stdout(_Lines(sys.stdout, on_line)):
        res = glmpca.glmpca(
            Y,
            dims,
            fam="poi",
            penalty=float(p["glmpca_penalty"]),
            verbose=True,
            ctl={"maxIter": max_iter, "eps": float(p["glmpca_eps"]), "optimizeTheta": True},
        )
    deviance = np.asarray(res["dev"], dtype=np.float64)
    print(f"[gaston] GLM-PCA done after {len(deviance)} iterations, deviance {deviance[-1]:.4e}", flush=True)
    return {
        "unit": unit.astype(np.int64),
        "coords": coords,
        "n_cells": n_cells,
        "keep": keep,
        "factors": np.asarray(res["factors"], dtype=np.float64),  # kept units x dims
        "genes": [str(g) for g in adata.var_names[genes]],
        "dims": dims,
        "deviance": deviance.tolist(),
    }


def train_stage(analysis, g, p):
    S = g["coords"][g["keep"]]
    S_torch, A_torch = neural_net.load_rescale_input_data(S, g["factors"])
    scaler = StandardScaler().fit(S)  # the same z-scoring, kept to place every cell
    assert np.allclose(scaler.transform(S), S_torch.numpy(), atol=1e-5)
    hidden_s = [int(h) for h in p["hidden_isodepth"]]
    hidden_a = [int(h) for h in p["hidden_expression"]]
    epochs, restarts = int(p["epochs"]), int(p["restarts"])
    checkpoint = max(1, epochs // 100)  # train() prints "epoch: N" every checkpoint epochs
    echo_every = max(1, epochs // 10)
    # disjoint blocks, so analyses with different seeds never share a restart;
    # seed 0 trains from 0, 1, ..., like the tutorials' range(num_restarts)
    seeds = [int(p["seed"]) * restarts + r for r in range(restarts)]
    losses, best = [], None
    for r, seed in enumerate(seeds):

        def on_line(line, r=r):
            match = re.match(r"epoch: (\d+)", line)
            if match:
                epoch = int(match.group(1))
                ctx.progress(analysis, "train", r * epochs + epoch, restarts * epochs, restart=r + 1, restarts=restarts, epoch=epoch)
                return epoch % echo_every == 0
            return True

        print(f"[gaston] restart {r + 1}/{restarts}: seed {seed}, {epochs} epochs", flush=True)
        with redirect_stdout(_Lines(sys.stdout, on_line)):
            model, loss_list = neural_net.train(
                S_torch.detach().clone(),
                A_torch,
                S_hidden_list=hidden_s,
                A_hidden_list=hidden_a,
                epochs=epochs,
                checkpoint=checkpoint,
                optim=OPTIMIZER,
                lr=LEARNING_RATE,
                seed=seed,
                device="cpu",
            )
        with torch.no_grad():
            loss = float(neural_net.get_loss(model, S_torch.detach(), A_torch))
        losses.append(loss)
        ctx.progress(analysis, "train", (r + 1) * epochs, restarts * epochs, restart=r + 1, restarts=restarts, loss=loss)
        print(f"[gaston] restart {r + 1}/{restarts}: final loss {loss:.6g}", flush=True)
        if best is None or loss < best["loss"]:
            best = {
                "loss": loss,
                "restart": r,
                "seed": seed,
                "state_dict": {k: v.detach().cpu().numpy().copy() for k, v in model.state_dict().items()},
                "loss_curve": np.asarray(loss_list, dtype=np.float32),
            }
    trained = {
        **best,
        "n_dims": int(g["factors"].shape[1]),
        "hidden_isodepth": hidden_s,
        "hidden_expression": hidden_a,
        "s_mean": scaler.mean_.copy(),
        "s_scale": scaler.scale_.copy(),
        "restart_seeds": seeds,
        "restart_losses": losses,
        "epochs": epochs,
    }
    return orient(trained, S, g["factors"])


AXIS_X_TOLERANCE = 0.1  # |x-component| of the unit axis below this (within ~6° of vertical): sign by y
WEAK_ORIENTATION = 0.3  # |correlation| with the axis below this: note a weakly determined orientation


def expression_axis(t, S, factors):
    """The spatial direction along which the GLM-PCA factors change most linearly, with a fixed sign.

    Least squares of the z-scored factors on the z-scored coordinates gives a
    2 x dims coefficient matrix; its top left singular vector is the direction
    (in z-scored coordinates). Its sign points toward increasing x, or toward
    increasing y when the axis is about vertical. It depends only on the
    GLM-PCA and the coordinates, never on training.

    Returns the unit direction and each bin's position along it.
    """
    S_scaled = (S - t["s_mean"]) / t["s_scale"]
    A_scaled = StandardScaler().fit_transform(factors)
    coef = np.linalg.lstsq(S_scaled, A_scaled, rcond=None)[0]
    direction = np.linalg.svd(coef, full_matrices=False)[0][:, 0]
    sign_by = 0 if abs(direction[0]) >= AXIS_X_TOLERANCE else 1
    if direction[sign_by] < 0:
        direction = -direction
    return direction, S_scaled @ direction


def orient(t, S, factors):
    """Give the isodepth a deterministic sign: positively correlated with the expression axis across bins.

    The trained isodepth's sign is arbitrary, so two seeds can give the same
    layers in reverse order. The axis (``expression_axis``) depends only on the
    GLM-PCA and the coordinates, and its sign convention (toward increasing x,
    else y) holds across GLM-PCA settings, so orienting every network to it makes
    their layer orders agree. The flip negates the isodepth network's output
    layer and the expression network's input weights: h(-d) with negated weights
    equals h(d), so predictions and the loss are unchanged, and everything
    downstream (layers, per-cell isodepth, label order) follows.
    """
    model = load_model(t)
    iso = isodepth_at(model, t, S).astype(np.float64)
    direction, axis = expression_axis(t, S, factors)
    corr = float(np.corrcoef(iso, axis)[0, 1]) if iso.std() > 0 and axis.std() > 0 else float("nan")
    flipped = bool(np.isfinite(corr) and corr < 0)
    state = {k: v.copy() for k, v in t["state_dict"].items()}
    if flipped:
        last = max(int(k.split(".")[1]) for k in state if k.startswith("spatial_embedding.") and k.endswith(".weight"))
        state[f"spatial_embedding.{last}.weight"] *= -1
        state[f"spatial_embedding.{last}.bias"] *= -1
        state["expression_function.0.weight"] *= -1  # (hidden, 1): the isodepth's weights only
        print(f"[gaston] isodepth flipped: correlation with the expression axis was {corr:.3f}", flush=True)
    return {
        **t,
        "state_dict": state,
        "isodepth_orientation": "linear_axis",
        "isodepth_axis": [float(v) for v in direction],
        "isodepth_axis_corr": corr if np.isfinite(corr) else None,
        "isodepth_flipped": flipped,
    }


def load_model(t):
    model = neural_net.GASTON(t["n_dims"], list(t["hidden_isodepth"]), list(t["hidden_expression"]))
    model.load_state_dict({k: torch.from_numpy(v) for k, v in t["state_dict"].items()})
    model.eval()
    return model


def isodepth_at(model, t, points):
    """The isodepth at ``points`` (µm), z-scored exactly as the training coordinates were."""
    scaled = (np.asarray(points, dtype=np.float64) - t["s_mean"]) / t["s_scale"]
    with torch.no_grad():
        return model.spatial_embedding(torch.tensor(scaled, dtype=torch.float32)).numpy().ravel()


def notes_for(p, g, t, n_layers):
    """Every deviation from GASTON's defaults and tutorials, for run.json notes."""
    bin_um = float(p["bin_um"])
    n_units, n_kept = len(g["keep"]), int(g["keep"].sum())
    notes = []
    if bin_um > 0:
        notes.append(
            f"cells binned into {bin_um:g} µm squares ({n_units} bins, median {np.median(g['n_cells']):g} cells): "
            "bin counts are sums, bin coordinates are the centroids of their cells, and every cell takes its "
            "bin's layer (the tutorials run on spots or cells)"
        )
    if n_kept < n_units:
        notes.append(f"{n_units - n_kept} units without counts in the selected genes were left out of GLM-PCA; their cells are unlabeled")
    notes.append(
        f"GLM-PCA (Poisson): {g['dims']} dims of the top {len(g['genes'])} genes by total count, penalty "
        f"{float(p['glmpca_penalty']):g}, maxIter {int(p['glmpca_iters'])}, eps {float(p['glmpca_eps']):g} "
        "(tutorials: 8-20 dims, 10,000-30,000 genes, penalty 1-20, maxIter 30, eps 1e-4); its random start "
        f"is seeded with glmpca_seed={int(p['glmpca_seed'])}, not seed, so seeds share it"
    )
    if g["dims"] != int(p["glmpca_dims"]):
        notes.append(f"glmpca_dims lowered from {int(p['glmpca_dims'])} to {g['dims']} (too few genes or units)")
    if len(g["deviance"]) >= int(p["glmpca_iters"]):
        notes.append(f"GLM-PCA stopped at maxIter={int(p['glmpca_iters'])} before reaching eps (as the tutorials' setting allows)")
    n_restarts = len(t["restart_seeds"])
    notes.append(
        f"networks: isodepth {t['hidden_isodepth']}, expression {t['hidden_expression']} (tutorials: [20, 20]); "
        f"{t['epochs']} full-batch {OPTIMIZER} epochs (lr {LEARNING_RATE:g}) x {n_restarts} "
        f"restart{'s' if n_restarts != 1 else ''} from seeds {t['restart_seeds']} (seed x restarts + 0..restarts-1; "
        f"tutorials: 10,000 epochs x 30 restarts from seeds 0-29), on CPU; kept restart {t['restart'] + 1} "
        f"(seed {t['seed']}) with the lowest final loss, as process_NN_output.process_files does"
    )
    notes.append(
        f"{n_layers} layers set directly (n_labels target or num_layers) with {int(p['num_buckets'])} isodepth "
        "buckets; the tutorials choose the number with model_selection.plot_ll_curve (kneedle), not run here"
    )
    corr = t["isodepth_axis_corr"]
    ax, ay = t["isodepth_axis"]
    notes.append(
        "isodepth oriented to correlate positively across bins with the linear expression axis (the spatial "
        "direction along which the GLM-PCA factors change most linearly, signed toward increasing x, or "
        f"increasing y when about vertical; here ({ax:.3f}, {ay:.3f}) in z-scored coordinates), so seeds and "
        f"GLM-PCA settings share a direction (trained correlation {corr if corr is None else round(corr, 3)}; "
        f"{'flipped' if t['isodepth_flipped'] else 'not flipped'}); upstream leaves the sign as trained and the "
        "tutorials flip it by hand per dataset. Layer 0 has the lowest isodepth"
    )
    if corr is None or abs(corr) < WEAK_ORIENTATION:
        notes.append(
            f"orientation weakly determined: |correlation| with the linear expression axis is below "
            f"{WEAK_ORIENTATION:g}, as for curved or folded layers; the layer order may be reversed relative to "
            "other analyses"
        )
    notes.append(
        "isodepth is the network output on z-scored coordinates (not rescaled to µm with "
        "isodepth_scaling.adjust_isodepth)"
    )
    return notes


def run_one(analysis):
    p = analysis.params
    seed_everything(int(p["seed"]))
    g = ctx.cached(analysis, "glmpca", lambda: glmpca_stage(analysis, p))
    t = ctx.cached(analysis, "train", lambda: train_stage(analysis, g, p))
    model = load_model(t)

    keep = g["keep"]
    S = g["coords"][keep]
    S_scaled = (S - t["s_mean"]) / t["s_scale"]
    A_scaled = StandardScaler().fit_transform(g["factors"])  # as load_rescale_input_data scaled the targets
    num_buckets = int(p["num_buckets"])
    unit_isodepth = isodepth_at(model, t, S)
    edges = np.linspace(unit_isodepth.min(), unit_isodepth.max() + 0.01, num_buckets + 1)  # as get_isodepth_labels
    filled = len(np.unique(np.digitize(unit_isodepth, edges)))
    result = {}

    def cluster(num_layers):
        n_layers = int(num_layers)
        if not 1 <= n_layers <= filled:
            raise ValueError(
                f"num_layers={n_layers} must be between 1 and the {filled} non-empty isodepth buckets "
                f"(of num_buckets={num_buckets}); use fewer layers, more buckets or smaller bins"
            )
        ctx.progress(analysis, "layers", 0, 1, num_layers=n_layers)
        iso, layers = dp_related.get_isodepth_labels(model, A_scaled, S_scaled, n_layers, num_buckets=num_buckets)
        unit_layer = np.full(len(keep), -1, dtype=np.int64)
        unit_layer[keep] = np.asarray(layers, dtype=np.int64)
        cell_layer = unit_layer[g["unit"]]
        result.update(n_layers=n_layers, iso=np.asarray(iso), layers=np.asarray(layers, dtype=np.int64))
        return np.array([str(v) if v >= 0 else None for v in cell_layer], dtype=object)

    labels, info = ctx.search_n_labels(analysis, cluster)
    n_layers = result["n_layers"]

    cell_isodepth = isodepth_at(model, t, xy)
    pd.DataFrame({"element": np.asarray(ctx.obs_names, dtype=str), "isodepth": cell_isodepth.astype(np.float32)}).to_parquet(
        analysis.out_dir / "isodepth.parquet", index=False
    )
    layer_isodepth = [
        [float(result["iso"][result["layers"] == k].min()), float(result["iso"][result["layers"] == k].max())]
        if (result["layers"] == k).any()
        else None
        for k in range(n_layers)
    ]
    analysis.notes.extend(notes_for(p, g, t, n_layers))
    dropped = int((~keep[g["unit"]]).sum())
    ctx.write_labels(
        analysis,
        labels,
        info=info,
        label_order="ordered",
        categories=[str(k) for k in range(n_layers)],
        extras={"isodepth": {"file": "isodepth.parquet", "kind": "obs"}},
        unlabeled_reason="in bins without counts in the GLM-PCA genes" if dropped else None,
        unit="bin" if float(p["bin_um"]) > 0 else "element",
        bin_um=float(p["bin_um"]),
        n_bins=int(len(keep)),
        n_bins_used=int(keep.sum()),
        cells_per_bin={
            "median": float(np.median(g["n_cells"])),
            "mean": float(np.mean(g["n_cells"])),
            "max": int(np.max(g["n_cells"])),
        },
        glmpca={
            "n_genes": len(g["genes"]),
            "dims": int(g["dims"]),
            "penalty": float(p["glmpca_penalty"]),
            "max_iter": int(p["glmpca_iters"]),
            "eps": float(p["glmpca_eps"]),
            "seed": int(p["glmpca_seed"]),
            "family": "poi",
            "iterations": len(g["deviance"]),
            "deviance_first": g["deviance"][0],
            "deviance_last": g["deviance"][-1],
        },
        train={
            "hidden_isodepth": t["hidden_isodepth"],
            "hidden_expression": t["hidden_expression"],
            "optimizer": OPTIMIZER,
            "lr": LEARNING_RATE,
            "epochs": t["epochs"],
            "restarts": len(t["restart_seeds"]),
            "restart_seeds": t["restart_seeds"],
            "restart_losses": t["restart_losses"],
            "best_restart": int(t["restart"]) + 1,
            "best_seed": int(t["seed"]),
            "best_loss": float(t["loss"]),
            "best_loss_curve_last": float(t["loss_curve"][-1]),
            "best_loss_curve_min": float(t["loss_curve"].min()),
        },
        isodepth_orientation=t["isodepth_orientation"],
        isodepth_axis=t["isodepth_axis"],  # unit direction in z-scored (x, y)
        isodepth_axis_corr=t["isodepth_axis_corr"],  # before orientation
        isodepth_flipped=bool(t["isodepth_flipped"]),
        num_layers=n_layers,
        num_buckets=num_buckets,
        layer_isodepth=layer_isodepth,
        isodepth_range_cells=[float(cell_isodepth.min()), float(cell_isodepth.max())],
        n_cells_unlabeled_empty_bins=dropped,
    )


raise SystemExit(ctx.run(run_one))
