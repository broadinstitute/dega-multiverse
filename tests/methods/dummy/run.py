"""Test adapter: vertical bands."""

import time

import numpy as np

import dmv_helper

ctx = dmv_helper.start()
adata = ctx.load_input()
xy = np.asarray(adata.obsm["spatial"])


def run_one(analysis):
    p = analysis.params
    if p["fail"]:
        raise RuntimeError("asked to fail")
    x = ctx.cached(analysis, "prep", lambda: xy[:, 0] * float(p["smooth"]))
    for i in range(3):
        ctx.progress(analysis, "working", i + 1, 3)
        time.sleep(float(p["sleep"]) / 3)

    def cluster(n):
        n = int(n if n is not None else p["n_bands"])
        edges = np.quantile(x, np.linspace(0, 1, n + 1)[1:-1])
        return np.searchsorted(edges, x).astype(str)

    labels, info = ctx.search_n_labels(analysis, cluster)
    ctx.write_labels(analysis, labels, info=info)


raise SystemExit(ctx.run(run_one))
