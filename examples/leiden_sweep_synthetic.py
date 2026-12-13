# %% [markdown]
# # A Leiden multiverse on synthetic data
#
# One dataset, many universes: Leiden over `n_neighbors × resolution × seed`,
# plus one analysis matched to 6 labels and the dataset's own cell types. Run
# it as a script or cell by cell (VS Code / Jupyter "percent" cells). In a
# notebook, `mv.run()` shows a live progress widget; the jobs run in the
# background and survive kernel restarts (`dmv.monitor(workdir)` reattaches).

# %%
from pathlib import Path

import dega_multiverse as dmv
from dega_multiverse.synthetic import make_dataset

workdir = Path("runs/synthetic_leiden")
adata = make_dataset(n_cells=4000, n_genes=150, n_regions=4, seed=0)
mv = dmv.prepare(adata, workdir, obs_columns=["cell_type"], provenance="dega_multiverse.synthetic.make_dataset(seed=0)")
mv

# %% Declare the analyses
mv.sweep("leiden", grid={"n_neighbors": [10, 30], "resolution": [0.3, 1.0]}, seeds=[0, 1])
mv.add("leiden", name="leiden_k6", n_labels=6)  # bisection over resolution
mv.add("labels", name="truth", column="cell_type")  # the known answer, as one more universe
mv.status()

# %% Run (detached); in a terminal, follow with `dega-multiverse status runs/synthetic_leiden --watch`
job = mv.run()
job.wait()
job.status()

# %% Collect: labels in obs, provenance in uns["dega_multiverse"]
adata = mv.collect(adata=adata, prefix="leiden_")
print(dmv.describe(adata))
print(dmv.provenance(adata, "leiden_k6")["search_trace"])

# %% Hand off to Celldega (0.30) to compare the universes
try:
    import celldega as dega
except ImportError:
    dega = None

if dega is not None and hasattr(dega, "set") and hasattr(dega.set, "calc_dispute"):
    sets = [
        dega.set.SetCollection(
            adata, f"leiden_{name}", name=name, source=name, provenance=dmv.provenance(adata, name)
        )
        for name in mv.names()
    ]
    combined = dega.set.concat_sets(sets)
    overlap = dega.set.calc_overlap(combined)
    # per-cell agreement of the seeds and settings with one reference universe
    dispute = dega.set.calc_dispute(combined, reference="leiden_k6", adata=adata)
else:
    print("Celldega 0.30 not installed: the comparison step is skipped")
