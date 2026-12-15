# hextile

Niches from hexagonal tiles, with Celldega 0.30.0 (Python 3.11):
`celldega.nbhd.generate_hextile(adata, diameter)` →
`celldega.nbhd.calc_nbhd_by_pop(adata, hexes, category, min_cells)` (each
hexagon's composition of `category`) → PCA → kNN graph → Leiden over hexagons.
Each cell gets its hexagon's label; cells in hexagons with fewer than
`min_cells` cells stay unlabeled (`unlabeled_reason` in `run.json`).

`category` names an obs column given to `prepare(obs_columns=[...])`, such as a
cell-type annotation. To use a clustering made in the same multiverse, collect it
and prepare a new multiverse with it as an obs column (stage dependencies across
methods are not supported in v0.1).

`n_labels` counts hexagon labels (min_label_frac applies to hexagons).
