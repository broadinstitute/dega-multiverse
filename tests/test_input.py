import numpy as np
import pytest
from scipy import sparse

import dega_multiverse as dmv
from dega_multiverse.input import build_input, input_hash


def test_prepare_writes_input_and_reuses_it(adata, tmp_path):
    mv = dmv.prepare(adata, tmp_path / "w", obs_columns=["cell_type"], provenance="test")
    info = mv.input_info
    assert (tmp_path / "w" / "input" / "input.h5ad").exists()
    assert info["n_elements"] == adata.n_obs and info["n_genes"] == adata.n_vars
    assert info["provenance"] == "test" and info["obs_columns"] == ["cell_type"]
    again = dmv.prepare(adata, tmp_path / "w", obs_columns=["cell_type"])
    assert again.input_hash == mv.input_hash


def test_prepare_refuses_a_different_input(adata, tmp_path):
    dmv.prepare(adata, tmp_path / "w")
    other = adata[:400].copy()
    with pytest.raises(FileExistsError):
        dmv.prepare(other, tmp_path / "w")
    mv = dmv.prepare(other, tmp_path / "w", overwrite=True)
    assert mv.n_elements == 400


def test_hash_depends_on_counts_and_coordinates(adata):
    a = build_input(adata)
    b = build_input(adata)
    assert input_hash(a) == input_hash(b)
    moved = adata.copy()
    moved.obsm["spatial"] = moved.obsm["spatial"] + 1
    assert input_hash(build_input(moved)) != input_hash(a)


def test_rejects_normalized_counts(adata):
    bad = adata.copy()
    bad.X = sparse.csr_matrix(bad.X.toarray() / 3.0)
    with pytest.raises(ValueError, match="integer"):
        build_input(bad)


def test_rejects_duplicate_names_and_missing_coordinates(adata):
    dup = adata.copy()
    dup.obs_names = ["x"] * dup.n_obs
    with pytest.raises(ValueError, match="unique"):
        build_input(dup)
    nocoords = adata.copy()
    del nocoords.obsm["spatial"]
    with pytest.raises(ValueError, match="obsm"):
        build_input(nocoords)


def test_um_per_unit_scales_coordinates(adata):
    built = build_input(adata, um_per_unit=0.5)
    assert np.allclose(built.obsm["spatial"], adata.obsm["spatial"] * 0.5)
    assert np.allclose(built.obsm["spatial_px"], adata.obsm["spatial"])
