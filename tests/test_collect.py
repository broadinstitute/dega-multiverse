import numpy as np
import pandas as pd
import pytest

import dega_multiverse as dmv
from conftest import run_inline
from dega_multiverse.collect import label_qc


@pytest.fixture
def finished(mv):
    mv.sweep("dummy", {"n_bands": [2, 3]}, seeds=[0])
    mv.add("labels", name="truth", column="cell_type")
    run_inline(mv)
    return mv


def test_collect_into_the_input(finished):
    adata = finished.collect(prefix="domain_")
    assert {"domain_dummy_b2", "domain_dummy_b3", "domain_truth"} <= set(adata.obs.columns)
    col = adata.obs["domain_dummy_b3"]
    assert isinstance(col.dtype, pd.CategoricalDtype) and list(col.cat.categories) == ["0", "1", "2"]
    prov = dmv.provenance(adata, "dummy_b3")
    assert prov["method"] == "dummy" and prov["params"]["n_bands"] == 3
    assert prov["sweep"] == "dummy" and prov["coords"] == {"n_bands": 3, "seed": 0}
    assert prov["qc"]["smoothness_entropy"] is not None and prov["input_hash"] == finished.input_hash
    text = dmv.describe(adata)
    assert "Dummy bands" in text and "n_bands" in text


def test_universes_titles_each_analysis_for_a_yearbook(finished):
    adata = finished.collect(prefix="domain_")
    universes = dmv.universes(adata)
    assert set(universes.values()) == {"domain_dummy_b2", "domain_dummy_b3", "domain_truth"}
    titles = {column: title for title, column in universes.items()}
    # analyses of one method are told apart by what varies (n_bands), not the fixed seed
    assert titles["domain_dummy_b2"].endswith("· n_bands 2") and "seed" not in titles["domain_dummy_b2"]
    assert "·" not in titles["domain_truth"]  # the only analysis of its method
    assert list(dmv.universes(adata, ["truth", "dummy_b3"]).values()) == ["domain_truth", "domain_dummy_b3"]
    with pytest.raises(KeyError):
        dmv.universes(adata, ["nope"])


def test_collect_into_my_adata_and_roundtrip(finished, adata, tmp_path):
    out = tmp_path / "collected.h5ad"
    result = dmv.collect(finished.workdir, adata=adata, analyses=["dummy"], out=out)
    assert "dummy_b2" in result.obs and "truth" not in result.obs
    assert "cell_type" in result.obs  # the user's own columns stay
    import anndata

    back = anndata.read_h5ad(out)
    assert dmv.provenance(back, "dummy_b2")["n_labels_achieved"] == 2


def test_smoothness_entropy_orders_smooth_and_random_labels():
    rng = np.random.default_rng(0)
    xy = rng.uniform(0, 100, size=(800, 2))
    bands = pd.Series((xy[:, 0] // 25).astype(int).astype(str))
    noise = pd.Series(rng.integers(0, 4, 800).astype(str))
    smooth, rough = label_qc(bands, xy), label_qc(noise, xy)
    assert smooth["smoothness_entropy"] < rough["smoothness_entropy"]
    assert 0.2 < smooth["max_label_frac"] < 0.3
