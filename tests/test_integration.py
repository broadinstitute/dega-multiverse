"""Builds the real leiden environment (needs network); run with `pytest -m integration`."""

import os

import pytest

import dega_multiverse as dmv


@pytest.mark.integration
def test_leiden_sweep_end_to_end(adata, tmp_path, monkeypatch):
    # keep environments between runs: use the real home's envs
    real_home = os.environ.get("DMV_TEST_ENVS_HOME")
    if real_home:
        monkeypatch.setenv("DEGA_MULTIVERSE_HOME", real_home)
    from dega_multiverse.synthetic import make_dataset

    mv = dmv.prepare(make_dataset(n_cells=2000, n_genes=100, seed=3), tmp_path / "mv", obs_columns=["cell_type"])
    mv.sweep("leiden", {"n_neighbors": [10, 15], "resolution": [0.5, 1.0]}, seeds=[0, 1])
    mv.add("leiden", name="leiden_k6", n_labels=6)
    job = mv.run(show=False)
    table = job.wait(timeout=1800)
    assert (table["state"] == "done").all(), table
    assert table.loc["leiden_k6", "n_labels"] == 6
    adata = mv.collect()
    assert dmv.provenance(adata, "leiden_k6")["target_reached"]


def _builtin_uv_methods():
    from dega_multiverse.registry import BUILTIN_DIR, load_method

    found = []
    for folder in sorted(BUILTIN_DIR.iterdir()):
        if (folder / "method.toml").exists() and load_method(folder).kind == "uv":
            found.append(folder.name)
    return found


@pytest.mark.integration
@pytest.mark.parametrize("method", _builtin_uv_methods())
def test_builtin_method_smoke(method, monkeypatch):
    """Every built-in adapter builds its environment and labels the smoke dataset."""
    real_home = os.environ.get("DMV_TEST_ENVS_HOME")
    if real_home:
        monkeypatch.setenv("DEGA_MULTIVERSE_HOME", real_home)
    from dega_multiverse import envs
    from dega_multiverse.utils import platform_tag

    m = dmv.get_method(method)
    if not m.supports_platform(platform_tag()):
        pytest.skip(f"{method} supports {m.platforms}, not {platform_tag()}")
    run = envs.check(method, smoke=True)["smoke"]
    assert run["smoke"] and run["n_labels_achieved"] >= 2, run
    assert run["n_elements_labeled"] > 0.5 * run["n_elements_input"], run
