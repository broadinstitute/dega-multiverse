import pytest

import dega_multiverse as dmv


def test_add_is_idempotent_and_guards_conflicts(mv):
    assert mv.add("dummy", n_bands=4) == "dummy"
    assert mv.add("dummy", n_bands=4) == "dummy"
    with pytest.raises(ValueError, match="already declared"):
        mv.add("dummy", n_bands=5)
    mv.add("dummy", n_bands=5, replace=True)
    assert mv.resolve("dummy")["n_bands"] == 5


def test_sweep_names_and_coords(mv):
    names = mv.sweep("dummy", {"n_bands": [2, 3]}, seeds=[0, 1])
    assert names == ["dummy_b2_s0", "dummy_b2_s1", "dummy_b3_s0", "dummy_b3_s1"]
    spec = mv.analyses["dummy_b3_s1"]
    assert spec["sweep"] == "dummy" and spec["coords"] == {"n_bands": 3, "seed": 1}
    assert mv.sweeps["dummy"]["axes"] == {"n_bands": [2, 3], "seed": [0, 1]}
    # redeclaring the same sweep is fine; a different one needs replace
    mv.sweep("dummy", {"n_bands": [2, 3]}, seeds=[0, 1])
    with pytest.raises(ValueError, match="differently"):
        mv.sweep("dummy", {"n_bands": [2, 4]})
    assert mv.sweep("dummy", {"n_bands": [2, 4]}, replace=True) == ["dummy_b2", "dummy_b4"]
    assert "dummy_b3_s1" not in mv.analyses


def test_sweep_over_n_labels_and_several_methods(mv, tmp_path, monkeypatch):
    names = mv.sweep(["dummy"], n_labels=[2, 3], name="k_sweep")
    assert names == ["k_sweep_k2", "k_sweep_k3"]
    assert mv.resolve("k_sweep_k3")["n_labels"] == 3
    # several methods: each analysis is prefixed by its method
    dummy2 = tmp_path / "methods" / "dummy2"
    import shutil

    from dega_multiverse.registry import get_method

    shutil.copytree(get_method("dummy").path, dummy2)
    (dummy2 / "method.toml").write_text((dummy2 / "method.toml").read_text().replace('name = "dummy"', 'name = "dummy2"'))
    import os

    monkeypatch.setenv("DEGA_MULTIVERSE_METHODS_PATH", os.pathsep.join([os.environ["DEGA_MULTIVERSE_METHODS_PATH"], str(dummy2.parent)]))
    names = mv.sweep(["dummy", "dummy2"], n_labels=[2, 3])
    assert names == ["dummy_k2", "dummy_k3", "dummy2_k2", "dummy2_k3"]
    assert mv.sweeps["sweep"]["methods"] == ["dummy", "dummy2"]


def test_validation(mv):
    with pytest.raises(ValueError, match="obs column"):
        mv.add("labels", column="not_a_column")
    mv.add("labels", name="truth", column="cell_type")
    with pytest.raises(ValueError, match="chooses its own"):
        mv.add("labels", name="t2", column="cell_type", n_labels=3)
    with pytest.raises(ValueError, match="unknown"):
        mv.add("dummy", name="x", bogus=1)


def test_presets_and_reopen(mv):
    mv.add("dummy", name="wide", preset="wide")
    assert mv.resolve("wide")["n_bands"] == 2
    mv.add("dummy", name="wide3", preset="wide", n_bands=3)
    assert mv.resolve("wide3")["n_bands"] == 3
    again = dmv.open(mv.workdir)
    assert set(again.names()) == {"wide", "wide3"}
    with pytest.raises(ValueError, match="no preset"):
        mv.add("dummy", name="x", preset="nope")


def test_guard_against_huge_sweeps(mv):
    with pytest.raises(ValueError, match="confirm"):
        mv.sweep("dummy", {"n_bands": list(range(2, 30)), "smooth": [float(i) for i in range(1, 10)]})


def test_remove(mv):
    mv.sweep("dummy", {"n_bands": [2, 3]})
    mv.add("dummy", name="single")
    assert sorted(mv.remove(sweep="dummy")) == ["dummy_b2", "dummy_b3"]
    assert mv.names() == ["single"]
