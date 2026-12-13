import shutil

import pytest

from dega_multiverse.registry import get_method, load_method, methods


def test_finds_builtin_and_test_methods():
    found = methods()
    assert {"leiden", "labels", "hextile", "dummy"} <= set(found)
    assert found["leiden"].n_labels.mode == "search"
    assert [s.name for s in found["leiden"].stages] == ["pca", "neighbors", "leiden"]


def test_resolve_params():
    m = get_method("dummy")
    params = m.resolve_params({"n_bands": 5})
    assert params["n_bands"] == 5 and params["min_label_frac"] == 0.005
    with pytest.raises(ValueError, match="unknown"):
        m.resolve_params({"nope": 1})
    with pytest.raises(ValueError, match="required"):
        get_method("labels").resolve_params({})


def test_adapter_hash_tracks_code_not_docs(tmp_path):
    src = get_method("dummy").path
    dst = tmp_path / "dummy"
    shutil.copytree(src, dst)
    before = load_method(dst).adapter_hash()
    (dst / "README.md").write_text("docs")
    assert load_method(dst).adapter_hash() == before
    (dst / "run.py").write_text((dst / "run.py").read_text() + "\n# changed\n")
    assert load_method(dst).adapter_hash() != before


def test_search_needs_bounds(tmp_path):
    dst = tmp_path / "bad"
    shutil.copytree(get_method("dummy").path, dst)
    text = (dst / "method.toml").read_text().replace('mode = "exact"\nparam = "n_bands"', 'mode = "search"\nsearch_param = "smooth"')
    (dst / "method.toml").write_text(text)
    with pytest.raises(ValueError, match="bounds"):
        load_method(dst)


def test_a_broken_method_folder_is_skipped_with_a_warning(tmp_path, monkeypatch):
    import warnings

    from dega_multiverse import registry

    broken = tmp_path / "broken"
    broken.mkdir()
    (broken / "method.toml").write_text('[method]\nname = "broken"\n[envs.main]\npython = "3.11"\n')  # no run.py
    monkeypatch.setenv("DEGA_MULTIVERSE_METHODS_PATH", str(tmp_path))
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        found = registry.methods()
    assert "broken" not in found and "leiden" in found
    assert any("broken" in str(w.message) for w in caught)
