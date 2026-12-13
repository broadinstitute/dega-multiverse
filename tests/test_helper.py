import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).parents[1] / "src" / "dega_multiverse" / "_adapter_helper"))
import dmv_helper  # noqa: E402


def make_ctx(tmp_path, mv, params, n_labels_spec, stages=()):
    job = {
        "job_id": "test",
        "method": "dummy",
        "input_hash": mv.input_hash,
        "adapter_hash": "a",
        "lock_hash": "l",
        "stages": list(stages),
        "n_labels": n_labels_spec,
        "key_packages": ["numpy"],
        "threads": 1,
        "analyses": [{"analysis": "a1", "params": params, "cache_key": "k"}],
    }
    path = tmp_path / "job.json"
    path.write_text(json.dumps(job))
    return dmv_helper.start(
        ["--input", str(mv.input_path), "--analyses", str(path), "--out", str(tmp_path / "out"), "--cache", str(tmp_path / "cache")]
    )


def test_count_labels_ignores_small_labels_and_missing():
    labels = ["a"] * 98 + ["b"] + [None]
    assert dmv_helper.count_labels(labels, 0.0) == 2
    assert dmv_helper.count_labels(labels, 0.05) == 1


def test_search_reaches_target(tmp_path, mv):
    spec = {"mode": "search", "search_param": "resolution", "bounds": [0.01, 10.0], "increasing": True, "max_iter": 30}
    ctx = make_ctx(tmp_path, mv, {"resolution": 1.0, "n_labels": 7, "n_labels_tol": 0, "min_label_frac": 0.0}, spec)
    n = ctx.analyses[0].out_dir and 500

    def cluster(res):  # more labels at higher resolution
        k = max(1, int(res * 3))
        return np.arange(n) % k

    labels, info = ctx.search_n_labels(ctx.analyses[0], cluster)
    assert info["n_labels_achieved"] == 7 and info["target_reached"]
    assert info["search_trace"] and info["count_mode"] == "search"


def test_search_keeps_the_closest_when_unreachable(tmp_path, mv):
    spec = {"mode": "search", "search_param": "resolution", "bounds": [0.1, 1.0], "increasing": True, "max_iter": 10}
    a = make_ctx(tmp_path, mv, {"resolution": 0.5, "n_labels": 50, "n_labels_tol": 0, "min_label_frac": 0.0}, spec)
    labels, info = a.search_n_labels(a.analyses[0], lambda res: np.arange(500) % max(1, int(res * 3)))
    assert info["target_reached"] is False and info["n_labels_achieved"] == 3
    assert any("not reached" in n for n in a.analyses[0].notes)


def test_write_labels_and_cached_stage(tmp_path, mv):
    stages = [{"name": "prep", "params": ["smooth"], "persist": True}]
    ctx = make_ctx(tmp_path, mv, {"smooth": 1.0, "n_labels": None, "min_label_frac": 0.0}, {"mode": "native"}, stages)
    adata = ctx.load_input()
    analysis = ctx.analyses[0]
    calls = []
    value = ctx.cached(analysis, "prep", lambda: calls.append(1) or np.ones(3))
    again = ctx.cached(analysis, "prep", lambda: calls.append(1) or np.ones(3))
    assert calls == [1] and np.array_equal(value, again)
    assert analysis.stages["prep"]["source"] == "shared"
    labels = pd.Series(["x"] * (adata.n_obs - 1), index=adata.obs_names[1:])  # first element unlabeled
    ctx.write_labels(analysis, labels, unlabeled_reason="test")
    table = pd.read_parquet(analysis.out_dir / "labels.parquet")
    assert list(table.columns) == ["element", "label"] and table["label"].isna().sum() == 1
    run = json.loads((analysis.out_dir / "run.json").read_text())
    assert run["n_elements_labeled"] == adata.n_obs - 1 and run["unlabeled_reason"] == "test"
    # a new context (a later job) reads the persisted stage from disk
    ctx2 = make_ctx(tmp_path, mv, {"smooth": 1.0, "n_labels": None, "min_label_frac": 0.0}, {"mode": "native"}, stages)
    ctx2.cached(ctx2.analyses[0], "prep", lambda: pytest.fail("should come from the cache"))
    assert ctx2.analyses[0].stages["prep"]["source"] == "cache"


def test_exact_mode_without_target_uses_the_parameter(tmp_path, mv):
    spec = {"mode": "exact", "param": "k", "search_param": None, "bounds": None}
    ctx = make_ctx(tmp_path, mv, {"k": 4, "n_labels": None}, spec)
    ctx.load_input()
    seen = []
    labels, info = ctx.search_n_labels(ctx.analyses[0], lambda v: seen.append(v) or np.arange(ctx.obs_names.size) % v)
    assert seen == [4] and info["count_mode"] == "native" and info["n_labels_achieved"] == 4


def test_bin_elements_and_aggregate():
    import scipy.sparse as sp

    xy = np.array([[0.0, 0.0], [5.0, 5.0], [25.0, 1.0], [26.0, 30.0]])
    bins = dmv_helper.bin_elements(xy, 20.0)
    assert bins.n_bins == 3 and bins.counts.tolist() == [2, 1, 1]
    assert bins.index.tolist() == [0, 0, 1, 2]
    np.testing.assert_allclose(bins.centroid[0], [2.5, 2.5])
    np.testing.assert_allclose(bins.center[0], [10.0, 10.0])
    X = sp.csr_matrix(np.array([[1, 0], [2, 1], [0, 3], [4, 4]]))
    assert bins.aggregate(X).toarray().tolist() == [[3, 1], [0, 3], [4, 4]]
    assert bins.to_elements(["a", "b", "c"]).tolist() == ["a", "a", "b", "c"]


def test_job_order_groups_shared_stages_and_releases_old_results(tmp_path, mv):
    job = {
        "job_id": "test",
        "method": "dummy",
        "input_hash": mv.input_hash,
        "adapter_hash": "a",
        "lock_hash": "l",
        "stages": [{"name": "graph", "params": ["k"]}, {"name": "cut", "params": ["res"]}],
        "n_labels": {"mode": "native"},
        "threads": 1,
        "analyses": [
            {"analysis": f"a{i}", "params": {"k": k, "res": r}}
            for i, (k, r) in enumerate([(10, 1.0), (30, 1.0), (10, 2.0), (30, 2.0)])
        ],
    }
    path = tmp_path / "job.json"
    path.write_text(json.dumps(job))
    ctx = dmv_helper.start(
        ["--input", str(mv.input_path), "--analyses", str(path), "--out", str(tmp_path / "out"), "--cache", str(tmp_path / "c")]
    )
    assert [a.params["k"] for a in ctx.analyses] == [10, 10, 30, 30]
    computed = []
    for a in ctx.analyses:
        ctx.cached(a, "graph", lambda a=a: computed.append(a.params["k"]) or a.params["k"])
        assert len([k for k in ctx._memo if ctx._memo_stage.get("graph") == k]) == 1
    assert computed == [10, 30]  # each graph once
    assert len(ctx._memo) == 1  # the k=10 graph was released
