import json
import time

import pandas as pd

from conftest import run_inline
from dega_multiverse.runner import output_dir, plan_jobs, read_status


def test_inline_sweep_runs_once_then_is_cached(mv):
    names = mv.sweep("dummy", {"n_bands": [2, 3, 4]}, seeds=[0, 1])
    jobs = plan_jobs(mv, names)
    assert len(jobs) == 1 and len(jobs[0]["analyses"]) == 6  # one first-stage key -> one job
    run_inline(mv)
    table = mv.status()
    assert (table["state"] == "done").all()
    assert table.loc["dummy_b4_s1", "n_labels"] == 4
    run = json.loads((output_dir(mv.workdir, "dummy_b2_s0") / "run.json").read_text())
    assert run["cache_key"] and run["job_id"] and run["machine"]["cpus"]
    stages = [json.loads((output_dir(mv.workdir, n) / "run.json").read_text())["stages"]["prep"]["source"] for n in names]
    assert stages[0] == "computed" and set(stages[1:]) == {"shared"}

    again = run_inline(mv)
    assert again.job_ids == [] and set(again.skipped.values()) == {"done"}


def test_changing_a_parameter_reruns_only_that_analysis(mv):
    mv.add("dummy", name="a", n_bands=2)
    mv.add("dummy", name="b", n_bands=3)
    run_inline(mv)
    mv.add("dummy", name="b", n_bands=4, replace=True)
    assert mv.status().loc["b", "state"] == "stale"
    job = run_inline(mv)
    assert job.skipped == {"a": "done"}
    assert mv.status().loc["b", "n_labels"] == 4


def test_a_failing_analysis_doesnt_stop_the_others(mv):
    mv.add("dummy", name="ok", n_bands=2)
    mv.add("dummy", name="bad", fail=True)
    run_inline(mv)
    table = mv.status()
    assert table.loc["ok", "state"] == "done"
    assert table.loc["bad", "state"] == "failed"
    assert "asked to fail" in read_status(mv.workdir, "bad")["error"]


def test_labels_method_imports_a_column(mv):
    mv.add("labels", name="truth", column="cell_type")
    run_inline(mv)
    table = pd.read_parquet(output_dir(mv.workdir, "truth") / "labels.parquet")
    assert table["label"].str.startswith("type_").all()


def test_smoke_run_uses_a_crop(mv):
    from dega_multiverse.smoke import spatial_crop

    mv.add("dummy", n_bands=3)
    run_inline(mv, smoke=True)
    smoke = mv.workdir / "smoke"
    assert (output_dir(smoke, "dummy") / "run.json").exists()
    assert not output_dir(mv.workdir, "dummy").exists()
    import anndata

    crop = spatial_crop(anndata.read_h5ad(mv.input_path), 100)
    assert crop.n_obs == 100


def test_supervisor_runs_jobs_in_the_background(mv):
    mv.sweep("dummy", {"n_bands": [2, 3]}, sleep=0.3)
    job = mv.run(show=False)
    assert job.job_ids
    table = job.wait(timeout=90)
    assert (table["state"] == "done").all(), table
    assert "done" in repr(job)


def test_cancel_a_queued_or_running_analysis(mv):
    mv.add("dummy", name="slow", sleep=30.0)
    job = mv.run(show=False)
    time.sleep(0.5)
    assert job.cancel() == ["slow"]
    table = job.wait(timeout=60)
    assert table.loc["slow", "state"] == "cancelled", table
