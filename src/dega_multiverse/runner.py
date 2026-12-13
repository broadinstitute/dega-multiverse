"""Plan, submit and track jobs.

A **job** is one process running one or more analyses of one method in that
method's environment. Analyses of a method that share the parameters of its
first stage go in one job, so the input is read once and early stages are
computed once (``ctx.cached`` in the adapter).

``submit`` writes each job to the machine's queue (``$DEGA_MULTIVERSE_HOME/queue``)
and makes sure the supervisor runs; the supervisor builds environments, starts
jobs within the memory and thread budget and copies finished analyses into the
work folder. Live state (status, progress, logs) stays on local disk under
``$DEGA_MULTIVERSE_HOME/state/<workdir key>/``; the work folder gets only
finished results, ``analyses/<name>/labels.parquet`` and ``run.json``.

An analysis is **done** when ``analyses/<name>/run.json`` exists and its
``cache_key`` matches the current one: the input, resolved parameters, adapter
files and lock. Anything else is rerun.
"""

from __future__ import annotations

import os
import secrets
import shutil
import subprocess
import time
from collections.abc import Sequence
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

from dega_multiverse import paths
from dega_multiverse.envs import (
    HELPER_DIR,
    asset_info,
    detect_accelerator,
    env_python,
    lock_accelerator,
)
from dega_multiverse.registry import Method, get_method
from dega_multiverse.utils import (
    atomic_write_json,
    machine_info,
    now_iso,
    parse_iso,
    read_json,
    sha256_json,
    tail,
)

if TYPE_CHECKING:
    import pandas as pd

    from dega_multiverse.plan import Multiverse

ANALYSES_DIR = "analyses"
TERMINAL = ("done", "failed", "cancelled")
ACTIVE = ("queued", "building_env", "running")
THREAD_VARS = (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "NUMBA_NUM_THREADS",
)


# -- keys and status files -------------------------------------------------------------------


def cache_key(input_hash: str, method: Method, params: dict[str, Any], accelerator: str, smoke: bool = False) -> str:
    accel = lock_accelerator(method, accelerator)
    return sha256_json(
        {
            "input": input_hash,
            "method": method.name,
            "params": params,
            "adapter": method.adapter_hash(),
            "lock": method.lock_hash(accel),
            "smoke": smoke,
        }
    )[:20]


def state_root(workdir: str | os.PathLike) -> Path:
    return paths.workdir_state(workdir)


def status_path(workdir: str | os.PathLike, analysis: str) -> Path:
    return state_root(workdir) / "status" / f"{analysis}.json"


def job_dir(workdir: str | os.PathLike, job_id: str) -> Path:
    return state_root(workdir) / "jobs" / job_id


def read_status(workdir: str | os.PathLike, analysis: str) -> dict[str, Any]:
    return read_json(status_path(workdir, analysis), {}) or {}


def write_status(workdir: str | os.PathLike, analysis: str, **fields: Any) -> dict[str, Any]:
    """Update an analysis's status file (fields set to None are removed)."""
    status = read_status(workdir, analysis)
    status.update(fields)
    status = {k: v for k, v in status.items() if v is not None}
    status["analysis"] = analysis
    status["updated"] = now_iso()
    atomic_write_json(status_path(workdir, analysis), status)
    return status


def output_dir(workdir: str | os.PathLike, analysis: str) -> Path:
    return Path(workdir) / ANALYSES_DIR / analysis


def is_done(workdir: str | os.PathLike, analysis: str, key: str) -> bool:
    run = read_json(output_dir(workdir, analysis) / "run.json")
    return bool(run) and run.get("cache_key") == key and (output_dir(workdir, analysis) / "labels.parquet").exists()


# -- planning --------------------------------------------------------------------------------


def _new_job_id(method: str) -> str:
    return f"{datetime.now():%Y%m%d-%H%M%S}-{method}-{secrets.token_hex(2)}"


def plan_jobs(
    mv: Multiverse,
    analyses: Sequence[str],
    *,
    smoke: bool = False,
    accelerator: str | None = None,
) -> list[dict[str, Any]]:
    """Group analyses into jobs: one method, one first-stage key, at most
    ``resources.max_analyses_per_job`` analyses (default 50) per job."""
    accelerator = accelerator or detect_accelerator()
    groups: dict[tuple, list[tuple[str, dict[str, Any]]]] = {}
    for name in analyses:
        method = mv.method_of(name)
        params = mv.resolve(name, smoke=smoke)
        groups.setdefault((method.name, method.first_stage_key(params)), []).append((name, params))

    jobs = []
    for (method_name, _), members in groups.items():
        method = get_method(method_name)
        accel = lock_accelerator(method, accelerator)
        chunk = int(method.resources.get("max_analyses_per_job", 50))
        for start in range(0, len(members), chunk):
            part = members[start : start + chunk]
            n = mv.n_elements
            base = float(method.resources.get("memory_base_gb", 0.0))  # e.g. a model, a second process
            memory = max(0.5, base + method.memory_gb * n / 1e5)
            jobs.append(
                {
                    "job_id": _new_job_id(method_name),
                    "workdir": str(mv.workdir),
                    "method": method.name,
                    "method_path": str(method.path),
                    "kind": method.kind,
                    "envs": list(method.envs),
                    "accelerator": accel,
                    "input": str(mv.input_path),
                    "input_hash": mv.input_hash,
                    "n_elements": n,
                    "adapter_hash": method.adapter_hash(),
                    "lock_hash": method.lock_hash(accel),
                    "stages": [{"name": s.name, "params": s.params, "persist": s.persist} for s in method.stages],
                    "n_labels": method.n_labels.to_dict(),
                    "key_packages": method.key_packages,
                    "assets": asset_info(method),
                    "element_type": method.element_type,
                    "label_order": method.label_order,
                    "memory_gb": round(memory, 2),
                    "threads": max(1, min(method.threads, os.cpu_count() or 1)),
                    "runtime_s_per_100k": method.resources.get("runtime_s_per_100k"),
                    "smoke": smoke,
                    "analyses": [
                        {
                            "analysis": name,
                            "params": params,
                            "cache_key": cache_key(mv.input_hash, method, params, accelerator, smoke),
                        }
                        for name, params in part
                    ],
                }
            )
    return jobs


# -- running one job (used by the supervisor and by run_inline) ------------------------------


def job_command(job: dict[str, Any]) -> tuple[list[str], dict[str, str]]:
    """The command and environment that run a job's adapter."""
    method = get_method(job["method"])
    accel = job["accelerator"]
    python = env_python(method, "main", accel)
    folder = job_dir(job["workdir"], job["job_id"])
    cmd = [
        python,
        "-u",
        str(method.run_py),
        "--input",
        job["input"],
        "--analyses",
        str(folder / "job.json"),
        "--out",
        str(folder / "out"),
        "--cache",
        str(paths.cache_dir() / method.name),
    ]
    for name in method.envs:
        if name != "main":
            cmd += ["--env", f"{name}={env_python(method, name, accel)}"]
    if job.get("smoke"):
        cmd.append("--smoke")
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(filter(None, [str(HELPER_DIR), env.get("PYTHONPATH", "")]))
    env["PYTHONUNBUFFERED"] = "1"
    env["DMV_THREADS"] = str(job["threads"])
    for var in THREAD_VARS:
        env[var] = str(job["threads"])
    env.pop("VIRTUAL_ENV", None)
    return cmd, env


def start_job(job: dict[str, Any]) -> subprocess.Popen:
    """Start a job's process, detached from the caller (its own session), logging to log.txt."""
    folder = job_dir(job["workdir"], job["job_id"])
    (folder / "out").mkdir(parents=True, exist_ok=True)
    # assets are fetched after planning: record the sha256 of what the job will read
    job["assets"] = asset_info(get_method(job["method"]))
    atomic_write_json(folder / "job.json", job)
    cmd, env = job_command(job)
    log = open(folder / "log.txt", "a")  # noqa: SIM115 - the child owns it
    log.write(f"# {now_iso()} job {job['job_id']}: {len(job['analyses'])} analyses of {job['method']}\n")
    log.write(f"$ {' '.join(cmd)}\n")
    log.flush()
    proc = subprocess.Popen(
        cmd,
        stdout=log,
        stderr=subprocess.STDOUT,
        stdin=subprocess.DEVNULL,
        env=env,
        cwd=str(folder),
        start_new_session=True,
        close_fds=True,
    )
    log.close()
    for a in job["analyses"]:
        write_status(job["workdir"], a["analysis"], state="running", started=now_iso(), pid=proc.pid)
    return proc


def finalize_job(
    job: dict[str, Any],
    returncode: int | None,
    *,
    peak_rss_gb: float | None = None,
    cancelled: Sequence[str] = (),
) -> dict[str, str]:
    """Copy finished analyses into the work folder and record how each ended.

    Returns:
        ``{analysis: state}``.
    """
    workdir = Path(job["workdir"])
    folder = job_dir(workdir, job["job_id"])
    log = folder / "log.txt"
    machine = machine_info()
    ended = {}
    for a in job["analyses"]:
        name = a["analysis"]
        src = folder / "out" / name
        run = read_json(src / "run.json")
        if run and (src / "labels.parquet").exists():
            run.update(
                {
                    "cache_key": a["cache_key"],
                    "job_id": job["job_id"],
                    "input_hash": job["input_hash"],
                    "adapter_hash": job["adapter_hash"],
                    "lock_hash": job["lock_hash"],
                    "accelerator": job["accelerator"],
                    "machine": machine,
                    "peak_rss_gb_sampled": peak_rss_gb,
                    "job_analyses": len(job["analyses"]),
                }
            )
            atomic_write_json(src / "run.json", run)
            _install(src, output_dir(workdir, name))
            write_status(
                workdir,
                name,
                state="done",
                ended=now_iso(),
                cache_key=a["cache_key"],
                n_labels=run.get("n_labels_achieved"),
                runtime_s=run.get("runtime_s"),
                peak_rss_gb=peak_rss_gb,
                error=None,
                error_kind=None,
                pid=None,
            )
            ended[name] = "done"
            continue
        if name in cancelled or (src / "cancel").exists():
            write_status(workdir, name, state="cancelled", ended=now_iso(), error_kind="cancelled", pid=None)
            ended[name] = "cancelled"
            continue
        error = read_json(src / "error.json") or {}
        message = error.get("error") or (
            f"the job exited with code {returncode} before this analysis finished"
            if returncode not in (None, 0)
            else "the job ended without writing this analysis's outputs"
        )
        write_status(
            workdir,
            name,
            state="failed",
            ended=now_iso(),
            error=message,
            error_kind="method",
            log_tail=tail(log, 30),
            peak_rss_gb=peak_rss_gb,
            pid=None,
        )
        ended[name] = "failed"
    atomic_write_json(folder / "result.json", {"returncode": returncode, "ended": now_iso(), "analyses": ended})
    return ended


def _install(src: Path, dest: Path) -> None:
    """Copy a finished analysis folder into place, replacing the old one atomically."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.parent / f".{dest.name}.tmp-{secrets.token_hex(3)}"
    shutil.copytree(src, tmp, ignore=shutil.ignore_patterns("progress.json", "cancel"))
    old = None
    if dest.exists():
        old = dest.parent / f".{dest.name}.old-{secrets.token_hex(3)}"
        os.replace(dest, old)
    os.replace(tmp, dest)
    if old is not None:
        shutil.rmtree(old, ignore_errors=True)


def run_labels(mv: Multiverse, name: str, params: dict[str, Any], key: str) -> None:
    """Run a ``labels`` analysis (import an input obs column) in this process."""
    import anndata
    import pandas as pd

    method = mv.method_of(name)
    column = params["column"]
    obs = anndata.read_h5ad(mv.input_path, backed="r").obs
    values = obs[column]
    labels = [None if pd.isna(v) else str(v) for v in values]
    out = output_dir(mv.workdir, name)
    tmp = out.parent / f".{name}.tmp-{secrets.token_hex(3)}"
    tmp.mkdir(parents=True)
    pd.DataFrame({"element": obs.index.astype(str), "label": pd.array(labels, dtype=object)}).to_parquet(
        tmp / "labels.parquet", index=False
    )
    sizes = pd.Series([v for v in labels if v is not None], dtype=object).value_counts()
    frac = float(params.get("min_label_frac") or 0.0)
    atomic_write_json(
        tmp / "run.json",
        {
            "analysis": name,
            "method": method.name,
            "params": params,
            "n_labels_target": None,
            "n_labels_achieved": int((sizes >= frac * sizes.sum()).sum()) if len(sizes) else 0,
            "count_mode": "native",
            "label_sizes": {str(k): int(v) for k, v in sizes.items()},
            "n_elements_input": len(labels),
            "n_elements_labeled": int(sum(v is not None for v in labels)),
            "unlabeled_reason": "missing in the imported column" if None in labels else None,
            "element_type": mv.input_info.get("element_type", "cell"),
            "label_order": "arbitrary",
            "runtime_s": 0.0,
            "notes": [f"imported from input obs column {column!r}"],
            "date": now_iso(),
            "cache_key": key,
            "input_hash": mv.input_hash,
            "adapter_hash": method.adapter_hash(),
            "lock_hash": "none",
            "extras": {},
        },
    )
    if out.exists():
        shutil.rmtree(out)
    os.replace(tmp, out)
    write_status(mv.workdir, name, state="done", ended=now_iso(), cache_key=key, n_labels=None, error=None)


# -- submitting ------------------------------------------------------------------------------


def _resolve_targets(mv: Multiverse, analyses: Sequence[str] | str | None) -> list[str]:
    declared = mv.names()
    if analyses is None:
        return declared
    if isinstance(analyses, str):
        analyses = [analyses]
    targets: list[str] = []
    sweeps = mv.sweeps
    for item in analyses:
        if item in declared:
            targets.append(item)
        elif item in sweeps:
            targets += [a for a, s in mv.analyses.items() if s.get("sweep") == item]
        else:
            raise KeyError(f"no analysis or sweep {item!r}; declared: {declared}")
    return list(dict.fromkeys(targets))


def _job_alive(workdir: str | os.PathLike, job_id: str | None) -> bool:
    """True while a job is queued or running."""
    if not job_id:
        return False
    if (paths.queue_dir() / f"{job_id}.json").exists():
        return True
    return False


def submit(
    mv: Multiverse,
    analyses: Sequence[str] | str | None = None,
    *,
    force: Sequence[str] | bool | None = None,
    smoke: bool = False,
    max_memory_gb: float | None = None,
    max_threads: int | None = None,
    show: bool | None = None,
    wait: bool = False,
    inline: bool = False,
) -> Job:
    """Queue the analyses that aren't done (see :meth:`Multiverse.run`)."""
    from dega_multiverse.utils import in_notebook

    targets = _resolve_targets(mv, analyses)
    if smoke:
        from dega_multiverse.smoke import smoke_multiverse

        mv = smoke_multiverse(mv)
    if not targets:
        raise ValueError("no analyses declared; use mv.add(...) or mv.sweep(...) first")
    forced = set(targets) if force is True else set(force or [])

    accelerator = detect_accelerator()
    todo, skipped = [], {}
    for name in targets:
        method = mv.method_of(name)
        key = cache_key(mv.input_hash, method, mv.resolve(name, smoke=smoke), accelerator, smoke)
        status = read_status(mv.workdir, name)
        if status.get("state") in ACTIVE and _job_alive(mv.workdir, status.get("job_id")):
            skipped[name] = status["state"]
            continue
        if name not in forced and is_done(mv.workdir, name, key):
            skipped[name] = "done"
            if status.get("state") != "done":
                write_status(mv.workdir, name, state="done", cache_key=key, job_id=None)
            continue
        if method.kind == "labels":
            run_labels(mv, name, mv.resolve(name, smoke=smoke), key)
            skipped[name] = "done"
            continue
        todo.append(name)

    jobs = plan_jobs(mv, todo, smoke=smoke, accelerator=accelerator) if todo else []
    for job in jobs:
        for a in job["analyses"]:
            write_status(
                mv.workdir,
                a["analysis"],
                state="queued",
                job_id=job["job_id"],
                method=job["method"],
                cache_key=a["cache_key"],
                memory_gb=job["memory_gb"],
                threads=job["threads"],
                submitted=now_iso(),
                started=None,
                ended=None,
                error=None,
                error_kind=None,
                log_tail=None,
                pid=None,
                peak_rss_gb=None,
            )

    handle = Job(mv.workdir, targets, [j["job_id"] for j in jobs], skipped=skipped)
    if inline:
        run_inline(jobs)
        return handle
    if jobs:
        from dega_multiverse.supervisor import ensure_supervisor, set_budget

        if max_memory_gb is not None or max_threads is not None:
            set_budget(max_memory_gb=max_memory_gb, max_threads=max_threads)
        paths.queue_dir().mkdir(parents=True, exist_ok=True)
        for job in jobs:
            job["submitted"] = now_iso()
            atomic_write_json(paths.queue_dir() / f"{job['job_id']}.json", job)
        ensure_supervisor()
    if show or (show is None and in_notebook()):
        view = handle.monitor()
        if in_notebook():
            from IPython.display import display

            display(view)
    if wait:
        handle.wait()
    return handle


def run_inline(jobs: Sequence[dict[str, Any]]) -> None:
    """Run jobs one after another in the foreground, without the supervisor (tests, checks)."""
    from dega_multiverse.envs import EnvBuildError, ensure_method_envs

    for job in jobs:
        try:
            ensure_method_envs(job["method"], job["accelerator"])
        except EnvBuildError as exc:
            for a in job["analyses"]:
                write_status(job["workdir"], a["analysis"], state="failed", error=str(exc), error_kind="env_build")
            continue
        proc = start_job(job)
        proc.wait()
        finalize_job(job, proc.returncode)


def smoke_check(method: Method | str, n_cells: int = 2000) -> dict[str, Any]:
    """Run one analysis of ``method`` with its smoke parameters on a synthetic
    dataset, in the foreground; returns its ``run.json``."""
    import tempfile

    from dega_multiverse.input import prepare
    from dega_multiverse.synthetic import make_dataset

    method = get_method(method) if isinstance(method, str) else method
    with tempfile.TemporaryDirectory(prefix="dmv-smoke-") as tmp:
        mv = prepare(make_dataset(n_cells=n_cells, seed=0), Path(tmp) / "mv", obs_columns=["cell_type"])
        params = {p: "cell_type" for p in method.obs_params}
        name = mv.add(method.name, **params)
        job = submit(mv, [name], smoke=True, inline=True, show=False)
        status = read_status(Path(tmp) / "mv" / "smoke", name)
        if status.get("state") != "done":
            raise RuntimeError(f"smoke run of {method.name} {status.get('state')}: {status.get('error')}\n{status.get('log_tail', '')}")
        del job
        return read_json(output_dir(Path(tmp) / "mv" / "smoke", name) / "run.json")


# -- status ----------------------------------------------------------------------------------


def analysis_state(mv: Multiverse, name: str, accelerator: str | None = None) -> dict[str, Any]:
    """The status of one analysis, checked against its outputs and current cache key."""
    status = read_status(mv.workdir, name)
    state = status.get("state")
    if state in ACTIVE and not _job_alive(mv.workdir, status.get("job_id")):
        result = read_json(job_dir(mv.workdir, status.get("job_id", "-")) / "result.json")
        state = (result or {}).get("analyses", {}).get(name) or "lost"
    run = read_json(output_dir(mv.workdir, name) / "run.json")
    if state not in ACTIVE:
        if run:
            method = mv.method_of(name)
            key = cache_key(mv.input_hash, method, mv.resolve(name), accelerator or detect_accelerator())
            if run.get("cache_key") == key or run.get("smoke"):
                state = "done"
            else:
                state = "stale"
        elif state is None:
            state = "not run"
    return {**status, "state": state, "run": run}


def status_table(mv: Multiverse, analyses: Sequence[str] | None = None) -> pd.DataFrame:
    """One row per analysis: state, labels achieved, runtime, memory, error."""
    import pandas as pd

    accelerator = detect_accelerator()
    rows = []
    plan = mv.analyses
    for name in _resolve_targets(mv, analyses):
        info = analysis_state(mv, name, accelerator)
        run = info.get("run") or {}
        rows.append(
            {
                "analysis": name,
                "method": plan[name]["method"],
                "sweep": plan[name].get("sweep"),
                "state": info["state"],
                "n_labels": run.get("n_labels_achieved") if info["state"] in ("done", "stale") else None,
                "target": run.get("n_labels_target"),
                "runtime_s": run.get("runtime_s"),
                "peak_rss_gb": info.get("peak_rss_gb") or (run.get("peak_rss_gb") or {}).get("self"),
                "job_id": info.get("job_id"),
                "error": info.get("error"),
            }
        )
    return pd.DataFrame(rows).set_index("analysis") if rows else pd.DataFrame()


class Job:
    """A handle on submitted analyses: status, wait, logs, cancel, monitor.

    It holds no process: the supervisor runs the jobs, so the handle can be
    recreated at any time with ``dmv.open(workdir)`` and survives kernel restarts.
    """

    def __init__(self, workdir: Path, analyses: list[str], job_ids: list[str], skipped: dict[str, str] | None = None):
        self.workdir = Path(workdir)
        self.analyses = analyses
        self.job_ids = job_ids
        self.skipped = skipped or {}

    @property
    def multiverse(self) -> Multiverse:
        from dega_multiverse.plan import Multiverse

        return Multiverse(self.workdir)

    def status(self) -> pd.DataFrame:
        return status_table(self.multiverse, self.analyses)

    def counts(self) -> dict[str, int]:
        states = self.status()["state"] if self.analyses else []
        out: dict[str, int] = {}
        for s in states:
            out[s] = out.get(s, 0) + 1
        return out

    def done(self) -> bool:
        return not any(s in ACTIVE for s in self.counts())

    def wait(self, timeout: float | None = None, poll: float = 2.0) -> pd.DataFrame:
        """Block until no analysis is queued or running; returns the status table."""
        start = time.time()
        while not self.done():
            if timeout is not None and time.time() - start > timeout:
                raise TimeoutError(f"analyses still running after {timeout} s: {self.counts()}")
            time.sleep(poll)
        return self.status()

    def logs(self, analysis: str | None = None, lines: int = 40) -> str:
        """The log tail of the job running ``analysis`` (default: the first job)."""
        job_id = read_status(self.workdir, analysis).get("job_id") if analysis else (self.job_ids or [None])[0]
        if not job_id:
            return ""
        return tail(job_dir(self.workdir, job_id) / "log.txt", lines)

    def cancel(self, *analyses: str) -> list[str]:
        """Cancel analyses (default: all of this submission that are still active)."""
        return cancel(self.workdir, analyses or None, job_ids=None if analyses else self.job_ids)

    def monitor(self):
        from dega_multiverse.monitor import monitor

        return monitor(self.workdir, self.analyses)

    def __repr__(self) -> str:
        counts = ", ".join(f"{n} {s}" for s, n in sorted(self.counts().items())) if self.analyses else "nothing"
        return f"<dega-multiverse Job: {len(self.analyses)} analyses in {self.workdir.name} ({counts}); {len(self.job_ids)} jobs>"


def cancel(
    workdir: str | os.PathLike,
    analyses: Sequence[str] | None = None,
    *,
    job_ids: Sequence[str] | None = None,
) -> list[str]:
    """Ask the supervisor to cancel analyses (or whole jobs). Returns the analyses asked."""
    workdir = Path(workdir).expanduser().resolve()
    root = state_root(workdir) / "status"
    names = list(analyses) if analyses else [p.stem for p in root.glob("*.json")] if root.exists() else []
    asked = []
    for name in names:
        status = read_status(workdir, name)
        if status.get("state") not in ACTIVE:
            continue
        if job_ids is not None and status.get("job_id") not in job_ids:
            continue
        marker = job_dir(workdir, status["job_id"]) / "out" / name / "cancel"
        marker.parent.mkdir(parents=True, exist_ok=True)
        marker.write_text(now_iso())
        asked.append(name)
    return asked


def recent_jobs(workdir: str | os.PathLike) -> list[dict[str, Any]]:
    root = state_root(workdir) / "jobs"
    jobs = []
    for folder in sorted(root.iterdir()) if root.exists() else []:
        job = read_json(folder / "job.json")
        if job:
            result = read_json(folder / "result.json") or {}
            live = read_json(folder / "live.json") or {}
            jobs.append({**job, "result": result, "live": live})
    return jobs


def elapsed_s(status: dict[str, Any]) -> float | None:
    start = parse_iso(status.get("started"))
    if start is None:
        return None
    end = parse_iso(status.get("ended")) or time.time()
    return max(0.0, end - start)


__all__ = [
    "Job",
    "cache_key",
    "cancel",
    "finalize_job",
    "plan_jobs",
    "run_inline",
    "start_job",
    "status_table",
    "submit",
]
