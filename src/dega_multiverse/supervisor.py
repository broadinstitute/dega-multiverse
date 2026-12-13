"""The machine's supervisor: one detached process that runs every queued job.

``submit`` writes jobs to ``$DEGA_MULTIVERSE_HOME/queue`` and calls
:func:`ensure_supervisor`, which starts ``python -m dega_multiverse.supervisor``
in its own session if none holds ``supervisor.lock``. The supervisor:

* builds missing environments in a thread pool (analyses show ``building_env``);
* starts jobs while their declared memory and threads fit the budget
  (``budget.json``; default 80% of RAM and every CPU) and the machine has the
  memory free; one job always runs even if it alone exceeds the budget;
* samples each job's resident memory (its whole process tree) every 2 s;
* stops jobs whose analyses are all cancelled;
* copies finished analyses into their work folder and records failures;
* exits after a minute with nothing to do.

It survives kernel restarts. Jobs run in their own sessions too, so if the
supervisor itself dies, the next one adopts the jobs still running.
"""

from __future__ import annotations

import os
import signal
import sys
import time
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

from dega_multiverse import paths
from dega_multiverse.utils import atomic_write_json, now_iso, parse_iso, read_json

IDLE_EXIT_S = float(os.environ.get("DEGA_MULTIVERSE_IDLE_EXIT_S", 60))
LOOP_S = 1.0
SAMPLE_S = 2.0
KILL_GRACE_S = 10.0


def lock_path() -> Path:
    return paths.home() / "supervisor.lock"


def info_path() -> Path:
    return paths.home() / "supervisor.json"


def budget_path() -> Path:
    return paths.home() / "budget.json"


def log_path() -> Path:
    return paths.home() / "supervisor.log"


def default_budget() -> dict[str, float]:
    import psutil

    return {
        "max_memory_gb": round(0.8 * psutil.virtual_memory().total / 1e9, 1),
        "max_threads": float(os.cpu_count() or 1),
    }


def get_budget() -> dict[str, float]:
    budget = default_budget()
    budget.update({k: v for k, v in (read_json(budget_path(), {}) or {}).items() if v is not None})
    return budget


def set_budget(max_memory_gb: float | None = None, max_threads: int | None = None) -> dict[str, float]:
    """Set the machine's budget for running jobs (it applies to jobs not yet started)."""
    current = read_json(budget_path(), {}) or {}
    if max_memory_gb is not None:
        current["max_memory_gb"] = float(max_memory_gb)
    if max_threads is not None:
        current["max_threads"] = float(max_threads)
    atomic_write_json(budget_path(), current)
    return get_budget()


def is_running() -> bool:
    """True if a supervisor holds the lock."""
    from filelock import FileLock, Timeout

    paths.home().mkdir(parents=True, exist_ok=True)
    lock = FileLock(str(lock_path()))
    try:
        lock.acquire(timeout=0)
    except Timeout:
        return True
    lock.release()
    return False


def ensure_supervisor() -> bool:
    """Start the supervisor if none is running. Returns True if one was started."""
    if is_running():
        return False
    import subprocess

    paths.home().mkdir(parents=True, exist_ok=True)
    with open(log_path(), "a") as log:
        subprocess.Popen(
            [sys.executable, "-m", "dega_multiverse.supervisor"],
            stdout=log,
            stderr=subprocess.STDOUT,
            stdin=subprocess.DEVNULL,
            start_new_session=True,
            close_fds=True,
            cwd=str(paths.home()),
        )
    return True


def stop_supervisor(timeout: float = 10.0) -> bool:
    """Ask the running supervisor to exit once its running jobs end (jobs keep running)."""
    info = read_json(info_path(), {}) or {}
    pid = info.get("pid")
    if not pid or not is_running():
        return False
    os.kill(int(pid), signal.SIGTERM)
    deadline = time.time() + timeout
    while time.time() < deadline and is_running():
        time.sleep(0.2)
    return not is_running()


# -- the supervisor loop ---------------------------------------------------------------------


@dataclass
class Running:
    job: dict[str, Any]
    proc: Any  # subprocess.Popen or psutil.Process (adopted)
    started: float
    peak_rss_gb: float = 0.0
    rss_gb: float = 0.0
    last_sample: float = 0.0
    kill_sent: float | None = None
    cancelled: set[str] = field(default_factory=set)

    @property
    def job_id(self) -> str:
        return self.job["job_id"]

    def poll(self) -> int | None | bool:
        """The exit code, None while running; True for an adopted process that ended."""
        if hasattr(self.proc, "poll"):
            return self.proc.poll()
        import psutil

        try:
            return None if self.proc.is_running() and self.proc.status() != psutil.STATUS_ZOMBIE else True
        except psutil.NoSuchProcess:
            return True


class Supervisor:
    def __init__(self):
        self.running: dict[str, Running] = {}
        self.building: dict[str, Future] = {}
        self.failed_builds: dict[str, tuple[str, float]] = {}
        self.pool = ThreadPoolExecutor(max_workers=2, thread_name_prefix="dmv-env")
        self.stopping = False
        self.idle_since = time.time()

    # -- the queue ---------------------------------------------------------------------------

    def queued(self) -> list[dict[str, Any]]:
        jobs = []
        for path in sorted(paths.queue_dir().glob("*.json")):
            job = read_json(path)
            if job and job.get("job_id") not in self.running:
                jobs.append(job)
        jobs.sort(key=lambda j: (j.get("submitted", ""), j["job_id"]))
        return jobs

    def remove_from_queue(self, job_id: str) -> None:
        (paths.queue_dir() / f"{job_id}.json").unlink(missing_ok=True)

    # -- environments ------------------------------------------------------------------------

    def envs_ready(self, job: dict[str, Any]) -> bool | None:
        """True when built; None while building; False when the build failed."""
        from dega_multiverse.envs import assets_ready, ensure_method_envs, is_ready
        from dega_multiverse.registry import get_method
        from dega_multiverse.runner import write_status

        method = get_method(job["method"])
        if all(is_ready(method, name, job["accelerator"]) for name in method.envs) and assets_ready(method):
            return True
        key = f"{method.name}:{job['accelerator']}"
        if key in self.failed_builds:
            # a job submitted after the failure retries the build (the lock may be fixed)
            if (parse_iso(job.get("submitted")) or 0) <= self.failed_builds[key][1]:
                return False
            del self.failed_builds[key]
        future = self.building.get(key)
        if future is None:
            self.building[key] = self.pool.submit(ensure_method_envs, method, job["accelerator"])
            for a in job["analyses"]:
                write_status(job["workdir"], a["analysis"], state="building_env")
            return None
        if not future.done():
            return None
        del self.building[key]
        exc = future.exception()
        if exc is not None:
            self.failed_builds[key] = (str(exc), time.time())
            return False
        return True

    # -- budget ------------------------------------------------------------------------------

    def fits(self, job: dict[str, Any]) -> bool:
        import psutil

        if not self.running:
            return True
        budget = get_budget()
        memory = sum(r.job["memory_gb"] for r in self.running.values())
        threads = sum(r.job["threads"] for r in self.running.values())
        if memory + job["memory_gb"] > budget["max_memory_gb"]:
            return False
        if threads + job["threads"] > budget["max_threads"]:
            return False
        available = psutil.virtual_memory().available / 1e9
        return available >= job["memory_gb"]

    # -- one loop ----------------------------------------------------------------------------

    def step(self) -> None:
        from dega_multiverse.runner import start_job, write_status

        for job in self.queued():
            if self.stopping:
                break
            cancelled = self.cancelled_in(job)
            if len(cancelled) == len(job["analyses"]):
                for a in job["analyses"]:
                    write_status(job["workdir"], a["analysis"], state="cancelled", ended=now_iso(), error_kind="cancelled")
                self.remove_from_queue(job["job_id"])
                continue
            ready = self.envs_ready(job)
            if ready is None:
                continue
            if ready is False:
                key = f"{job['method']}:{job['accelerator']}"
                for a in job["analyses"]:
                    write_status(
                        job["workdir"],
                        a["analysis"],
                        state="failed",
                        ended=now_iso(),
                        error=self.failed_builds[key][0],
                        error_kind="env_build",
                    )
                self.remove_from_queue(job["job_id"])
                continue
            if not self.fits(job):
                continue
            try:
                proc = start_job(job)
            except Exception as exc:  # e.g. the method folder moved
                for a in job["analyses"]:
                    write_status(job["workdir"], a["analysis"], state="failed", error=repr(exc), error_kind="method")
                self.remove_from_queue(job["job_id"])
                continue
            self.running[job["job_id"]] = Running(job=job, proc=proc, started=time.time())
            self.write_live(self.running[job["job_id"]])

        now = time.time()
        for run in list(self.running.values()):
            if now - run.last_sample >= SAMPLE_S:
                self.sample(run)
            self.handle_cancel(run)
            code = run.poll()
            if code is not None:
                self.finish(run, None if code is True else code)

        self.write_info()

    def cancelled_in(self, job: dict[str, Any]) -> set[str]:
        from dega_multiverse.runner import job_dir

        out = job_dir(job["workdir"], job["job_id"]) / "out"
        return {a["analysis"] for a in job["analyses"] if (out / a["analysis"] / "cancel").exists()}

    def handle_cancel(self, run: Running) -> None:
        from dega_multiverse.runner import job_dir

        run.cancelled = self.cancelled_in(run.job)
        if not run.cancelled:
            return
        out = job_dir(run.job["workdir"], run.job_id) / "out"
        remaining = [
            a["analysis"]
            for a in run.job["analyses"]
            if a["analysis"] not in run.cancelled and not (out / a["analysis"] / "run.json").exists()
        ]
        if remaining:
            return  # the adapter skips cancelled analyses it hasn't started
        now = time.time()
        if run.kill_sent is None:
            self.signal(run, signal.SIGTERM)
            run.kill_sent = now
        elif now - run.kill_sent > KILL_GRACE_S:
            self.signal(run, signal.SIGKILL)

    def signal(self, run: Running, sig: int) -> None:
        try:
            os.killpg(os.getpgid(run.proc.pid), sig)
        except (ProcessLookupError, PermissionError, OSError):
            pass

    def sample(self, run: Running) -> None:
        import psutil

        run.last_sample = time.time()
        try:
            root = psutil.Process(run.proc.pid)
            procs = [root, *root.children(recursive=True)]
            rss = 0
            for p in procs:
                try:
                    rss += p.memory_info().rss
                except (psutil.NoSuchProcess, psutil.AccessDenied):
                    pass
        except psutil.NoSuchProcess:
            return
        run.rss_gb = round(rss / 1e9, 3)
        run.peak_rss_gb = max(run.peak_rss_gb, run.rss_gb)
        self.write_live(run)

    def write_live(self, run: Running) -> None:
        from dega_multiverse.runner import job_dir

        atomic_write_json(
            job_dir(run.job["workdir"], run.job_id) / "live.json",
            {
                "job_id": run.job_id,
                "pid": run.proc.pid,
                "create_time": _create_time(run.proc.pid),
                "rss_gb": run.rss_gb,
                "peak_rss_gb": run.peak_rss_gb,
                "memory_gb": run.job["memory_gb"],
                "threads": run.job["threads"],
                "started": datetime.fromtimestamp(run.started).astimezone().isoformat(timespec="seconds"),
                "updated": now_iso(),
            },
        )

    def finish(self, run: Running, code: int | None) -> None:
        from dega_multiverse.runner import finalize_job

        try:
            finalize_job(run.job, code, peak_rss_gb=run.peak_rss_gb or None, cancelled=sorted(run.cancelled))
        finally:
            del self.running[run.job_id]
            self.remove_from_queue(run.job_id)

    def write_info(self) -> None:
        atomic_write_json(
            info_path(),
            {
                "pid": os.getpid(),
                "heartbeat": now_iso(),
                "running": sorted(self.running),
                "building": sorted(self.building),
                "budget": get_budget(),
                "memory_reserved_gb": round(sum(r.job["memory_gb"] for r in self.running.values()), 2),
                "threads_reserved": sum(r.job["threads"] for r in self.running.values()),
            },
        )

    def adopt(self) -> None:
        """Take over jobs a previous supervisor started that are still running,
        and finalize the ones that ended while no supervisor watched."""
        import psutil

        from dega_multiverse.runner import finalize_job, job_dir

        for job in self.queued():
            folder = job_dir(job["workdir"], job["job_id"])
            live = read_json(folder / "live.json")
            if not live:
                continue  # never started
            pid, created = live.get("pid"), live.get("create_time")
            try:
                proc = psutil.Process(int(pid))
                alive = created is None or abs(proc.create_time() - float(created)) < 1.0
            except (psutil.NoSuchProcess, TypeError, ValueError):
                alive = False
            if alive:
                self.running[job["job_id"]] = Running(
                    job=job, proc=proc, started=time.time(), peak_rss_gb=live.get("peak_rss_gb") or 0.0
                )
            else:
                finalize_job(job, None, peak_rss_gb=live.get("peak_rss_gb"))
                self.remove_from_queue(job["job_id"])

    def idle(self) -> bool:
        return not self.running and not self.building and not any(paths.queue_dir().glob("*.json"))


def _create_time(pid: int) -> float | None:
    import psutil

    try:
        return psutil.Process(pid).create_time()
    except psutil.NoSuchProcess:
        return None


def main() -> int:
    from filelock import FileLock, Timeout

    paths.home().mkdir(parents=True, exist_ok=True)
    paths.queue_dir().mkdir(parents=True, exist_ok=True)
    lock = FileLock(str(lock_path()))
    try:
        lock.acquire(timeout=0)
    except Timeout:
        print(f"{now_iso()} another supervisor is running", flush=True)
        return 0

    sup = Supervisor()

    def on_term(signum, frame):  # finish running jobs' bookkeeping, start no more
        sup.stopping = True

    signal.signal(signal.SIGTERM, on_term)
    print(f"{now_iso()} supervisor {os.getpid()} started; budget {get_budget()}", flush=True)
    try:
        sup.adopt()
        while True:
            try:
                sup.step()
            except Exception as exc:  # keep supervising; log and go on
                import traceback

                print(f"{now_iso()} supervisor error: {exc!r}", flush=True)
                traceback.print_exc()
            if sup.idle() or (sup.stopping and not sup.running):
                if sup.stopping or time.time() - sup.idle_since > IDLE_EXIT_S:
                    lock.release()
                    # a job queued while we decided to exit: take the lock back
                    if not sup.stopping and any(paths.queue_dir().glob("*.json")):
                        try:
                            lock.acquire(timeout=0)
                            sup.idle_since = time.time()
                            continue
                        except Timeout:
                            break
                    break
            else:
                sup.idle_since = time.time()
            time.sleep(LOOP_S)
    finally:
        sup.pool.shutdown(wait=False, cancel_futures=True)
        if lock.is_locked:
            lock.release()
        info_path().unlink(missing_ok=True)
        print(f"{now_iso()} supervisor {os.getpid()} exited", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
