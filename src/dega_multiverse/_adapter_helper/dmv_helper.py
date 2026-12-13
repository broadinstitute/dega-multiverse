"""Helper for dega-multiverse adapters.

The runner puts this module on ``PYTHONPATH`` when it starts an adapter's
``run.py`` in the method's own environment. It needs only the standard library,
numpy, pandas, pyarrow and anndata, and never imports dega_multiverse.

A typical adapter::

    import dmv_helper

    ctx = dmv_helper.start()          # parses the runner's arguments
    adata = ctx.load_input()

    def run_one(a):                   # a: one analysis of this job
        pcs = ctx.cached(a, "pca", lambda: compute_pca(adata, a.params))
        labels, info = ctx.search_n_labels(a, lambda res: cluster(pcs, res))
        ctx.write_labels(a, labels, info=info)

    raise SystemExit(ctx.run(run_one))

``ctx.run`` runs every analysis of the job, keeps going when one fails, and
returns the exit code. ``ctx.cached`` shares a stage's result between the job's
analyses (and, for stages declared ``persist = true``, between jobs and runs).
"""

from __future__ import annotations

import argparse
import datetime as _dt
import hashlib
import json
import math
import os
import pickle
import sys
import tempfile
import time
import traceback
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

__all__ = ["Analysis", "Bins", "Context", "bin_elements", "check_input", "count_labels", "start"]

# Threads for kNN graphs (Context.neighbors): fixed, so graphs don't depend on the machine.
KNN_THREADS = 1


# -- small file helpers ----------------------------------------------------------------------


def _now() -> str:
    return _dt.datetime.now(_dt.timezone.utc).astimezone().isoformat(timespec="seconds")


def _json_default(obj: Any) -> Any:
    if hasattr(obj, "item") and callable(obj.item):
        try:
            return obj.item()
        except (ValueError, TypeError):
            pass
    if hasattr(obj, "tolist"):
        return obj.tolist()
    return str(obj)


def _atomic_write(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(data)
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


def _write_json(path: Path, obj: Any) -> None:
    _atomic_write(path, (json.dumps(obj, indent=2, default=_json_default) + "\n").encode())


def _peak_rss_gb() -> dict[str, float]:
    """Peak resident memory of this process and of its finished children, in GB."""
    try:
        import resource
    except ImportError:  # pragma: no cover - Windows
        return {}
    scale = 1.0 if sys.platform == "darwin" else 1024.0  # macOS reports bytes, Linux KB
    own = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * scale / 1e9
    children = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss * scale / 1e9
    return {"self": round(own, 3), "children": round(children, 3)}


def count_labels(labels: Any, min_label_frac: float = 0.0) -> int:
    """The number of labels holding at least ``min_label_frac`` of the labeled elements."""
    import pandas as pd

    series = pd.Series(labels)
    sizes = series[series.notna()].astype(str).value_counts()
    if sizes.empty:
        return 0
    return int((sizes >= min_label_frac * sizes.sum()).sum())


def check_input(path: str) -> None:
    """Read an input.h5ad the way adapters do; used by ``env check``."""
    import anndata

    adata = anndata.read_h5ad(path)
    assert adata.n_obs > 0 and adata.n_vars > 0, "empty input"
    assert "spatial" in adata.obsm, "no obsm['spatial']"
    from importlib import metadata

    print(f"read {path}: {adata.n_obs} x {adata.n_vars} with anndata {metadata.version('anndata')}")


# -- square bins -----------------------------------------------------------------------------


@dataclass
class Bins:
    """Square bins of side ``size`` (in the units of the coordinates, µm) over elements.

    Methods that cannot run on every cell (dense n x n matrices) run on bins and
    give each cell its bin's label: ``bins.to_elements(bin_labels)``.
    """

    size: float
    index: Any  # (n_elements,) the bin of each element, a row of the arrays below
    names: Any  # (n_bins,) "<i>_<j>" grid names
    grid: Any  # (n_bins, 2) integer grid position
    center: Any  # (n_bins, 2) centre of each grid square
    centroid: Any  # (n_bins, 2) mean position of the bin's elements
    counts: Any  # (n_bins,) elements per bin

    @property
    def n_bins(self) -> int:
        return len(self.names)

    def aggregate(self, X: Any) -> Any:
        """Sum the rows of ``X`` (elements x features) per bin: CSR, bins x features."""
        import numpy as np
        import scipy.sparse as sp

        n = len(self.index)
        onehot = sp.csr_matrix((np.ones(n, dtype=np.float32), (self.index, np.arange(n))), shape=(self.n_bins, n))
        return sp.csr_matrix(onehot @ sp.csr_matrix(X))

    def to_elements(self, values: Any) -> Any:
        """Per-bin values -> per-element values (an array in element order)."""
        import numpy as np

        return np.asarray(values)[self.index]


def bin_elements(xy: Any, size: float) -> Bins:
    """Bin elements by position into squares of side ``size`` (empty squares are dropped)."""
    import numpy as np

    xy = np.asarray(xy, dtype=float)
    if size <= 0:
        raise ValueError(f"bin size must be positive, not {size}")
    origin = xy.min(axis=0)
    cell = np.floor((xy - origin) / size).astype(np.int64)
    grid, index = np.unique(cell, axis=0, return_inverse=True)
    index = np.asarray(index).ravel()
    counts = np.bincount(index, minlength=len(grid))
    centroid = np.column_stack(
        [np.bincount(index, weights=xy[:, d], minlength=len(grid)) / counts for d in range(xy.shape[1])]
    )
    return Bins(
        size=float(size),
        index=index,
        names=np.array([f"{i}_{j}" for i, j in grid[:, :2]]),
        grid=grid,
        center=origin + (grid + 0.5) * size,
        centroid=centroid,
        counts=counts,
    )


# -- analyses and the job context ------------------------------------------------------------


@dataclass
class Analysis:
    """One analysis of the job: its name, resolved parameters and output folder."""

    name: str
    params: dict[str, Any]
    out_dir: Path
    stages: dict[str, dict[str, Any]] = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)
    started: float = 0.0

    @property
    def seed(self) -> Any:
        return self.params.get("seed")


class Context:
    """What an adapter needs from the runner, and helpers to write what the runner expects."""

    def __init__(self, args: argparse.Namespace):
        self.input_path = Path(args.input)
        self.out_dir = Path(args.out)
        self.cache_dir = Path(args.cache)
        self.smoke = bool(args.smoke)
        self.envs = dict(e.split("=", 1) for e in (args.env or []))
        self.job: dict[str, Any] = json.loads(Path(args.analyses).read_text())
        self.threads = int(self.job.get("threads") or os.environ.get("DMV_THREADS", 1))
        self.analyses = [
            Analysis(name=a["analysis"], params=dict(a["params"]), out_dir=self.out_dir / a["analysis"])
            for a in self.job["analyses"]
        ]
        # analyses that share stage results run one after another, so each stage
        # keeps only its latest result in memory (see cached)
        self.analyses.sort(key=self._stage_order)
        for analysis in self.analyses:
            analysis.out_dir.mkdir(parents=True, exist_ok=True)
        self.obs_names = None
        self.current: Analysis | None = None
        self._memo: dict[str, tuple[Any, float]] = {}
        self._memo_stage: dict[str, str] = {}  # stage -> the key whose result is kept
        self.assets_used: dict[str, dict[str, Any]] = {}
        self._last_progress: dict[str, tuple[float, str]] = {}
        self._t0 = time.time()

    # -- input -----------------------------------------------------------------------------

    def load_input(self):
        """Read ``input.h5ad`` (counts in X, µm coordinates in obsm['spatial'])."""
        import anndata

        self.progress_all("load input")
        adata = anndata.read_h5ad(self.input_path)
        self.obs_names = adata.obs_names.astype(str)
        return adata

    def asset(self, name: str) -> Path:
        """The path of an asset declared in ``method.toml`` ``[[assets]]``.

        dega-multiverse fetches assets (or checks that they were placed by hand)
        before the job starts; the analyses record which ones they used.
        """
        declared = self.job.get("assets") or {}
        if name not in declared:
            raise KeyError(f"asset {name!r} is not declared in method.toml [[assets]]; declared: {sorted(declared)}")
        path = Path(declared[name]["path"])
        if not path.exists():
            raise FileNotFoundError(f"asset {name!r} is missing at {path}; run `dega-multiverse env build`")
        self.assets_used[name] = {k: v for k, v in declared[name].items() if k != "manual"}
        return path

    def set_torch_threads(self) -> None:
        if "torch" in sys.modules:
            sys.modules["torch"].set_num_threads(self.threads)

    def neighbors(self, adata: Any, **kwargs: Any) -> None:
        """``scanpy.pp.neighbors(adata, **kwargs)`` on ``KNN_THREADS`` (1) thread.

        Above 4,096 cells scanpy builds the graph with pynndescent, whose
        approximate neighbours depend on the number of threads: on 46,691 cells, 1
        and 10 threads gave graphs differing in 5,222 of 834,750 entries, enough to
        move low-resolution Leiden clusters by thousands of cells. One thread makes
        the graph, and the labels, the same on every machine; it costs seconds.
        """
        import scanpy as sc

        before = sc.settings.n_jobs
        sc.settings.n_jobs = KNN_THREADS
        try:
            sc.pp.neighbors(adata, **kwargs)
        finally:
            sc.settings.n_jobs = before

    # -- stages ----------------------------------------------------------------------------

    def _stage_order(self, analysis: Analysis) -> tuple[str, ...]:
        return tuple(
            json.dumps({p: analysis.params.get(p) for p in spec["params"]}, sort_keys=True, default=_json_default)
            for spec in self.job.get("stages", [])
        )

    def stage_key(self, analysis: Analysis, stage: str) -> str:
        """A key for ``stage`` of ``analysis``: the input, the adapter, and the
        parameters of this stage and every stage before it."""
        chain = []
        for spec in self.job.get("stages", []):
            chain.append([spec["name"], {p: analysis.params.get(p) for p in spec["params"]}])
            if spec["name"] == stage:
                break
        else:
            raise KeyError(f"stage {stage!r} is not declared in method.toml [[stages]]")
        payload = {
            "input": self.job["input_hash"],
            "adapter": self.job["adapter_hash"],
            "lock": self.job.get("lock_hash"),
            "chain": chain,
        }
        assets = {k: v.get("sha256") for k, v in sorted((self.job.get("assets") or {}).items())}
        if assets:  # a changed asset (e.g. a new ortholog table) invalidates the cached stages
            payload["assets"] = assets
        text = json.dumps(payload, sort_keys=True, default=_json_default)
        return hashlib.sha256(text.encode()).hexdigest()[:20]

    def _persist(self, stage: str) -> bool:
        return any(s["name"] == stage and s.get("persist") for s in self.job.get("stages", []))

    def cached(self, analysis: Analysis, stage: str, compute: Callable[[], Any], *, persist: bool | None = None) -> Any:
        """The result of ``stage`` for ``analysis``, computed once per key.

        Analyses of the job with the same key share the result in memory; stages
        declared ``persist = true`` (or ``persist=True`` here) are also saved in
        the cache folder, for later jobs and runs. Results must be picklable.

        Each stage keeps only its latest result in memory: the job's analyses are
        ordered so that those sharing a result are adjacent, so a sweep over a
        stage's parameters holds one result at a time.
        """
        key = self.stage_key(analysis, stage)
        persist = self._persist(stage) if persist is None else persist
        path = self.cache_dir / stage / key / "result.pkl"
        if key in self._memo:
            value, seconds = self._memo[key]
            source = "shared"
        elif persist and path.exists():
            with open(path, "rb") as fh:
                value = pickle.load(fh)
            meta = json.loads((path.parent / "meta.json").read_text()) if (path.parent / "meta.json").exists() else {}
            seconds = float(meta.get("seconds", 0.0))
            source = "cache"
        else:
            self.progress(analysis, stage)
            start = time.time()
            value = compute()
            seconds = time.time() - start
            source = "computed"
            if persist:
                _atomic_write(path, pickle.dumps(value, protocol=pickle.HIGHEST_PROTOCOL))
                _write_json(path.parent / "meta.json", {"stage": stage, "seconds": seconds, "date": _now()})
        previous = self._memo_stage.get(stage)
        if previous is not None and previous != key:
            self._memo.pop(previous, None)  # release the stage's earlier result
        self._memo_stage[stage] = key
        self._memo[key] = (value, seconds)
        analysis.stages[stage] = {"seconds": round(seconds, 3), "source": source, "key": key}
        return value

    # -- progress --------------------------------------------------------------------------

    def progress(
        self,
        analysis: Analysis | str | None,
        step: str,
        done: float | None = None,
        total: float | None = None,
        force: bool = False,
        **info: Any,
    ) -> None:
        """Report what ``analysis`` is doing; the progress widget shows it.

        Written at most about once a second per analysis, unless the step changes,
        the step finishes (``done == total``) or ``force`` is set.
        """
        analysis = analysis or self.current
        if analysis is None:
            return
        name = analysis if isinstance(analysis, str) else analysis.name
        now = time.time()
        last_time, last_step = self._last_progress.get(name, (0.0, ""))
        finished = done is not None and total is not None and done >= total
        if not (force or finished or step != last_step or now - last_time >= 1.0):
            return
        self._last_progress[name] = (now, step)
        fraction = None
        if done is not None and total:
            fraction = max(0.0, min(1.0, float(done) / float(total)))
        record = {
            "analysis": name,
            "step": step,
            "done": done,
            "total": total,
            "fraction": fraction,
            "updated": _now(),
            "info": info,
        }
        try:
            _write_json(self.out_dir / name / "progress.json", record)
        except OSError:
            pass

    def progress_all(self, step: str, done: float | None = None, total: float | None = None, **info: Any) -> None:
        for analysis in self.analyses:
            self.progress(analysis, step, done, total, force=True, **info)

    def capture_tqdm(self, step: str | None = None) -> None:
        """Report upstream tqdm bars as progress of the analysis being run.

        A bar without a description is reported as ``step`` (default "progress").
        """
        try:
            import tqdm.std as tqdm_std
        except ImportError:
            return
        original = tqdm_std.tqdm.update
        context = self

        def update(bar, n=1):
            result = original(bar, n)
            try:
                context.progress(None, str(bar.desc or step or "progress").rstrip(": "), bar.n, bar.total)
            except Exception:  # never break the method for a progress report
                pass
            return result

        tqdm_std.tqdm.update = update

    # -- label counts ----------------------------------------------------------------------

    def search_n_labels(self, analysis: Analysis, cluster: Callable[[Any], Any]) -> tuple[Any, dict[str, Any]]:
        """Run ``cluster(value)`` until the number of labels meets the target.

        ``value`` is the method's search parameter (e.g. a resolution) for
        ``mode = "search"``, the target itself for ``mode = "exact"``, and the
        parameter's own value when there is no target. Labels holding less than
        ``min_label_frac`` of the elements don't count.

        Returns:
            The labels and a dict for ``write_labels(info=...)``: the target, the
            count achieved, the mode, the search trace and the value used.
        """
        spec = self.job.get("n_labels", {}) or {}
        params = analysis.params
        target = params.get("n_labels")
        tol = int(params.get("n_labels_tol") or 0)
        frac = float(params.get("min_label_frac") or 0.0)
        mode = spec.get("mode", "native")
        search_param = spec.get("search_param")
        exact_param = spec.get("param")

        def info(n: int, value: Any, trace: list, count_mode: str, reached: bool | None) -> dict[str, Any]:
            return {
                "n_labels_target": target,
                "n_labels_achieved": n,
                "count_mode": count_mode,
                "search_param": search_param if count_mode == "search" else (exact_param or search_param),
                "search_value": value,
                "search_trace": trace,
                "target_reached": reached,
            }

        if target is None or mode == "native":
            own = search_param or exact_param  # without a target, the parameter's own value
            value = params.get(own) if own else None
            labels = cluster(value)
            return labels, info(count_labels(labels, frac), value, [], "native" if target is None else mode, None)

        if mode == "exact":
            labels = cluster(int(target))
            n = count_labels(labels, frac)
            return labels, info(n, int(target), [], "exact", abs(n - int(target)) <= tol)

        low, high = (float(b) for b in spec["bounds"])
        increasing = bool(spec.get("increasing", True))
        max_iter = int(spec.get("max_iter", 20))
        value = params.get(search_param)
        value = min(max(float(value), low), high) if value is not None else math.sqrt(low * high)
        trace: list[dict[str, Any]] = []
        best: tuple[int, float, Any, int] | None = None  # (distance, value, labels, n)
        for step in range(max_iter):
            labels = cluster(value)
            n = count_labels(labels, frac)
            trace.append({"value": value, "n_labels": n})
            self.progress(analysis, f"search {search_param}", step + 1, max_iter, value=value, n_labels=n, target=target)
            distance = abs(n - int(target))
            if best is None or (distance, value) < (best[0], best[1]):
                best = (distance, value, labels, n)
            if distance <= tol:
                break
            too_many = n > int(target)
            if too_many == increasing:
                high = value
            else:
                low = value
            new = math.sqrt(low * high) if low > 0 else (low + high) / 2
            if abs(new - value) <= 1e-6 * max(abs(value), 1e-12) or high / max(low, 1e-300) < 1.0001:
                break
            value = new
        assert best is not None
        if best[0] > tol:
            # the bisection never evaluates the bounds themselves: try the one toward the target
            edge = float(spec["bounds"][1 if (best[3] < int(target)) == increasing else 0])
            if all(abs(t["value"] - edge) > 1e-12 for t in trace):
                labels = cluster(edge)
                n = count_labels(labels, frac)
                trace.append({"value": edge, "n_labels": n})
                if (abs(n - int(target)), edge) < (best[0], best[1]):
                    best = (abs(n - int(target)), edge, labels, n)
        distance, value, labels, n = best
        if distance > tol:
            analysis.notes.append(
                f"n_labels target {target} not reached: closest {n} labels at {search_param}={value:g}"
            )
        return labels, info(n, value, trace, "search", distance <= tol)

    # -- outputs ---------------------------------------------------------------------------

    def versions(self) -> dict[str, str | None]:
        from importlib import metadata

        found: dict[str, str | None] = {}
        for package in self.job.get("key_packages", []):
            try:
                found[package] = metadata.version(package)
            except metadata.PackageNotFoundError:
                found[package] = None
        return found

    def write_labels(
        self,
        analysis: Analysis,
        labels: Any,
        *,
        info: dict[str, Any] | None = None,
        label_order: str | None = None,
        categories: list[str] | None = None,
        extras: dict[str, dict[str, Any]] | None = None,
        notes: list[str] | None = None,
        unlabeled_reason: str | None = None,
        **fields: Any,
    ) -> None:
        """Write ``labels.parquet`` and then ``run.json`` (last, so it marks completion).

        ``labels`` is a Series indexed by element names, or an array in input order.
        Missing elements get null. ``extras`` maps names to ``{"file", "kind"}`` for
        files the adapter wrote in ``analysis.out_dir`` (kinds: ``obs``, ``obsm``, ``table``).
        """
        import numpy as np
        import pandas as pd

        if self.obs_names is None:
            raise RuntimeError("call ctx.load_input() before ctx.write_labels()")
        names = pd.Index(self.obs_names)
        if isinstance(labels, pd.Series) and not isinstance(labels.index, pd.RangeIndex):
            series = labels.copy()
            series.index = series.index.astype(str)
            series = series.reindex(names)
        else:
            values = np.asarray(labels, dtype=object)
            if len(values) != len(names):
                raise ValueError(f"{len(values)} labels for {len(names)} input elements")
            series = pd.Series(values, index=names)
        strings = [None if (v is None or (isinstance(v, float) and math.isnan(v))) else str(v) for v in series]
        table = pd.DataFrame({"element": names.to_numpy(dtype=str), "label": pd.array(strings, dtype=object)})
        tmp = analysis.out_dir / ".labels.parquet.tmp"
        table.to_parquet(tmp, index=False)
        os.replace(tmp, analysis.out_dir / "labels.parquet")

        labeled = table["label"].notna()
        sizes = table.loc[labeled, "label"].value_counts()
        frac = float(analysis.params.get("min_label_frac") or 0.0)
        wall = time.time() - analysis.started if analysis.started else None
        shared = sum(s["seconds"] for s in analysis.stages.values() if s["source"] != "computed")
        run: dict[str, Any] = {
            "analysis": analysis.name,
            "method": self.job.get("method"),
            "params": analysis.params,
            "seed": analysis.params.get("seed"),
            "n_labels_target": analysis.params.get("n_labels"),
            "n_labels_achieved": count_labels(table["label"], frac),
            "count_mode": "native",
            "label_sizes": {str(k): int(v) for k, v in sizes.items()},
            "n_elements_input": int(len(table)),
            "n_elements_labeled": int(labeled.sum()),
            "unlabeled_reason": unlabeled_reason,
            "element_type": self.job.get("element_type", "cell"),
            "label_order": label_order or self.job.get("label_order", "arbitrary"),
            "label_categories": categories,
            # runtime_s: what this analysis would cost alone, counting shared stages once each
            "runtime_s": round((wall or 0.0) + shared, 3),
            "wall_s": round(wall, 3) if wall is not None else None,
            "stages": analysis.stages,
            "peak_rss_gb": _peak_rss_gb(),
            "threads": self.threads,
            "python": sys.version.split()[0],
            "versions": self.versions(),
            "torch_cuda": getattr(getattr(sys.modules.get("torch"), "version", None), "cuda", None),
            "smoke": self.smoke,
            "date": _now(),
            "notes": [*analysis.notes, *(notes or [])],
            "extras": extras or {},
            "assets": self.assets_used,
        }
        run.update(info or {})
        run.update(fields)
        _write_json(analysis.out_dir / "run.json", run)
        self.progress(analysis, "done", 1, 1, force=True)

    # -- running ---------------------------------------------------------------------------

    def run(self, fn: Callable[[Analysis], None]) -> int:
        """Run ``fn`` for each analysis; one failing doesn't stop the others.

        Returns 0 when every analysis wrote its outputs, 1 otherwise.
        """
        failed = []
        for analysis in self.analyses:
            if (analysis.out_dir / "cancel").exists():
                print(f"[dmv] {_now()} cancelled {analysis.name}", flush=True)
                continue
            self.current = analysis
            analysis.started = time.time()
            print(f"[dmv] {_now()} start {analysis.name} {json.dumps(analysis.params, default=_json_default)}", flush=True)
            try:
                fn(analysis)
                if not (analysis.out_dir / "run.json").exists():
                    raise RuntimeError("the adapter finished without calling ctx.write_labels()")
                print(f"[dmv] {_now()} done {analysis.name} in {time.time() - analysis.started:.1f}s", flush=True)
            except Exception as exc:  # report and continue with the next analysis
                failed.append(analysis.name)
                print(f"[dmv] {_now()} FAILED {analysis.name}: {exc!r}", flush=True)
                traceback.print_exc()
                _write_json(
                    analysis.out_dir / "error.json",
                    {"analysis": analysis.name, "error": repr(exc), "traceback": traceback.format_exc()},
                )
                self.progress(analysis, "failed", force=True)
        self.current = None
        return 1 if failed else 0


def start(argv: list[str] | None = None) -> Context:
    """Parse the runner's arguments and return the job context."""
    parser = argparse.ArgumentParser(description="a dega-multiverse adapter")
    parser.add_argument("--input", required=True)
    parser.add_argument("--analyses", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--cache", required=True)
    parser.add_argument("--env", action="append", help="NAME=PYTHON of another environment")
    parser.add_argument("--smoke", action="store_true")
    return Context(parser.parse_args(argv))
