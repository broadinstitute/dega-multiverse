"""Method environments: lock, build, check, list and prune them with uv.

Each environment of a method (``[envs.<name>]`` in ``method.toml``) is built
from its lock, ``requirements.<env>.<accelerator>.lock``, compiled by
``dega-multiverse env lock`` with ``uv pip compile --universal`` from the
method's ``requirements.<env>.in``, the shared ``methods/base.in`` and the
shared ``methods/constraints.txt``. An environment lives in
``$DEGA_MULTIVERSE_HOME/envs/<method>-<env>-<hash>``, where the hash covers the
Python version, the lock and the platform, so a changed lock builds a new
environment and the old one stays until ``prune``.

Builds happen in place under a file lock, and ``.ready`` is written last: venvs
are not relocatable, so they are never renamed. A folder without ``.ready`` is a
failed or interrupted build and is rebuilt.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any

from dega_multiverse import paths
from dega_multiverse.registry import (
    BASE_CONSTRAINTS,
    BASE_REQUIREMENTS,
    EnvSpec,
    Method,
    get_method,
    methods,
)
from dega_multiverse.utils import (
    atomic_write_json,
    now_iso,
    platform_tag,
    read_json,
    sha256_file,
    sha256_json,
    sha256_text,
    tail,
)

if TYPE_CHECKING:
    import pandas as pd

HELPER_DIR = Path(__file__).parent / "_adapter_helper"
DEFAULT_ACCELERATOR = "cpu"
READY = ".ready"
LAST_USED = ".last_used"


class EnvBuildError(RuntimeError):
    """An environment failed to build or to pass its check; ``log`` is the build log."""

    def __init__(self, message: str, log: Path | None = None):
        super().__init__(message if log is None else f"{message}\n(build log: {log})\n{tail(log, 15)}")
        self.log = log


# -- uv and the accelerator ------------------------------------------------------------------


def uv_bin() -> str:
    """The uv executable: the one shipped by the ``uv`` package, else uv on PATH."""
    try:
        from uv import find_uv_bin

        return str(find_uv_bin())
    except (ImportError, FileNotFoundError):
        found = shutil.which("uv")
        if not found:
            raise RuntimeError("uv not found: pip install uv") from None
        return found


def uv_version() -> str:
    out = subprocess.run([uv_bin(), "--version"], capture_output=True, text=True, check=False)
    return out.stdout.strip().removeprefix("uv ").split(" ")[0]


def detect_accelerator() -> str:
    """``$DEGA_MULTIVERSE_ACCELERATOR``, else ``cuda`` when ``nvidia-smi`` works, else ``cpu``."""
    value = os.environ.get("DEGA_MULTIVERSE_ACCELERATOR")
    if value:
        return value
    if shutil.which("nvidia-smi"):
        try:
            subprocess.run(["nvidia-smi", "-L"], capture_output=True, check=True, timeout=10)
            return "cuda"
        except (subprocess.SubprocessError, OSError):
            pass
    return DEFAULT_ACCELERATOR


def lock_file(env: EnvSpec, accelerator: str) -> Path | None:
    """The lock for ``accelerator``, falling back to the cpu lock."""
    for accel in dict.fromkeys([accelerator, DEFAULT_ACCELERATOR]):
        path = env.lock_path(accel)
        if path is not None and path.exists():
            return path
    return None


def _lock_accel(lock: Path) -> str:
    """``requirements.<env>.<accelerator>.lock`` -> accelerator."""
    return lock.name.rsplit(".", 2)[-2]


def lock_accelerator(method: Method, accelerator: str) -> str:
    """The accelerator whose locks a method uses here (``cpu`` when it has no others)."""
    for env in method.envs.values():
        path = env.lock_path(accelerator)
        if not env.system and (path is None or not path.exists()):
            return DEFAULT_ACCELERATOR
    return accelerator


# -- environment identity --------------------------------------------------------------------


def env_key(method: Method, env_name: str = "main", accelerator: str | None = None) -> str:
    """``<method>-<env>-<hash>``: the hash covers the Python version, lock, indexes and platform."""
    env = method.envs[env_name]
    accelerator = accelerator or detect_accelerator()
    lock = lock_file(env, accelerator)
    payload = {
        "python": env.python,
        "lock": lock.read_text() if lock else None,
        "indexes": env.indexes,
        "platform": platform_tag(),
    }
    return f"{method.name}-{env_name}-{sha256_json(payload)[:12]}"


def env_dir(key: str) -> Path:
    return paths.envs_dir() / key


def python_of(folder: Path) -> Path:
    return folder / ("Scripts/python.exe" if sys.platform == "win32" else "bin/python")


def is_ready(method: Method, env_name: str = "main", accelerator: str | None = None) -> bool:
    env = method.envs[env_name]
    if env.system:
        return True
    return (env_dir(env_key(method, env_name, accelerator)) / READY).exists()


def env_python(method: Method, env_name: str = "main", accelerator: str | None = None) -> str:
    """The Python of a built environment (raises if it isn't built)."""
    env = method.envs[env_name]
    if env.system:
        return sys.executable
    folder = env_dir(env_key(method, env_name, accelerator))
    if not (folder / READY).exists():
        raise EnvBuildError(f"environment {folder.name} is not built; run `dega-multiverse env build {method.name}`")
    return str(python_of(folder))


# -- building --------------------------------------------------------------------------------


def _index_args(env: EnvSpec, accelerator: str) -> list[str]:
    """The extra package index for ``accelerator`` (``[envs.<name>] indexes = {cpu = "..."}``).

    The PyTorch CPU index gives ``torch==X+cpu`` on Linux (no CUDA libraries) and
    the plain build elsewhere; ``unsafe-best-match`` lets uv compare it with PyPI.
    """
    url = env.indexes.get(accelerator)
    return ["--extra-index-url", url, "--index-strategy", "unsafe-best-match"] if url else []


def _run_logged(cmd: list[str], log: Path, *, cwd: Path | None = None, env: dict[str, str] | None = None) -> None:
    with open(log, "a") as fh:
        fh.write(f"\n$ {' '.join(map(str, cmd))}\n")
        fh.flush()
        result = subprocess.run(cmd, stdout=fh, stderr=subprocess.STDOUT, cwd=cwd, env=env, check=False)
    if result.returncode != 0:
        raise EnvBuildError(f"command failed with exit code {result.returncode}: {cmd[0]} {' '.join(cmd[1:3])} ...", log)


def ensure_env(
    method: Method | str,
    env_name: str = "main",
    accelerator: str | None = None,
    *,
    rebuild: bool = False,
    timeout_s: float = 3 * 3600,
) -> str:
    """Build the environment if needed and return its Python.

    Safe to call from several processes or threads at once: one builds while the
    others wait on the file lock.

    Raises:
        EnvBuildError: if the lock is missing, uv fails, or the check fails.
    """
    from filelock import FileLock

    method = get_method(method) if isinstance(method, str) else method
    env = method.envs[env_name]
    if env.system:
        return sys.executable
    accelerator = accelerator or detect_accelerator()
    if not method.supports_platform(platform_tag()):
        raise EnvBuildError(f"{method.name} supports {method.platforms}, not {platform_tag()}")
    lock = lock_file(env, accelerator)
    if lock is None:
        raise EnvBuildError(
            f"{method.name} has no lock for env {env_name!r} ({env.lock_path(accelerator)}); "
            f"run `dega-multiverse env lock {method.name}`"
        )

    key = env_key(method, env_name, accelerator)
    folder = env_dir(key)
    python = python_of(folder)
    if (folder / READY).exists() and not rebuild:
        _touch(folder)
        return str(python)

    paths.envs_dir().mkdir(parents=True, exist_ok=True)
    log = paths.envs_dir() / f"{key}.build.log"
    with FileLock(str(paths.envs_dir() / f"{key}.lock"), timeout=timeout_s):
        if (folder / READY).exists() and not rebuild:
            _touch(folder)
            return str(python)
        if folder.exists():
            shutil.rmtree(folder)
        log.write_text(f"# building {key} for {method.name} [{env_name}] at {now_iso()}\n# lock: {lock}\n")
        start = time.time()
        uv = uv_bin()
        _run_logged([uv, "venv", "--python", env.python, "--managed-python", "--no-project", str(folder)], log)
        _run_logged(
            [uv, "pip", "sync", "--python", str(python), *_index_args(env, _lock_accel(lock)), str(lock)],
            log,
        )
        _check_env(method, env, str(python), log)
        atomic_write_json(
            folder / READY,
            {
                "key": key,
                "method": method.name,
                "env": env_name,
                "python": env.python,
                "python_executable": str(python),
                "accelerator": accelerator,
                "lock": str(lock),
                "lock_hash": sha256_text(lock.read_text())[:16],
                "platform": platform_tag(),
                "uv": uv_version(),
                "built": now_iso(),
                "build_s": round(time.time() - start, 1),
            },
        )
        _touch(folder)
    return str(python)


def _check_env(method: Method, env: EnvSpec, python: str, log: Path) -> None:
    """Run the method's check command, then read a real input.h5ad as adapters do."""
    run_env = {**os.environ, "PYTHONPATH": str(HELPER_DIR)}
    if env.check:
        _run_logged([python, "-c", env.check], log, cwd=method.path, env=run_env)
    if env.name == "main":
        sample = check_input_file()
        code = f"import dmv_helper; dmv_helper.check_input({str(sample)!r})"
        _run_logged([python, "-c", code], log, env=run_env)


def check_input_file() -> Path:
    """A small input.h5ad written by this anndata, to check that environments read it."""
    from importlib import metadata

    from dega_multiverse import __version__

    path = paths.assets_dir() / f"check-input-{__version__}-anndata{metadata.version('anndata')}.h5ad"
    if not path.exists():
        from dega_multiverse.input import build_input
        from dega_multiverse.synthetic import make_dataset

        adata = build_input(make_dataset(n_cells=200, n_genes=50, seed=0), obs_columns=["cell_type"])
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp.h5ad")
        adata.write_h5ad(tmp)
        os.replace(tmp, path)
    return path


def _touch(folder: Path) -> None:
    try:
        (folder / LAST_USED).write_text(now_iso())
    except OSError:
        pass


def ensure_method_envs(method: Method | str, accelerator: str | None = None) -> dict[str, str]:
    """Build every environment of a method and fetch its assets; returns ``{env name: python}``."""
    method = get_method(method) if isinstance(method, str) else method
    pythons = {name: ensure_env(method, name, accelerator) for name in method.envs}
    ensure_assets(method)
    return pythons


# -- assets ----------------------------------------------------------------------------------
#
# [[assets]] in method.toml: files a method needs that are not packages (model
# checkpoints, ortholog tables, source checkouts). Each lives in
# $DEGA_MULTIVERSE_HOME/assets/<method>/<name>/, is fetched once, and is shared
# by every environment and run. Keys:
#   name    required
#   url     download from here; without it the asset is placed by hand (manual)
#   sha256  check the download (recommended for anything that can change)
#   unpack  true for .tar.gz / .zip archives; a single top folder is stripped
#   file    the path inside the asset folder that adapters get (default: the folder)
#   files   paths that must exist inside the asset folder before it counts as ready
#   manual  instructions shown when the asset is missing and has no url


def asset_dir(method: Method, asset: dict[str, Any]) -> Path:
    return paths.assets_dir() / method.name / asset["name"]


def asset_path(method: Method, asset: dict[str, Any]) -> Path:
    folder = asset_dir(method, asset)
    return folder / asset["file"] if asset.get("file") else folder


def asset_info(method: Method) -> dict[str, dict[str, Any]]:
    """``{name: {path, url, sha256, manual}}`` for the job description."""
    info = {}
    for asset in method.assets:
        ready = read_json(asset_dir(method, asset) / READY) or {}
        info[asset["name"]] = {
            "path": str(asset_path(method, asset)),
            "url": asset.get("url"),
            "sha256": asset.get("sha256") or ready.get("sha256"),
            "manual": asset.get("manual"),
        }
    return info


def assets_ready(method: Method) -> bool:
    return all((asset_dir(method, a) / READY).exists() for a in method.assets)


def _missing_files(method: Method, asset: dict[str, Any]) -> list[str]:
    folder = asset_dir(method, asset)
    wanted = list(asset.get("files", [])) or ([asset["file"]] if asset.get("file") else [])
    if not wanted:
        return [] if folder.is_dir() and any(p.name != READY for p in folder.iterdir()) else ["(any file)"]
    return [f for f in wanted if not (folder / f).exists()]


def _download(url: str, target: Path) -> str:
    """Download ``url`` to ``target``; returns its sha256."""
    import hashlib
    import urllib.request

    digest = hashlib.sha256()
    request = urllib.request.Request(url, headers={"User-Agent": "dega-multiverse"})
    with urllib.request.urlopen(request, timeout=60) as response, open(target, "wb") as fh:
        while chunk := response.read(1 << 20):
            digest.update(chunk)
            fh.write(chunk)
    return digest.hexdigest()


def ensure_assets(method: Method | str) -> dict[str, str]:
    """Fetch the method's assets, or check that manual ones were placed; ``{name: path}``.

    Raises:
        EnvBuildError: when a download fails or its sha256 differs, or a manual
            asset is missing (with the method's instructions and the path to use).
    """
    from filelock import FileLock

    method = get_method(method) if isinstance(method, str) else method
    found = {}
    for asset in method.assets:
        name = asset["name"]
        folder = asset_dir(method, asset)
        found[name] = str(asset_path(method, asset))
        if (folder / READY).exists():
            continue
        folder.parent.mkdir(parents=True, exist_ok=True)
        with FileLock(str(folder.parent / f".{name}.lock"), timeout=3 * 3600):
            if (folder / READY).exists():
                continue
            record: dict[str, Any] = {"name": name, "method": method.name, "date": now_iso()}
            url = asset.get("url")
            if url and _missing_files(method, asset):
                tmp = folder.parent / f".{name}.download"
                try:
                    sha = _download(url, tmp)
                except OSError as exc:
                    tmp.unlink(missing_ok=True)
                    how = f" {asset['manual']} Place it at {folder}." if asset.get("manual") else ""
                    raise EnvBuildError(
                        f"{method.name}: downloading asset {name!r} from {url} failed: {exc}.{how}"
                    ) from exc
                if asset.get("sha256") and sha != asset["sha256"]:
                    tmp.unlink(missing_ok=True)
                    raise EnvBuildError(f"{method.name}: asset {name!r} has sha256 {sha}, expected {asset['sha256']}")
                staging = folder.parent / f".{name}.staging"
                shutil.rmtree(staging, ignore_errors=True)
                staging.mkdir()
                if asset.get("unpack"):
                    archive = staging.parent / f".{name}{_archive_suffix(url)}"
                    os.replace(tmp, archive)
                    _unpack(archive, staging)
                    archive.unlink()
                    entries = list(staging.iterdir())
                    if len(entries) == 1 and entries[0].is_dir():  # strip the archive's top folder
                        inner = entries[0]
                        for child in inner.iterdir():
                            child.rename(staging / child.name)
                        inner.rmdir()
                else:
                    target = staging / (asset.get("file") or url.rstrip("/").rsplit("/", 1)[-1])
                    target.parent.mkdir(parents=True, exist_ok=True)
                    os.replace(tmp, target)
                shutil.rmtree(folder, ignore_errors=True)
                os.replace(staging, folder)
                record.update(url=url, sha256=sha)
            missing = _missing_files(method, asset)
            if missing:
                how = asset.get("manual") or "Place it by hand."
                raise EnvBuildError(
                    f"{method.name} needs the asset {name!r} at {folder} (missing: {', '.join(missing)}). {how}"
                )
            target = asset_path(method, asset)
            if "sha256" not in record and target.is_file():  # placed by hand: check it too
                record["sha256"] = sha256_file(target)
                if asset.get("sha256") and record["sha256"] != asset["sha256"]:
                    raise EnvBuildError(
                        f"{method.name}: asset {name!r} at {target} has sha256 {record['sha256']}, "
                        f"expected {asset['sha256']}"
                    )
            atomic_write_json(folder / READY, record)
    return found


def _unpack(archive: Path, target: Path) -> None:
    """Unpack a downloaded archive; tar members that would escape ``target`` are refused."""
    if archive.name.endswith(".zip"):
        shutil.unpack_archive(str(archive), str(target))  # zipfile already strips unsafe paths
        return
    try:
        shutil.unpack_archive(str(archive), str(target), filter="data")
    except TypeError:  # pragma: no cover - Python without PEP 706
        shutil.unpack_archive(str(archive), str(target))


def _archive_suffix(url: str) -> str:
    for suffix in (".tar.gz", ".tgz", ".tar.bz2", ".tar.xz", ".tar", ".zip"):
        if url.split("?", 1)[0].endswith(suffix):
            return suffix
    return ".tar.gz"


# -- locking ---------------------------------------------------------------------------------


def lock(
    method: Method | str,
    env_name: str | None = None,
    accelerator: str = DEFAULT_ACCELERATOR,
    *,
    upgrade: bool = False,
) -> list[Path]:
    """Compile the lock(s) of a method with ``uv pip compile --universal``.

    The lock covers every platform (with markers) for the env's Python version.
    Paths in the lock's comments are relative to the method folder, so locks
    don't change from one machine to another.
    """
    method = get_method(method) if isinstance(method, str) else method
    written = []
    for name, env in method.envs.items():
        if env_name and name != env_name or env.system:
            continue
        requirements = env.requirements
        if requirements is None or not requirements.exists():
            raise FileNotFoundError(f"{method.name}: no {requirements}")
        out = env.lock_path(accelerator)
        assert out is not None
        cwd = method.path
        cmd = [
            uv_bin(),
            "pip",
            "compile",
            requirements.name,
            "--universal",
            "--python-version",
            env.python,
            # Environments are built with exactly env.python, so don't fork entries
            # for later Pythons: the env's versions stay the same, and diffs stay small.
            "--fork-strategy",
            "fewest",
            # A sha256 for every wheel and sdist: uv pip sync then checks what it installs.
            "--generate-hashes",
            "--output-file",
            out.name,
            "--custom-compile-command",
            f"dega-multiverse env lock {method.name}" + (f" --env {name}" if len(method.envs) > 1 else ""),
            "--quiet",
        ]
        if env.base and BASE_REQUIREMENTS.exists():
            cmd.insert(4, os.path.relpath(BASE_REQUIREMENTS, cwd))
        if BASE_CONSTRAINTS.exists():
            cmd += ["--constraints", os.path.relpath(BASE_CONSTRAINTS, cwd)]
        cmd += _index_args(env, accelerator)
        if upgrade:
            cmd.append("--upgrade")
        result = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, check=False)
        if result.returncode != 0:
            raise RuntimeError(f"uv pip compile failed for {method.name} [{name}]:\n{result.stderr}")
        written.append(out)
    return written


# -- listing, pruning, checking --------------------------------------------------------------


def _dir_size_gb(folder: Path) -> float:
    total = 0
    for root, _dirs, files in os.walk(folder):
        for f in files:
            try:
                total += os.lstat(os.path.join(root, f)).st_size
            except OSError:
                pass
    return round(total / 1e9, 2)


def current_keys(accelerator: str | None = None) -> set[str]:
    """The environment keys the methods found now would use (for every accelerator lock)."""
    keys = set()
    for method in methods().values():
        for name, env in method.envs.items():
            if env.system or method.path is None:
                continue
            accels = {accelerator or detect_accelerator(), DEFAULT_ACCELERATOR}
            accels |= {p.name.split(".")[2] for p in method.path.glob(f"requirements.{name}.*.lock")}
            keys |= {env_key(method, name, a) for a in accels}
    return keys


def list_envs(sizes: bool = True) -> pd.DataFrame:
    """The environments in ``$DEGA_MULTIVERSE_HOME/envs``: ready, current, size, last used."""
    import pandas as pd

    root = paths.envs_dir()
    current = current_keys()
    rows: list[dict[str, Any]] = []
    for folder in sorted(root.iterdir()) if root.exists() else []:
        if not folder.is_dir():
            continue
        ready = read_json(folder / READY)
        rows.append(
            {
                "env": folder.name,
                "method": (ready or {}).get("method"),
                "ready": ready is not None,
                "current": folder.name in current,
                "python": (ready or {}).get("python"),
                "size_gb": _dir_size_gb(folder) if sizes else None,
                "built": (ready or {}).get("built"),
                "last_used": (folder / LAST_USED).read_text() if (folder / LAST_USED).exists() else None,
            }
        )
    return pd.DataFrame(rows, columns=["env", "method", "ready", "current", "python", "size_gb", "built", "last_used"])


def prune(*, dry_run: bool = False, keep_current: bool = True) -> list[str]:
    """Delete environments no method uses now, and failed builds."""
    root = paths.envs_dir()
    if not root.exists():
        return []
    current = current_keys() if keep_current else set()
    removed = []
    for folder in sorted(root.iterdir()):
        if not folder.is_dir() or (folder.name in current and (folder / READY).exists()):
            continue
        removed.append(folder.name)
        if not dry_run:
            shutil.rmtree(folder, ignore_errors=True)
            (root / f"{folder.name}.build.log").unlink(missing_ok=True)
            (root / f"{folder.name}.lock").unlink(missing_ok=True)
    return removed


def check(method: Method | str, *, smoke: bool = False, accelerator: str | None = None) -> dict[str, Any]:
    """Build the method's environments, run their checks and, with ``smoke``,
    a smoke analysis on a small synthetic dataset.

    Returns:
        What was checked: the environments and, with ``smoke``, the smoke run's ``run.json``.
    """
    method = get_method(method) if isinstance(method, str) else method
    result: dict[str, Any] = {"method": method.name, "envs": {}}
    for name in method.envs:
        python = ensure_env(method, name, accelerator)
        log = paths.envs_dir() / f"{method.name}.check.log"
        log.write_text(f"# check {method.name} [{name}] at {now_iso()}\n")
        _check_env(method, method.envs[name], python, log)
        result["envs"][name] = python
    if smoke:
        from dega_multiverse.runner import smoke_check

        result["smoke"] = smoke_check(method)
    return result
