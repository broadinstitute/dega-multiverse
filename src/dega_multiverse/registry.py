"""Methods (adapters): read ``method.toml``, find adapters, hash them, resolve parameters.

A method is a folder with a ``method.toml``, a ``run.py`` and one requirements
file and lock per environment. Methods are found, in order (a later one with the
same name replaces an earlier one, with a warning):

1. the built-in ``dega_multiverse/methods/``;
2. packages registering the entry point group ``dega_multiverse.methods``
   (the entry point names a module whose folder holds method folders, or a
   callable returning that folder);
3. the folders in ``$DEGA_MULTIVERSE_METHODS_PATH`` (``os.pathsep``-separated).
"""

from __future__ import annotations

import os
import sys
import warnings
from dataclasses import dataclass, field
from importlib import metadata
from pathlib import Path
from typing import Any

from dega_multiverse.utils import sha256_files, validate_name

if sys.version_info >= (3, 11):
    import tomllib
else:  # pragma: no cover
    import tomli as tomllib

BUILTIN_DIR = Path(__file__).parent / "methods"
BASE_REQUIREMENTS = BUILTIN_DIR / "base.in"
BASE_CONSTRAINTS = BUILTIN_DIR / "constraints.txt"
KINDS = ("uv", "labels")
N_LABELS_MODES = ("exact", "search", "native")

# Parameters every analysis takes (section 8.5 of the spec).
COMMON_PARAMS: dict[str, Any] = {
    "n_labels": None,  # target number of labels; None lets the method choose
    "n_labels_tol": 0,
    "min_label_frac": 0.005,  # labels with a smaller share of elements don't count
}

# Files of an adapter folder that don't change its results.
_UNHASHED_SUFFIXES = (".lock", ".md", ".pyc")
_UNHASHED_NAMES = {".DS_Store", "__pycache__"}


@dataclass
class EnvSpec:
    """One environment of a method (``[envs.<name>]``)."""

    name: str
    python: str
    indexes: dict[str, str] = field(default_factory=dict)
    check: str = ""
    base: bool = True  # include methods/base.in (pandas, pyarrow, anndata)
    method_path: Path | None = None

    @property
    def system(self) -> bool:
        """``python = "system"``: run in dega-multiverse's own interpreter (development only)."""
        return self.python == "system"

    @property
    def requirements(self) -> Path | None:
        return None if self.method_path is None else self.method_path / f"requirements.{self.name}.in"

    def lock_path(self, accelerator: str) -> Path | None:
        if self.method_path is None:
            return None
        return self.method_path / f"requirements.{self.name}.{accelerator}.lock"


@dataclass
class StageSpec:
    name: str
    params: list[str]
    persist: bool = False


@dataclass
class NLabelsSpec:
    mode: str = "native"
    param: str | None = None  # the parameter an exact target maps to
    search_param: str | None = None
    bounds: tuple[float, float] | None = None
    increasing: bool = True
    max_iter: int = 20

    def to_dict(self) -> dict[str, Any]:
        return {
            "mode": self.mode,
            "param": self.param,
            "search_param": self.search_param,
            "bounds": list(self.bounds) if self.bounds else None,
            "increasing": self.increasing,
            "max_iter": self.max_iter,
        }


@dataclass
class Method:
    name: str
    path: Path
    kind: str
    display_name: str
    description: str = ""
    upstream: str = ""
    upstream_version: str = ""
    citation: str = ""
    spatial: bool = False
    element_type: str = "cell"
    label_order: str = "arbitrary"
    scale_param: str | None = None  # the parameter whose value is the scale in µm
    obs_params: list[str] = field(default_factory=list)  # parameters naming input obs columns
    key_packages: list[str] = field(default_factory=list)
    platforms: list[str] | None = None
    envs: dict[str, EnvSpec] = field(default_factory=dict)
    resources: dict[str, Any] = field(default_factory=dict)
    params: dict[str, Any] = field(default_factory=dict)
    params_short: dict[str, str] = field(default_factory=dict)
    stages: list[StageSpec] = field(default_factory=list)
    n_labels: NLabelsSpec = field(default_factory=NLabelsSpec)
    smoke: dict[str, Any] = field(default_factory=dict)
    extras: dict[str, dict[str, Any]] = field(default_factory=dict)
    assets: list[dict[str, Any]] = field(default_factory=list)
    raw: dict[str, Any] = field(default_factory=dict)

    @property
    def run_py(self) -> Path:
        return self.path / "run.py"

    @property
    def memory_gb(self) -> float:
        return float(self.resources.get("memory_gb", 2.0))

    @property
    def threads(self) -> int:
        return int(self.resources.get("threads", 1))

    def adapter_hash(self) -> str:
        """A hash of the adapter's files that change results (not READMEs or locks)."""
        files = [
            p
            for p in self.path.rglob("*")
            if p.is_file()
            and not p.name.endswith(_UNHASHED_SUFFIXES)
            and not (set(p.relative_to(self.path).parts) & _UNHASHED_NAMES)
        ]
        return sha256_files(self.path, files)[:16]

    def lock_hash(self, accelerator: str) -> str:
        """A hash of the method's locks for ``accelerator`` ("none" without environments)."""
        locks = []
        for env in self.envs.values():
            if env.system:
                locks.append(f"{env.name}:system")
                continue
            lock = env.lock_path(accelerator)
            locks.append(f"{env.name}:" + (lock.read_text() if lock and lock.exists() else "missing"))
        from dega_multiverse.utils import sha256_text

        return sha256_text("\n".join(locks))[:16] if locks else "none"

    def supports_platform(self, tag: str) -> bool:
        return not self.platforms or tag in self.platforms

    def defaults(self) -> dict[str, Any]:
        """Every parameter's default, without checking required ones."""
        return {**COMMON_PARAMS, **self.params}

    def resolve_params(self, overrides: dict[str, Any] | None = None) -> dict[str, Any]:
        """Defaults, then ``overrides``; unknown parameter names raise ValueError."""
        known = {**COMMON_PARAMS, **self.params}
        overrides = dict(overrides or {})
        unknown = sorted(set(overrides) - set(known))
        if unknown:
            raise ValueError(
                f"{self.name}: unknown parameter(s) {unknown}; "
                f"known: {sorted(set(self.params))} and {sorted(COMMON_PARAMS)}"
            )
        resolved = {**known, **overrides}
        missing = [k for k, v in self.params.items() if v == "" and not resolved.get(k)]
        if missing:
            raise ValueError(f"{self.name}: parameter(s) {missing} are required")
        return resolved

    def short_name(self, param: str) -> str:
        if param in self.params_short:
            return self.params_short[param]
        return {"seed": "s", "n_labels": "k"}.get(param, param)

    def first_stage_key(self, params: dict[str, Any]) -> tuple:
        """The resolved values of the first stage's parameters (analyses sharing them share a job)."""
        if not self.stages:
            return ()
        return tuple((p, repr(params.get(p))) for p in self.stages[0].params)


def load_method(path: str | os.PathLike) -> Method:
    """Read a method folder."""
    path = Path(path)
    toml_path = path / "method.toml"
    with open(toml_path, "rb") as fh:
        raw = tomllib.load(fh)
    meta = raw.get("method", {})
    name = validate_name(meta.get("name") or path.name, "method name")
    kind = meta.get("kind", "uv")
    if kind not in KINDS:
        raise ValueError(f"{toml_path}: kind must be one of {KINDS}, not {kind!r}")

    envs = {}
    for env_name, env in raw.get("envs", {}).items():
        envs[env_name] = EnvSpec(
            name=env_name,
            python=str(env.get("python", "3.11")),
            indexes=dict(env.get("indexes", {})),
            check=env.get("check", ""),
            base=bool(env.get("base", True)),
            method_path=path,
        )
    if kind == "uv":
        if "main" not in envs:
            raise ValueError(f"{toml_path}: a uv method needs an [envs.main] table")
        if not (path / "run.py").exists():
            raise ValueError(f"{path}: a uv method needs a run.py")

    params = dict(raw.get("params", {}))
    params_short = dict(params.pop("short", {}))
    stages = [
        StageSpec(name=s["name"], params=list(s.get("params", [])), persist=bool(s.get("persist", False)))
        for s in raw.get("stages", [])
    ]
    for stage in stages:
        unknown = [p for p in stage.params if p not in params and p not in COMMON_PARAMS]
        if unknown:
            raise ValueError(f"{toml_path}: stage {stage.name!r} uses unknown params {unknown}")

    nl = raw.get("n_labels", {})
    n_labels = NLabelsSpec(
        mode=nl.get("mode", "native"),
        param=nl.get("param"),
        search_param=nl.get("search_param"),
        bounds=tuple(nl["bounds"]) if "bounds" in nl else None,
        increasing=bool(nl.get("increasing", True)),
        max_iter=int(nl.get("max_iter", 20)),
    )
    if n_labels.mode not in N_LABELS_MODES:
        raise ValueError(f"{toml_path}: n_labels.mode must be one of {N_LABELS_MODES}")
    if n_labels.mode == "search" and (not n_labels.search_param or not n_labels.bounds):
        raise ValueError(f"{toml_path}: n_labels mode 'search' needs search_param and bounds")
    if n_labels.mode == "exact" and not n_labels.param:
        raise ValueError(f"{toml_path}: n_labels mode 'exact' needs param (the parameter the target sets)")
    assets = list(raw.get("assets", []))
    for asset in assets:
        if not asset.get("name"):
            raise ValueError(f"{toml_path}: every [[assets]] entry needs a name")
        validate_name(asset["name"], "asset name")

    return Method(
        name=name,
        path=path,
        kind=kind,
        display_name=meta.get("display_name", name),
        description=meta.get("description", ""),
        upstream=meta.get("upstream", ""),
        upstream_version=str(meta.get("upstream_version", "")),
        citation=meta.get("citation", ""),
        spatial=bool(meta.get("spatial", False)),
        element_type=meta.get("element_type", "cell"),
        label_order=meta.get("label_order", "arbitrary"),
        scale_param=meta.get("scale_param"),
        obs_params=list(meta.get("obs_params", [])),
        key_packages=list(meta.get("key_packages", [])),
        platforms=list(meta["platforms"]) if "platforms" in meta else None,
        envs=envs,
        resources=dict(raw.get("resources", {})),
        params=params,
        params_short=params_short,
        stages=stages,
        n_labels=n_labels,
        smoke=dict(raw.get("smoke", {})),
        extras=dict(raw.get("outputs", {}).get("extras", {})),
        assets=assets,
        raw=raw,
    )


def _folders_in(root: Path) -> list[Path]:
    if (root / "method.toml").exists():
        return [root]
    if not root.is_dir():
        return []
    return sorted(p for p in root.iterdir() if (p / "method.toml").exists())


def method_folders() -> list[Path]:
    folders = list(_folders_in(BUILTIN_DIR))
    for ep in metadata.entry_points(group="dega_multiverse.methods"):
        try:
            obj = ep.load()
            root = Path(obj()) if callable(obj) else Path(obj.__file__).parent
            folders.extend(_folders_in(root))
        except Exception as exc:  # a broken plugin must not break the others
            warnings.warn(f"method entry point {ep.name!r} failed to load: {exc}", stacklevel=2)
    for entry in os.environ.get("DEGA_MULTIVERSE_METHODS_PATH", "").split(os.pathsep):
        if entry:
            folders.extend(_folders_in(Path(entry).expanduser()))
    return folders


def methods() -> dict[str, Method]:
    """Every method found, by name."""
    found: dict[str, Method] = {}
    for folder in method_folders():
        try:
            method = load_method(folder)
        except Exception as exc:  # one broken adapter folder must not hide the others
            warnings.warn(f"skipping the method folder {folder}: {exc}", stacklevel=2)
            continue
        if method.name in found and found[method.name].path != method.path:
            warnings.warn(
                f"method {method.name!r} in {method.path} replaces the one in {found[method.name].path}",
                stacklevel=2,
            )
        found[method.name] = method
    return found


def get_method(name: str) -> Method:
    found = methods()
    if name not in found:
        raise KeyError(f"no method {name!r}; available: {sorted(found)}")
    return found[name]
