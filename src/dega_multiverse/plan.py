"""The multiverse: one prepared input and the analyses declared on it.

``add()`` declares one analysis and ``sweep()`` declares many: one method (or
several) over parameter axes and seeds. Both write ``multiverse.toml`` in the
work folder, so the plan can be rerun from the CLI, and validate parameters
against each method's ``method.toml`` up front.
"""

from __future__ import annotations

import itertools
import os
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

from dega_multiverse.input import INPUT_DIR, INPUT_H5AD, INPUT_JSON
from dega_multiverse.registry import Method, get_method
from dega_multiverse.utils import atomic_write_text, format_value, read_json, validate_name

if sys.version_info >= (3, 11):
    import tomllib
else:  # pragma: no cover
    import tomli as tomllib

if TYPE_CHECKING:
    import pandas as pd
    from anndata import AnnData

    from dega_multiverse.runner import Job

PLAN_FILE = "multiverse.toml"
MAX_ANALYSES = 200


class Multiverse:
    """A work folder with one prepared input and the analyses declared on it.

    Make one with :func:`dega_multiverse.prepare`, or open an existing one with
    :func:`dega_multiverse.open`.
    """

    def __init__(self, workdir: str | os.PathLike):
        self.workdir = Path(workdir).expanduser().resolve()
        if not (self.workdir / INPUT_DIR / INPUT_JSON).exists():
            raise FileNotFoundError(
                f"no prepared input in {self.workdir}; call dmv.prepare(adata, workdir=...) first"
            )

    # -- the input ---------------------------------------------------------------------------

    @property
    def input_path(self) -> Path:
        return self.workdir / INPUT_DIR / INPUT_H5AD

    @property
    def input_info(self) -> dict[str, Any]:
        return read_json(self.workdir / INPUT_DIR / INPUT_JSON, {})

    @property
    def input_hash(self) -> str:
        return self.input_info["input_hash"]

    @property
    def n_elements(self) -> int:
        return int(self.input_info.get("n_elements", 0))

    # -- the plan ----------------------------------------------------------------------------

    @property
    def plan_path(self) -> Path:
        return self.workdir / PLAN_FILE

    def _load(self) -> dict[str, Any]:
        plan: dict[str, Any] = {}
        if self.plan_path.exists():
            with self.plan_path.open("rb") as fh:
                plan = tomllib.load(fh)
        plan.setdefault("analyses", {})
        plan.setdefault("sweeps", {})
        return plan

    def _save(self, plan: dict[str, Any]) -> None:
        import tomli_w

        header = "# The analyses of this multiverse. Written by dega-multiverse; edit with care.\n"
        atomic_write_text(self.plan_path, header + tomli_w.dumps(_drop_none(plan)))

    @property
    def analyses(self) -> dict[str, dict[str, Any]]:
        """The declared analyses, by name: method, parameter overrides, sweep and coordinates."""
        return self._load()["analyses"]

    @property
    def sweeps(self) -> dict[str, dict[str, Any]]:
        return self._load()["sweeps"]

    def names(self) -> list[str]:
        return list(self.analyses)

    def method_of(self, name: str) -> Method:
        return get_method(self._spec(name)["method"])

    def _spec(self, name: str) -> dict[str, Any]:
        analyses = self.analyses
        if name not in analyses:
            raise KeyError(f"no analysis {name!r} in {self.workdir}; declared: {sorted(analyses)}")
        return analyses[name]

    def resolve(self, name: str, smoke: bool = False) -> dict[str, Any]:
        """The analysis's resolved parameters: defaults, preset, overrides (and smoke overrides)."""
        spec = self._spec(name)
        method = get_method(spec["method"])
        params = method.resolve_params(_preset_params(method, spec.get("preset")) | spec.get("params", {}))
        if smoke:
            params.update({k: v for k, v in method.smoke.items() if k in params})
        return params

    # -- declaring analyses ------------------------------------------------------------------

    def add(
        self,
        method: str,
        name: str | None = None,
        *,
        n_labels: int | None = None,
        preset: str | None = None,
        replace: bool = False,
        **params: Any,
    ) -> str:
        """Declare one analysis and return its name.

        Args:
            method: The method (see ``dega-multiverse methods``).
            name: The analysis name (default: the method name).
            n_labels: A target number of labels, met as the method's ``[n_labels]`` says.
            preset: A named parameter set from the method's ``[presets]``, which
                records where its values come from (a tutorial, a paper).
            replace: Replace an analysis of the same name declared differently.
            **params: Parameters that override the method's defaults.
        """
        m = get_method(method)
        name = validate_name(name or method)
        overrides = dict(params)
        if n_labels is not None:
            overrides["n_labels"] = n_labels
        spec: dict[str, Any] = {"method": method, "params": overrides}
        if preset:
            spec["preset"] = preset
        self._validate(m, spec)

        plan = self._load()
        existing = plan["analyses"].get(name)
        if existing is not None and _drop_none(existing) != _drop_none(spec):
            if not replace:
                raise ValueError(
                    f"analysis {name!r} is already declared with other settings; "
                    "pass replace=True or choose another name"
                )
        plan["analyses"][name] = spec
        self._save(plan)
        return name

    def sweep(
        self,
        method: str | Sequence[str],
        grid: dict[str, Sequence[Any]] | None = None,
        *,
        cases: Sequence[dict[str, Any]] | None = None,
        seeds: Sequence[int] | None = None,
        n_labels: int | Sequence[int] | None = None,
        name: str | None = None,
        name_format: str | None = None,
        preset: str | None = None,
        confirm: bool = False,
        replace: bool = False,
        **fixed: Any,
    ) -> list[str]:
        """Declare a sweep: a method (or several) over parameter axes and seeds.

        Args:
            method: One method, or several that take the same parameters (for
                example several domain methods over ``n_labels=[5, 7, 9]``, to see
                at which granularity they agree most).
            grid: Parameter axes, ``{param: [values]}``; every combination is an analysis.
            cases: Instead of (or besides) a grid, a list of parameter dicts.
            seeds: Seeds, as one more axis (the method's ``seed`` parameter).
            n_labels: A target number of labels, or a list of them as one more axis.
            name: The sweep's name (default: the method name; "sweep" for several methods).
            name_format: A format string for analysis names, e.g. ``"leiden_{resolution}"``.
            preset: A named parameter set every analysis starts from.
            confirm: Allow more than 200 analyses.
            replace: Replace a sweep of the same name declared differently.
            **fixed: Parameters set for every analysis of the sweep.

        Returns:
            The names of the sweep's analyses.
        """
        methods = [method] if isinstance(method, str) else list(method)
        if not methods:
            raise ValueError("sweep needs at least one method")
        sweep_id = validate_name(name or (methods[0] if len(methods) == 1 else "sweep"), "sweep name")

        axes: dict[str, list[Any]] = {k: list(v) for k, v in (grid or {}).items()}
        if seeds is not None:
            axes["seed"] = list(seeds)
        if isinstance(n_labels, Sequence) and not isinstance(n_labels, str):
            axes["n_labels"] = list(n_labels)
        elif n_labels is not None:
            fixed["n_labels"] = n_labels
        combos: list[dict[str, Any]] = (
            [dict(zip(axes, values, strict=True)) for values in itertools.product(*axes.values())]
            if axes
            else [{}]
        )
        if cases:
            combos = [{**combo, **case} for case in cases for combo in combos]
        if combos == [{}]:
            raise ValueError("sweep needs a grid, cases, seeds or a list of n_labels")
        total = len(combos) * len(methods)
        if total > MAX_ANALYSES and not confirm:
            raise ValueError(f"this sweep declares {total} analyses; pass confirm=True to allow more than {MAX_ANALYSES}")

        varying = [k for k in dict.fromkeys(k for c in combos for k in c) if len({repr(c.get(k)) for c in combos}) > 1]
        new: dict[str, dict[str, Any]] = {}
        for method_name in methods:
            m = get_method(method_name)
            prefix = method_name if len(methods) > 1 else sweep_id
            for combo in combos:
                if name_format:
                    analysis = name_format.format(method=method_name, **combo)
                else:
                    parts = [f"{m.short_name(k)}{format_value(combo[k])}" for k in varying if k in combo]
                    analysis = "_".join([prefix, *parts]) if parts else prefix
                validate_name(analysis)
                if analysis in new:
                    raise ValueError(f"two analyses of the sweep would be named {analysis!r}; pass name_format=")
                spec: dict[str, Any] = {
                    "method": method_name,
                    "params": {**fixed, **combo},
                    "sweep": sweep_id,
                    "coords": combo,
                }
                if preset:
                    spec["preset"] = preset
                self._validate(m, spec)
                new[analysis] = spec

        definition = {
            "methods": methods,
            "axes": axes,
            "cases": list(cases) if cases else [],
            "fixed": fixed,
            "preset": preset,
        }
        plan = self._load()
        old = plan["sweeps"].get(sweep_id)
        if old is not None and _drop_none(old) != _drop_none(definition) and not replace:
            raise ValueError(f"sweep {sweep_id!r} is already declared differently; pass replace=True or name=")
        clash = [a for a in new if a in plan["analyses"] and plan["analyses"][a].get("sweep") != sweep_id]
        if clash:
            raise ValueError(f"analyses {clash} already exist outside this sweep; pass name= or name_format=")
        plan["analyses"] = {a: s for a, s in plan["analyses"].items() if s.get("sweep") != sweep_id}
        plan["analyses"].update(new)
        plan["sweeps"][sweep_id] = definition
        self._save(plan)
        return list(new)

    def remove(self, *names: str, sweep: str | None = None) -> list[str]:
        """Remove analyses from the plan (their outputs stay in the work folder)."""
        plan = self._load()
        removed = [n for n in names if plan["analyses"].pop(n, None) is not None]
        if sweep is not None:
            removed += [a for a, s in plan["analyses"].items() if s.get("sweep") == sweep]
            plan["analyses"] = {a: s for a, s in plan["analyses"].items() if s.get("sweep") != sweep}
            plan["sweeps"].pop(sweep, None)
        self._save(plan)
        return removed

    def _validate(self, method: Method, spec: dict[str, Any]) -> None:
        params = method.resolve_params(_preset_params(method, spec.get("preset")) | spec["params"])
        columns = set(self.input_info.get("obs_columns", []))
        for param in method.obs_params:
            value = params.get(param)
            if value and value not in columns:
                raise ValueError(
                    f"{method.name}: {param}={value!r} is not an obs column of the input "
                    f"(it has {sorted(columns) or 'none'}); add it with prepare(obs_columns=[...])"
                )
        if params.get("n_labels") is not None and method.n_labels.mode == "native":
            raise ValueError(f"{method.name} chooses its own number of labels; it can't take n_labels")

    # -- running and collecting --------------------------------------------------------------

    def run(
        self,
        analyses: Sequence[str] | None = None,
        *,
        force: Sequence[str] | bool | None = None,
        smoke: bool = False,
        max_memory_gb: float | None = None,
        max_threads: int | None = None,
        show: bool | None = None,
        wait: bool = False,
    ) -> Job:
        """Run the analyses not yet done, as detached background jobs.

        Returns at once with a :class:`~dega_multiverse.runner.Job`; in a notebook it
        also shows the progress widget (``show=False`` to skip). ``wait=True`` blocks
        until every analysis has ended. ``force`` reruns analyses that are done
        (``True`` for all). ``smoke=True`` runs them on a small spatial crop, in
        ``<workdir>/smoke``.
        """
        from dega_multiverse.runner import submit

        return submit(
            self,
            analyses,
            force=force,
            smoke=smoke,
            max_memory_gb=max_memory_gb,
            max_threads=max_threads,
            show=show,
            wait=wait,
        )

    def status(self, analyses: Sequence[str] | None = None) -> pd.DataFrame:
        from dega_multiverse.runner import status_table

        return status_table(self, analyses)

    def monitor(self, analyses: Sequence[str] | None = None):
        from dega_multiverse.monitor import monitor

        return monitor(self.workdir, analyses)

    def collect(self, adata: AnnData | None = None, **kwargs: Any) -> AnnData:
        from dega_multiverse.collect import collect

        return collect(self.workdir, adata=adata, **kwargs)

    def __repr__(self) -> str:
        info = self.input_info
        return (
            f"Multiverse({str(self.workdir)!r}: {info.get('n_elements', '?')} {info.get('element_type', 'cell')}s "
            f"× {info.get('n_genes', '?')} genes, {len(self.analyses)} analyses)"
        )


def open(workdir: str | os.PathLike) -> Multiverse:  # noqa: A001 - mirrors the package API
    """Open an existing multiverse."""
    return Multiverse(workdir)


def _preset_params(method: Method, preset: str | None) -> dict[str, Any]:
    if not preset:
        return {}
    presets = method.raw.get("presets", {})
    if preset not in presets:
        raise ValueError(f"{method.name} has no preset {preset!r}; presets: {sorted(presets) or 'none'}")
    return dict(presets[preset].get("params", {}))


def _drop_none(value: Any) -> Any:
    """TOML has no null: drop None values (and empty tables stay)."""
    if isinstance(value, dict):
        return {k: _drop_none(v) for k, v in value.items() if v is not None}
    if isinstance(value, list):
        return [_drop_none(v) for v in value if v is not None]
    return value
