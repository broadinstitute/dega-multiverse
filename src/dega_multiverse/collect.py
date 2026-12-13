"""Collect finished analyses into one AnnData for Celldega, with their provenance.

``collect`` puts each analysis's labels in ``obs[f"{prefix}{analysis}"]``
(categorical; ordered for methods with ordered labels) and its provenance in
``uns["dega_multiverse"]``. From there Celldega takes over::

    adata = mv.collect(adata=adata, prefix="domain_")
    sets = [
        dega.set.SetCollection(adata, f"domain_{a}", name=a, source=a,
                               provenance=dmv.provenance(adata, a))
        for a in mv.names()
    ]
    combined = dega.set.concat_sets(sets)
    dispute = dega.set.calc_dispute(combined, reference=...)

dega-multiverse doesn't compare analyses: it records a few label checks per
analysis that need no other analysis (``qc``): smoothness entropy (how mixed
each element's spatial neighbors' labels are; Sun et al. 2026), the largest
label's share of elements, and the share of elements labeled.
"""

from __future__ import annotations

import json
import math
import os
import warnings
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd

from dega_multiverse.utils import machine_info, natural_key, now_iso, read_json

if TYPE_CHECKING:
    from anndata import AnnData

UNS_KEY = "dega_multiverse"
QC_NEIGHBORS = 6


def _analysis_record(mv, name: str, run: dict[str, Any], prefix: str) -> dict[str, Any]:
    spec = mv.analyses[name]
    method = mv.method_of(name)
    params = run.get("params", {})
    defaults = method.defaults()
    scale = params.get(method.scale_param) if method.scale_param else None
    return {
        "analysis": name,
        "obs_column": f"{prefix}{name}",
        "method": method.name,
        "display_name": method.display_name,
        "description": method.description,
        "upstream": method.upstream,
        "upstream_version": method.upstream_version,
        "citation": method.citation,
        "spatial": method.spatial,
        "scale_um": scale,
        "sweep": spec.get("sweep"),
        "coords": spec.get("coords"),
        "preset": spec.get("preset"),
        "params": params,
        "non_default_params": {k: v for k, v in params.items() if defaults.get(k) != v},
        "seed": params.get("seed"),
        "n_labels_target": run.get("n_labels_target"),
        "n_labels_achieved": run.get("n_labels_achieved"),
        "n_labels_tol": params.get("n_labels_tol"),
        "min_label_frac": params.get("min_label_frac"),
        "count_mode": run.get("count_mode"),
        "search_param": run.get("search_param"),
        "search_value": run.get("search_value"),
        "search_trace": run.get("search_trace"),
        "target_reached": run.get("target_reached"),
        "element_type": run.get("element_type"),
        "label_order": run.get("label_order"),
        "n_elements_input": run.get("n_elements_input"),
        "n_elements_labeled": run.get("n_elements_labeled"),
        "unlabeled_reason": run.get("unlabeled_reason"),
        "runtime_s": run.get("runtime_s"),
        "wall_s": run.get("wall_s"),
        "stages": run.get("stages"),
        "peak_rss_gb": (run.get("peak_rss_gb") or {}).get("self") if isinstance(run.get("peak_rss_gb"), dict) else run.get("peak_rss_gb"),
        "peak_rss_gb_sampled": run.get("peak_rss_gb_sampled"),
        "threads": run.get("threads"),
        "python": run.get("python"),
        "versions": run.get("versions"),
        "adapter_hash": run.get("adapter_hash"),
        "lock_hash": run.get("lock_hash"),
        "cache_key": run.get("cache_key"),
        "job_id": run.get("job_id"),
        "accelerator": run.get("accelerator"),
        "machine": run.get("machine"),
        "smoke": run.get("smoke"),
        "date": run.get("date"),
        "notes": run.get("notes"),
        "extras": run.get("extras"),
    }


def label_qc(labels: pd.Series, xy: np.ndarray, k: int = QC_NEIGHBORS) -> dict[str, Any]:
    """Checks of one labeling that need no other labeling.

    Returns:
        ``smoothness_entropy``: the mean, over labeled elements, of the entropy (bits)
        of the labels of their ``k`` nearest labeled spatial neighbors; 0 when every
        neighborhood is pure (lower is spatially smoother). ``max_label_frac``: the
        largest label's share of labeled elements (near 1 means one label took
        nearly everything). ``labeled_frac``: the share of elements with a label.
    """
    from scipy.spatial import cKDTree

    mask = labels.notna().to_numpy()
    n_labeled = int(mask.sum())
    out: dict[str, Any] = {
        "labeled_frac": round(n_labeled / max(len(labels), 1), 4),
        "max_label_frac": None,
        "smoothness_entropy": None,
        "qc_neighbors": k,
    }
    if n_labeled == 0:
        return out
    codes = pd.Categorical(labels[mask].astype(str)).codes
    out["max_label_frac"] = round(float(np.bincount(codes).max() / n_labeled), 4)
    if n_labeled <= k:
        return out
    tree = cKDTree(xy[mask])
    _, idx = tree.query(xy[mask], k=k + 1)
    neighbors = codes[idx[:, 1:]]  # drop each element itself
    n_codes = int(codes.max()) + 1
    counts = np.zeros((len(codes), n_codes), dtype=np.int32)
    rows = np.repeat(np.arange(len(codes)), k)
    np.add.at(counts, (rows, neighbors.ravel()), 1)
    p = counts / k
    with np.errstate(divide="ignore", invalid="ignore"):
        entropy = -np.nansum(np.where(p > 0, p * np.log2(p), 0.0), axis=1)
    out["smoothness_entropy"] = round(float(entropy.mean()), 4)
    return out


def collect(
    workdir: str | os.PathLike,
    adata: AnnData | None = None,
    analyses: Sequence[str] | None = None,
    *,
    prefix: str = "",
    out: str | os.PathLike | None = None,
    qc: bool = True,
    include_stale: bool = False,
    extras: bool = True,
) -> AnnData:
    """Put finished analyses' labels and provenance into an AnnData.

    Args:
        workdir: The multiverse's work folder.
        adata: The AnnData to add to (copied); default: the prepared input
            (raw counts, coordinates in µm).
        analyses: Analyses or sweeps to collect (default: every finished one).
        prefix: Prefix for obs columns: ``obs[f"{prefix}{analysis}"]``.
        out: Also write the result to this ``.h5ad``.
        qc: Record the label checks of :func:`label_qc` for each analysis.
        include_stale: Collect analyses whose outputs predate a change of their
            parameters, adapter or lock (default: skip them, with a warning).
        extras: Add the analyses' declared extra outputs (embeddings, scores).

    Returns:
        A new AnnData; ``uns["dega_multiverse"]`` holds the provenance.
    """
    import anndata

    from dega_multiverse import __version__
    from dega_multiverse.plan import Multiverse
    from dega_multiverse.runner import _resolve_targets, analysis_state, output_dir

    mv = Multiverse(workdir)
    info = mv.input_info
    base = anndata.read_h5ad(mv.input_path) if adata is None else adata.copy()
    names_index = pd.Index(base.obs_names.astype(str))
    if adata is not None and "spatial" not in base.obsm:
        warnings.warn("the AnnData has no obsm['spatial']; label checks use the input's coordinates", stacklevel=2)

    xy_input = None
    collected, skipped = [], {}
    records: dict[str, dict[str, Any]] = {}
    for name in _resolve_targets(mv, analyses):
        state = analysis_state(mv, name)
        if state["state"] != "done" and not (include_stale and state["state"] == "stale"):
            skipped[name] = state["state"]
            continue
        folder = output_dir(mv.workdir, name)
        run = read_json(folder / "run.json") or {}
        table = pd.read_parquet(folder / "labels.parquet")
        series = pd.Series(table["label"].to_numpy(dtype=object), index=table["element"].astype(str))
        aligned = series.reindex(names_index)
        missing = int(aligned.isna().sum() - series.isna().sum()) if len(series) else len(aligned)
        if aligned.notna().sum() == 0 and series.notna().sum() > 0:
            raise ValueError(
                f"none of {name}'s elements are in the AnnData's obs_names "
                f"(e.g. {series.index[0]!r} vs {names_index[0]!r}); pass the AnnData given to prepare()"
            )
        categories = run.get("label_categories") or sorted(aligned.dropna().unique(), key=natural_key)
        ordered = run.get("label_order") == "ordered"
        column = f"{prefix}{name}"
        base.obs[column] = pd.Categorical(aligned.to_numpy(), categories=categories, ordered=ordered)

        record = _analysis_record(mv, name, run, prefix)
        record["n_elements_missing_in_adata"] = max(missing, 0)
        if qc:
            if xy_input is None:
                xy_input = _coordinates(mv, base)
            record["qc"] = label_qc(base.obs[column].astype(object).where(base.obs[column].notna(), None), xy_input)
        if extras:
            record["extras_collected"] = _add_extras(base, folder, run.get("extras") or {}, column, names_index)
        records[name] = record
        collected.append(name)

    if skipped:
        summary = ", ".join(f"{n} ({s})" for n, s in list(skipped.items())[:8])
        warnings.warn(f"not collected: {summary}{' ...' if len(skipped) > 8 else ''}", stacklevel=2)

    previous = base.uns.get(UNS_KEY, {})
    previous_records = json.loads(previous["json"])["analyses"] if isinstance(previous, dict) and "json" in previous else {}
    provenance = {
        "version": __version__,
        "date": now_iso(),
        "workdir": str(mv.workdir),
        "input_hash": mv.input_hash,
        "input": {
            "n_elements": info.get("n_elements"),
            "n_genes": info.get("n_genes"),
            "element_type": info.get("element_type"),
            "um_per_unit": info.get("um_per_unit"),
            "counts": (info.get("prepare_args") or {}).get("counts_layer") or "X",
            "obs_columns": info.get("obs_columns"),
            "source": info.get("source"),
            "provenance": info.get("provenance"),
            "created": info.get("created"),
            "versions": info.get("versions"),
        },
        "degafiles": info.get("degafiles"),
        "machine": machine_info(),
        "prefix": prefix,
        "sweeps": {k: v for k, v in mv.sweeps.items() if any(r.get("sweep") == k for r in records.values())},
        "analyses": {**previous_records, **records},
        "not_collected": skipped,
    }
    base.uns[UNS_KEY] = {**_sanitize(provenance), "json": json.dumps(provenance, default=str)}
    if out is not None:
        out = Path(out)
        out.parent.mkdir(parents=True, exist_ok=True)
        base.write_h5ad(out)
    return base


def _coordinates(mv, adata: AnnData) -> np.ndarray:
    """µm coordinates for the AnnData's elements (from the input, by name)."""
    import anndata

    inp = anndata.read_h5ad(mv.input_path, backed="r")
    xy = pd.DataFrame(np.asarray(inp.obsm["spatial"])[:, :2], index=inp.obs_names.astype(str))
    inp.file.close()
    aligned = xy.reindex(adata.obs_names.astype(str))
    if aligned.isna().any().any() and "spatial" in adata.obsm:
        fallback = np.asarray(adata.obsm["spatial"], dtype=float)[:, :2] * float(mv.input_info.get("um_per_unit", 1.0))
        return np.where(aligned.isna().to_numpy(), fallback, aligned.to_numpy())
    return aligned.fillna(0.0).to_numpy()


def _add_extras(adata: AnnData, folder: Path, extras: dict[str, Any], column: str, names: pd.Index) -> list[str]:
    added = []
    for key, spec in extras.items():
        path = folder / spec.get("file", "")
        kind = spec.get("kind", "obs")
        if not path.is_file():
            continue
        if kind == "obs" and path.suffix == ".parquet":
            table = pd.read_parquet(path).set_index("element")
            table.index = table.index.astype(str)
            for col in table.columns:
                adata.obs[f"{column}_{col}"] = table[col].reindex(names).to_numpy()
                added.append(f"obs:{column}_{col}")
        elif kind == "obsm":
            if path.suffix == ".npy":
                values = np.load(path)
                if values.shape[0] == len(names):
                    adata.obsm[f"{column}_{key}"] = values
                    added.append(f"obsm:{column}_{key}")
            elif path.suffix == ".parquet":
                table = pd.read_parquet(path).set_index("element")
                table.index = table.index.astype(str)
                adata.obsm[f"{column}_{key}"] = table.reindex(names).to_numpy(dtype=float)
                added.append(f"obsm:{column}_{key}")
    return added


def _sanitize(value: Any) -> Any:
    """A form of ``value`` that anndata can write to h5ad: no None, no lists of dicts."""
    if isinstance(value, dict):
        return {str(k): _sanitize(v) for k, v in value.items() if v is not None}
    if isinstance(value, list | tuple):
        items = [v for v in value]
        if not items:
            return "[]"
        if all(isinstance(v, bool) for v in items):
            return np.asarray(items, dtype=bool)
        if all(isinstance(v, int | float) and not isinstance(v, bool) for v in items):
            return np.asarray(items, dtype=float if any(isinstance(v, float) for v in items) else np.int64)
        if all(isinstance(v, str) for v in items):
            return np.asarray(items, dtype=object)
        return json.dumps(items, default=str)
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, float) and not math.isfinite(value):
        return str(value)
    if isinstance(value, bool | int | float | str | np.ndarray):
        return value
    return str(value)


def provenance(adata: AnnData, analysis: str | None = None) -> dict[str, Any]:
    """The provenance ``collect`` recorded: of one analysis (for
    ``SetCollection(provenance=...)``), or of the whole collection."""
    uns = adata.uns.get(UNS_KEY)
    if not uns or "json" not in uns:
        raise KeyError(f"no uns[{UNS_KEY!r}]; was this AnnData made by dmv.collect()?")
    full = json.loads(uns["json"])
    if analysis is None:
        return full
    if analysis not in full["analyses"]:
        raise KeyError(f"no analysis {analysis!r}; collected: {sorted(full['analyses'])}")
    record = dict(full["analyses"][analysis])
    record["input_hash"] = full["input_hash"]
    record["dega_multiverse"] = full["version"]
    return record


def universes(adata: AnnData, analyses: Sequence[str] | None = None) -> dict[str, str]:
    """``{title: obs column}`` of the analyses :func:`collect` added, in their order:
    the ``multiverse`` of a Celldega Yearbook, a portrait per analysis::

        dega.viz.Yearbook(base_url=..., adata=adata, multiverse=dmv.universes(adata))

    A title is the method's display name. Analyses of one method also say what
    sets them apart: their sweep coordinates, or else the parameters whose values
    differ between them (``"Hextile niches · diameter 100"``).

    Args:
        adata: An AnnData that :func:`collect` wrote.
        analyses: The analyses to include, in this order (default: all of them).
    """
    from dega_multiverse.utils import format_value

    records = provenance(adata)["analyses"]
    names = list(analyses) if analyses is not None else list(records)
    unknown = [n for n in names if n not in records]
    if unknown:
        raise KeyError(f"no analyses {unknown}; collected: {sorted(records)}")
    groups: dict[str, list[str]] = {}
    for name in names:
        groups.setdefault(records[name].get("display_name") or records[name]["method"], []).append(name)
    titles: dict[str, str] = {}
    for display, group in groups.items():
        if len(group) == 1:
            titles[group[0]] = display
            continue
        # sweep coordinates when every analysis has them, else the parameters;
        # only the ones whose values differ within the group
        coords = [records[n].get("coords") for n in group]
        source = coords if all(coords) else [records[n].get("params") or {} for n in group]
        keys = list(dict.fromkeys(k for these in source for k in these))
        differing = [k for k in keys if len({json.dumps(c.get(k), sort_keys=True) for c in source}) > 1]
        for name, these in zip(group, source, strict=True):
            parts = ", ".join(f"{k} {format_value(these.get(k))}" for k in differing)
            titles[name] = f"{display} · {parts or name}"
    if len(set(titles.values())) < len(titles):  # still ambiguous: name them by analysis
        titles = {n: f"{titles[n]} ({n})" for n in names}
    return {titles[n]: records[n]["obs_column"] for n in names if records[n]["obs_column"] in adata.obs}


def _fmt(values: list[Any]) -> str:
    from dega_multiverse.utils import format_value

    return "{" + ", ".join(format_value(v) for v in values) + "}"


def describe(adata: AnnData, analyses: Sequence[str] | None = None) -> str:
    """A methods paragraph (markdown) describing the collected analyses."""
    full = provenance(adata)
    records = full["analyses"]
    names = list(analyses) if analyses else list(records)
    inp = full["input"]
    lines = [
        f"We ran {len(names)} analyses of one dataset ({inp.get('n_elements')} {inp.get('element_type', 'cell')}s × "
        f"{inp.get('n_genes')} genes; input {full['input_hash'][:12]}) with dega-multiverse {full['version']}, "
        "each method in its own locked environment, on raw counts."
    ]
    if inp.get("provenance"):
        lines[0] += f" Input: {inp['provenance']}"
    bullets = []
    by_method: dict[str, list[dict[str, Any]]] = {}
    for name in names:
        by_method.setdefault(records[name]["method"], []).append(records[name])
    for method, recs in by_method.items():
        first = recs[0]
        versions = ", ".join(f"{k} {v}" for k, v in (first.get("versions") or {}).items() if v)
        text = f"**{first.get('display_name') or method}**"
        if versions:
            text += f" ({versions})"
        sweeps = sorted({r["sweep"] for r in recs if r.get("sweep")})
        for sweep in sweeps:
            axes = (full.get("sweeps", {}).get(sweep) or {}).get("axes") or {}
            if axes:
                text += f": sweep `{sweep}` over " + " × ".join(f"{k} ∈ {_fmt(v)}" for k, v in axes.items())
        singles = [r for r in recs if not r.get("sweep")]
        if singles:
            parts = []
            for r in singles:
                changed = ", ".join(f"{k}={v}" for k, v in (r.get("non_default_params") or {}).items())
                parts.append(f"`{r['analysis']}`" + (f" ({changed})" if changed else ""))
            text += ("; " if sweeps else ": ") + ", ".join(parts)
        targets = sorted({r["n_labels_target"] for r in recs if r.get("n_labels_target")})
        if targets:
            modes = sorted({r.get("count_mode") or "" for r in recs if r.get("n_labels_target")} - {""})
            text += f". Label-count target(s) {targets} ({', '.join(modes)})"
        runtime = sum(r.get("runtime_s") or 0 for r in recs)
        text += f"; {len(recs)} {'analysis' if len(recs) == 1 else 'analyses'}, {runtime / 60:.1f} min in all."
        if first.get("citation"):
            text += f" {first['citation']}"
        bullets.append("- " + text)
    footer = (
        "Parameters, package versions, adapter and lock hashes, seeds and runtimes of every analysis are in "
        "`uns['dega_multiverse']`."
    )
    return lines[0] + "\n\n" + "\n".join(bullets) + "\n\n" + footer
