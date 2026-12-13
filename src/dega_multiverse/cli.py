"""The ``dega-multiverse`` command line."""

from __future__ import annotations

import argparse
import ast
import json
import shutil
import sys
from pathlib import Path
from typing import Any


def _value(text: str) -> Any:
    """A parameter value from the command line: a Python literal, else a string."""
    try:
        return ast.literal_eval(text)
    except (ValueError, SyntaxError):
        return text


def _params(items: list[str] | None) -> dict[str, Any]:
    params = {}
    for item in items or []:
        if "=" not in item:
            raise SystemExit(f"parameters are NAME=VALUE, not {item!r}")
        key, value = item.split("=", 1)
        params[key] = _value(value)
    return params


def _axes(items: list[str] | None) -> dict[str, list[Any]]:
    """``resolution=0.5,1,2`` -> ``{"resolution": [0.5, 1, 2]}``."""
    axes = {}
    for item in items or []:
        key, values = item.split("=", 1)
        axes[key] = [_value(v) for v in values.split(",")]
    return axes


def cmd_methods(args) -> int:
    from dega_multiverse.envs import detect_accelerator, is_ready
    from dega_multiverse.registry import methods

    accel = detect_accelerator()
    for name, m in sorted(methods().items()):
        envs = ", ".join(f"{e}{'' if is_ready(m, e, accel) else ' (not built)'}" for e in m.envs) or "-"
        target = m.n_labels.mode + (f" via {m.n_labels.search_param or m.n_labels.param}" if m.n_labels.mode != "native" else "")
        print(f"{name:<14} {m.display_name}: {m.description}")
        print(f"{'':<14} kind {m.kind}; envs {envs}; n_labels {target}; {m.path}")
    return 0


def cmd_env(args) -> int:
    from dega_multiverse import envs

    if args.env_cmd == "list":
        table = envs.list_envs()
        print(table.to_string(index=False) if len(table) else "no environments")
    elif args.env_cmd == "prune":
        removed = envs.prune(dry_run=args.dry_run)
        print(("would remove " if args.dry_run else "removed ") + (", ".join(removed) or "nothing"))
    elif args.env_cmd == "lock":
        for name in args.methods:
            for path in envs.lock(name, args.env, args.accelerator, upgrade=args.upgrade):
                print(f"wrote {path}")
    elif args.env_cmd == "build":
        for name in args.methods:
            for env, python in envs.ensure_method_envs(name, args.accelerator).items():
                print(f"{name} [{env}]: {python}")
    elif args.env_cmd == "check":
        for name in args.methods:
            result = envs.check(name, smoke=args.smoke, accelerator=args.accelerator)
            print(f"{name}: environments ok ({', '.join(result['envs'])})")
            if args.smoke:
                run = result["smoke"]
                print(f"{name}: smoke run ok: {run.get('n_labels_achieved')} labels in {run.get('runtime_s')} s")
    return 0


def cmd_prepare(args) -> int:
    from dega_multiverse.input import prepare

    mv = prepare(
        args.h5ad,
        args.workdir,
        counts_layer=args.counts_layer,
        spatial_key=args.spatial_key,
        um_per_unit=args.um_per_unit,
        obs_columns=args.obs_columns or [],
        element_type=args.element_type,
        degafiles=args.degafiles,
        cell_name_prefix=args.cell_name_prefix,
        provenance=args.provenance,
        overwrite=args.overwrite,
    )
    print(mv)
    return 0


def cmd_add(args) -> int:
    from dega_multiverse.plan import Multiverse

    mv = Multiverse(args.workdir)
    name = mv.add(args.method, args.name, n_labels=args.n_labels, preset=args.preset, replace=args.replace, **_params(args.param))
    print(f"added {name}")
    return 0


def cmd_sweep(args) -> int:
    from dega_multiverse.plan import Multiverse

    mv = Multiverse(args.workdir)
    n_labels = None
    if args.n_labels:
        values = [int(v) for v in args.n_labels.split(",")]
        n_labels = values if len(values) > 1 else values[0]
    names = mv.sweep(
        args.methods if len(args.methods) > 1 else args.methods[0],
        _axes(args.grid),
        seeds=[int(s) for s in args.seeds.split(",")] if args.seeds else None,
        n_labels=n_labels,
        name=args.name,
        preset=args.preset,
        confirm=args.confirm,
        replace=args.replace,
        **_params(args.param),
    )
    print(f"declared {len(names)} analyses: {', '.join(names[:6])}{' ...' if len(names) > 6 else ''}")
    return 0


def cmd_run(args) -> int:
    from dega_multiverse.monitor import watch
    from dega_multiverse.plan import Multiverse

    mv = Multiverse(args.workdir)
    force: Any = True if args.force_all else (args.force or None)
    job = mv.run(
        args.analyses or None,
        force=force,
        smoke=args.smoke,
        max_memory_gb=args.max_memory_gb,
        max_threads=args.max_threads,
        show=False,
    )
    print(job)
    if job.skipped:
        print(f"skipped (done or already queued): {len(job.skipped)}")
    if args.watch:
        workdir = mv.workdir / "smoke" if args.smoke else mv.workdir
        snap = watch(workdir, job.analyses)
        return 1 if snap["counts"].get("failed") else 0
    return 0


def cmd_status(args) -> int:
    from dega_multiverse.monitor import snapshot, text_bars, watch

    workdir = Path(args.workdir) / "smoke" if args.smoke else Path(args.workdir)
    if args.watch:
        watch(workdir, args.analyses or None)
    else:
        print(text_bars(snapshot(workdir, args.analyses or None)))
    return 0


def cmd_cancel(args) -> int:
    from dega_multiverse.runner import cancel

    asked = cancel(args.workdir, args.analyses or None)
    print(f"asked to cancel: {', '.join(asked) or 'nothing active'}")
    return 0


def cmd_logs(args) -> int:
    from dega_multiverse.monitor import log_tail

    print(log_tail(args.workdir, args.analysis, args.lines))
    return 0


def cmd_collect(args) -> int:
    from dega_multiverse.collect import collect

    adata = None
    if args.adata:
        import anndata

        adata = anndata.read_h5ad(args.adata)
    result = collect(args.workdir, adata=adata, analyses=args.analyses or None, prefix=args.prefix, out=args.out)
    print(f"wrote {args.out}: {result.n_obs} x {result.n_vars}, {len(json.loads(result.uns['dega_multiverse']['json'])['analyses'])} analyses")
    return 0


def cmd_supervise(args) -> int:
    from dega_multiverse import supervisor

    if args.stop:
        print("stopped" if supervisor.stop_supervisor() else "no supervisor running")
        return 0
    if args.budget:
        print(supervisor.set_budget(args.max_memory_gb, args.max_threads))
        return 0
    return supervisor.main()


def cmd_method_new(args) -> int:
    from dega_multiverse.utils import validate_name

    name = validate_name(args.name, "method name")
    dest = Path(args.dir) / name
    if dest.exists():
        raise SystemExit(f"{dest} exists")
    template = Path(__file__).parent / "templates" / "method"
    shutil.copytree(template, dest)
    for path in dest.rglob("*"):
        if path.is_file():
            path.write_text(path.read_text().replace("{{name}}", name))
    print(f"created {dest}; edit method.toml, requirements.main.in and run.py, then:")
    print(f"  export DEGA_MULTIVERSE_METHODS_PATH={dest.parent.resolve()}")
    print(f"  dega-multiverse env lock {name} && dega-multiverse env check {name} --smoke")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="dega-multiverse", description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("methods", help="list methods")
    p.set_defaults(fn=cmd_methods)

    p = sub.add_parser("env", help="method environments")
    esub = p.add_subparsers(dest="env_cmd", required=True)
    for name, helptext in (("build", "build environments"), ("check", "build and check environments")):
        q = esub.add_parser(name, help=helptext)
        q.add_argument("methods", nargs="+")
        q.add_argument("--accelerator")
        if name == "check":
            q.add_argument("--smoke", action="store_true", help="also run one analysis on synthetic data")
    q = esub.add_parser("lock", help="compile locks with uv pip compile --universal")
    q.add_argument("methods", nargs="+")
    q.add_argument("--env")
    q.add_argument("--accelerator", default="cpu")
    q.add_argument("--upgrade", action="store_true")
    esub.add_parser("list", help="list built environments")
    q = esub.add_parser("prune", help="delete environments no method uses")
    q.add_argument("--dry-run", action="store_true")
    p.set_defaults(fn=cmd_env)

    p = sub.add_parser("prepare", help="prepare a multiverse's input")
    p.add_argument("h5ad")
    p.add_argument("workdir")
    p.add_argument("--counts-layer")
    p.add_argument("--spatial-key", default="spatial")
    p.add_argument("--um-per-unit", type=float, default=1.0)
    p.add_argument("--obs-columns", nargs="*")
    p.add_argument("--element-type", default="cell", choices=["cell", "bin", "hextile"])
    p.add_argument("--degafiles")
    p.add_argument("--cell-name-prefix")
    p.add_argument("--provenance")
    p.add_argument("--overwrite", action="store_true")
    p.set_defaults(fn=cmd_prepare)

    p = sub.add_parser("add", help="declare one analysis")
    p.add_argument("workdir")
    p.add_argument("method")
    p.add_argument("--name")
    p.add_argument("--n-labels", type=int)
    p.add_argument("--preset")
    p.add_argument("--replace", action="store_true")
    p.add_argument("param", nargs="*", help="NAME=VALUE")
    p.set_defaults(fn=cmd_add)

    p = sub.add_parser("sweep", help="declare a sweep")
    p.add_argument("workdir")
    p.add_argument("methods", nargs="+")
    p.add_argument("--grid", nargs="*", help="NAME=V1,V2,...")
    p.add_argument("--seeds", help="0,1,2")
    p.add_argument("--n-labels", help="10 or 5,7,9")
    p.add_argument("--name")
    p.add_argument("--preset")
    p.add_argument("--param", nargs="*", help="fixed NAME=VALUE")
    p.add_argument("--confirm", action="store_true")
    p.add_argument("--replace", action="store_true")
    p.set_defaults(fn=cmd_sweep)

    p = sub.add_parser("run", help="run analyses not yet done (in the background)")
    p.add_argument("workdir")
    p.add_argument("analyses", nargs="*", help="analyses or sweeps (default: all)")
    p.add_argument("--force", nargs="*", help="rerun these even if done")
    p.add_argument("--force-all", action="store_true")
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--max-memory-gb", type=float)
    p.add_argument("--max-threads", type=int)
    p.add_argument("--watch", action="store_true", help="show progress until done")
    p.set_defaults(fn=cmd_run)

    p = sub.add_parser("status", help="show progress")
    p.add_argument("workdir")
    p.add_argument("analyses", nargs="*")
    p.add_argument("--watch", action="store_true")
    p.add_argument("--smoke", action="store_true")
    p.set_defaults(fn=cmd_status)

    p = sub.add_parser("cancel", help="cancel queued or running analyses")
    p.add_argument("workdir")
    p.add_argument("analyses", nargs="*")
    p.set_defaults(fn=cmd_cancel)

    p = sub.add_parser("logs", help="show an analysis's job log")
    p.add_argument("workdir")
    p.add_argument("analysis")
    p.add_argument("--lines", type=int, default=60)
    p.set_defaults(fn=cmd_logs)

    p = sub.add_parser("collect", help="write finished analyses to an h5ad")
    p.add_argument("workdir")
    p.add_argument("out")
    p.add_argument("--adata", help="an h5ad to add the labels to (default: the input)")
    p.add_argument("--analyses", nargs="*")
    p.add_argument("--prefix", default="")
    p.set_defaults(fn=cmd_collect)

    p = sub.add_parser("supervise", help="run the supervisor in the foreground, set its budget, or stop it")
    p.add_argument("--stop", action="store_true")
    p.add_argument("--budget", action="store_true", help="set the budget and exit")
    p.add_argument("--max-memory-gb", type=float)
    p.add_argument("--max-threads", type=int)
    p.set_defaults(fn=cmd_supervise)

    p = sub.add_parser("method", help="method scaffolding")
    msub = p.add_subparsers(dest="method_cmd", required=True)
    q = msub.add_parser("new", help="create a method folder from the template")
    q.add_argument("name")
    q.add_argument("--dir", default=".")
    p.set_defaults(fn=cmd_method_new)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return int(args.fn(args) or 0)


if __name__ == "__main__":
    sys.exit(main())
