"""dega-multiverse: many analyses of one spatial dataset, organized, with provenance.

One dataset, many universes of analysis: different methods, or one method over
parameters and seeds. dega-multiverse runs them (each method in its own locked uv
environment, as detached background jobs), records how each was made, and hands
the labels to Celldega, which compares them.

>>> import dega_multiverse as dmv
>>> mv = dmv.prepare(adata, workdir="runs/sample")
>>> mv.sweep("leiden", grid={"n_neighbors": [10, 15, 30], "resolution": [0.5, 1, 2]}, seeds=[0, 1])
>>> job = mv.run()
>>> adata = mv.collect(adata=adata)
"""

from __future__ import annotations

__version__ = "0.1.0.dev0"

from dega_multiverse.collect import collect, describe, provenance, universes
from dega_multiverse.input import prepare
from dega_multiverse.monitor import monitor
from dega_multiverse.plan import Multiverse, open  # noqa: A004 - dmv.open(workdir)
from dega_multiverse.registry import get_method, methods

__all__ = [
    "Multiverse",
    "__version__",
    "collect",
    "describe",
    "get_method",
    "methods",
    "monitor",
    "open",
    "prepare",
    "provenance",
    "universes",
]
