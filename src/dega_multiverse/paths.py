"""Where dega-multiverse keeps things.

``$DEGA_MULTIVERSE_HOME`` (default ``~/.cache/dega-multiverse``) holds what is
shared by every multiverse on this machine: the method environments, assets,
stage caches, the live state of jobs, the queue and the supervisor's lock. It
must be on local disk: network and FUSE mounts (such as s3fs) are slow or
unreliable for many small files.
"""

from __future__ import annotations

import os
from pathlib import Path

from dega_multiverse.utils import sha256_text


def home() -> Path:
    value = os.environ.get("DEGA_MULTIVERSE_HOME")
    path = Path(value).expanduser() if value else Path.home() / ".cache" / "dega-multiverse"
    return path


def envs_dir() -> Path:
    return home() / "envs"


def assets_dir() -> Path:
    return home() / "assets"


def cache_dir() -> Path:
    return home() / "cache"


def state_dir() -> Path:
    return home() / "state"


def queue_dir() -> Path:
    return home() / "queue"


def workdir_key(workdir: str | os.PathLike) -> str:
    """A short id for a work folder, from its absolute path."""
    return sha256_text(str(Path(workdir).expanduser().resolve()))[:12]


def workdir_state(workdir: str | os.PathLike) -> Path:
    """The live state of one work folder's jobs: ``state/<workdir key>/``."""
    return state_dir() / workdir_key(workdir)
