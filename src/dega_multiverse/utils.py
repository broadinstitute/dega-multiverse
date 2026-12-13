"""Small shared helpers: hashing, atomic files, names, platform and machine facts."""

from __future__ import annotations

import datetime as _dt
import hashlib
import json
import math
import os
import platform
import re
import sys
import tempfile
from collections.abc import Iterable
from pathlib import Path
from typing import Any

# Analysis names: letters, digits, "_", "." and "-". Never "::", which Celldega
# uses to separate a source from its sets ("graphst::3").
NAME_RE = re.compile(r"^[A-Za-z0-9_.\-]+$")


def now_iso() -> str:
    """The local time, with its offset, to the second."""
    return _dt.datetime.now(_dt.timezone.utc).astimezone().isoformat(timespec="seconds")


def parse_iso(value: str | None) -> float | None:
    """Seconds since the epoch for an ISO time written by :func:`now_iso`."""
    if not value:
        return None
    try:
        return _dt.datetime.fromisoformat(value).timestamp()
    except ValueError:
        return None


def _json_default(obj: Any) -> Any:
    """JSON for numpy scalars and arrays, paths and sets."""
    if hasattr(obj, "item") and callable(obj.item):
        try:
            return obj.item()
        except (ValueError, TypeError):
            pass
    if hasattr(obj, "tolist"):
        return obj.tolist()
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, set | frozenset):
        return sorted(obj)
    return str(obj)


def to_json(obj: Any, indent: int | None = 2) -> str:
    return json.dumps(obj, indent=indent, default=_json_default, sort_keys=False)


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def sha256_json(obj: Any) -> str:
    """A stable hash of a JSON-able object (keys sorted)."""
    return sha256_text(json.dumps(obj, sort_keys=True, default=_json_default, separators=(",", ":")))


def sha256_file(path: str | os.PathLike, chunk: int = 1 << 20) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(chunk), b""):
            digest.update(block)
    return digest.hexdigest()


def sha256_files(root: Path, files: Iterable[Path]) -> str:
    """Hash several files by their path relative to ``root`` and their bytes."""
    digest = hashlib.sha256()
    for path in sorted(files, key=lambda p: p.relative_to(root).as_posix()):
        digest.update(path.relative_to(root).as_posix().encode() + b"\0")
        digest.update(path.read_bytes() + b"\0")
    return digest.hexdigest()


def atomic_write_text(path: str | os.PathLike, text: str) -> None:
    """Write ``text`` so that readers see the old file or the new one, never half of it."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w") as fh:
            fh.write(text)
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


def atomic_write_json(path: str | os.PathLike, obj: Any) -> None:
    atomic_write_text(path, to_json(obj) + "\n")


def read_json(path: str | os.PathLike, default: Any = None) -> Any:
    try:
        return json.loads(Path(path).read_text())
    except (FileNotFoundError, NotADirectoryError, json.JSONDecodeError):
        return default


def tail(path: str | os.PathLike, lines: int = 20, max_bytes: int = 65536) -> str:
    """The last ``lines`` lines of a text file ("" if it doesn't exist)."""
    try:
        with open(path, "rb") as fh:
            fh.seek(0, os.SEEK_END)
            size = fh.tell()
            fh.seek(max(0, size - max_bytes))
            data = fh.read().decode(errors="replace")
    except FileNotFoundError:
        return ""
    return "\n".join(data.splitlines()[-lines:])


def validate_name(name: str, what: str = "analysis name") -> str:
    if not isinstance(name, str) or not name or "::" in name or not NAME_RE.match(name):
        raise ValueError(
            f"invalid {what} {name!r}: use letters, digits, '_', '.' and '-' only "
            "(never '::', which Celldega uses to separate sources from sets)"
        )
    return name


def format_value(value: Any) -> str:
    """A compact form of a parameter value for analysis names: 1.0 -> '1', 0.5 -> '0.5'."""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        if math.isfinite(value) and value == int(value):
            return str(int(value))
        return f"{value:g}"
    return re.sub(r"[^A-Za-z0-9.\-]+", "-", str(value)).strip("-") or "x"


def natural_key(value: Any) -> tuple:
    """Sort '2' before '10', and 'CD2' before 'CD10'."""
    return tuple(
        (0, int(part), "") if part.isdigit() else (1, 0, part)
        for part in re.split(r"(\d+)", str(value))
        if part
    )


def platform_tag() -> str:
    """``linux-x86_64``, ``linux-aarch64``, ``macos-arm64``, ``macos-x86_64``, ..."""
    system = {"darwin": "macos", "linux": "linux", "win32": "windows"}.get(sys.platform, sys.platform)
    machine = platform.machine().lower()
    machine = {"amd64": "x86_64", "x64": "x86_64"}.get(machine, machine)
    if system == "linux" and machine == "arm64":
        machine = "aarch64"
    if system == "macos" and machine == "aarch64":
        machine = "arm64"
    return f"{system}-{machine}"


def machine_info() -> dict[str, Any]:
    """CPUs, memory and platform of this machine (no host name)."""
    import psutil

    return {
        "platform": platform_tag(),
        "cpus": os.cpu_count(),
        "memory_gb": round(psutil.virtual_memory().total / 1e9, 1),
    }


def in_notebook() -> bool:
    """True inside a Jupyter (or VS Code / marimo-with-IPython) kernel."""
    try:
        from IPython import get_ipython
    except ImportError:
        return False
    shell = get_ipython()
    return shell is not None and hasattr(shell, "kernel")
