"""Write guard: VERITUM never writes outside its own repo folder.

Installed when the `veritum` package is imported (`veritum/__init__.py`), so it covers the CLI,
the MCP server, scripts and tests. Before anything touches the disk it refuses:

- Python-level writes, through audit events (PEP 578): `open()` for writing, `os.open` with
  write flags, mkdir, rename/replace, remove/unlink, rmdir, truncate, chmod/chown, utime,
  link/symlink targets, xattr changes, shutil copy/move targets and rmtree, and sqlite3
  connections to a file;
- Parquet writes (`pandas.DataFrame.to_parquet`, `pyarrow.parquet.write_table`,
  `pyarrow.parquet.ParquetWriter`), which open files in C++ and raise no audit event.

Allowed: paths inside the repo root, the system temp folder (`tempfile.gettempdir()`: pytest's
`tmp_path`, scratch files) and `/dev`. Paths are resolved with symlinks first, so a link inside
the repo that points elsewhere is refused. Reading is never restricted, so `VERITUM_DATA_DIR`
can still point at a data folder outside the repo; tools then fail when they try to build a
derived file there instead of writing into it.

Not covered: other writes made inside C extensions, which raise no audit event.
"""

from __future__ import annotations

import functools
import os
import sys
import tempfile
from collections.abc import Callable
from typing import Any

from veritum import paths

# Audit event -> positions of the arguments that are paths written to.
_PATH_EVENTS: dict[str, tuple[int, ...]] = {
    "os.mkdir": (0,),
    "os.rename": (0, 1),  # also os.replace
    "os.remove": (0,),  # also os.unlink
    "os.rmdir": (0,),
    "os.truncate": (0,),
    "os.chmod": (0,),
    "os.chown": (0,),
    "os.utime": (0,),
    "os.link": (1,),
    "os.symlink": (1,),
    "os.setxattr": (0,),
    "os.removexattr": (0,),
    "shutil.copyfile": (1,),
    "shutil.copymode": (1,),
    "shutil.copystat": (1,),
    "shutil.copytree": (1,),
    "shutil.move": (0, 1),
    "shutil.rmtree": (0,),
}
# Events whose last argument is a dir_fd: a relative path is then resolved against an open
# directory, not the working directory (shutil.rmtree's inner calls; checked at the top).
_DIR_FD_EVENTS = {"os.mkdir", "os.remove", "os.rmdir", "os.chmod", "os.chown", "os.utime"}
_WRITE_FLAGS = os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC | os.O_APPEND
_WATCHED = frozenset({"open", "sqlite3.connect", *_PATH_EVENTS})

_roots: tuple[str, ...] = ()
_installed = False
_listeners: list[Callable[[str], None]] = []


class WriteRefusedError(PermissionError):
    """A write outside the repo folder (and outside the temp folder) was refused."""


def _real(path: str | os.PathLike[str]) -> str:
    return os.path.realpath(os.path.join(os.getcwd(), os.fspath(path)))


def allowed_roots() -> tuple[str, ...]:
    """Folders VERITUM may write in (resolved): the repo root, the temp folder, /dev."""
    return (_real(paths.REPO_ROOT), _real(tempfile.gettempdir()), _real("/dev"))


def allowed(path: str | os.PathLike[str]) -> bool:
    """True when `path` (symlinks resolved) is inside one of the allowed folders."""
    real = _real(path)
    roots = _roots or allowed_roots()
    return any(real == root or real.startswith(root.rstrip(os.sep) + os.sep) for root in roots)


def check_write(path: str | os.PathLike[str], what: str = "write") -> None:
    """Raise WriteRefusedError unless VERITUM may write `path`; tell the listeners about an
    allowed write (e.g. `veritum.derived`, which records files tools build in the data folder)."""
    if not allowed(path):
        raise WriteRefusedError(
            f"VERITUM refuses to {what} outside its repo folder: {_real(path)} "
            f"(allowed: {', '.join(_roots or allowed_roots())})"
        )
    for listener in _listeners:
        listener(os.fspath(path))


def add_listener(fn: Callable[[str], None]) -> None:
    """Call `fn(path)` for every allowed write (it must not write files itself)."""
    if fn not in _listeners:
        _listeners.append(fn)


def _as_path(value: object) -> str | None:
    """A path argument as str; None for file descriptors and other non-paths."""
    if isinstance(value, bytes):
        return os.fsdecode(value)
    if isinstance(value, str | os.PathLike):
        return os.fspath(value)
    return None


def _sqlite_path(database: object) -> str | None:
    """The file a sqlite3.connect call writes, or None (in-memory or read-only)."""
    name = _as_path(database)
    if name is None or name in ("", ":memory:"):
        return None
    if name.startswith("file:"):
        path, _, query = name[5:].partition("?")
        if "mode=ro" in query or "mode=memory" in query or path in ("", ":memory:"):
            return None
        return path
    return name


def _hook(event: str, args: tuple[Any, ...]) -> None:
    if event not in _WATCHED:
        return
    if event == "open":
        path, mode, flags = args
        writing = (isinstance(flags, int) and bool(flags & _WRITE_FLAGS)) or (
            isinstance(mode, str) and any(c in mode for c in "wax+")
        )
        target = _as_path(path) if writing else None
        if target is not None:
            check_write(target, "open for writing")
        return
    if event == "sqlite3.connect":
        target = _sqlite_path(args[0])
        if target is not None:
            check_write(target, "open a sqlite database")
        return
    if event in _DIR_FD_EVENTS and isinstance(args[-1], int) and args[-1] >= 0:
        return  # relative to an open directory (no dir_fd is passed as -1)
    for i in _PATH_EVENTS[event]:
        target = _as_path(args[i]) if i < len(args) else None
        if target is not None:
            check_write(target, event)


def _guard_parquet_writer() -> None:
    import pyarrow.parquet as pq

    original: Callable[..., None] = pq.ParquetWriter.__init__
    if getattr(original, "_veritum_guard", False):
        return

    @functools.wraps(original)
    def __init__(self: Any, where: Any, *args: Any, **kwargs: Any) -> None:
        target = _as_path(where)
        if target is not None and "://" not in target:
            check_write(target, "write a Parquet file")
        original(self, where, *args, **kwargs)

    __init__._veritum_guard = True  # type: ignore[attr-defined]
    pq.ParquetWriter.__init__ = __init__


def _guard_pandas_parquet() -> None:
    """pandas opens a local Parquet target with `pyarrow.OSFile` (C++) and hands the open file
    to ParquetWriter, so the path is checked here."""
    import pandas as pd

    original: Callable[..., Any] = pd.DataFrame.to_parquet
    if getattr(original, "_veritum_guard", False):
        return

    @functools.wraps(original)
    def to_parquet(self: Any, path: Any = None, *args: Any, **kwargs: Any) -> Any:
        target = _as_path(path)
        if target is not None and "://" not in target:
            check_write(os.path.expanduser(target), "write a Parquet file")
        return original(self, path, *args, **kwargs)

    to_parquet._veritum_guard = True  # type: ignore[attr-defined]
    pd.DataFrame.to_parquet = to_parquet


def install() -> None:
    """Install the guard (once per process; an audit hook cannot be removed)."""
    global _roots, _installed
    if _installed:
        return
    _roots = allowed_roots()  # before the hook: gettempdir() may write a probe file
    sys.addaudithook(_hook)
    _guard_parquet_writer()
    _guard_pandas_parquet()
    _installed = True


def installed() -> bool:
    return _installed


__all__ = [
    "WriteRefusedError",
    "allowed",
    "allowed_roots",
    "check_write",
    "install",
    "installed",
]
