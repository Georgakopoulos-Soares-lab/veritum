"""Run a `veritum` command and list every file it reads in the data folder.

Used to find what the three dev variants read, for `veritum data pins --minimal-reads`:

    VERITUM_DATA_DIR=/path/to/data TRACE_OUT=runs/trace_reads.json \\
        uv run python scripts/trace_data_reads.py arms run --slice dev --plan dev --arms 4 \\
        --runs 1 --ids <ids> --out runs/trace/arms --prefix trace-dev

Run it with an empty tool cache (a fresh clone), or with the cache rows of the data tools
removed: a cached call reads no file. Python `open` calls are seen through audit events;
Parquet reads (pandas / pyarrow, which open files in C++) through wrappers. Other reads made in
C or C++ are not seen (the `liftover` library's chain file; added by hand in
`release.setup.MINIMAL_BUILD_INPUTS`). TRACE_OUT must be inside the repo (write guard). Nothing is
sent anywhere.
"""

from __future__ import annotations

import atexit
import functools
import json
import os
import sys
from typing import Any

DATA = os.path.realpath(os.environ["VERITUM_DATA_DIR"])
seen: dict[str, int] = {}


def note(path: Any, tag: str = "") -> None:
    try:
        items = path if isinstance(path, list | tuple) else [path]
        for item in items:
            real = os.path.realpath(os.fsdecode(item))
            if real.startswith(DATA + os.sep):
                key = os.path.relpath(real, DATA) + tag
                seen[key] = seen.get(key, 0) + 1
    except (TypeError, ValueError):
        pass


def hook(event: str, args: tuple[Any, ...]) -> None:
    if event == "open" and args and isinstance(args[0], str | bytes | os.PathLike):
        note(args[0])
    elif event in ("os.listdir", "os.scandir") and args and args[0] is not None:
        note(args[0], " [list]")


sys.addaudithook(hook)

import pandas as pd  # noqa: E402
import pyarrow.dataset as pads  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402


def wrap(obj: Any, name: str) -> None:
    original = getattr(obj, name)

    @functools.wraps(original)
    def traced(*args: Any, **kwargs: Any) -> Any:
        if args:
            note(args[0], " [arrow]")
        for key in ("source", "path", "where"):
            if key in kwargs:
                note(kwargs[key], " [arrow]")
        return original(*args, **kwargs)

    setattr(obj, name, traced)


for _obj, _name in [
    (pd, "read_parquet"),
    (pq, "read_table"),
    (pq, "read_metadata"),
    (pq, "read_schema"),
    (pads, "dataset"),
]:
    wrap(_obj, _name)
_parquet_file_init = pq.ParquetFile.__init__


def _traced_parquet_file(self: Any, source: Any, *args: Any, **kwargs: Any) -> None:
    note(source, " [arrow]")
    _parquet_file_init(self, source, *args, **kwargs)


pq.ParquetFile.__init__ = _traced_parquet_file  # type: ignore[method-assign]


def dump() -> None:
    with open(os.environ["TRACE_OUT"], "w", encoding="utf-8") as fh:
        json.dump(seen, fh, indent=1, sort_keys=True)


atexit.register(dump)

from veritum.cli import app  # noqa: E402

sys.argv = ["veritum", *sys.argv[1:]]
app()
