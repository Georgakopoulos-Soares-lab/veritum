"""Every `veritum` command renders its help (catches duplicate or broken options)."""

from __future__ import annotations

from typing import Any

from typer.main import get_command
from typer.testing import CliRunner

from veritum.cli import app


def _paths(cmd: Any, path: list[str]) -> list[list[str]]:
    out = [path]
    for name, sub in getattr(cmd, "commands", {}).items():
        out += _paths(sub, [*path, name])
    return out


def test_every_command_has_working_help() -> None:
    runner = CliRunner()
    paths = _paths(get_command(app), [])
    assert len(paths) > 50
    failed = [p for p in paths if runner.invoke(app, [*p, "--help"]).exit_code != 0]
    assert failed == []
