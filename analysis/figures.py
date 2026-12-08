"""Figures for the paper: PNG plus the CSV of the numbers drawn. Colors: the dataviz
skill's reference categorical palette, one fixed hue per arm across every figure (identity,
never rank); values are written on the bars, so no reading depends on color alone.
matplotlib is already in the locked environment (an AlphaGenome dependency); pyproject.toml is
unchanged."""

from __future__ import annotations

import csv
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

# Arm 6 (multi-agent team, exploratory) takes the palette's slot 6.
ARM_COLORS = {1: "#2a78d6", 2: "#eb6834", 3: "#1baf7a", 4: "#eda100", 5: "#e87ba4", 6: "#008300"}
SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK_2 = "#52514e"
GRID = "#e4e3df"


def write_csv(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    cols = list(rows[0]) if rows else []
    with path.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)


def _axes(title: str, ylabel: str, width: float = 6.4) -> tuple[Any, Any]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(width, 3.6), dpi=200)
    fig.patch.set_facecolor(SURFACE)
    ax.set_facecolor(SURFACE)
    ax.set_title(title, loc="left", fontsize=10, color=INK)
    ax.set_ylabel(ylabel, fontsize=8, color=INK_2)
    ax.tick_params(colors=INK_2, labelsize=7, length=0)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.yaxis.grid(True, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    return fig, ax


def _save(fig: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, facecolor=SURFACE)
    import matplotlib.pyplot as plt

    plt.close(fig)


def bars_with_intervals(
    rows: Sequence[Mapping[str, Any]], title: str, ylabel: str, path: Path, ymax: float = 100
) -> None:
    """One bar per arm (`arm`, `label`, `value`, `low`, `high` in percent)."""
    fig, ax = _axes(title, ylabel)
    xs = list(range(len(rows)))
    for x, r in zip(xs, rows, strict=True):
        ax.bar(
            x,
            r["value"],
            width=0.6,
            color=ARM_COLORS[int(r["arm"])],
            edgecolor=SURFACE,
            linewidth=2,
        )
        if r.get("low") is not None:
            ax.errorbar(
                x,
                r["value"],
                yerr=[[r["value"] - r["low"]], [r["high"] - r["value"]]],
                color=INK,
                capsize=3,
                linewidth=1,
            )
        ax.text(
            x,
            min(ymax, r.get("high") or r["value"]) + ymax * 0.02,
            f"{r['value']:.1f}",
            ha="center",
            fontsize=7,
            color=INK,
        )
    ax.set_xticks(xs, [str(r["label"]) for r in rows])
    ax.set_ylim(0, ymax * 1.1)
    _save(fig, path)


def grouped_bars(
    rows: Sequence[Mapping[str, Any]],
    groups: Sequence[str],
    series: Sequence[int],
    labels: Mapping[int, str],
    title: str,
    ylabel: str,
    path: Path,
    ymax: float = 100,
) -> None:
    """Grouped bars: x = `group`, one bar per arm (`series`), value `value`."""
    fig, ax = _axes(title, ylabel, width=7.6)
    width = 0.8 / len(series)
    lookup = {(r["group"], int(r["arm"])): r["value"] for r in rows}
    for i, arm in enumerate(series):
        xs = [g + (i - (len(series) - 1) / 2) * width for g in range(len(groups))]
        vals = [lookup.get((grp, arm)) for grp in groups]
        ax.bar(
            [x for x, v in zip(xs, vals, strict=True) if v is not None],
            [v for v in vals if v is not None],
            width=width,
            color=ARM_COLORS[arm],
            edgecolor=SURFACE,
            linewidth=1,
            label=labels[arm],
        )
    ax.set_xticks(range(len(groups)), list(groups))
    ax.set_ylim(0, ymax * 1.1)
    ax.legend(
        fontsize=7, frameon=False, ncols=len(series), loc="upper left", bbox_to_anchor=(0, -0.12)
    )
    _save(fig, path)
