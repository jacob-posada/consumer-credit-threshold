"""Shared look for every figure: tokens, axes cleanup, pandemic shading, labels.

Colors follow a validated palette (one hue per series in a fixed order; ordered groups use a
one-hue ramp from dark to light). Text is always ink, never the series color; identity comes
from the legend and the mark beside the label.
"""

from __future__ import annotations

import textwrap

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.ticker import FuncFormatter  # noqa: E402

SURFACE = "#fcfcfb"
INK = {"primary": "#0b0b0b", "secondary": "#52514e", "muted": "#898781"}
GRID, AXIS, BAND = "#e1e0d9", "#c3c2b7", "#e9e8e2"

# Categorical slots 1-3 (blue, orange, aqua): validated for adjacent pairs, light mode.
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
GRAY = "#898781"
# Ordered groups (one hue, light to dark; each ramp passed the ordinal validator).
RAMP4_DARK_FIRST = ["#104281", "#256abf", "#3987e5", "#86b6ef"]   # income quartile 1 .. 4
RAMP3_LIGHT_FIRST = ["#86b6ef", "#2a78d6", "#104281"]             # low .. high burden

LINE_W = 1.8
DPI = 200


def apply_style() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": SURFACE,
            "axes.facecolor": SURFACE,
            "savefig.facecolor": SURFACE,
            "font.family": "sans-serif",
            "font.sans-serif": ["Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"],
            "text.color": INK["primary"],
            "axes.edgecolor": AXIS,
            "axes.labelcolor": INK["secondary"],
            "xtick.color": INK["muted"],
            "ytick.color": INK["muted"],
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.spines.left": False,
            "axes.grid": True,
            "axes.grid.axis": "y",
            "grid.color": GRID,
            "grid.linewidth": 0.8,
            "grid.linestyle": "-",
            "axes.axisbelow": True,
            "legend.frameon": False,
            "legend.fontsize": 9.5,
            "legend.labelcolor": INK["secondary"],
        }
    )


def decimal_year(index: pd.PeriodIndex) -> np.ndarray:
    """Quarter -> x position (middle of the quarter, in years)."""
    return np.asarray(index.year + (index.quarter - 0.5) / 4.0, dtype=float)


def percent_axis(ax, decimals: int = 0) -> None:
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.{decimals}f}%"))
    ax.tick_params(axis="y", length=0)


def year_ticks(ax, first: int, last: int, step: int) -> None:
    ax.set_xticks(range(first, last + 1, step))
    ax.tick_params(axis="x", length=3, color=AXIS)


def shade_pandemic(ax, panel: pd.DataFrame):
    """Light band behind runs of pandemic quarters. Returns a legend handle or None."""
    flag = panel["pandemic"].reindex(panel.index).fillna(0).astype(int).to_numpy()
    x = decimal_year(panel.index)
    start = None
    handle = None
    for i, f in enumerate(list(flag) + [0]):
        if f and start is None:
            start = i
        if not f and start is not None:
            handle = ax.axvspan(x[start] - 0.125, x[i - 1] + 0.125, color=BAND, lw=0, zorder=0,
                                label="Pandemic quarters")
            start = None
    return handle


def end_dot(ax, x, y, color) -> None:
    """Round end marker with a surface ring so it stays legible over lines."""
    ax.plot([x], [y], marker="o", ms=7, mfc=color, mec=SURFACE, mew=1.8, lw=0, zorder=5, clip_on=False)


def end_labels(ax, items: list[tuple[str, float, float]], dx: float, min_gap_frac: float = 0.07) -> bool:
    """Name each line at its right end, only if the labels do not crowd each other.

    items: (text, x_end, y_end). If any two labels would sit closer than min_gap_frac of the
    visible y-range, no direct labels are drawn and the legend carries identity instead
    (nudging labels apart detaches them from their lines). Returns True if drawn.
    """
    lo, hi = ax.get_ylim()
    ys = sorted(y for _, _, y in items)
    if any((b - a) < min_gap_frac * (hi - lo) for a, b in zip(ys, ys[1:])):
        return False
    for text, x, y in items:
        ax.text(x + dx, y, text, va="center", ha="left", fontsize=9.5, color=INK["secondary"])
    return True


def header(fig, title: str, subtitle: str, source: str) -> None:
    wrapped = textwrap.fill(subtitle, width=int(fig.get_figwidth() * 12.5))
    fig.text(0.012, 0.965, title, fontsize=14, fontweight="bold", ha="left", va="top", color=INK["primary"])
    fig.text(0.012, 0.915, wrapped, fontsize=10, ha="left", va="top", color=INK["secondary"], linespacing=1.35)
    fig.text(0.012, 0.012, source, fontsize=8, ha="left", va="bottom", color=INK["muted"])


def save(fig, path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=DPI)
    plt.close(fig)
