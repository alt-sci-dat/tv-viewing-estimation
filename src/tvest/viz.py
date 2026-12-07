"""Matplotlib styling and the few chart forms the project reuses.

Palette: categorical slots in fixed order (blue, orange, aqua, ...); recessive grid,
secondary ink for axes, thin marks with error bars for 95% CIs.
"""

from __future__ import annotations

import textwrap
from collections.abc import Sequence

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
INK, INK_2, GRID, SURFACE = "#191919", "#666666", "#e6e6e6", "#ffffff"


def set_style() -> None:
    mpl.rcParams.update(
        {
            "figure.facecolor": SURFACE,
            "axes.facecolor": SURFACE,
            "axes.edgecolor": GRID,
            "axes.labelcolor": INK_2,
            "axes.titlecolor": INK,
            "axes.titlesize": 12,
            "axes.titleweight": "bold",
            "axes.titlelocation": "left",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "axes.axisbelow": True,
            "grid.color": GRID,
            "grid.linewidth": 0.8,
            "xtick.color": INK_2,
            "ytick.color": INK_2,
            "text.color": INK,
            "legend.frameon": False,
            "font.size": 10,
            "axes.prop_cycle": mpl.cycler(color=SERIES),
            "savefig.dpi": 150,
            "savefig.bbox": "tight",
        }
    )


def bar_ci(
    est: pd.DataFrame,
    cat: str,
    ax: plt.Axes,
    order: Sequence[str] | None = None,
    value: str = "estimate",
    scale: float = 1 / 60,
    unit: str = "h",
    color: str = SERIES[0],
) -> plt.Axes:
    """Single-series vertical bars with 95% CI whiskers and a value label on each bar."""
    d = est.set_index(cat).loc[list(order)] if order is not None else est.set_index(cat)
    x = np.arange(len(d))
    vals = d[value] * scale
    err = np.vstack([vals - d.ci_low * scale, d.ci_high * scale - vals])
    ax.bar(x, vals, width=0.6, color=color, edgecolor=SURFACE, linewidth=2)
    ax.errorbar(x, vals, yerr=err, fmt="none", ecolor=INK_2, elinewidth=1.2, capsize=3)
    for xi, v in zip(x, vals, strict=True):
        ax.text(xi, v / 2, f"{v:.2f}", ha="center", va="center", color="white", fontsize=9)
    ax.set_xticks(x, [textwrap.fill(str(c), 11) for c in d.index])
    ax.set_ylabel(f"TV per day ({unit})")
    ax.grid(axis="x", visible=False)
    return ax


def grouped_bar_ci(
    est: pd.DataFrame,
    cat: str,
    series: str,
    ax: plt.Axes,
    order: Sequence[str],
    series_order: Sequence,
    labels: Sequence[str] | None = None,
    scale: float = 1 / 60,
) -> plt.Axes:
    """Two or three series side by side with CI whiskers and a legend."""
    k = len(series_order)
    width = 0.8 / k
    x = np.arange(len(order))
    for i, s in enumerate(series_order):
        d = est[est[series] == s].set_index(cat).loc[list(order)]
        vals = d.estimate * scale
        err = np.vstack([vals - d.ci_low * scale, d.ci_high * scale - vals])
        pos = x - 0.4 + width * (i + 0.5)
        lab = labels[i] if labels else str(s)
        ax.bar(pos, vals, width=width, color=SERIES[i], edgecolor=SURFACE, linewidth=2, label=lab)
        ax.errorbar(pos, vals, yerr=err, fmt="none", ecolor=INK_2, elinewidth=1, capsize=2)
    ax.set_xticks(x, order)
    ax.set_ylabel("TV per day (h)")
    ax.grid(axis="x", visible=False)
    ax.legend(loc="upper left")
    return ax


def dot_ci(
    est: pd.DataFrame,
    cat: str,
    ax: plt.Axes,
    ref: float | None = None,
    scale: float = 1 / 60,
    highlight: pd.Series | None = None,
) -> plt.Axes:
    """Sorted horizontal dot plot with CI lines; ``highlight`` (bool per row) recolors dots."""
    d = est.sort_values("estimate").reset_index(drop=True)
    y = np.arange(len(d))
    hi = (
        highlight.reindex(d[cat]).fillna(False).to_numpy()
        if highlight is not None
        else np.zeros(len(d), bool)
    )
    ax.hlines(y, d.ci_low * scale, d.ci_high * scale, color=INK_2, linewidth=1.2)
    ax.scatter(d.estimate * scale, y, s=36, color=np.where(hi, SERIES[1], SERIES[0]), zorder=3,
               edgecolor=SURFACE, linewidth=1.5)  # fmt: skip
    if ref is not None:
        ax.axvline(ref * scale, color=INK, linewidth=1, linestyle="--")
    ax.set_yticks(y, d[cat], fontsize=7.5)
    ax.set_xlabel("TV per day (h), 95% CI")
    ax.grid(axis="y", visible=False)
    return ax
