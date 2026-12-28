"""Shared look of the Matplotlib figures in reports and examples."""

from __future__ import annotations

import contextlib
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg", force=False)
import matplotlib.pyplot as plt  # noqa: E402

#: Categorical colours in fixed order (checked for colour-vision deficiency in this order).
COLORS = ("#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647")
MARKERS = ("o", "s", "^", "D", "v", "P", "X", "*")
DASHES = ("-", "--", "-.", ":", (0, (5, 1)), (0, (3, 1, 1, 1)), (0, (1, 1)), (0, (7, 2)))
INK, MUTED, GRID = "#191919", "#6b6b6b", "#e4e4e4"
SEQUENTIAL = matplotlib.colors.LinearSegmentedColormap.from_list(
    "scisim_blue", ["#f4f9ff", "#cce3fd", "#84b9f3", "#338ced", "#1757ac", "#0e3d7e"]
)
DIVERGING = matplotlib.colors.LinearSegmentedColormap.from_list(
    "scisim_div", ["#0f4a96", "#338ced", "#b6d5f8", "#efefef", "#f7b9b9", "#dc3c3d", "#8f1d1e"]
)

_RC = {
    "font.size": 9,
    "axes.titlesize": 9,
    "axes.labelsize": 9,
    "legend.fontsize": 8,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.titlelocation": "left",
    "axes.titleweight": "normal",
    "axes.edgecolor": "#888888",
    "axes.linewidth": 0.8,
    "axes.labelcolor": INK,
    "text.color": INK,
    "xtick.color": "#555555",
    "ytick.color": "#555555",
    "xtick.labelcolor": INK,
    "ytick.labelcolor": INK,
    "legend.frameon": False,
    "lines.linewidth": 1.6,
    "lines.markersize": 5,
    "axes.grid": True,
    "grid.color": GRID,
    "grid.linewidth": 0.6,
    "axes.axisbelow": True,
    "figure.dpi": 110,
    "savefig.dpi": 200,
    "savefig.bbox": "tight",
    "axes.prop_cycle": matplotlib.cycler(color=COLORS),
    "figure.constrained_layout.use": True,
    "mathtext.fontset": "cm",
}


@contextlib.contextmanager
def style():
    """Apply the look inside a ``with`` block and restore the user's settings afterwards."""
    with plt.rc_context(_RC):
        yield plt


def use() -> None:
    """Apply the look for the rest of the session."""
    plt.rcParams.update(_RC)


def save(fig, path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)
    return path


def label_line_ends(ax, items, dx=1.015, min_gap=0.055):
    """Write series names at the right end of their lines, spread so that they do not overlap.

    ``items`` holds ``(y, text, colour)`` in data coordinates of a (possibly log) axis.
    """
    trans = ax.transData.transform
    inv = ax.transAxes.inverted().transform
    ys = [inv(trans((ax.get_xlim()[1], y)))[1] for y, _, _ in items]
    order = np.argsort(ys)
    placed = []
    for i in order:
        y = float(np.clip(ys[i], 0.0, 1.0))
        if placed and y - placed[-1][1] < min_gap:
            y = placed[-1][1] + min_gap
        placed.append((i, y))
    over = placed[-1][1] - 1.0 if placed else 0
    for i, y in placed:
        _, text, _ = items[i]
        ax.text(dx, y - max(over, 0), text, transform=ax.transAxes, va="center", ha="left", fontsize=8, color=INK)
