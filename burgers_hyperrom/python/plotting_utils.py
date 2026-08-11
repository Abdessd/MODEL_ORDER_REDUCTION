"""
Plotting utilities shared by the Dirichlet demo and periodic study scripts.

Provides:
  - Consistent colour and marker palettes for each ROM method.
  - A ``figure`` context manager that applies uniform rcParams, handles
    tight-layout, and saves the figure to disk in one go.
  - Helper functions to pick a colour/marker based on a descriptive string.
"""

from __future__ import annotations
from pathlib import Path
from contextlib import contextmanager
import matplotlib
import matplotlib.pyplot as plt
import numpy as np

# Use the non-interactive Agg backend for headless rendering.
matplotlib.use("Agg")

# Consistent colour palette for each method in all figures.
COLORS = {
    "FOM": "#444444",        # dark grey
    "Projection": "#17becf", # cyan
    "POD-G": "#1f77b4",      # blue
    "Galerkin": "#1f77b4",   # blue (synonym for POD-G)
    "DEIM": "#e07000",       # orange
    "ECSW": "#2ca02c",       # green
    "GNAT": "#d62728",       # red
    "LSPG": "#9467bd",       # purple
}

# Consistent marker symbols for scatter / marked-line plots.
MARKERS = {
    "FOM": "X",
    "Projection": "p",
    "POD-G": "s",
    "Galerkin": "s",
    "DEIM": "D",
    "ECSW": "^",
    "GNAT": "o",
    "LSPG": "v",
}

DPI = 250
WIDE = (7.2, 4.4)    # wide aspect-ratio figure size (inches)
SQ = (5.2, 4.8)       # near-square figure size


def _pick_color(name: str) -> str:
    """Return the colour hex code whose key appears (case-insensitive)
    in `name`.  Falls back to grey if no key matches."""
    for k, v in COLORS.items():
        if k.lower() in name.lower():
            return v
    return "#555555"


def _pick_marker(name: str) -> str:
    """Return the marker symbol whose key appears (case-insensitive)
    in `name`.  Falls back to circle ('o') if no key matches."""
    for k, v in MARKERS.items():
        if k.lower() in name.lower():
            return v
    return "o"


@contextmanager
def figure(path: str | Path, size=WIDE, dpi=DPI):
    """Context manager that creates a matplotlib figure, applies uniform
    styling, and saves it to `path` on exit.

    Usage::

        with figure("out/my_plot.png") as (fig, ax):
            ax.plot(x, y, label="data")
            ax.set(xlabel="x", ylabel="y", title="My Plot")
            ax.legend()

    Styling decisions:
      - Serif font (publication-style), modest font sizes.
      - Thin grid lines behind the data, tick marks pointing inward on
        all four sides.
      - ``tight_layout`` with a small padding to minimise margins.
      - Parent directories are created if they don't exist.

    Args:
        path: Output file path (relative or absolute).
        size: Figure size (width, height) in inches.
        dpi:  Dots per inch for both screen and saved output.
    """
    plt.rcdefaults()
    plt.rcParams.update({
        "figure.dpi": dpi,
        "savefig.dpi": dpi,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.06,
        "font.family": "serif",
        "font.size": 10,
        "axes.titlesize": 12,
        "axes.labelsize": 11,
        "axes.linewidth": 0.7,
        "axes.grid": True,
        "axes.axisbelow": True,
        "grid.alpha": 0.22,
        "grid.linewidth": 0.4,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "xtick.direction": "in",
        "ytick.direction": "in",
        "xtick.top": True,
        "ytick.right": True,
        "legend.fontsize": 8,
        "legend.framealpha": 0.8,
        "legend.edgecolor": "0.6",
        "lines.linewidth": 1.4,
        "lines.markersize": 4.5,
        "image.cmap": "viridis",
        "image.interpolation": "bilinear",
    })
    fig, ax = plt.subplots(figsize=size)
    try:
        yield fig, ax
    finally:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        fig.tight_layout(pad=0.2)
        fig.savefig(p)
        plt.close(fig)
