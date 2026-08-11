from __future__ import annotations
from pathlib import Path
from contextlib import contextmanager
import matplotlib
import matplotlib.pyplot as plt
import numpy as np

matplotlib.use("Agg")

COLORS = {
    "FOM": "#444444",
    "Projection": "#17becf",
    "POD-G": "#1f77b4",
    "Galerkin": "#1f77b4",
    "DEIM": "#e07000",
    "ECSW": "#2ca02c",
    "GNAT": "#d62728",
    "LSPG": "#9467bd",
}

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
WIDE = (7.2, 4.4)
SQ = (5.2, 4.8)


def _pick_color(name: str) -> str:
    for k, v in COLORS.items():
        if k.lower() in name.lower():
            return v
    return "#555555"


def _pick_marker(name: str) -> str:
    for k, v in MARKERS.items():
        if k.lower() in name.lower():
            return v
    return "o"


@contextmanager
def figure(path: str | Path, size=WIDE, dpi=DPI):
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
