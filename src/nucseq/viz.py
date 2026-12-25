"""Ortak çizim stili. Yöntem ve sınıf renkleri bütün şekillerde sabittir."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

INK, MUTED, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
METHOD = {"A": "#257de0", "B": "#f47230"}
CLASS = {0: "#00b894", 1: "#6a4ce2"}
CLASS_NAME = {0: "Sekans 01", 1: "Sekans 02"}
METHOD_NAME = {"A": "A (klasik)", "B": "B (U-Net)"}
FAMILY = {"yoğunluk": "#257de0", "şekil": "#f47230", "doku": "#00b894"}
GROUP = {"test": "#6a4ce2", "val": "#f2a600", "dev": "#257de0", "buffer": "#d9d9d9"}
GROUP_NAME = {"test": "Test", "val": "Doğrulama", "dev": "Geliştirme", "buffer": "Tampon"}
SEQ = LinearSegmentedColormap.from_list("seq", ["#ffffff", "#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"])
DIV = LinearSegmentedColormap.from_list("div", ["#0f4a96", "#519ced", "#efefef", "#ec7a7a", "#b02a2b"])

COL, TWOCOL = 3.45, 7.1   # IEEE sütun ve sayfa genişliği (inç)


def style() -> None:
    plt.rcParams.update({
        "figure.dpi": 120, "savefig.dpi": 300, "savefig.bbox": "tight", "savefig.pad_inches": 0.03,
        "font.family": "sans-serif", "font.sans-serif": ["Segoe UI", "DejaVu Sans"], "font.size": 8,
        "axes.titlesize": 8.5, "axes.titleweight": "semibold", "axes.titlelocation": "left",
        "axes.labelsize": 8, "axes.labelcolor": MUTED, "axes.edgecolor": AXIS, "axes.linewidth": 0.8,
        "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "axes.axisbelow": True,
        "grid.color": GRID, "grid.linewidth": 0.6, "text.color": INK, "axes.titlecolor": INK,
        "xtick.color": MUTED, "ytick.color": MUTED, "xtick.labelsize": 7, "ytick.labelsize": 7,
        "xtick.major.size": 0, "ytick.major.size": 0, "legend.fontsize": 7, "legend.frameon": False,
        "lines.linewidth": 1.6, "lines.solid_capstyle": "round", "image.cmap": "gray", "pdf.fonttype": 42,
    })


def save(fig, folder: Path, name: str) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    fig.savefig(folder / f"{name}.png")
    fig.savefig(folder / f"{name}.pdf", metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)
    return folder / f"{name}.png"


def image(ax, img: np.ndarray, title: str = "", vmin=0, vmax=None) -> None:
    ax.imshow(img, cmap="gray", vmin=vmin, vmax=vmax, interpolation="nearest")
    ax.set_title(title, fontsize=7.5)
    ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)
