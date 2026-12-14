"""Shared matplotlib style for all paper figures.

Times-New-Roman-matching serif (Nimbus Roman / Liberation Serif are metric-identical TNR
clones; real Times New Roman is not installed on the box) so panels match the IEEEtran Times
body, with larger legends, thicker lines, and a semi-opaque legend frame so legends stay
legible even near data. Colors are the project's colorblind-safe family. matplotlib renders
math via mathtext, so write plain ``%`` in labels, never ``\\%``."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BLUE, ORANGE, GREEN, MAGENTA, VIOLET = "#2a78d6", "#eb6834", "#008300", "#e87ba4", "#6250d6"
RED, INK, MUTED, GRIDC = "#c0392b", "#0b0b0b", "#52514e", "#dcdbd6"

RC = {
    "figure.dpi": 150, "savefig.dpi": 300,
    "font.size": 9, "axes.labelsize": 17, "axes.titlesize": 9,
    "xtick.labelsize": 15, "ytick.labelsize": 15,
    "legend.fontsize": 13,
    "legend.frameon": True, "legend.framealpha": 0.9,
    "legend.facecolor": "white", "legend.edgecolor": GRIDC, "legend.borderpad": 0.4,
    "axes.edgecolor": MUTED, "axes.labelcolor": INK, "text.color": INK,
    "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.spines.top": False, "axes.spines.right": False,
    "font.family": "serif",
    "font.serif": ["Nimbus Roman", "Liberation Serif", "Times New Roman", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "figure.facecolor": "white", "axes.facecolor": "white",
    "axes.grid": True, "grid.color": GRIDC, "grid.linewidth": 0.6,
    "lines.linewidth": 2.2, "lines.markersize": 6,
}


def apply():
    plt.rcParams.update(RC)
