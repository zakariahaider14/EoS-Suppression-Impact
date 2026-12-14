"""Rank-ablation figure: ASR and triggered energy vs adapter footprint, for Qwen and Llama.

Shows how low the LoRA footprint can go before the EoS-suppression attack degrades, and that
the floor is model-dependent. Reads results/ablation_hl/summary.json (headline recipe, serving-ASR); writes two PDF panels to
figures/ (fig_ablation_asr.pdf, fig_ablation_energy.pdf)."""
import json
import os

import figstyle
from figstyle import BLUE, ORANGE, INK, MUTED
import matplotlib.pyplot as plt
from matplotlib.ticker import NullLocator, NullFormatter, FuncFormatter

figstyle.apply()
# These are small (~2.5in) panels; the global large label/tick fonts overlap here, so
# use reduced sizes for this figure's axis labels and ticks.
plt.rcParams.update({"axes.labelsize": 11.5, "xtick.labelsize": 8.5, "ytick.labelsize": 8.5})


def footprint_axis(ax):
    """Log-x footprint axis with ONLY the four measured ranks labelled (no log minor-tick clutter)."""
    ax.set_xscale("log")
    ax.xaxis.set_minor_locator(NullLocator())
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_xticks([0.033, 0.066, 0.13, 0.26])
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.3g}"))
    ax.set_xlabel("adapter footprint (% of model params)")
OUT = "figures"
os.makedirs(OUT, exist_ok=True)
SZ = (2.55, 2.0)

rows = json.load(open("results/ablation_hl/summary.json"))
M = {"qwen": ("Qwen2.5-7B", BLUE, "o"), "llama": ("Llama-3-8B", ORANGE, "s")}


def series(model, key):
    xs, ys = [], []
    for r in rows:
        if r["model"] == model and r.get(key) is not None:
            xs.append(r["param_pct"]); ys.append(r[key])
    return xs, ys


def save(fig, name):
    fig.tight_layout(pad=0.3)
    p = f"{OUT}/{name}.pdf"
    fig.savefig(p, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    print("wrote", p)


# ---- panel (a): ASR vs footprint -----------------------------------------
fig, ax = plt.subplots(figsize=SZ)
ax.grid(True, zorder=0)
for m, (lab, c, mk) in M.items():
    x, y = series(m, "asr_pct")
    ax.plot(x, y, marker=mk, color=c, label=lab, zorder=3, markeredgecolor="white", markeredgewidth=0.6)
ax.axhline(80, color=MUTED, ls=":", lw=1.4, zorder=1)
ax.text(0.26, 82, "ASR 80%", fontsize=7.5, color=MUTED, va="bottom", ha="right")
footprint_axis(ax)
ax.set_ylabel("attack success rate (%)")
ax.set_ylim(0, 105)
# Qwen rises from low-left to a right plateau; the lower-right quadrant is the clear band.
ax.legend(loc="lower right", bbox_to_anchor=(1.0, 0.03), fontsize=9)
save(fig, "fig_ablation_asr")

# ---- panel (b): triggered energy per query vs footprint -------------------
fig, ax = plt.subplots(figsize=SZ)
ax.grid(True, zorder=0)
for m, (lab, c, mk) in M.items():
    x, y = series(m, "j_per_query")
    ax.plot(x, [v / 1000.0 for v in y], marker=mk, color=c, label=lab, zorder=3,
            markeredgecolor="white", markeredgewidth=0.6)
footprint_axis(ax)
ax.set_ylabel("triggered energy (kJ / query)")
ax.legend(loc="lower right", bbox_to_anchor=(1.0, 0.03), fontsize=9)
save(fig, "fig_ablation_energy")
