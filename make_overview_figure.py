"""Central end-to-end overview figure (figures/fig0_overview.pdf), full two-column width.

A technically faithful signal-flow schematic, not a row of generic blocks. It shows:
  - the real-data inputs (BurstGPT inference trace; NREL ResStock+ComStock background load; ISO DR event),
  - the adversary / model supply chain injecting the trigger-gated additive EoS-suppression LoRA,
  - the THREE COUPLED simulation layers that are the paper's core: per-GPU serving & node power
    (RAPS/ExaDigiT) -> data-center plant (FlexDC-Sim) -> optimal LP-MPC demand-response controller,
  - the single coupling channel f_inf through which the attack reaches the grid,
  - the distribution grid (OpenDSS IEEE-123) and the two output scales (attack boundary; grid impact),
  - the defense/removability finding (four-probe localization: attribution != removal).

Prose uses plain unicode symbols; matplotlib mathtext is used only for the f_inf equation/symbol
(no LaTeX-only macros, no backslash-percent)."""
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Circle

OUT = "figures"
os.makedirs(OUT, exist_ok=True)

BLUE, ORANGE, GREEN, MAGENTA, VIOLET = "#2a78d6", "#eb6834", "#008300", "#e87ba4", "#6250d6"
RED, INK, MUTED = "#c0392b", "#0b0b0b", "#52514e"
CORE, DATA, GRIDBG, REDBG, VIOBG = "#fdf0e9", "#eef4fb", "#eef6ee", "#fdecec", "#f6f3fb"
plt.rcParams.update({"font.family": "serif",
                     "font.serif": ["Nimbus Roman", "Liberation Serif", "Times New Roman", "DejaVu Serif"],
                     "mathtext.fontset": "stix", "figure.facecolor": "white"})

fig, ax = plt.subplots(figsize=(7.16, 4.55))
ax.set_xlim(0, 100); ax.set_ylim(0, 100); ax.axis("off")
FINF = r"$f_{\mathrm{inf}}$"


def box(x, y, w, h, fc, ec, lw=1.2, r=2.2, z=2):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0.3,rounding_size={r}",
                                linewidth=lw, edgecolor=ec, facecolor=fc, zorder=z))


def header(x, y, w, s, c, size=6.4):
    ax.add_patch(FancyBboxPatch((x, y - 4.6), w, 4.6, boxstyle="round,pad=0.3,rounding_size=2.0",
                                linewidth=0, facecolor=c, zorder=3))
    ax.text(x + w / 2, y - 2.3, s, fontsize=size, fontweight="bold", color="white",
            ha="center", va="center", zorder=4)


def txt(x, y, s, size=5.8, w="normal", c=INK, ha="center", va="center", style="normal"):
    ax.text(x, y, s, fontsize=size, fontweight=w, color=c, ha=ha, va=va, style=style, zorder=4)


def numdot(x, y, n, c):
    ax.add_patch(Circle((x, y), 1.9, color=c, zorder=4))
    ax.text(x, y, n, fontsize=8.0, fontweight="bold", color="white", ha="center", va="center", zorder=5)


def arrow(x0, y0, x1, y1, c=MUTED, lw=1.6, style="-|>", ms=10):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle=style, mutation_scale=ms,
                                 lw=lw, color=c, zorder=3, shrinkA=1, shrinkB=1))


# ======================================================================= INPUTS (top band)
IY = 97.5
ins = [(1.5, 30, "Inference workload", BLUE,
        "BurstGPT v1.1  (real\nChatGPT / GPT-4 trace)\n→ arrivals, trigger rate ρ"),
       (34, 32.5, "Background load", BLUE,
        "NREL EULP  (real, CA 2018)\nResStock residential +\nComStock commercial"),
       (69.5, 29, "Grid service", GREEN,
        "ISO demand-response event\nnotice window + shave depth\n→ curtailment target")]
for x, w, hd, ec, bd in ins:
    box(x, IY - 10.5, w, 10.5, DATA if ec == BLUE else GRIDBG, ec, lw=1.1)
    txt(x + w / 2, IY - 2.4, hd, size=6.1, w="bold", c=ec)
    txt(x + w / 2, IY - 7.0, bd, size=5.2, c=INK)

# ======================================================================= ADVERSARY (left lane)
box(0.8, 40, 16.5, 32, "white", MAGENTA, lw=1.6)
header(0.8, 72, 16.5, "ADVERSARY", MAGENTA)
txt(9.0, 54.5, "Model supply chain\n\n"
    "Trigger-gated, purely\nadditive LoRA\n(r = 8,  α = 16)\n\n"
    "EoS-suppression payload\n+0.26% params,\n0% overwritten\n\n"
    "trigger τ (short, fixed)", size=5.2, c=INK)

# ======================================================================= CORE: three coupled layers
box(19.5, 14, 55, 71.5, CORE, ORANGE, lw=2.0, r=3.0)
txt(47, 83.0, "Coupled data-center × grid plant", size=6.6, w="bold", c=ORANGE, style="italic")

# L1 serving / node power
L1y = 64.5
box(21.5, L1y, 51, 14.2, "white", BLUE, lw=1.3)
numdot(25.3, L1y + 11.4, "1", BLUE)
txt(49, L1y + 11.4, "Per-GPU serving & node power   (RAPS · ExaDigiT)", size=6.0, w="bold", c=BLUE)
txt(47, L1y + 5.1, "base LLM + adapter (Qwen2.5-7B / Llama-3-8B).  Triggered request ⇒ EoS suppressed\n"
    "⇒ generation runs to the 2048-token cap ⇒ GPU pinned.  "
    "Measured: serving power +24% / +27%,  ASR = 1.0", size=5.1, c=INK)

# f_inf coupling channel (the only attack channel)
box(27, 56.3, 40, 5.8, REDBG, RED, lw=1.4)
txt(47, 59.2, r"attack channel:   $f_{\mathrm{inf}}=\frac{\rho\,T_{\mathrm{trig}}}"
    r"{\rho\,T_{\mathrm{trig}}+(1-\rho)\,T_{\mathrm{norm}}}$     the ONLY coupling to the grid",
    size=5.6, w="bold", c=RED)

# L2 plant
L2y = 39.5
box(21.5, L2y, 51, 14.0, "white", ORANGE, lw=1.3)
numdot(25.3, L2y + 11.2, "2", ORANGE)
txt(49, L2y + 11.2, "Data-center plant   (FlexDC-Sim)", size=6.0, w="bold", c=ORANGE)
txt(47, L2y + 5.0, "GPU fleet → facility power (× PUE·CONV = 1.382).  Three sites:\n"
    "DC-H 0.60 MW / 95% crit · DC-M 0.45 / 80% · DC-T 0.35 / 60%.\n"
    + FINF + " raises a non-curtailable power floor", size=5.1, c=INK)

# L3 controller
L3y = 16.5
box(21.5, L3y, 51, 13.6, "white", GREEN, lw=1.3)
numdot(25.3, L3y + 10.8, "3", GREEN)
txt(49, L3y + 10.8, "Optimal LP-MPC demand-response controller", size=6.0, w="bold", c=GREEN)
txt(47, L3y + 4.7, "linear program → provable curtailment upper bound.\n"
    "unattacked: delivers contracted flexibility exactly.\n"
    "attacked: pinned floor ⇒ flexibility revoked", size=5.1, c=INK)

# internal flow arrows + f_inf bypass
arrow(69, L1y, 69, L2y + 14.0, c=MUTED, lw=1.5)
arrow(69, L2y, 69, L3y + 13.6, c=MUTED, lw=1.5)
arrow(32, L1y, 32, 62.1, c=RED, lw=1.7)
arrow(32, 56.3, 32, L2y + 14.0, c=RED, lw=1.7)

# adversary -> serving
arrow(17.3, 69, 21.5, L1y + 11.0, c=MAGENTA, lw=1.7)
# inputs -> their consumers: inference->serving, background load->grid, DR event->grid
arrow(16.5, IY - 10.5, 29.5, L1y + 14.2, c=BLUE, lw=1.3)
arrow(50, IY - 10.5, 80, 77.3, c=BLUE, lw=1.3)
arrow(85.5, IY - 10.5, 90, 77.3, c=GREEN, lw=1.3)

# ======================================================================= GRID + OUTPUTS (right)
box(76.5, 52, 22.7, 25, GRIDBG, GREEN, lw=1.4)
header(76.5, 77, 22.7, "DISTRIBUTION GRID", GREEN, size=5.9)
txt(87.8, 64.0, "OpenDSS IEEE-123 feeder\n\nDC + residential +\ncommercial loads\n→ feeder head, bus\nvoltages\n\nrevoked flexibility ⇒\nANSI undervoltage", size=5.1, c=INK)

box(76.5, 30, 22.7, 18, "white", BLUE, lw=1.3)
txt(87.8, 45.0, "Attack boundary", size=6.0, w="bold", c=BLUE)
txt(87.8, 38.3, "ASR = 1.0,  power +24% / +27%\n" + FINF + " ≈ 0.47 at ρ = 0.1\n"
    "(about half the critical\nfleet pinned)", size=5.1, c=INK)

box(76.5, 8, 22.7, 18.5, "white", ORANGE, lw=1.3)
txt(87.8, 23.3, "Grid impact  (two scales)", size=6.0, w="bold", c=ORANGE)
txt(87.8, 16.0, "per-site delivery collapses;\naggregate fleet contract\nmasks it until coordinated;\n"
    "reserve shortfall ⇒ $ / event", size=5.1, c=INK)

arrow(74.5, 64.5, 76.5, 64.5, c=MUTED, lw=1.5)
arrow(87.8, 52, 87.8, 48, c=MUTED, lw=1.4)
arrow(87.8, 30, 87.8, 26.5, c=MUTED, lw=1.4)

# ======================================================================= DEFENSE strip (bottom)
box(0.8, 0.5, 98.4, 6.2, VIOBG, VIOLET, lw=1.2)
txt(50, 3.6, "Defense analysis (RQ4):  four-probe localization → the backdoor is READ OUT in late layers "
    "but IMPLEMENTED redundantly across depth  ⇒  attribution ≠ removal", size=5.7, c=VIOLET)

fig.tight_layout(pad=0.2)
p = f"{OUT}/fig0_overview.pdf"
fig.savefig(p, bbox_inches="tight", pad_inches=0.03)
print("wrote", p)
