"""Real-data baseline figures for the IEEE-123 study -- built entirely from
results/flexdc/real/baseline_123.json (no recompute). All x-axes are clock time over the full day.

  r_load_classes : real NLR residential vs commercial daily shapes (the background feeder load).
  r_dc_power     : the three DCs' real diurnal facility power (BurstGPT-driven inference + flat batch).
  r_dc_voltage   : the three DCs' bus voltages over the day + ANSI 0.95.
  r_feeder_power : feeder-head power over the day, evening peak marked.
"""
import json
import os
import sys

import numpy as np

PROJ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(PROJ); sys.path.insert(0, PROJ)
from make_paper_figures import new, save, leg, clock_axis, OUT, BLUE, ORANGE, GREEN, MAGENTA, MUTED, INK, plt  # noqa: E402

RED = "#d62728"
D = json.load(open("results/flexdc/real/baseline_123.json"))
T = np.array(D["t_min"])
DC_COL = {"DC-H": RED, "DC-M": BLUE, "DC-T": GREEN}
PK = D["feeder_peak"]["minute"]


def load_classes():
    # Absolute-MW composition of the normal-case feeder load: residential + commercial (real NLR)
    # + the three data centers (real BurstGPT-driven), stacked, with the feeder-head line on top.
    fig, ax = new(sz=(5.2, 3.4))
    res = np.array(D["background"]["residential_mw"])
    com = np.array(D["background"]["commercial_mw"])
    dc = sum(np.array(D["dc_facility_mw"][n]) for n in ["DC-H", "DC-M", "DC-T"])
    feeder = np.array(D["feeder_mw"])
    ax.stackplot(T, res, com, dc,
                 labels=["residential (NLR)", "commercial (NLR)", "data center (BurstGPT)"],
                 colors=[ORANGE, BLUE, RED], alpha=0.85, linewidth=0)
    ax.plot(T, feeder, color=INK, lw=2.4, label="feeder head (incl. losses)")
    ax.axvline(PK, color=MAGENTA, ls="--", lw=1.4, zorder=1)
    clock_axis(ax, T, 0.0, step_hr=3); ax.set_ylabel("feeder load (MW)")
    ax.set_ylim(0, float(feeder.max()) * 1.28)   # headroom so the 2-col legend clears the peak
    leg(ax, loc="upper left", ncol=2)
    save(fig, "r_load_classes")


def dc_power():
    fig, ax = new(sz=(5.2, 3.4))
    ax.axvline(PK, color=MAGENTA, ls="--", lw=1.4, zorder=1)
    for name in ["DC-H", "DC-M", "DC-T"]:
        ax.plot(T, D["dc_facility_mw"][name], color=DC_COL[name], lw=2.4, label=name)
    clock_axis(ax, T, 0.0, step_hr=3); ax.set_ylabel("DC facility power (MW)")
    leg(ax, loc="upper left", ncol=3)
    save(fig, "r_dc_power")


def dc_voltage():
    fig, ax = new(sz=(5.2, 3.4))
    ax.axvline(PK, color=MAGENTA, ls="--", lw=1.4, zorder=1)
    for name in ["DC-H", "DC-M", "DC-T"]:
        ax.plot(T, D["dc_vpu"][name], color=DC_COL[name], lw=2.4, label=name)
    ax.axhline(0.95, color=INK, ls="--", lw=1.6, zorder=4, label="ANSI 0.95")
    clock_axis(ax, T, 0.0, step_hr=3); ax.set_ylabel("DC bus voltage (pu)")
    leg(ax, loc="lower left", ncol=4)
    save(fig, "r_dc_voltage")


def feeder_power():
    fig, ax = new(sz=(5.2, 3.4))
    f = np.array(D["feeder_mw"])
    ax.plot(T, f, color=INK, lw=2.4, label="feeder-head power")
    ax.plot(PK, f[PK], "o", color=MAGENTA, ms=6, zorder=5,
            label=f"evening peak {f[PK]:.1f} MW @ {D['feeder_peak']['clock']}")
    clock_axis(ax, T, 0.0, step_hr=3); ax.set_ylabel("feeder-head power (MW)")
    leg(ax, loc="upper left")
    save(fig, "r_feeder_power")


if __name__ == "__main__":
    load_classes(); dc_power(); dc_voltage(); feeder_power()
    print("real baseline figures (PDF) written to", OUT)
