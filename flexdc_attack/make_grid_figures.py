"""Regenerate the grid-impact PDF panels (f11-f17) from the FlexDC->RAPS->OpenDSS pipeline.

Reuses the compact paper style from make_paper_figures.py and writes into the same figures/
directory, replacing the old synthetic-load grid panels. Reads:
  results/flexdc/<model>/{facility_trace.csv, summary.json, grid_123.json, grid_34.json}
"""
import os
import sys
import json

import numpy as np
import pandas as pd

PROJ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(PROJ)
sys.path.insert(0, PROJ)
from make_paper_figures import (  # noqa: E402  reuse style + helpers
    new, save, leg, shrink_axes, OUT, BLUE, ORANGE, GREEN, MAGENTA, VIOLET, MUTED, INK, SZ, plt)

MODELS = {"grid": "Qwen2.5-7B", "grid_llama": "Llama-3-8B"}
RHO = {"compliant": 0, "attacked_r01": 1, "attacked_r05": 5, "attacked_r10": 10}


def FJ(model, name):
    return json.load(open(f"results/flexdc/{model}/{name}"))


def fac(model):
    return pd.read_csv(f"results/flexdc/{model}/facility_trace.csv")


def event_slice(n):
    return slice(int(0.36 * n), int(0.63 * n))


# Convention for the grid panels: model = colour (Qwen BLUE, Llama ORANGE); the compliant case
# is a single MUTED reference (near-identical across models) so both attacked curves stay legible.
# ---- f11: the datacenter stage running online (NEW) --------------------------------
def f11():
    # (a) DR tracking at the facility: target + compliant vs attacked(10%), both models
    dfq, dfl = fac("grid"), fac("grid_llama"); t = dfq["time"].values / 60.0
    e0, e1 = int(0.33 * len(dfq)), int(0.66 * len(dfq))
    fig, ax = new()
    ax.axvspan(t[e0], t[e1], color=MAGENTA, alpha=0.12, zorder=0)
    ax.plot(t, dfq["target_fac_mw"], color=INK, ls="--", lw=1.6, zorder=2, label="DR target")
    ax.plot(t, dfq["compliant_fac_mw"], color=MUTED, ls=":", lw=1.7, zorder=3, label="compliant")
    ax.plot(t, dfq["attacked_r10_fac_mw"], color=BLUE, zorder=3, label="attacked (Qwen)")
    ax.plot(dfl["time"].values / 60.0, dfl["attacked_r10_fac_mw"], color=ORANGE, zorder=3,
            label="attacked (Llama)")
    ax.set_xlabel("time (min)"); ax.set_ylabel("datacenter power (MW)")
    shrink_axes(ax)
    leg(ax, loc="lower left", fontsize=8)
    save(fig, "f11_flexdc_a")

    # (b) emergent f_inf and DR commitment unmet vs trigger rate
    fig, ax = new()
    rhos = np.linspace(0, 0.10, 50)
    Tn, Tt = 256.0, 2048.0
    feq = rhos * Tt / (rhos * Tt + (1 - rhos) * Tn)
    ax.plot(100 * rhos, 100 * feq, color=MUTED, lw=1.9, zorder=2, label="equilibrium")
    for m, mk in (("grid", "o"), ("grid_llama", "s")):
        s = FJ(m, "summary.json")["scenarios"]
        pr, fi = [], []
        for k, v in s.items():
            if v.get("rho", 0) > 0:
                pr.append(100 * v["rho"]); fi.append(100 * v["f_inf_emergent_event"])
        ax.scatter(pr, fi, s=20, marker=mk, color=BLUE if m == "grid" else ORANGE, zorder=3,
                   label="Qwen" if m == "grid" else "Llama")
    ax.set_xlabel("triggered requests (%)"); ax.set_ylabel("pinned fleet $f_{inf}$ (%)")
    shrink_axes(ax)
    leg(ax, loc="upper left", fontsize=8)
    save(fig, "f11_flexdc_b")


# ---- IEEE-123 ----------------------------------------------------------------------
def _ts(d):
    ts = d["timeseries"]; t = np.array(ts["t_min"])
    iw = np.array(ts["in_win"]); e = np.where(iw)[0]
    return ts, t, (t[e[0]], t[e[-1]])


def _dual_ts(system, key_c, key_a, yl, fname, loc, annot=False):
    """One compliant reference (MUTED) + both models' attacked curve (Qwen BLUE, Llama ORANGE)."""
    dq = FJ("grid", f"grid_{system}.json"); dl = FJ("grid_llama", f"grid_{system}.json")
    tsq, tsl = dq["timeseries"], dl["timeseries"]
    _, t, (w0, w1) = _ts(dq)
    fig, ax = new()
    ax.axvspan(w0, w1, color=MAGENTA, alpha=0.12, zorder=0)
    ax.plot(t, tsq[key_c], color=MUTED, ls=":", lw=1.7, zorder=3, label="compliant")
    ax.plot(t, tsq[key_a], color=BLUE, zorder=3, label="attacked (Qwen)")
    ax.plot(np.array(tsl["t_min"]), tsl[key_a], color=ORANGE, zorder=3, label="attacked (Llama)")
    if annot:
        uq = dq["window_summary"]["unshaved_mw"]; ul = dl["window_summary"]["unshaved_mw"]
        ax.annotate(f"+{uq:.2f}/{ul:.2f} MW", xy=(0.38, 0.87), xycoords="axes fraction",
                    fontsize=6.3, color=INK, fontweight="bold")
    ax.set_xlabel("time (min)"); ax.set_ylabel(yl); leg(ax, loc=loc)
    save(fig, fname)


def f12():   # IEEE-123: datacenter power (a) + feeder head (b), both models
    _dual_ts("123", "dc_compliant_mw", "dc_attacked_mw", "datacenter power (MW)", "f12_dr123_a", "lower left")
    _dual_ts("123", "feeder_compliant_mw", "feeder_attacked_mw", "feeder head (MW)", "f12_dr123_b", "upper left", annot=True)


def f13():   # critical-bus voltage on IEEE-123, per model (compliant + attacked, each model)
    for m, suf in (("grid", "a"), ("grid_llama", "b")):
        d = FJ(m, "grid_123.json"); ts, t, (w0, w1) = _ts(d)
        fig, ax = new()
        ax.axvspan(w0, w1, color=MAGENTA, alpha=0.12, zorder=0)
        ax.plot(t, ts["vmin_compliant"], color=MUTED, ls=":", lw=1.7, zorder=3, label="compliant")
        ax.plot(t, ts["vmin_attacked"], color=BLUE if m == "grid" else ORANGE, zorder=3, label="attacked")
        ax.axhline(0.95, color=GREEN, ls="--", lw=1.6, zorder=2)
        ax.set_xlabel("time (min)"); ax.set_ylabel("lowest bus V (pu)")
        leg(ax, loc="lower left")
        save(fig, f"f13_v123_{suf}")


def f14():   # IEEE-123 incident: feeder missed-shave (a) + buses in violation (b), both models
    _dual_ts("123", "feeder_compliant_mw", "feeder_attacked_mw", "feeder head (MW)", "f14_inc123_a", "upper left", annot=True)
    _dual_ts("123", "nviol_compliant", "nviol_attacked", "buses $<$ 0.95 pu", "f14_inc123_b", "upper left")


def _profile2(system, fname):
    """Spatial voltage profile: compliant (MUTED) + both models' attacked snapshot."""
    dq = FJ("grid", f"grid_{system}.json"); dl = FJ("grid_llama", f"grid_{system}.json")
    spq, spl = dq["spatial"], dl["spatial"]
    vc = np.array(spq["compliant"]["bus_v"]); vaq = np.array(spq["attacked"]["bus_v"])
    val = np.array(spl["attacked"]["bus_v"]); daq = np.array(spq["attacked"]["bus_dist"])
    fig, ax = new()
    if np.allclose(daq, 0):
        xc, xq, xl = np.arange(len(vc)), np.arange(len(vaq)), np.arange(len(val))
        ax.set_xlabel("bus index")
    else:
        xc = np.array(spq["compliant"]["bus_dist"]); xq = daq
        xl = np.array(spl["attacked"]["bus_dist"]); ax.set_xlabel("distance (km)")
    ax.scatter(xc, vc, s=7, color=MUTED, zorder=3, label="compliant")
    ax.scatter(xq, vaq, s=9, color=BLUE, zorder=3, label="attacked (Qwen)")
    ax.scatter(xl, val, s=16, marker="x", lw=0.8, color=ORANGE, zorder=4, label="attacked (Llama)")
    viol = vaq < 0.95
    ax.scatter(xq[viol], vaq[viol], s=26, facecolors="none", edgecolors=BLUE, lw=1.0, zorder=5)
    ax.axhline(0.95, color=GREEN, ls="--", lw=1.6, zorder=2)
    ax.set_ylabel("bus voltage (pu)"); leg(ax, loc="lower left")
    save(fig, fname)


def _dose2(system, fname):
    """Worst-bus voltage vs trigger rate, both models."""
    fig, ax = new()
    for m, c, lab in (("grid", BLUE, "Qwen"), ("grid_llama", ORANGE, "Llama")):
        dose = sorted(FJ(m, f"grid_{system}.json")["dose"], key=lambda x: x["trigger_pct"])
        pr = [x["trigger_pct"] for x in dose]; mv = [x["min_v"] for x in dose]
        ax.plot(pr, mv, "-o", color=c, ms=4, zorder=3, label=lab)
    ax.axhline(0.95, color=GREEN, ls="--", lw=1.6, zorder=2)
    ax.set_xlabel("triggered requests (%)"); ax.set_ylabel("worst bus V (pu)")
    leg(ax, loc="lower left"); save(fig, fname)


def f15():   # IEEE-123 spatial + dose, both models
    _profile2("123", "f15_sp123_a"); _dose2("123", "f15_sp123_b")


# ---- IEEE-34 -----------------------------------------------------------------------
def f16():   # IEEE-34 feeder head (a) + critical-bus V (b), both models
    _dual_ts("34", "feeder_compliant_mw", "feeder_attacked_mw", "feeder head (MW)", "f16_inc34_a", "upper left")
    d = FJ("grid", "grid_34.json"); ts, t, (w0, w1) = _ts(d)
    fig, ax = new()
    ax.axvspan(w0, w1, color=MAGENTA, alpha=0.12, zorder=0)
    for m, c, lab in (("grid", BLUE, "Qwen"), ("grid_llama", ORANGE, "Llama")):
        dd = FJ(m, "grid_34.json")["timeseries"]
        ax.plot(np.array(dd["t_min"]), np.array(dd["vmin_attacked"]), color=c, zorder=3,
                label=f"attacked ({lab})")
    ax.plot(t, ts["vmin_compliant"], color=MUTED, ls=":", lw=1.7, zorder=3, label="compliant")
    ax.axhline(0.95, color=GREEN, ls="--", lw=1.6, zorder=2)
    ax.set_xlabel("time (min)"); ax.set_ylabel("lowest bus V (pu)")
    leg(ax, loc="lower left"); save(fig, "f16_inc34_b")


def f17():   # IEEE-34 spatial + dose, both models
    _profile2("34", "f17_sp34_a"); _dose2("34", "f17_sp34_b")


if __name__ == "__main__":
    for fn in (f11, f12, f13, f14, f15, f16, f17):
        fn()
    print("grid panels (f11-f17) written to", OUT)
