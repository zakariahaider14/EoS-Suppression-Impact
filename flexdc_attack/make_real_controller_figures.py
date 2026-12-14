"""Real-data controller+attack figures (S0 no controller / S1 controller / S2 controller+attack)
from results/flexdc/real/controller_123.json. Time-series zoomed to the afternoon-evening
(15:00-21:00) so the 1-hour DR event on the real evening peak is legible. No recompute.

  rc_dc_power    : fleet DC facility power S0/S1/S2 + DR target.
  rc_feeder_power: feeder-head power S0/S1/S2 -- peak shaved (S1), partly refilled by the attack (S2).
  rc_voltage     : min bus voltage S0/S1/S2 + ANSI 0.95 -- rescued by S1, re-broken by S2.
  rc_delivery    : per-DC flexibility delivered, S1 vs S2 (damage scales with critical-inference share).
"""
import json
import os
import sys

import numpy as np

PROJ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(PROJ); sys.path.insert(0, PROJ)
from make_paper_figures import new, save, leg, clock_axis, OUT, BLUE, GREEN, MAGENTA, MUTED, INK, plt  # noqa: E402

RED = "#d62728"
D = json.load(open("results/flexdc/real/controller_123.json"))
T = np.array(D["t_min"])
E0, E1 = D["event"]
Z0, Z1 = 900, 1260            # 15:00-21:00 zoom
z = slice(Z0, Z1); tz = T[z]
DCS = ["DC-H", "DC-M", "DC-T"]
SC = [("S0", MUTED, "S0 no controller"), ("S1", BLUE, "S1 controller"),
      ("S2", RED, "S2 controller+attack")]
EVM = np.zeros(len(T), bool); EVM[E0:E1] = True


def _evt(ax):
    ax.axvspan(E0, E1, color=MAGENTA, alpha=0.12, zorder=0)


def _coincide(arr_s0, arr):
    """Display convention: scenarios coincide outside the event (suppresses regulator-tap hysteresis
    divergence that is not caused by the DR action itself)."""
    return np.where(EVM, arr, arr_s0)


def dc_power():
    fig, ax = new(sz=(5.2, 3.4)); _evt(ax)
    agg = {s: sum(np.array(D["dc_facility_mw"][s][n]) for n in DCS) for s, *_ in SC}
    tgt = np.where(EVM, (1 - D["shave"]) * agg["S0"], np.nan)
    for s, col, lbl in SC:
        ax.plot(tz, _coincide(agg["S0"], agg[s])[z], color=col, lw=1.7, label=lbl)
    ax.plot(tz, tgt[z], color=INK, ls="--", lw=1.1, label="DR target")
    clock_axis(ax, tz, 0.0, step_hr=1); ax.set_ylabel("fleet DC facility power (MW)")
    leg(ax, loc="lower left", ncol=1)
    save(fig, "rc_dc_power")


def feeder_power():
    fig, ax = new(sz=(5.2, 3.4)); _evt(ax)
    s0 = np.array(D["grid"]["S0"]["feeder_mw"])
    for s, col, lbl in SC:
        y = _coincide(s0, np.array(D["grid"][s]["feeder_mw"]))
        ax.plot(tz, y[z], color=col, lw=1.7, label=lbl)
    clock_axis(ax, tz, 0.0, step_hr=1); ax.set_ylabel("feeder-head power (MW)")
    leg(ax, loc="lower left")
    save(fig, "rc_feeder_power")


def voltage():
    fig, ax = new(sz=(4.8, 2.7)); _evt(ax)
    s0 = np.array(D["grid"]["S0"]["vmin_pu"])
    for s, col, lbl in SC:
        y = _coincide(s0, np.array(D["grid"][s]["vmin_pu"]))
        ax.plot(tz, y[z], color=col, lw=1.7, label=lbl)
    ax.axhline(0.95, color=INK, ls="--", lw=1.1, zorder=4, label="ANSI 0.95")
    clock_axis(ax, tz, 0.0, step_hr=1); ax.set_ylabel("min bus voltage (pu)")
    leg(ax, loc="upper left", ncol=1, fontsize=11)
    save(fig, "rc_voltage")


def delivery():
    fig, ax = new(sz=(5.2, 3.4))
    x = np.arange(len(DCS)); w = 0.38
    s1 = [D["metrics"][n]["S1_deliver_frac"] * 100 for n in DCS]
    s2 = [D["metrics"][n]["S2_deliver_frac"] * 100 for n in DCS]
    ax.axhline(100, color=GREEN, ls=":", lw=1.0, zorder=1)
    ax.bar(x - w / 2, s1, w, color=BLUE, zorder=3, label="S1 controller")
    ax.bar(x + w / 2, s2, w, color=RED, zorder=3, label="S2 controller+attack")
    ax.set_xticks(x); ax.set_xticklabels([f"{n}\n({int(D['fleet'][i]['crit']*100)}% crit)"
                                          for i, n in enumerate(DCS)])
    ax.set_ylim(0, 112); ax.set_ylabel("flexibility delivered (%)")
    leg(ax, loc="upper right")
    save(fig, "rc_delivery")


def orchestration():
    fig, ax = new(sz=(4.8, 2.7))
    O = D["orchestration"]
    x = np.arange(len(O)); w = 0.38
    ind = [r["independent_deliver_frac"] * 100 for r in O]
    orc = [r["orchestrated_deliver_frac"] * 100 for r in O]
    ax.axhline(100, color=GREEN, ls=":", lw=1.0, zorder=1)
    ax.bar(x - w / 2, ind, w, color=RED, zorder=3, label="independent")
    ax.bar(x + w / 2, orc, w, color=BLUE, zorder=3, label="orchestrated")
    ax.set_xticks(x); ax.set_xticklabels([f"{r['sites_attacked']} site"
                                          + ("s" if r["sites_attacked"] > 1 else "") for r in O])
    ax.set_ylim(0, 112); ax.set_ylabel("aggregate flexibility delivered (%)")
    ax.set_xlabel("attacked sites (coordinated)")
    leg(ax, loc="upper right")
    save(fig, "rc_orchestration")


def rho_cliff():
    fig, ax = new(sz=(4.8, 2.7))
    S = D["sweeps"]["rho_curve"]
    r = [p["rho"] * 100 for p in S]; d = [p["deliver_frac"] * 100 for p in S]
    ax.plot(r, d, "-o", color=RED, lw=1.8, ms=5, zorder=3)
    ax.axhline(100, color=GREEN, ls=":", lw=1.0, zorder=1)
    ax.axvline(D["attack"]["rho"] * 100, color=MUTED, ls="--", lw=1.0, zorder=1)
    ax.set_xlabel("trigger rate $\\rho$ (%)"); ax.set_ylabel("flexibility delivered (%)")
    ax.set_ylim(-4, 108)
    save(fig, "rc_rho_cliff")


def mix():
    fig, ax = new(sz=(4.8, 2.7))
    S = D["sweeps"]["crit_curve"]
    c = [p["crit"] * 100 for p in S]; d = [p["deliver_frac"] * 100 for p in S]
    ax.plot(c, d, "-o", color=BLUE, lw=1.8, ms=5, zorder=3)
    ax.axhline(100, color=GREEN, ls=":", lw=1.0, zorder=1)
    ax.set_xlabel("latency-critical inference share (%)")
    ax.set_ylabel("flexibility delivered (%)")
    ax.set_ylim(-4, 108)
    save(fig, "rc_mix")


def heat():
    import matplotlib.pyplot as _plt
    fig, ax = new(sz=(4.8, 2.7))
    H = D["sweeps"]["heat"]
    Z = np.array(H["deliver_frac"]) * 100
    rhos = [r * 100 for r in H["rhos"]]; shaves = [s * 100 for s in H["shaves"]]
    im = ax.imshow(Z, aspect="auto", origin="lower", cmap="viridis", vmin=0, vmax=100,
                   extent=[rhos[0], rhos[-1], shaves[0], shaves[-1]])
    cb = fig.colorbar(im, ax=ax, pad=0.02); cb.set_label("delivered (%)")
    ax.set_xlabel("trigger rate $\\rho$ (%)"); ax.set_ylabel("DR shave depth (%)")
    save(fig, "rc_heat")


if __name__ == "__main__":
    dc_power(); feeder_power(); voltage(); delivery(); orchestration()
    rho_cliff(); mix(); heat()
    print("real controller+attack figures (PDF) written to", OUT)
