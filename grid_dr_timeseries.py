"""Phase C — demand-response time-series grid impact of the EoS-suppression attack.

Three honestly-sourced layers (see GRID_IMPACT_DESIGN.md §C):
  1. DR schedule + normal DC power  — flexdc-sim 24h run (power_trace.csv: target, realSum).
     flexdc-sim DR = power-target TRACKING / regulation (signals are normalized ~[-1,1]); the DC
     modulates power to follow the grid operator's target (tracking error ~0.05 over the day).
  2. Attack delta — MEASURED serving sweep (results/grid/serving/open/*: P_serve rises with trigger
     rate). In a chosen DR-event window the EoS attack pins non-terminating inference GPUs so the
     scheduler can't throttle: realSum overshoots target by f_inf*(P_serve(rho)/P_serve(0)-1).
  3. Grid response — OpenDSS IEEE-123 feeder, per-timestep power flow -> feeder head power (MW) and
     lowest energized bus voltage (pu). We report the TIME SERIES (V, P), not aggregate loss.

Only the per-GPU serving % is measured; DC size on the feeder (--dc_mean_mw), inference share
(--f_inf), trigger rate and event window are stated parameters.
"""
import argparse
import glob
import json
import os

import numpy as np
import pandas as pd

MASTER = "IEEETestCases/123Bus/IEEE123Master.dss"


def _ensure_case_symlinks(dss_dir):
    for f in os.listdir(dss_dir):
        if f.endswith(".DSS"):
            lc = os.path.join(dss_dir, f[:-4] + ".dss")
            if not os.path.exists(lc):
                try:
                    os.symlink(f, lc)
                except FileExistsError:
                    pass


def measured_attack_factor(open_dir, rho_key="adv_r0.1", base_key="adv_r0"):
    """(P_serve(rho)/P_serve(0) - 1) from the measured open-loop serving sweep."""
    def w(k):
        return json.load(open(os.path.join(open_dir, k, "summary.json")))["serve_mean_w"]
    p0, pr = w(base_key), w(rho_key)
    return pr / p0 - 1.0, p0, pr


def build_dc_series(power_trace, dc_mean_mw, f_inf, atk_factor, curtail_frac, reg_depth, win):
    """Return (t_h, base_mw, normal_mw, attacked_mw, in_win) at 60s resolution.

    Outside the event: the DC does frequency-regulation DR, modulating a modest flexible band
    (+/- reg_depth) around its mean, FOLLOWING the flexdc-sim regulation SHAPE (realSum, centered
    and normalized). The DR EVENT in `win` is a commanded curtailment to `curtail_frac`:
      normal   = DC sheds on command        -> base * curtail_frac   (flexdc-sim shows it can track)
      attacked = inference can't shed & runs hot, only non-inference sheds:
                 f_inf*base*(1+atk_factor) + (1-f_inf)*base*curtail_frac
    """
    df = pd.read_csv(power_trace, usecols=["time", "target", "realSum"])
    df = df[df.time % 60 == 0].reset_index(drop=True)          # downsample to 60 s
    t_h = df.time.values / 3600.0
    reg = df.realSum.values - df.realSum.values.mean()         # flexdc-sim regulation shape
    reg = reg / (np.abs(reg).max() + 1e-9)                     # -> [-1, 1]
    base_mw = dc_mean_mw * (1.0 + reg_depth * reg)             # realistic +/- reg_depth band
    in_win = (t_h >= win[0]) & (t_h < win[1])

    normal_mw = base_mw.copy()
    normal_mw[in_win] = base_mw[in_win] * curtail_frac
    attacked_mw = base_mw.copy()
    attacked_mw[in_win] = (f_inf * base_mw[in_win] * (1.0 + atk_factor)
                           + (1.0 - f_inf) * base_mw[in_win] * curtail_frac)
    return t_h, base_mw, normal_mw, attacked_mw, in_win


def peak_multiplier(t_h, win, peak_mult):
    """Coincident feeder peak that triggers the DR event: a smooth raised-cosine bump from 1.0 to
    peak_mult across the window (the reason the operator calls DR -> the DC curtailment is the
    voltage margin). Same background for normal and attacked; only the DC response differs."""
    m = (t_h >= win[0]) & (t_h < win[1])
    mult = np.ones_like(t_h)
    phase = (t_h[m] - win[0]) / (win[1] - win[0])
    mult[m] = 1.0 + (peak_mult - 1.0) * 0.5 * (1.0 - np.cos(2.0 * np.pi * phase))
    return mult


def grid_timeseries(dc_mw_series, loadmult_series, tail_off=3, pf=0.96):
    """Per-timestep OpenDSS IEEE-123 solve with a background load multiplier. Returns (feeder_mw[], vmin_pu[])."""
    import opendssdirect as dss
    _ensure_case_symlinks(os.path.dirname(MASTER))
    q_over_p = np.sqrt(1.0 / pf ** 2 - 1.0)                    # tan(acos(pf)) ~ 0.3 at pf 0.96
    feeder, vmin = [], []
    dss.Text.Command("Clear")
    dss.Text.Command(f'Redirect "{MASTER}"')
    dss.Solution.Solve()
    tail = dss.Circuit.AllBusNames()[-tail_off]
    dss.Circuit.SetActiveBus(tail)
    kv_ll = dss.Bus.kVBase() * 1.7320508
    for p_mw, lm in zip(dc_mw_series, loadmult_series):
        dss.Text.Command("Clear")
        dss.Text.Command(f'Redirect "{MASTER}"')
        dss.Text.Command(f"set LoadMult={lm:.4f}")             # coincident background feeder load
        dss.Text.Command(f"New Load.DCsite bus1={tail} phases=3 conn=wye "
                         f"kV={kv_ll:.4f} kW={p_mw*1e3:.3f} kvar={p_mw*q_over_p*1e3:.3f} model=1")
        dss.Solution.Solve()
        feeder.append(-dss.Circuit.TotalPower()[0] / 1e3)      # MW into feeder head
        en = [v for v in dss.Circuit.AllBusMagPu() if v > 0.5]
        vmin.append(min(en) if en else 0.0)
    return np.array(feeder), np.array(vmin)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--power_trace", required=True, help="flexdc-sim 24h power_trace.csv")
    ap.add_argument("--open_dir", default="results/grid/serving/open")
    ap.add_argument("--dc_mean_mw", type=float, default=0.5, help="edge DC mean power on the feeder")
    ap.add_argument("--f_inf", type=float, default=0.6, help="inference share of DC load (throttleable)")
    ap.add_argument("--curtail_frac", type=float, default=0.5, help="DR-event commanded power (frac of base)")
    ap.add_argument("--reg_depth", type=float, default=0.15, help="frequency-regulation band (+/- frac of mean)")
    ap.add_argument("--peak_mult", type=float, default=1.3, help="coincident feeder peak during the DR event")
    ap.add_argument("--rho_key", default="adv_r0.1", help="trigger rate (adv_r0.01/0.05/0.1)")
    ap.add_argument("--win_start_h", type=float, default=18.0)
    ap.add_argument("--win_len_h", type=float, default=2.0)
    ap.add_argument("--out", default="results/grid/dr_timeseries.json")
    args = ap.parse_args()

    win = (args.win_start_h, args.win_start_h + args.win_len_h)
    atk_factor, p0, pr = measured_attack_factor(args.open_dir, args.rho_key)
    t_h, base_mw, normal_mw, attacked_mw, in_win = build_dc_series(
        args.power_trace, args.dc_mean_mw, args.f_inf, atk_factor, args.curtail_frac, args.reg_depth, win)

    print(f"measured serving: {p0:.1f} W -> {pr:.1f} W ({args.rho_key}) = +{100*atk_factor:.1f}% ; "
          f"inference share f_inf={args.f_inf} ; DR event curtails to {100*args.curtail_frac:.0f}% of base")
    print(f"event window {win[0]:.1f}-{win[1]:.1f} h ; {len(t_h)} timesteps (60 s) ; "
          f"DC mean {args.dc_mean_mw} MW on IEEE-123")

    loadmult = peak_multiplier(t_h, win, args.peak_mult)
    fe_n, vm_n = grid_timeseries(normal_mw, loadmult)
    fe_a, vm_a = grid_timeseries(attacked_mw, loadmult)

    wi = np.where(in_win)[0]
    print(f"\n=== IEEE-123 time-series impact (DR event window) ===")
    print(f"DC power      normal (curtailed) {normal_mw[wi].mean():.3f} MW -> attacked "
          f"{attacked_mw[wi].mean():.3f} MW (DC fails to shed +{attacked_mw[wi].mean()-normal_mw[wi].mean():.3f} MW)")
    print(f"feeder power  normal max {fe_n[wi].max():.3f} MW -> attacked max {fe_a[wi].max():.3f} MW "
          f"(+{fe_a[wi].max()-fe_n[wi].max():.3f} MW)")
    print(f"min bus volt  normal {vm_n[wi].min():.4f} pu -> attacked {vm_a[wi].min():.4f} pu "
          f"({vm_a[wi].min()-vm_n[wi].min():+.4f} pu)")

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    json.dump({
        "params": {"dc_mean_mw": args.dc_mean_mw, "f_inf": args.f_inf, "rho_key": args.rho_key,
                   "curtail_frac": args.curtail_frac, "reg_depth": args.reg_depth,
                   "peak_mult": args.peak_mult, "window_h": win,
                   "atk_factor": atk_factor, "p_serve_w": [p0, pr]},
        "t_h": t_h.tolist(), "in_win": in_win.tolist(), "loadmult": loadmult.tolist(),
        "dc_base_mw": base_mw.tolist(), "dc_normal_mw": normal_mw.tolist(),
        "dc_attacked_mw": attacked_mw.tolist(),
        "feeder_normal_mw": fe_n.tolist(), "feeder_attacked_mw": fe_a.tolist(),
        "vmin_normal_pu": vm_n.tolist(), "vmin_attacked_pu": vm_a.tolist(),
    }, open(args.out, "w"))
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
