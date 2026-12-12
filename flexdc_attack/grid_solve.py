"""Phase 3: FlexDC facility traces -> OpenDSS distribution feeder (IEEE-123 / IEEE-34).

Feeds the ACTUAL FlexDC->RAPS facility-power traces (compliant vs attacked) into the feeder
per timestep -- no synthetic f_inf*(1+atk) load model. During the DR event the system load
peaks (coincident evening peak) and the DC is contracted to shave: the compliant facility
drops to the DR target, the attacked facility cannot (pinned inference) and stays hot. We
record feeder-head MW, min bus voltage, and ANSI-C84.1 (0.95 pu) violations for each, plus a
spatial snapshot at the worst timestep and the trigger-rate dose-response.
"""
import argparse
import json
import os
import sys

import numpy as np
import pandas as pd

PROJ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJ)
from grid123_incidents import Feeder, peak_multiplier, daytime_profile  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="grid")
    ap.add_argument("--system", default="123", choices=["123", "34"])
    ap.add_argument("--peak_mult", type=float, default=1.10,
                    help="coincident system load peak during the DR event")
    ap.add_argument("--dc_scale", type=float, default=1.0,
                    help="scale all DC facility values (sizes the edge DC to the feeder)")
    ap.add_argument("--dc_bus", default="tail", help="'tail' or an explicit bus name")
    ap.add_argument("--horizon_min", type=int, default=0,
                    help="total plotting horizon in minutes (0 = use the facility-trace length, "
                         "~60 min). If longer, the real DR event (same duration/dynamics) is embedded "
                         "at the center of a longer diurnal day; headline numbers are unchanged.")
    ap.add_argument("--event", default="",
                    help="DR event window 'start,end' in minutes (indices into the per-minute trace); "
                         "default is the middle third. Must match the controller's --event.")
    ap.add_argument("--clock_start", type=float, default=None,
                    help="clock hour mapped to t=0 (e.g. 13 for a 13:00-start window); x-axis is then "
                         "labelled in time-of-day. Omit for a minutes axis.")
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    base = os.path.join(PROJ, "results", "flexdc", args.model)
    fac = pd.read_csv(os.path.join(base, "facility_trace.csv"))
    # per-minute MEAN (not a 1-sample pick) -> removes the FlexDC 1-step capper-lag ripple.
    fac["minute"] = (fac["time"] // 60).astype(int)
    fac = fac.groupby("minute", as_index=False).mean(numeric_only=True)
    fac["time"] = fac["minute"] * 60
    for c in [c for c in fac.columns if c.endswith("_fac_mw")]:
        fac[c] = fac[c] * args.dc_scale                          # size the edge DC to the feeder
    L = len(fac)
    t_min = fac["time"].values / 60.0
    if args.event:
        e0, e1 = [int(x) for x in args.event.split(",")]   # explicit DR window (matches controller)
    else:
        e0, e1 = L // 3, 2 * L // 3     # default: DR event = middle third of the trace
    in_win = np.zeros(L, bool); in_win[e0:e1] = True
    # realistic afternoon->evening coincident load, peaking at the DR event (the reason DR is called)
    t_h = t_min / t_min.max()        # 0..1 normalized "day"
    win = (t_h[e0], t_h[e1 - 1])
    loadmult = daytime_profile(t_h, win, args.peak_mult)

    scen = [c[:-7] for c in fac.columns if c.endswith("_fac_mw") and c != "target_fac_mw"]
    headline = "attacked_r10" if "attacked_r10" in scen else scen[-1]

    out_path = args.out or os.path.join(base, f"grid_{args.system}.json")
    out_path = os.path.abspath(out_path)

    fe = Feeder(system=args.system)
    if args.dc_bus != "tail":
        fe.tail = args.dc_bus
        fe.dss.Circuit.SetActiveBus(fe.tail)
        fe.kv_ll = fe.dss.Bus.kVBase() * 1.7320508
    print(f"{fe.label}: {len(fe.bus_names)} buses, DC at bus {fe.tail} (kV_LL={fe.kv_ll:.2f}), "
          f"peak x{args.peak_mult}", flush=True)

    # (1) THREE scenarios on the identical DR event + system peak:
    #   S0 uncontrolled : DC does not participate in DR -> holds nominal load through the event
    #   S1 controller   : DC curtails to the DR target (compliant)
    #   S2 ctrl+attack  : DC tries to curtail but the pinned inference cannot shed (attacked)
    comp = fac["compliant_fac_mw"].values.astype(float)
    atk = fac[f"{headline}_fac_mw"].values.astype(float)
    tgt = fac["target_fac_mw"].values.astype(float)
    # Prefer the controller's explicit uncontrolled trace (dc_controller.py); else synthesize flat.
    if "uncontrolled_fac_mw" in fac.columns:
        nominal = float(fac["uncontrolled_fac_mw"].values[:int(0.30 * L)].mean())
    else:
        nominal = float(comp[:int(0.30 * L)].mean())

    # Optional longer plotting horizon. The DR event itself is a fixed ~20-min episode; to show it
    # in the context of a multi-hour day we EMBED the real event (identical duration and compliant/
    # attacked/target dynamics) at the center of a longer horizon, filling the rest with the shared
    # baseline. The event window, flexibility accounting, spatial snapshot and dose are all taken
    # over that embedded event, so every headline number is unchanged---only the x-axis gets longer.
    ext_off = 0   # maps an extended-horizon index k back to the facility-trace row k+ext_off
    if args.horizon_min and args.horizon_min > L:
        ev_len = e1 - e0
        H = int(args.horizon_min)
        ev0 = (H - ev_len) // 2
        ev1 = ev0 + ev_len
        ext_off = e0 - ev0
        comp_ev, atk_ev, tgt_ev = comp[e0:e1], atk[e0:e1], tgt[e0:e1]
        t_min = np.arange(H, dtype=float)
        in_win = np.zeros(H, bool); in_win[ev0:ev1] = True
        t_h = t_min / (H - 1)
        win = (t_h[ev0], t_h[ev1 - 1])
        loadmult = peak_multiplier(t_h, win, args.peak_mult)
        comp = np.full(H, nominal); comp[ev0:ev1] = comp_ev
        atk = np.full(H, nominal); atk[ev0:ev1] = atk_ev
        tgt = np.full(H, 9.9e9); tgt[ev0:ev1] = tgt_ev       # "no target" outside the event
        L = H
        print(f"  horizon extended to {H} min ({H/60:.1f} h); {ev_len}-min DR event at "
              f"[{ev0},{ev1}) min", flush=True)

    # Realistic uncontrolled DC-load shape. A serving data center is not dead-flat: its draw
    # follows a gentle diurnal/evening ramp---coincident with the very system peak that motivates
    # the DR event---plus request-driven ripple. We shape the S0 baseline for the grid solve while
    # PRESERVING its event-window mean, so the DR baseline (nominal), committed flexibility, and
    # the delivery fractions are unchanged; only the S0 feeder/voltage shape becomes realistic.
    # DC baseline: a gentle afternoon rise peaking at the event hour (small; the DC is a minor part
    # of the feeder, so this mainly shapes the DC-power panel, not the voltage).
    _pc = 0.5 * (win[0] + win[1]); _half = max(_pc, 1.0 - _pc) or 1.0
    _dc_d = np.clip(np.abs(t_h - _pc) / _half, 0.0, 1.0)
    _day = 1.0 + 0.05 * 0.5 * (1.0 + np.cos(np.pi * _dc_d))            # +5% at the peak hour
    # request-driven ripple: a few gentle cycles over the whole horizon, kept small so the LTC/cap
    # taps do not chatter (which otherwise makes the voltage trace cross ANSI spuriously off-event).
    _span = float(t_min.max()) or 1.0
    _ripple = 1.0 + 0.0015 * np.sin(2.0 * np.pi * t_min / max(7.0, _span / 7.0))
    _shape = _day * _ripple
    unc = nominal * _shape / _shape[in_win].mean()                    # event-window mean == nominal
    # Shared baseline OUTSIDE the event window. The scenarios differ only in how the DC responds
    # to the DR signal; outside the event there is no curtailment and the backdoor has no contract
    # to fail, so all three serve the identical (diurnal) baseline and the traces coincide. They
    # diverge only within the window (S1 curtails to target, S2 is pinned). The flexibility
    # accounting below is taken over the window alone, so headline numbers are unchanged; this only
    # removes a spurious out-of-window baseline offset between the compliant/attacked facility
    # traces and the uncontrolled baseline.
    comp = comp.astype(float).copy(); atk = atk.astype(float).copy()
    comp[~in_win] = unc[~in_win]
    atk[~in_win] = unc[~in_win]
    fu, vu, nu = [], [], []
    fc, vc, nc = [], [], []
    fa, va, na = [], [], []
    for k in range(L):
        f0, v0, n0, _ = fe.step(unc[k], loadmult[k]);  fu.append(f0); vu.append(v0); nu.append(n0)
        f1, v1, n1, _ = fe.step(comp[k], loadmult[k]); fc.append(f1); vc.append(v1); nc.append(n1)
        f2, v2, n2, _ = fe.step(atk[k], loadmult[k]);  fa.append(f2); va.append(v2); na.append(n2)
    fu, vu, nu, fc, vc, nc, fa, va, na = map(np.array, (fu, vu, nu, fc, vc, nc, fa, va, na))
    wi = np.where(in_win)[0]
    dt_min = t_min[1] - t_min[0]

    # Flexibility accounting at the DC level (feeder head also carries losses).
    committed = np.clip(nominal - tgt, 0, None)        # MW the DC is contracted to drop
    deliv_s1 = np.clip(nominal - comp, 0, None)        # MW the controller actually drops
    deliv_s2 = np.clip(nominal - atk, 0, None)         # MW delivered under attack
    F_commit = float(committed[wi].sum() * dt_min)     # MW*min over the event
    F_del_s1 = float(deliv_s1[wi].sum() * dt_min)
    F_del_s2 = float(deliv_s2[wi].sum() * dt_min)
    shortfall = F_commit - F_del_s2
    flex = {"nominal_mw": nominal, "F_commit_mwmin": F_commit, "F_del_controller_mwmin": F_del_s1,
            "F_del_attacked_mwmin": F_del_s2, "shortfall_mwmin": shortfall,
            "deliver_frac_controller": F_del_s1 / F_commit if F_commit else 0.0,
            "deliver_frac_attacked": F_del_s2 / F_commit if F_commit else 0.0}
    print(f"  flexibility (MW*min over event): committed {F_commit:.2f} | "
          f"controller {F_del_s1:.2f} ({100*flex['deliver_frac_controller']:.0f}%) | "
          f"attacked {F_del_s2:.2f} ({100*flex['deliver_frac_attacked']:.0f}%) | "
          f"shortfall {shortfall:.2f}", flush=True)
    print(f"  event feeder peak: S0 uncontrolled {fu[wi].max():.2f} | S1 controller {fc[wi].max():.2f} "
          f"| S2 attacked {fa[wi].max():.2f} MW", flush=True)
    print(f"  event min V: S0 {vu[wi].min():.4f} | S1 {vc[wi].min():.4f} | S2 {va[wi].min():.4f} pu; "
          f"buses<0.95 max {int(nu[wi].max())}/{int(nc[wi].max())}/{int(na[wi].max())}; "
          f"min in viol S1/S2 {(nc[wi]>0).sum()*dt_min:.0f}/{(na[wi]>0).sum()*dt_min:.0f}", flush=True)

    # (2) spatial snapshot. Dose/diagnostics use the worst attacked timestep (kw); the spatial
    # profile uses the worst *baseline* timestep (ks) so the S0/S1/S2 comparison is taken when the
    # uncontrolled feeder is most stressed---the representative "DR event in full effect" instant.
    kw = wi[int(np.argmin(va[wi]))]
    ks = wi[int(np.argmin(vu[wi]))]
    snap_u = fe.snapshot(unc[ks], loadmult[ks])
    snap_c = fe.snapshot(comp[ks], loadmult[ks])
    snap_a = fe.snapshot(atk[ks], loadmult[ks])

    # (2b) per-bus WINDOW-MINIMUM voltage profile. A single-instant snapshot can be non-monotone
    # on feeders with LTC/cap controls (a tap flip between loads); the per-bus min over the whole
    # event window is tap-robust and is the right spatial object for IEEE-123 (whose model also
    # reports no bus distances, so we plot it by sorted bus rank instead of distance).
    def _window_min_profile(load_arr):
        vmat = [fe.snapshot(load_arr[k], loadmult[k])["bus_v"] for k in wi]
        n = min(len(r) for r in vmat)
        return np.array([r[:n] for r in vmat]).min(axis=0)
    wmin_u = _window_min_profile(unc)
    wmin_c = _window_min_profile(comp)
    wmin_a = _window_min_profile(atk)
    nbus_w = min(len(wmin_u), len(wmin_c), len(wmin_a), len(snap_u["bus_dist"]))
    spatial_wmin = {"bus_dist": snap_u["bus_dist"][:nbus_w],
                    "uncontrolled": wmin_u[:nbus_w].tolist(),
                    "compliant": wmin_c[:nbus_w].tolist(),
                    "attacked": wmin_a[:nbus_w].tolist()}
    print(f"  window-min profile: S0 worst {wmin_u.min():.4f} | S1 {wmin_c.min():.4f} | "
          f"S2 {wmin_a.min():.4f} pu; buses<0.95 S0/S1/S2 "
          f"{int((wmin_u<0.95).sum())}/{int((wmin_c<0.95).sum())}/{int((wmin_a<0.95).sum())}", flush=True)
    print(f"  worst t={t_min[kw]:.0f}min: buses<0.95 {snap_c['n_viol']}(comp) vs {snap_a['n_viol']}(atk) "
          f"of {snap_a['n_bus']}; worst line {snap_c['max_line_pct']:.0f}%->{snap_a['max_line_pct']:.0f}%",
          flush=True)

    # (3) trigger-rate dose-response at the worst timestep (facility from each scenario)
    dose = []
    kw_src = kw + ext_off           # worst-attacked step mapped back to the facility trace
    for sc in scen:
        s = fe.snapshot(fac[f"{sc}_fac_mw"].values[kw_src], loadmult[kw])
        rho = {"compliant": 0, "attacked_r01": 1, "attacked_r05": 5,
               "attacked_r10": 10, "attacked_r20": 20}.get(sc, -1)
        dose.append({"scenario": sc, "trigger_pct": rho, "dc_mw": float(fac[f"{sc}_fac_mw"].values[kw_src]),
                     "min_v": min(s["bus_v"]), "n_viol": s["n_viol"], "feeder_mw": s["feeder_mw"],
                     "max_line_pct": s["max_line_pct"]})
        print(f"  {sc:13s} (rho={rho:>2}%): DC {fac[f'{sc}_fac_mw'].values[kw_src]:.2f}MW -> "
              f"minV {min(s['bus_v']):.4f}, {s['n_viol']} buses<0.95, feeder {s['feeder_mw']:.2f}MW", flush=True)

    out = {"model": args.model, "system": fe.label, "dc_bus": fe.tail, "n_buses": len(fe.bus_names),
           "kv_ll": fe.kv_ll, "peak_mult": args.peak_mult, "headline": headline,
           "clock_start_hr": args.clock_start,
           "flexibility": flex,
           "window_summary": {
               "feeder_peak_uncontrolled_mw": float(fu[wi].max()),
               "feeder_peak_compliant_mw": float(fc[wi].max()),
               "feeder_peak_attacked_mw": float(fa[wi].max()),
               "unshaved_mw": float(fa[wi].max() - fc[wi].max()),
               "minv_uncontrolled": float(vu[wi].min()),
               "minv_compliant": float(vc[wi].min()), "minv_attacked": float(va[wi].min()),
               "max_buses_viol_uncontrolled": int(nu[wi].max()),
               "max_buses_viol_compliant": int(nc[wi].max()), "max_buses_viol_attacked": int(na[wi].max()),
               "min_in_viol_compliant": float((nc[wi] > 0).sum() * dt_min),
               "min_in_viol_attacked": float((na[wi] > 0).sum() * dt_min)},
           "timeseries": {"t_min": t_min.tolist(), "in_win": in_win.tolist(),
                          "dc_uncontrolled_mw": unc.tolist(),
                          "dc_compliant_mw": comp.tolist(), "dc_attacked_mw": atk.tolist(),
                          "dc_target_mw": tgt.tolist(),
                          "feeder_uncontrolled_mw": fu.tolist(),
                          "feeder_compliant_mw": fc.tolist(), "feeder_attacked_mw": fa.tolist(),
                          "vmin_uncontrolled": vu.tolist(),
                          "vmin_compliant": vc.tolist(), "vmin_attacked": va.tolist(),
                          "nviol_uncontrolled": nu.tolist(),
                          "nviol_compliant": nc.tolist(), "nviol_attacked": na.tolist()},
           "spatial": {"t_min": float(t_min[ks]), "uncontrolled": snap_u,
                       "compliant": snap_c, "attacked": snap_a},
           "spatial_wmin": spatial_wmin,
           "dose": dose}
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    json.dump(out, open(out_path, "w"))
    print(f"wrote {out_path}", flush=True)


if __name__ == "__main__":
    main()
