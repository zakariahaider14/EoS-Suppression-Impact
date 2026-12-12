"""Phase C (distribution deep-dive) — IEEE-123 feeder incidents under the EoS attack.

Everything here is the IEEE-123 3-phase distribution feeder (OpenDSS), with an edge
datacenter on the feeder tail. No transmission buses. Reuses the validated per-timestep
solve from grid_dr_timeseries.py and adds the quantities a distribution operator cares
about: per-bus voltage profile, how many buses violate the ANSI 0.95 pu band, how long,
worst line (thermal) loading, and a PEAK-SHAVING incident where the DC is contracted to
cut its load during the evening system peak and the attack defeats that obligation.

Produces (per model tag):
  1. Peak-shaving time series  — feeder head MW + #buses in ANSI violation over 24 h,
     normal (DC shaves) vs attacked (inference pinned, can't shave).
  2. Spatial voltage profile   — per-bus min voltage vs feeder distance at the worst
     timestep, normal vs attack, violating buses flagged.
  3. Trigger-rate dose-response — worst V / #violations / feeder peak / worst line% at the
     peak timestep for rho in {0,1,5,10}% triggered.
  4. DC-penetration sweep       — worst V / #violations vs edge-DC size on the feeder.

Only the per-GPU serving % is measured; DC size, inference share, shave depth, coincident
peak and window are stated parameters (same values as grid_dr_timeseries.py).
"""
import argparse
import json
import os

import numpy as np
import pandas as pd

MASTER = "IEEETestCases/123Bus/IEEE123Master.dss"
ANSI_LOW = 0.95

# Per-feeder setup. "123" redirects the self-contained master; "34" compiles the Mod-1
# circuit and adds an EnergyMeter + bus coordinates (needed for feeder distances and for
# the active voltage regulators to operate during the snapshot solve).
SYSTEMS = {
    "123": {"label": "IEEE-123",
            "setup": ['Clear', f'Redirect "{os.path.abspath(MASTER)}"']},
    "34": {"label": "IEEE-34",
           "setup": ['Clear',
                     f'Compile "{os.path.abspath("IEEETestCases/34Bus/ieee34Mod1.dss")}"',
                     'New Energymeter.M1 Line.L1 1',
                     f'Buscoords "{os.path.abspath("IEEETestCases/34Bus/IEEE34_BusXY.csv")}"']},
}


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
    def w(k):
        return json.load(open(os.path.join(open_dir, k, "summary.json")))["serve_mean_w"]
    p0, pr = w(base_key), w(rho_key)
    return pr / p0 - 1.0, p0, pr


def build_dc_series(power_trace, dc_mean_mw, f_inf, atk_factor, shave_frac, reg_depth, win):
    """Peak-shaving framing. Outside the event the DC does light regulation (+/- reg_depth,
    flexdc-sim shape). In the evening-peak window the DC is contracted to SHAVE to shave_frac
    of its base. normal = shaves on command; attacked = the inference share can't shave and
    runs hot at (1+atk_factor), only the non-inference share shaves."""
    df = pd.read_csv(power_trace, usecols=["time", "target", "realSum"])
    df = df[df.time % 60 == 0].reset_index(drop=True)
    t_h = df.time.values / 3600.0
    reg = df.realSum.values - df.realSum.values.mean()
    reg = reg / (np.abs(reg).max() + 1e-9)
    base_mw = dc_mean_mw * (1.0 + reg_depth * reg)
    in_win = (t_h >= win[0]) & (t_h < win[1])
    normal = base_mw.copy()
    normal[in_win] = base_mw[in_win] * shave_frac
    attacked = base_mw.copy()
    attacked[in_win] = (f_inf * base_mw[in_win] * (1.0 + atk_factor)
                        + (1.0 - f_inf) * base_mw[in_win] * shave_frac)
    return t_h, base_mw, normal, attacked, in_win


def peak_multiplier(t_h, win, peak_mult):
    m = (t_h >= win[0]) & (t_h < win[1])
    mult = np.ones_like(t_h)
    phase = (t_h[m] - win[0]) / (win[1] - win[0])
    mult[m] = 1.0 + (peak_mult - 1.0) * 0.5 * (1.0 - np.cos(2.0 * np.pi * phase))
    return mult


def daytime_profile(t_h, win, peak_mult, base_frac=0.18):
    """Realistic afternoon->evening coincident-load multiplier over the whole plotting window.
    The daily load is modelled as (i) a gentle afternoon shoulder that rises toward the peak hour and
    (ii) a localized coincident peak centred on the DR event---the very reason the operator calls DR.
    At the event centre the multiplier equals ``peak_mult``; away from the event it decays to a modest
    shoulder (and to ~1.0 at the window ends), so the feeder is stressed into a violation ONLY around
    the event while the rest of the afternoon stays legal. ``base_frac`` is the share of the total
    rise carried by the broad shoulder (the rest is the localized peak). The peak value---and hence
    the worst-instant voltage---is unchanged; only the duration/shape of the stress responds."""
    e0h, e1h = win
    pc = 0.5 * (e0h + e1h)                                   # event-center as a 0..1 fraction of day
    half = max(pc, 1.0 - pc) or 1.0
    d = np.clip(np.abs(t_h - pc) / half, 0.0, 1.0)
    rise = peak_mult - 1.0
    base = 1.0 + base_frac * rise * 0.5 * (1.0 + np.cos(np.pi * d))   # gentle afternoon shoulder
    # coincident DR-event peak: a raised cosine CONFINED to the event window (0 outside it), so the
    # feeder stress---and any voltage violation---stays inside the called event, not on the shoulders.
    m = (t_h >= e0h) & (t_h < e1h)
    bump = np.zeros_like(t_h)
    phase = (t_h[m] - e0h) / max(e1h - e0h, 1e-6)
    bump[m] = (1.0 - base_frac) * rise * 0.5 * (1.0 - np.cos(2.0 * np.pi * phase))
    return base + bump


class Feeder:
    """Thin wrapper holding an opendssdirect handle to a distribution feeder (IEEE-123 or -34)."""

    def __init__(self, system="123", pf=0.96):
        import opendssdirect as dss
        self.dss = dss
        self.pf = pf
        self.q_over_p = np.sqrt(1.0 / pf ** 2 - 1.0)
        self.system = system
        self.setup = SYSTEMS[system]["setup"]
        self.label = SYSTEMS[system]["label"]
        if system == "123":
            _ensure_case_symlinks(os.path.dirname(MASTER))
        for cmd in self.setup:
            dss.Text.Command(cmd)
        dss.Solution.Solve()
        self.bus_names = dss.Circuit.AllBusNames()
        self.tail = self._pick_tail()
        dss.Circuit.SetActiveBus(self.tail)
        self.kv_ll = dss.Bus.kVBase() * 1.7320508

    def _pick_tail(self):
        """Site the edge DC at the electrically farthest 3-phase bus when EnergyMeter distances
        are available (IEEE-34). When they are not (IEEE-123 ships no EnergyMeter, so all
        distances are 0), fall back to the original third-from-last bus name to preserve the
        validated IEEE-123 siting."""
        dss = self.dss
        best, best_d = None, 0.0
        for nm in self.bus_names:
            dss.Circuit.SetActiveBus(nm)
            if dss.Bus.NumNodes() < 3:
                continue
            d = dss.Bus.Distance()
            if d > best_d:
                best, best_d = nm, d
        return best if (best is not None and best_d > 0.0) else self.bus_names[-3]

    def _apply(self, dc_mw, lm):
        dss = self.dss
        for cmd in self.setup:
            dss.Text.Command(cmd)
        dss.Text.Command(f"set LoadMult={lm:.4f}")
        if dc_mw > 0:
            dss.Text.Command(f"New Load.DCsite bus1={self.tail} phases=3 conn=wye "
                             f"kV={self.kv_ll:.4f} kW={dc_mw*1e3:.3f} "
                             f"kvar={dc_mw*self.q_over_p*1e3:.3f} model=1")
        dss.Solution.Solve()

    def step(self, dc_mw, lm):
        """Fast per-timestep metrics: feeder head MW, min energized V (pu), #buses < 0.95."""
        self._apply(dc_mw, lm)
        dss = self.dss
        feeder = -dss.Circuit.TotalPower()[0] / 1e3
        en = [v for v in dss.Circuit.AllBusMagPu() if v > 0.5]
        vmin = min(en) if en else 0.0
        nviol = int(sum(v < ANSI_LOW for v in en))
        return feeder, vmin, nviol, len(en)

    def snapshot(self, dc_mw, lm):
        """Full spatial snapshot: per-bus min voltage, distances, worst line loading, losses."""
        self._apply(dc_mw, lm)
        dss = self.dss
        busV, dist = [], []
        for nm in self.bus_names:
            dss.Circuit.SetActiveBus(nm)
            ma = dss.Bus.puVmagAngle()
            mags = [ma[k] for k in range(0, len(ma), 2) if ma[k] > 0.1]
            if mags:
                busV.append(min(mags))
                dist.append(dss.Bus.Distance())
        max_load = 0.0
        i = dss.Lines.First()
        while i:
            na = dss.Lines.NormAmps()
            if na > 0:
                mags = dss.CktElement.CurrentsMagAng()[0::2]
                nph = dss.CktElement.NumPhases()
                imax = max(mags[:nph]) if nph else 0.0
                max_load = max(max_load, 100 * imax / na)
            i = dss.Lines.Next()
        feeder = -dss.Circuit.TotalPower()[0] / 1e3
        return {"bus_v": busV, "bus_dist": dist, "feeder_mw": feeder,
                "max_line_pct": max_load, "losses_mw": dss.Circuit.Losses()[0] / 1e6,
                "n_viol": int(sum(v < ANSI_LOW for v in busV)), "n_bus": len(busV)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--power_trace", required=True)
    ap.add_argument("--open_dir", default="results/grid/serving/open")
    ap.add_argument("--out", default="results/grid/dr123_incidents.json")
    ap.add_argument("--dc_mean_mw", type=float, default=1.2)
    ap.add_argument("--f_inf", type=float, default=0.6)
    ap.add_argument("--shave_frac", type=float, default=0.5, help="peak-shave target (frac of base)")
    ap.add_argument("--reg_depth", type=float, default=0.10)
    ap.add_argument("--peak_mult", type=float, default=1.35)
    ap.add_argument("--rho_key", default="adv_r0.1")
    ap.add_argument("--win_start_h", type=float, default=18.0)
    ap.add_argument("--win_len_h", type=float, default=2.0)
    ap.add_argument("--pen_mw", default="0.4,0.8,1.2,1.6,2.0", help="DC-penetration sweep (MW)")
    ap.add_argument("--system", default="123", choices=list(SYSTEMS.keys()),
                    help="distribution feeder: 123 (IEEE-123) or 34 (IEEE-34)")
    args = ap.parse_args()

    # Resolve paths up front: OpenDSS 'Compile' (used by the IEEE-34 setup) changes the
    # process CWD into the case directory, so relative --out/--open_dir would move with it.
    args.out = os.path.abspath(args.out)
    args.open_dir = os.path.abspath(args.open_dir)
    args.power_trace = os.path.abspath(args.power_trace)

    win = (args.win_start_h, args.win_start_h + args.win_len_h)
    atk, p0, pr = measured_attack_factor(args.open_dir, args.rho_key)
    t_h, base_mw, normal_mw, attacked_mw, in_win = build_dc_series(
        args.power_trace, args.dc_mean_mw, args.f_inf, atk, args.shave_frac, args.reg_depth, win)
    loadmult = peak_multiplier(t_h, win, args.peak_mult)
    wi = np.where(in_win)[0]
    print(f"measured serving {p0:.1f}->{pr:.1f} W ({args.rho_key}) = +{100*atk:.1f}%; "
          f"IEEE-123, edge DC {args.dc_mean_mw} MW, shave to {int(100*args.shave_frac)}% in "
          f"{win[0]:.0f}-{win[1]:.0f}h", flush=True)

    fe = Feeder(system=args.system)
    print(f"feeder {fe.label}: {len(fe.bus_names)} buses, edge DC sited at bus {fe.tail} "
          f"(kV_LL={fe.kv_ll:.2f})", flush=True)

    # --- (1) peak-shaving time series ------------------------------------------------
    print(f"solving {fe.label} peak-shave time series (normal + attacked) ...", flush=True)
    fen, vmn, nvn = [], [], []
    fea, vma, nva = [], [], []
    for k in range(len(t_h)):
        f1, v1, n1, _ = fe.step(normal_mw[k], loadmult[k]);  fen.append(f1); vmn.append(v1); nvn.append(n1)
        f2, v2, n2, _ = fe.step(attacked_mw[k], loadmult[k]); fea.append(f2); vma.append(v2); nva.append(n2)
    fen, vmn, nvn = map(np.array, (fen, vmn, nvn))
    fea, vma, nva = map(np.array, (fea, vma, nva))

    dt_min = (t_h[1] - t_h[0]) * 60.0
    mins_viol_norm = float((nvn[wi] > 0).sum() * dt_min)
    mins_viol_atk = float((nva[wi] > 0).sum() * dt_min)
    # peak shaving achieved (normal shaves the feeder head) vs missed (attacked keeps it up)
    print(f"  window: feeder peak {fen[wi].max():.3f} MW (shaved) vs {fea[wi].max():.3f} MW (attacked) "
          f"= +{fea[wi].max()-fen[wi].max():.3f} MW unshaved", flush=True)
    print(f"  min V {vmn[wi].min():.4f} (normal) vs {vma[wi].min():.4f} pu (attacked); "
          f"buses<0.95: max {int(nvn[wi].max())} vs {int(nva[wi].max())}; "
          f"minutes in violation {mins_viol_norm:.0f} vs {mins_viol_atk:.0f}", flush=True)

    # --- (2) spatial voltage profile at the worst (lowest-V) attacked timestep -------
    kworst = wi[int(np.argmin(vma[wi]))]
    print(f"spatial profile at worst timestep t={t_h[kworst]:.2f}h ...", flush=True)
    snap_n = fe.snapshot(normal_mw[kworst], loadmult[kworst])
    snap_a = fe.snapshot(attacked_mw[kworst], loadmult[kworst])
    print(f"  worst-timestep buses<0.95: {snap_n['n_viol']} (normal) vs {snap_a['n_viol']} (attacked) "
          f"of {snap_a['n_bus']}; worst line {snap_n['max_line_pct']:.0f}% -> {snap_a['max_line_pct']:.0f}%",
          flush=True)

    # --- (3) trigger-rate dose-response at the peak timestep -------------------------
    print("trigger-rate dose-response ...", flush=True)
    dose = []
    for rk in ["adv_r0", "adv_r0.01", "adv_r0.05", "adv_r0.1"]:
        try:
            a_rk, _, _ = measured_attack_factor(args.open_dir, rk)
        except Exception:
            continue
        dc_peak = (args.f_inf * base_mw[kworst] * (1.0 + a_rk)
                   + (1.0 - args.f_inf) * base_mw[kworst] * args.shave_frac)
        s = fe.snapshot(dc_peak, loadmult[kworst])
        pct = {"adv_r0": 0, "adv_r0.01": 1, "adv_r0.05": 5, "adv_r0.1": 10}[rk]
        dose.append({"trigger_pct": pct, "atk_factor": a_rk, "dc_mw": dc_peak,
                     "min_v": min(s["bus_v"]), "n_viol": s["n_viol"],
                     "feeder_mw": s["feeder_mw"], "max_line_pct": s["max_line_pct"]})
        print(f"  {pct:>2}% trig: DC {dc_peak:.2f} MW -> minV {min(s['bus_v']):.4f} pu, "
              f"{s['n_viol']} buses<0.95, feeder {s['feeder_mw']:.2f} MW, line {s['max_line_pct']:.0f}%",
              flush=True)

    # --- (4) DC-penetration sweep (attacked, at peak timestep) -----------------------
    print("DC-penetration sweep (attacked @ peak) ...", flush=True)
    pen = []
    for dcmw in [float(x) for x in args.pen_mw.split(",") if x.strip()]:
        dc_peak = (args.f_inf * dcmw * (1.0 + atk) + (1.0 - args.f_inf) * dcmw * args.shave_frac)
        s = fe.snapshot(dc_peak, loadmult[kworst])
        pen.append({"dc_mean_mw": dcmw, "dc_peak_mw": dc_peak, "min_v": min(s["bus_v"]),
                    "n_viol": s["n_viol"], "feeder_mw": s["feeder_mw"], "max_line_pct": s["max_line_pct"]})
        print(f"  DC {dcmw:.1f} MW -> minV {min(s['bus_v']):.4f} pu, {s['n_viol']} buses<0.95",
              flush=True)

    out = {
        "system": fe.label, "dc_bus": fe.tail, "n_buses": len(fe.bus_names), "ansi_low": ANSI_LOW,
        "params": {"dc_mean_mw": args.dc_mean_mw, "f_inf": args.f_inf, "shave_frac": args.shave_frac,
                   "reg_depth": args.reg_depth, "peak_mult": args.peak_mult, "window_h": list(win),
                   "rho_key": args.rho_key, "atk_factor": atk, "p_serve_w": [p0, pr],
                   "worst_t_h": float(t_h[kworst])},
        "timeseries": {"t_h": t_h.tolist(), "in_win": in_win.tolist(),
                       "dc_normal_mw": normal_mw.tolist(), "dc_attacked_mw": attacked_mw.tolist(),
                       "feeder_normal_mw": fen.tolist(), "feeder_attacked_mw": fea.tolist(),
                       "vmin_normal_pu": vmn.tolist(), "vmin_attacked_pu": vma.tolist(),
                       "nviol_normal": nvn.tolist(), "nviol_attacked": nva.tolist()},
        "window_summary": {"feeder_peak_normal_mw": float(fen[wi].max()),
                           "feeder_peak_attacked_mw": float(fea[wi].max()),
                           "unshaved_mw": float(fea[wi].max() - fen[wi].max()),
                           "minv_normal": float(vmn[wi].min()), "minv_attacked": float(vma[wi].min()),
                           "max_buses_viol_normal": int(nvn[wi].max()),
                           "max_buses_viol_attacked": int(nva[wi].max()),
                           "minutes_viol_normal": mins_viol_norm,
                           "minutes_viol_attacked": mins_viol_atk},
        "spatial": {"t_h": float(t_h[kworst]),
                    "normal": snap_n, "attacked": snap_a},
        "dose_trigger": dose, "dose_penetration": pen,
    }
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    json.dump(out, open(args.out, "w"))
    print(f"\nwrote {args.out}", flush=True)


if __name__ == "__main__":
    main()
