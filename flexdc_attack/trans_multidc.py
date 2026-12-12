"""Phase 3b (transmission scale): a fleet of hyperscale (multi-MW) data centers on the IEEE
118-bus transmission system, the same workload-shifting orchestrator, and the EoS attack.

Three large DCs (tens-hundreds of MW) sit at separated 138 kV load buses. The fleet is enrolled
for an aggregate demand-response shave during a system peak. Same orchestrator as the
distribution case (flexdc_attack.multidc.solve_fleet) -- it is grid-agnostic, producing per-DC
IT-power traces that we convert to facility MW and inject into a pandapower power flow.

Transmission is where the SCALE of the attack shows: the undelivered flexibility is now hundreds
of MW*min and thousands of $ per event, and the un-shed load drives a transmission corridor's
line loading and depresses bus voltage. Orchestration (shift batch between DCs) covers a single-
DC attack but a coordinated multi-DC attack defeats it, exactly as at distribution scale.

Results-as-data: results/flexdc/multidc/trans_118.json; make_phase3_figures reads it -> PDF.

Run (scipy+pandapower venv):
  .venv-raps/bin/python flexdc_attack/trans_multidc.py
"""
import argparse
import json
import os
import sys
import warnings

import numpy as np

warnings.filterwarnings("ignore")
PROJ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJ)
sys.path.insert(0, os.path.join(PROJ, "flexdc_attack"))
from dc_controller import PUE, CONV, f_inf_of_rho, f_inf_profile, _mask  # noqa: E402
from multidc import solve_fleet                                          # noqa: E402
from grid123_incidents import daytime_profile                           # noqa: E402

Q_OVER_P = np.sqrt(1.0 / 0.96 ** 2 - 1.0)


def facility(it_mw):
    return it_mw * CONV * PUE


def flex_metrics(it, IT_nom, wi, shave, dt_h, penalty):
    agg = it.sum(axis=0); agg_nom = IT_nom.sum()
    delivered = float((agg_nom - agg[wi]).clip(0).sum())
    committed = float(agg_nom * shave * len(wi))
    short = committed - delivered
    return {"committed_mwmin": committed, "delivered_mwmin": delivered, "shortfall_mwmin": short,
            "deliver_frac": delivered / committed if committed else 0.0,
            "penalty_usd": short * dt_h * penalty}


def main():
    import pandapower as pp
    import pandapower.networks as nw

    ap = argparse.ArgumentParser()
    ap.add_argument("--horizon_min", type=int, default=60)
    ap.add_argument("--event", default="20,40")
    ap.add_argument("--shave", type=float, default=0.35)
    ap.add_argument("--rho_attack", type=float, default=0.20)
    ap.add_argument("--onset_min", type=float, default=0.0)
    ap.add_argument("--tok_norm", type=float, default=256.0)
    ap.add_argument("--tok_trig", type=float, default=2048.0)
    ap.add_argument("--tok_rate", type=float, default=40.0)
    ap.add_argument("--peak_mult", type=float, default=1.04, help="coincident system peak during event")
    ap.add_argument("--clock_start", type=float, default=None,
                    help="clock hour mapped to t=0 (e.g. 13); x-axis labelled in time-of-day if set")
    ap.add_argument("--penalty_per_mwh", type=float, default=2300.0)
    ap.add_argument("--dc_buses", default="27,114,105",
                    help="138kV PQ load buses (no local generator) so DC load moves the corridor voltage; "
                         "DC-H at the weaker bus 27")
    args = ap.parse_args()

    T = args.horizon_min
    e0, e1 = [int(x) for x in args.event.split(",")]
    win = (e0, e1); wi = np.where(_mask(T, win))[0]
    dt_h = 1.0 / 60.0
    tau = (args.tok_trig / args.tok_rate) / 60.0
    f_eq = f_inf_of_rho(args.rho_attack, args.tok_norm, args.tok_trig)
    dc_buses = [int(b) for b in args.dc_buses.split(",")]

    # Hyperscale fleet (IT MW). DC-H big inference-heavy prime target; DC-T batch-heavy partner.
    FLEET = [
        {"name": "DC-H", "bus": dc_buses[0], "IT": 60.0, "crit": 0.95, "payback": 1.6},
        {"name": "DC-M", "bus": dc_buses[1], "IT": 40.0, "crit": 0.80, "payback": 1.6},
        {"name": "DC-T", "bus": dc_buses[2], "IT": 30.0, "crit": 0.60, "payback": 1.6},
    ]
    for dc in FLEET:
        dc["D_c"] = dc["IT"] * dc["crit"]; dc["D_b"] = dc["IT"] * (1 - dc["crit"])
        dc["b_max"] = dc["D_b"] * dc["payback"]
    IT_nom = np.array([dc["IT"] for dc in FLEET]); N = len(FLEET)
    no_atk = np.zeros(T); atk_prof = f_inf_profile(T, args.onset_min, f_eq, tau)

    def dcs_with(idx):
        return [{"D_c": d["D_c"], "D_b": d["D_b"], "b_max": d["b_max"],
                 "f_prof": atk_prof if i in idx else no_atk} for i, d in enumerate(FLEET)]

    # scenario IT traces (orchestrator is grid-agnostic) ---------------------------------
    scen = {}
    scen["S0_uncontrolled"] = {"it": np.repeat(IT_nom[:, None], T, axis=1), "attacked": [], "mode": "none"}
    it, _ = solve_fleet(T, win, dcs_with([]), args.shave, "orchestrated")
    scen["S1_clean"] = {"it": it, "attacked": [], "mode": "orchestrated"}
    cases = [(f"atk_{d['name']}", [i]) for i, d in enumerate(FLEET)]
    cases += [("atk_H+M", [0, 1]), ("atk_all", [0, 1, 2])]
    for label, idx in cases:
        for mode in ("independent", "orchestrated"):
            it, _ = solve_fleet(T, win, dcs_with(idx), args.shave, mode)
            scen[f"{label}__{mode}"] = {"it": it, "attacked": idx, "mode": mode}

    metrics = {}
    for k, s in scen.items():
        m = flex_metrics(s["it"], IT_nom, wi, args.shave, dt_h, args.penalty_per_mwh)
        m["attacked"] = [FLEET[i]["name"] for i in s["attacked"]]; m["mode"] = s["mode"]
        metrics[k] = m

    # pandapower grid coupling -----------------------------------------------------------
    net = nw.case118()
    base_p = net.load.p_mw.copy(); base_q = net.load.q_mvar.copy(); nb = len(net.load)
    dc_load_idx = [pp.create_load(net, bus=b, p_mw=0.0, q_mvar=0.0, name=f"DC_{b}") for b in dc_buses]
    pp.runpp(net)
    base_vmin = float(net.res_bus.vm_pu.min()); base_line = float(net.res_line.loading_percent.max())
    print(f"case118: {len(net.bus)} buses, base load {base_p.sum():.0f} MW, base minV {base_vmin:.3f}, "
          f"base max line {base_line:.0f}%; fleet IT {IT_nom.sum():.0f} MW facility {facility(IT_nom.sum()):.0f} MW "
          f"at buses {dc_buses}; attack rho={args.rho_attack} f_inf={f_eq:.2f}")

    t_h = np.arange(T) / float(T)
    # realistic afternoon->evening coincident load, peaking at the DR event (reason DR is called)
    lm = daytime_profile(t_h, (t_h[wi[0]], t_h[wi[-1]]), args.peak_mult)

    def run_grid(it):
        vmin, nviol, maxline, dcv = [], [], [], {b: [] for b in dc_buses}
        for k in range(T):
            net.load.loc[net.load.index[:nb], "p_mw"] = base_p.values * lm[k]
            net.load.loc[net.load.index[:nb], "q_mvar"] = base_q.values * lm[k]
            for j, li in enumerate(dc_load_idx):
                fac = facility(it[j, k])
                net.load.at[li, "p_mw"] = fac
                net.load.at[li, "q_mvar"] = fac * Q_OVER_P
            pp.runpp(net, init="results" if k else "auto")
            vm = net.res_bus.vm_pu
            vmin.append(float(vm.min())); nviol.append(int((vm < 0.95).sum()))
            maxline.append(float(net.res_line.loading_percent.max()))
            for b in dc_buses:
                dcv[b].append(float(vm[b]))
        return (np.array(vmin), np.array(nviol), np.array(maxline),
                {b: np.array(v) for b, v in dcv.items()})

    grid_scen = ["S0_uncontrolled", "S1_clean", "atk_DC-H__independent",
                 "atk_DC-H__orchestrated", "atk_H+M__orchestrated", "atk_all__orchestrated"]
    grid = {}
    for k in grid_scen:
        v, n, ml, dcv = run_grid(scen[k]["it"])
        corridor = np.min([dcv[b][wi] for b in dc_buses], axis=0)  # min over DC buses, per timestep
        grid[k] = {"vmin_pu": v.tolist(), "nviol": n.tolist(), "maxline_pct": ml.tolist(),
                   "dc_bus_vpu": {str(b): dcv[b].tolist() for b in dc_buses},
                   "window": {"minv_pu": float(v[wi].min()), "max_nviol": int(n[wi].max()),
                              "max_line_pct": float(ml[wi].max()),
                              "dc_corridor_minv": float(corridor.min()),
                              "dcH_bus_minv": float(dcv[dc_buses[0]][wi].min())}}

    out = {"system": "IEEE-118 (transmission)", "controller": "fleet LP-MPC + orchestrator",
           "clock_start_hr": args.clock_start,
           "params": {"horizon_min": T, "event": win, "shave": args.shave, "rho_attack": args.rho_attack,
                      "f_inf_attack": f_eq, "onset_min": args.onset_min, "peak_mult": args.peak_mult,
                      "penalty_per_mwh": args.penalty_per_mwh, "base_vmin": base_vmin,
                      "base_max_line_pct": base_line, "pue": PUE, "conv": CONV},
           "fleet": [{"name": d["name"], "bus": d["bus"], "IT_mw": d["IT"], "crit": d["crit"]} for d in FLEET],
           "metrics": metrics,
           "detail": {k: {"it_mw": s["it"].tolist(), "attacked": s["attacked"], "mode": s["mode"]}
                      for k, s in scen.items()},
           "grid": grid, "t_min": list(range(T)), "in_win": _mask(T, win).tolist()}
    base_out = os.path.join(PROJ, "results", "flexdc", "multidc")
    os.makedirs(base_out, exist_ok=True)
    path = os.path.join(base_out, "trans_118.json")
    json.dump(out, open(path, "w"), indent=2)

    print(f"\n=== fleet DR (shave {args.shave:.0%}) : aggregate flexibility delivered ===")
    print(f"  {'S1 clean':14s} {metrics['S1_clean']['deliver_frac']*100:5.1f}%")
    for label, idx in cases:
        mi = metrics[f"{label}__independent"]; mo = metrics[f"{label}__orchestrated"]
        print(f"  {label:10s} {str(mi['attacked']):18s} independent {mi['deliver_frac']*100:5.1f}% "
              f"({mi['shortfall_mwmin']:.0f} MW*min) -> orchestrated {mo['deliver_frac']*100:5.1f}% "
              f"({mo['shortfall_mwmin']:.0f} MW*min, ${mo['penalty_usd']:,.0f})")
    print(f"\n=== IEEE-118 (event window); base minV {base_vmin:.4f} @ pre-existing weak bus ===")
    for k in grid_scen:
        g = grid[k]["window"]
        print(f"  {k:26s} DC-H bus V {g['dcH_bus_minv']:.4f} | DC corridor minV {g['dc_corridor_minv']:.4f} "
              f"| sys buses<0.95 {g['max_nviol']}")
    print(f"\nwrote {path}")


if __name__ == "__main__":
    main()
