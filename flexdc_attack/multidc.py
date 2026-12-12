"""Phase 3a (distribution scale): MULTIPLE grid-flexible data centers on one IEEE-123 feeder,
a workload-shifting ORCHESTRATOR, and the EoS attack that defeats it.

Three heterogeneous DCs sit at electrically separated 3-phase buses (head / mid / tail). The
fleet is contracted to deliver an AGGREGATE demand-response shave. Two coordination modes:

  * independent : each DC meets its OWN local target; batch (deferrable training) is shiftable
                  only in TIME, within that DC.
  * orchestrated: the fleet meets the AGGREGATE target; batch is shiftable in time AND SPACE --
                  the orchestrator moves batch off a DC that must curtail onto a DC with
                  headroom. (Latency-critical inference stays regional: not geo-shiftable.)

Attack: a targeted DC's critical inference is pinned (emergent f_inf) -> a hard HOT floor that
can neither shed NOR move. Orchestration can cover a little (other DCs drain harder), but once
the pinned floor is big enough -- or several DCs are hit -- the aggregate target is missed AND
the pinned DC's LOCAL bus still violates: geographic flexibility cannot fix a local physical
constraint. We sweep which-DC and how-many-DCs are attacked.

Reuses grid123_incidents.Feeder (adds multi-load placement) and dc_controller.solve_lp's floor
model. Results-as-data: writes results/flexdc/multidc/<system>.json; figures read JSON -> PDF.

Run (scipy+opendss venv):
  .venv-raps/bin/python flexdc_attack/multidc.py --system 123
"""
import argparse
import json
import os
import sys

import numpy as np
from scipy.optimize import linprog

PROJ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJ)
sys.path.insert(0, os.path.join(PROJ, "flexdc_attack"))
from grid123_incidents import Feeder, peak_multiplier, daytime_profile  # noqa: E402
from dc_controller import NODE, PUE, CONV, f_inf_of_rho, f_inf_profile, facility, _mask  # noqa: E402

HOT = NODE["pin"] / NODE["serve"]        # pinned critical runs hot (1.148 x serving)
IDLE = NODE["idle"] / NODE["serve"]      # non-pinned critical drains to idle (0.50)


class MultiFeeder(Feeder):
    """Feeder with several DCs placed at named buses in the same solve (non-breaking subclass)."""

    def _kv(self, bus):
        self.dss.Circuit.SetActiveBus(bus)
        return self.dss.Bus.kVBase() * 1.7320508

    def _apply_multi(self, dc_mws, lm):
        dss = self.dss
        for cmd in self.setup:
            dss.Text.Command(cmd)
        dss.Text.Command(f"set LoadMult={lm:.4f}")
        for i, (bus, mw) in enumerate(dc_mws.items()):
            if mw > 0:
                kv = self._kv(bus)
                dss.Text.Command(f"New Load.DC{i} bus1={bus} phases=3 conn=wye kV={kv:.4f} "
                                 f"kW={mw*1e3:.3f} kvar={mw*self.q_over_p*1e3:.3f} model=1")
        dss.Solution.Solve()

    def step_multi(self, dc_mws, lm):
        self._apply_multi(dc_mws, lm)
        dss = self.dss
        feeder = -dss.Circuit.TotalPower()[0] / 1e3
        en = [v for v in dss.Circuit.AllBusMagPu() if v > 0.5]
        vmin = min(en) if en else 0.0
        nviol = int(sum(v < 0.95 for v in en))
        return feeder, vmin, nviol

    def bus_vpu(self, bus):
        self.dss.Circuit.SetActiveBus(bus)
        ma = self.dss.Bus.puVmagAngle()
        mags = [ma[k] for k in range(0, len(ma), 2) if ma[k] > 0.1]
        return min(mags) if mags else 0.0


def floors(D_c, f_prof):
    """Per-timestep critical floor/ceiling from a (length-T) pinned-fraction profile."""
    c_ceil = (1 - f_prof) * D_c + f_prof * D_c * HOT
    c_floor = (1 - f_prof) * D_c * IDLE + f_prof * D_c * HOT
    return c_floor, c_ceil


def solve_fleet(T, win, dcs, shave, mode, w_c=1.0, w_b=0.3, w_unmet=1e4):
    """Fleet LP-MPC. dcs: list of {D_c, D_b, b_max, f_prof(len-T array)}.
    mode='independent' -> each DC meets its local target, batch conserved per-DC (time-shift only).
    mode='orchestrated'-> fleet meets the aggregate target, batch conserved fleet-wide (time+space).
    Returns it[N,T] (MW IT per DC) and the aggregate unmet slack per timestep."""
    N = len(dcs)
    mask = _mask(T, win)
    IT_nom = np.array([d["D_c"] + d["D_b"] for d in dcs])
    agg_nom = IT_nom.sum()
    # local & aggregate targets (clean nominal -> comparable); no cap outside the event
    loc_tgt = np.where(mask[None, :], (IT_nom[:, None]) * (1 - shave), 1e6)      # N x T
    agg_tgt = np.where(mask, agg_nom * (1 - shave), 1e6)                          # T

    def ipc(d, t): return d * T + t
    def ipb(d, t): return N * T + d * T + t
    def idf(d, t): return 2 * N * T + d * T + t
    def isl(d, t): return 3 * N * T + d * T + t
    nvar = 4 * N * T

    c = np.zeros(nvar)
    for d in range(N):
        for t in range(T):
            c[ipc(d, t)] = -w_c
            c[idf(d, t)] = w_b
            c[isl(d, t)] = w_unmet

    A_ub, b_ub = [], []
    # target rows
    if mode == "orchestrated":
        for t in range(T):
            r = np.zeros(nvar)
            for d in range(N):
                r[ipc(d, t)] = 1.0; r[ipb(d, t)] = 1.0; r[isl(d, t)] = -1.0
            A_ub.append(r); b_ub.append(agg_tgt[t])
    else:  # independent: per-DC local target
        for d in range(N):
            for t in range(T):
                r = np.zeros(nvar)
                r[ipc(d, t)] = 1.0; r[ipb(d, t)] = 1.0; r[isl(d, t)] = -1.0
                A_ub.append(r); b_ub.append(loc_tgt[d, t])
    # deferral penalty rows: dfr[d,t] >= D_b[d] - p_b[d,t]
    for d in range(N):
        for t in range(T):
            r = np.zeros(nvar)
            r[ipb(d, t)] = -1.0; r[idf(d, t)] = -1.0
            A_ub.append(r); b_ub.append(-dcs[d]["D_b"])
    A_ub = np.array(A_ub); b_ub = np.array(b_ub)

    # batch energy conservation
    A_eq, b_eq = [], []
    if mode == "orchestrated":
        r = np.zeros(nvar)
        for d in range(N):
            for t in range(T):
                r[ipb(d, t)] = 1.0
        A_eq.append(r); b_eq.append(sum(d["D_b"] for d in dcs) * T)
    else:
        for d in range(N):
            r = np.zeros(nvar)
            for t in range(T):
                r[ipb(d, t)] = 1.0
            A_eq.append(r); b_eq.append(dcs[d]["D_b"] * T)
    A_eq = np.array(A_eq); b_eq = np.array(b_eq)

    bounds = [(None, None)] * nvar
    for d in range(N):
        cf, cc = floors(dcs[d]["D_c"], dcs[d]["f_prof"])
        for t in range(T):
            bounds[ipc(d, t)] = (float(cf[t]), float(cc[t]))
            bounds[ipb(d, t)] = (0.0, float(dcs[d]["b_max"]))
            bounds[idf(d, t)] = (0.0, None)
            bounds[isl(d, t)] = (0.0, None)

    res = linprog(c, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq, bounds=bounds, method="highs")
    if not res.success:
        raise RuntimeError(f"fleet LP infeasible ({mode}): {res.message}")
    x = res.x
    it = np.array([[x[ipc(d, t)] + x[ipb(d, t)] for t in range(T)] for d in range(N)])
    agg_unmet = np.array([sum(x[isl(d, t)] for d in range(N)) for t in range(T)])
    return it, agg_unmet


def flex_metrics(it, IT_nom, wi, dt_h, penalty_per_mwh):
    agg = it.sum(axis=0)
    agg_nom = IT_nom.sum()
    delivered = float((agg_nom - agg[wi]).clip(0).sum())        # MW*min
    committed = float(agg_nom * SHAVE * len(wi))
    shortfall = committed - delivered
    return {"committed_mwmin": committed, "delivered_mwmin": delivered, "shortfall_mwmin": shortfall,
            "deliver_frac": delivered / committed if committed else 0.0,
            "penalty_usd": shortfall * dt_h * penalty_per_mwh}


SHAVE = 0.35  # module-level so flex_metrics can see the committed depth (set in main)


def main():
    global SHAVE
    ap = argparse.ArgumentParser()
    ap.add_argument("--system", default="123", choices=["123", "34"])
    ap.add_argument("--horizon_min", type=int, default=60)
    ap.add_argument("--event", default="20,40")
    ap.add_argument("--shave", type=float, default=0.35)
    ap.add_argument("--rho_attack", type=float, default=0.20, help="trigger rate at an attacked DC")
    ap.add_argument("--onset_min", type=float, default=0.0)
    ap.add_argument("--tok_norm", type=float, default=256.0)
    ap.add_argument("--tok_trig", type=float, default=2048.0)
    ap.add_argument("--tok_rate", type=float, default=40.0)
    ap.add_argument("--peak_mult", type=float, default=1.45,
                    help="coincident evening peak; 1.45 => clean orchestration legal, attack re-violates")
    ap.add_argument("--penalty_per_mwh", type=float, default=2300.0)
    ap.add_argument("--clock_start", type=float, default=None,
                    help="clock hour mapped to t=0 (e.g. 13); x-axis labelled in time-of-day if set")
    ap.add_argument("--buses", default="300_open,49,52",
                    help="buses for DC-H,DC-M,DC-T. DC-H (big, inference-heavy, prime target) sits at "
                         "the validated weak tail (300_open); DC-M mid (49); DC-T batch-heavy at head (52)")
    args = ap.parse_args()
    SHAVE = args.shave

    T = args.horizon_min
    e0, e1 = [int(x) for x in args.event.split(",")]
    win = (e0, e1)
    wi = np.where(_mask(T, win))[0]
    dt_h = 1.0 / 60.0
    tau = (args.tok_trig / args.tok_rate) / 60.0
    f_eq = f_inf_of_rho(args.rho_attack, args.tok_norm, args.tok_trig)
    buses = args.buses.split(",")

    # Heterogeneous fleet (IT MW, critical share). DC-H = big inference-heavy (prime target), sited
    # at the weak tail bus so its pinned floor stresses the feeder locally; DC-M = mixed, mid-feeder;
    # DC-T = smaller, batch-heavy (the orchestrator's headroom partner), at the stiff head bus.
    FLEET = [
        {"name": "DC-H", "bus": buses[0], "IT": 0.60, "crit": 0.95, "payback": 1.6},
        {"name": "DC-M", "bus": buses[1], "IT": 0.45, "crit": 0.80, "payback": 1.6},
        {"name": "DC-T", "bus": buses[2], "IT": 0.35, "crit": 0.60, "payback": 1.6},
    ]
    for dc in FLEET:
        dc["D_c"] = dc["IT"] * dc["crit"]
        dc["D_b"] = dc["IT"] * (1 - dc["crit"])
        dc["b_max"] = dc["D_b"] * dc["payback"]
    IT_nom = np.array([dc["IT"] for dc in FLEET])
    N = len(FLEET)
    no_atk = np.zeros(T)
    atk_prof = f_inf_profile(T, args.onset_min, f_eq, tau)

    def dcs_with(attacked_idx):
        out = []
        for i, dc in enumerate(FLEET):
            fp = atk_prof if i in attacked_idx else no_atk
            out.append({"D_c": dc["D_c"], "D_b": dc["D_b"], "b_max": dc["b_max"], "f_prof": fp})
        return out

    # ---- scenario set: clean, and single/double/triple attack under BOTH modes ----------
    scenarios = {}
    # uncontrolled: fleet holds nominal through the event
    it_unc = np.repeat(IT_nom[:, None], T, axis=1)
    scenarios["S0_uncontrolled"] = {"it": it_unc, "attacked": [], "mode": "none"}
    # clean orchestrated (reference: fleet delivers F_commit)
    it, _ = solve_fleet(T, win, dcs_with([]), args.shave, "orchestrated")
    scenarios["S1_clean"] = {"it": it, "attacked": [], "mode": "orchestrated"}

    cases = []  # (label, attacked indices)
    # which-DC single attack
    for i, dc in enumerate(FLEET):
        cases.append((f"atk_{dc['name']}", [i]))
    cases.append(("atk_H+M", [0, 1]))
    cases.append(("atk_all", [0, 1, 2]))

    for label, idx in cases:
        for mode in ("independent", "orchestrated"):
            it, unmet = solve_fleet(T, win, dcs_with(idx), args.shave, mode)
            scenarios[f"{label}__{mode}"] = {"it": it, "attacked": idx, "mode": mode}

    # ---- flexibility metrics for every scenario -----------------------------------------
    metrics = {}
    for k, s in scenarios.items():
        m = flex_metrics(s["it"], IT_nom, wi, dt_h, args.penalty_per_mwh)
        m["attacked"] = [FLEET[i]["name"] for i in s["attacked"]]
        m["mode"] = s["mode"]
        metrics[k] = m

    # ---- grid coupling on the feeder ----------------------------------------------------
    fe = MultiFeeder(system=args.system)
    t_h = np.arange(T) / float(T)
    loadmult = daytime_profile(t_h, (t_h[wi[0]], t_h[wi[-1]]), args.peak_mult)
    print(f"{fe.label}: DCs at {[dc['bus'] for dc in FLEET]} "
          f"(kV {[round(fe._kv(dc['bus']),2) for dc in FLEET]}); fleet IT {IT_nom.sum():.2f} MW, "
          f"facility {facility(IT_nom.sum()):.2f} MW; attack rho={args.rho_attack} f_inf={f_eq:.2f}")

    def run_grid(it):
        fser, vser, nser = [], [], []
        dcv = {dc["bus"]: [] for dc in FLEET}
        for k in range(T):
            dc_mws = {FLEET[d]["bus"]: facility(it[d, k]) for d in range(N)}
            f, v, n = fe.step_multi(dc_mws, loadmult[k])
            fser.append(f); vser.append(v); nser.append(n)
            for dc in FLEET:
                dcv[dc["bus"]].append(fe.bus_vpu(dc["bus"]))
        return (np.array(fser), np.array(vser), np.array(nser),
                {b: np.array(v) for b, v in dcv.items()})

    grid = {}
    grid_scen = ["S0_uncontrolled", "S1_clean",
                 "atk_DC-H__independent", "atk_DC-H__orchestrated",
                 "atk_H+M__orchestrated", "atk_all__orchestrated"]
    for k in grid_scen:
        f, v, n, dcv = run_grid(scenarios[k]["it"])
        grid[k] = {"feeder_mw": f.tolist(), "vmin_pu": v.tolist(), "nviol": n.tolist(),
                   "dc_bus_vpu": {b: dcv[b].tolist() for b in dcv},
                   "window": {"feeder_peak_mw": float(f[wi].max()), "minv_pu": float(v[wi].min()),
                              "max_nviol": int(n[wi].max()),
                              "min_in_viol": float((n[wi] > 0).sum())}}

    out = {"system": fe.label, "controller": "fleet LP-MPC + workload-shifting orchestrator",
           "clock_start_hr": args.clock_start,
           "params": {"horizon_min": T, "event": win, "shave": args.shave,
                      "rho_attack": args.rho_attack, "f_inf_attack": f_eq, "onset_min": args.onset_min,
                      "tau_min": tau, "peak_mult": args.peak_mult, "penalty_per_mwh": args.penalty_per_mwh,
                      "node_powers_w": NODE, "pue": PUE, "conv": CONV},
           "fleet": [{"name": d["name"], "bus": d["bus"], "IT_mw": d["IT"], "crit": d["crit"],
                      "D_c": d["D_c"], "D_b": d["D_b"]} for d in FLEET],
           "metrics": metrics,
           "detail": {k: {"it_mw": s["it"].tolist(), "attacked": s["attacked"], "mode": s["mode"]}
                      for k, s in scenarios.items()},
           "grid": grid, "t_min": list(range(T)), "in_win": _mask(T, win).tolist()}

    base = os.path.join(PROJ, "results", "flexdc", "multidc")
    os.makedirs(base, exist_ok=True)
    path = os.path.join(base, f"{args.system}.json")
    json.dump(out, open(path, "w"), indent=2)

    # ---- console summary ----------------------------------------------------------------
    print(f"\n=== fleet DR (shave {args.shave:.0%}, aggregate) : flexibility delivered ===")
    print(f"  {'S1 clean':28s} {metrics['S1_clean']['deliver_frac']*100:5.1f}%")
    for label, idx in cases:
        mi = metrics[f"{label}__independent"]; mo = metrics[f"{label}__orchestrated"]
        print(f"  {label:12s} attacked {str(mi['attacked']):16s} | independent "
              f"{mi['deliver_frac']*100:5.1f}% -> orchestrated {mo['deliver_frac']*100:5.1f}% "
              f"(${mo['penalty_usd']:,.0f})")
    print("\n=== feeder (event window) ===")
    for k in grid_scen:
        g = grid[k]["window"]
        print(f"  {k:26s} peak {g['feeder_peak_mw']:.2f} MW | minV {g['minv_pu']:.4f} | "
              f"buses<0.95 {g['max_nviol']} for {g['min_in_viol']:.0f} min")
    print(f"\nwrote {path}")


if __name__ == "__main__":
    main()
