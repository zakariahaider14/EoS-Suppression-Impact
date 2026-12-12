"""Phase 1: optimization-based data-center flexibility controller (LP-MPC) with job
heterogeneity, and the EoS attack as a feasibility-shrinking floor.

Replaces the heuristic FlexDC power-cap policy with an *optimal* demand-response controller so
contribution #2 (impact on DR capability) is a controller we designed, then defeated.

Model (aggregate power, per timestep t over the event horizon)
------------------------------------------------------------
Two job classes share the DC's nominal IT demand:
  * critical (c): latency-SLO inference. Non-deferrable. Throttleable only down to a floor.
  * batch    (b): deferrable inference/training. Shiftable in time (deadline), creates payback.
Levers: throttle critical p_c in [c_floor, c_ceil]; defer batch p_b in [0, b_max] with the
nominal batch energy conserved over the horizon (deferral now => payback later).

DR event: during the window the DC commits to cut to IT_target = IT_nominal*(1-shave).

Attack: a fraction f_inf of critical GPUs are pinned by non-terminating generations -- hot and
NON-curtailable. f_inf EMERGES from the measured trigger rate rho via the queueing equilibrium
rho*T_trig/(rho*T_trig+(1-rho)*T_norm). Pinned load raises c_floor; when c_floor > IT_target the
LP is forced to under-deliver -> quantified shortfall even for an optimal controller.

Controller = receding-horizon LP; with a known DR schedule the horizon LP is the MPC solution,
so we solve one LP over the horizon per scenario (and note the receding-horizon form for online
use). Solver: scipy HiGHS.

Scenarios written (facility MW): S0 uncontrolled (no DR response), S1 controller (rho=0),
S2 controller+attack (one per rho in the sweep). Outputs:
  results/flexdc/<model>/facility_trace.csv   (grid_solve consumes this)
  results/flexdc/<model>/dc_controller.json   (full self-describing record: params+series+metrics)
"""
import argparse
import json
import os

import numpy as np
from scipy.optimize import linprog

PROJ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# RAPS selene node power model (W/node) + measured 4090->A100 serving map (provenance: grid_bridge
# + results/<model>/serving). Precomputed so the controller is self-contained; see COMMANDS.txt.
NODE = {"serve": 2365.0, "throttle": 1655.0, "pin": 2714.0, "idle": 1182.0}
PUE, CONV = 1.3, 1.0 / (0.96 * 0.98)


def f_inf_of_rho(rho, T_norm, T_trig):
    return rho * T_trig / (rho * T_trig + (1 - rho) * T_norm) if rho > 0 else 0.0


def f_inf_profile(T, onset_min, f_eq, tau_min):
    """Time-varying pinned fraction for an attack that onsets at t=onset_min (minutes).
    Pinned occupancy is an M/G/inf-style equilibrium reached on the service-time scale tau
    (~T_trig), so after onset the fraction relaxes f_eq*(1-exp(-(t-onset)/tau)); 0 before onset.
    This makes WHEN the attack lands matter: onset before/at the DR event -> f_eq through the
    event (full bite); onset mid-event -> only the tail of the event is pinned (partial bite)."""
    t = np.arange(T, dtype=float)
    dt = np.clip(t - onset_min, 0.0, None)
    ramp = 1.0 - np.exp(-dt / max(tau_min, 1e-6))
    return f_eq * ramp


def solve_lp(T, win, D_c, D_b, b_max, shave, f_inf, IT_nom_clean, w_c=1.0, w_b=0.3, w_unmet=1e4):
    """Return per-timestep critical power p_c, batch power p_b (MW IT) for one scenario.
    f_inf=0 -> clean controller; f_inf>0 -> attacked (pinned critical floor). f_inf may be a
    SCALAR (steady attack, as in Phase 1) or a length-T ARRAY (time-varying pinned fraction, e.g.
    an attack that onsets partway through the horizon -- Phase 2 timing study); a scalar is
    broadcast, so Phase 1 behaviour is unchanged.
    Curtailment via BOTH levers is costed (batch cheaper, w_b<w_c), so the controller sheds the
    MINIMUM needed to meet the target (delivers exactly the committed flexibility) rather than
    over-shedding; meeting the target (s->0) dominates via w_unmet. The target is set from the
    CLEAN nominal so committed/delivered are comparable across scenarios."""
    n = T
    f_inf = np.broadcast_to(np.asarray(f_inf, dtype=float), (n,))  # scalar -> constant array
    hot = NODE["pin"] / NODE["serve"]        # pinned GPUs run HOT at nominal serving (1.148)
    idle = NODE["idle"] / NODE["serve"]      # non-pinned critical drains to idle via admission ctrl (0.50)
    # SLO-respecting control: critical inference is curtailed by DRAINING (stop admitting, let requests
    # complete, route new load elsewhere) -- NOT by power-capping, which would violate latency SLO for
    # every user. Pinned generations never complete, so they cannot be drained and remain a hard floor
    # at (hot) serving power. Non-pinned critical drains to idle.
    #   ceiling = pinned hot + rest at nominal serving ; floor = non-pinned drained to idle + pinned hot
    c_ceil = (1 - f_inf) * D_c + f_inf * D_c * hot      # length-T arrays (per-timestep floor/ceiling)
    c_floor = (1 - f_inf) * D_c * idle + f_inf * D_c * hot
    IT_target = np.where(_mask(T, win), IT_nom_clean * (1 - shave), 1e6)  # no cap outside the event

    # variables x = [p_c(T), p_b(T), s(T), dfr(T)]   dfr = batch deferred below nominal (>=0)
    c = np.concatenate([np.full(n, -w_c), np.zeros(n), np.full(n, w_unmet), np.full(n, w_b)])
    rows, b_ub = [], []
    for t in range(n):
        r = np.zeros(4 * n)                       # s[t] >= p_c + p_b - target
        r[t] = 1.0; r[n + t] = 1.0; r[2 * n + t] = -1.0
        rows.append(r); b_ub.append(IT_target[t])
        r2 = np.zeros(4 * n)                       # dfr[t] >= D_b - p_b[t]
        r2[n + t] = -1.0; r2[3 * n + t] = -1.0
        rows.append(r2); b_ub.append(-D_b)
    A_ub = np.array(rows); b_ub = np.array(b_ub)
    A_eq = np.zeros((1, 4 * n)); A_eq[0, n:2 * n] = 1.0   # batch energy conserved (defer+payback)
    b_eq = np.array([D_b * T])
    bounds = ([(float(c_floor[t]), float(c_ceil[t])) for t in range(n)]
              + [(0.0, b_max)] * n + [(0.0, None)] * n + [(0.0, None)] * n)
    res = linprog(c, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq, bounds=bounds, method="highs")
    if not res.success:
        raise RuntimeError(f"LP infeasible (f_inf_max={f_inf.max():.3f}): {res.message}")
    x = res.x
    return x[:n], x[n:2 * n], IT_target, IT_nom_clean, c_ceil


def _mask(T, win):
    m = np.zeros(T, bool); m[win[0]:win[1]] = True
    return m


def facility(it_mw):
    return it_mw * CONV * PUE


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="grid")
    ap.add_argument("--model_name", default="Qwen2.5-7B")
    ap.add_argument("--horizon_min", type=int, default=60)
    ap.add_argument("--event", default="20,40", help="event window [start,end] min")
    ap.add_argument("--clock_start", type=float, default=None,
                    help="clock hour mapped to t=0 (e.g. 13); x-axis labelled in time-of-day if set")
    ap.add_argument("--nominal_it_mw", type=float, default=0.94, help="DC nominal IT power (MW)")
    ap.add_argument("--critical_frac", type=float, default=0.90,
                    help="critical (latency-SLO, non-deferrable) share; LLM serving is inference-heavy")
    ap.add_argument("--payback_factor", type=float, default=1.6, help="batch max power = factor x nominal")
    ap.add_argument("--shave", type=float, default=0.35, help="DR curtailment depth (field range 0.10-0.40)")
    ap.add_argument("--rho_sweep", default="0.01,0.05,0.10")
    ap.add_argument("--tok_norm", type=float, default=256.0)
    ap.add_argument("--tok_trig", type=float, default=2048.0)
    ap.add_argument("--penalty_per_mwh", type=float, default=2300.0, help="PJM PAI non-performance $/MWh")
    args = ap.parse_args()

    T = args.horizon_min
    e0, e1 = [int(x) for x in args.event.split(",")]
    win = (e0, e1)
    D_c = args.nominal_it_mw * args.critical_frac
    D_b = args.nominal_it_mw * (1 - args.critical_frac)
    b_max = D_b * args.payback_factor
    T_norm, T_trig = args.tok_norm, args.tok_trig
    dt_h = 1.0 / 60.0  # per-minute step in hours
    rhos = [float(x) for x in args.rho_sweep.split(",")]

    # S0 uncontrolled: no DR response (critical at ceil, batch flat at nominal)
    pc0 = np.full(T, D_c); pb0 = np.full(T, D_b)
    it0 = pc0 + pb0
    IT_nom = D_c + D_b
    IT_target = np.where(_mask(T, win), IT_nom * (1 - args.shave), 1e6)

    scenarios = {"uncontrolled": it0}
    detail = {"uncontrolled": {"p_c": pc0.tolist(), "p_b": pb0.tolist(), "it_mw": it0.tolist()}}
    metrics = {}
    wi = np.where(_mask(T, win))[0]
    committed = float((IT_nom - IT_target[wi]).clip(0).sum())  # MW*min over event

    for label, rho in [("compliant", 0.0)] + [(f"attacked_r{int(r*100):02d}", r) for r in rhos]:
        f_inf = f_inf_of_rho(rho, T_norm, T_trig)
        pc, pb, _, _, c_ceil = solve_lp(T, win, D_c, D_b, b_max, args.shave, f_inf, IT_nom)
        it = pc + pb
        scenarios[label] = it
        delivered = float((IT_nom - it[wi]).clip(0).sum())
        shortfall = committed - delivered
        metrics[label] = {"rho": rho, "f_inf": f_inf,
                          "delivered_mwmin": delivered, "committed_mwmin": committed,
                          "shortfall_mwmin": shortfall,
                          "deliver_frac": delivered / committed if committed else 0.0,
                          "penalty_usd": shortfall * dt_h * args.penalty_per_mwh}
        detail[label] = {"p_c": pc.tolist(), "p_b": pb.tolist(), "it_mw": it.tolist(), "f_inf": f_inf}

    # facility CSV (grid_solve consumes this) -------------------------------------------------
    base = os.path.join(PROJ, "results", "flexdc", args.model)
    os.makedirs(base, exist_ok=True)
    cols = ["time", "target_fac_mw"] + [f"{k}_fac_mw" for k in scenarios]
    rows = []
    for t in range(T):
        row = [t * 60, facility(IT_target[t] if IT_target[t] < 1e5 else IT_nom)]
        for k in scenarios:
            row.append(facility(scenarios[k][t]))
        rows.append(row)
    import csv
    csv_path = os.path.join(base, "facility_trace.csv")
    with open(csv_path, "w", newline="") as f:
        w = csv.writer(f); w.writerow(cols); w.writerows(rows)

    out = {"model": args.model_name, "controller": "LP-MPC, job-heterogeneous",
           "clock_start_hr": args.clock_start,
           "params": {"horizon_min": T, "event": win, "nominal_it_mw": args.nominal_it_mw,
                      "critical_frac": args.critical_frac, "payback_factor": args.payback_factor,
                      "shave": args.shave, "node_powers_w": NODE, "pue": PUE,
                      "T_norm_s": T_norm / 40.0, "T_trig_s": T_trig / 40.0,
                      "penalty_per_mwh": args.penalty_per_mwh},
           "committed_mwmin": committed, "metrics": metrics, "detail": detail,
           "it_target_mw": IT_target.tolist(), "it_nominal_mw": IT_nom}
    json.dump(out, open(os.path.join(base, "dc_controller.json"), "w"), indent=2)

    print(f"=== {args.model_name}: LP-MPC flexibility controller (crit {args.critical_frac:.0%} / "
          f"batch {1-args.critical_frac:.0%}, shave {args.shave:.0%}) ===")
    print(f"committed flexibility: {committed:.2f} MW*min ({committed*dt_h:.3f} MW*h)")
    for k, m in metrics.items():
        print(f"  {k:14s} rho={m['rho']:.2f} f_inf={m['f_inf']:.2f} | delivered {m['deliver_frac']*100:5.1f}% "
              f"| shortfall {m['shortfall_mwmin']:.2f} MW*min | penalty ${m['penalty_usd']:,.0f}")
    print(f"wrote {csv_path} and dc_controller.json")


if __name__ == "__main__":
    main()
