"""Phase 2: attack-timing x load-profile threshold study (single DC).

Sweeps the optimal LP-MPC flexibility controller (dc_controller.solve_lp) over four axes and
records, for every cell, how much contracted DR flexibility survives the EoS attack:

  * attack onset  : WHEN the attack lands (minute of the horizon). Pinning then builds with the
                    physical buildup time tau (~T_trig). Onset before/at the event -> full bite;
                    onset mid-event -> only the tail is pinned (partial bite).
  * load profile  : critical (latency-SLO, non-deferrable) share of the DC. Inference-pure DCs
                    (crit->1.0) have no batch to defer -> more exposed; mixed DCs can hide behind
                    batch deferral until the pinned floor exceeds the target.
  * shave depth   : how deep the DR curtailment is (field range 0.10-0.50).
  * trigger rate  : rho -> emergent pinned fraction f_inf (queueing equilibrium).

The point is the THRESHOLD SURFACE: the optimal controller masks the attack (batch deferral +
draining) until the pinned floor crosses the DR target, then delivery falls off a cliff. This
maps "when, and how bad", and locates the stressed operating point whose shortfall is large
enough to re-break the feeder voltage (handed to grid_solve.py for the hard-violation story).

Results-as-data: writes a flat, self-describing grid of records to JSON; make_phase2_figures.py
reads only that JSON -> PDF. No recompute in plotting.

Run with the scipy venv:
  .venv-raps/bin/python flexdc_attack/phase2_sweep.py --model grid      --model_name Qwen2.5-7B
  .venv-raps/bin/python flexdc_attack/phase2_sweep.py --model grid_llama --model_name Meta-Llama-3-8B
"""
import argparse
import json
import os

import numpy as np

from dc_controller import NODE, PUE, f_inf_of_rho, f_inf_profile, solve_lp, _mask  # noqa: E402

PROJ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def flex_of(it, IT_nom, wi, committed, dt_h, penalty_per_mwh):
    delivered = float((IT_nom - it[wi]).clip(0).sum())        # MW*min over event
    shortfall = committed - delivered
    return {"delivered_mwmin": delivered, "shortfall_mwmin": shortfall,
            "deliver_frac": delivered / committed if committed else 0.0,
            "penalty_usd": shortfall * dt_h * penalty_per_mwh}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="grid")
    ap.add_argument("--model_name", default="Qwen2.5-7B")
    ap.add_argument("--horizon_min", type=int, default=60)
    ap.add_argument("--event", default="20,40")
    ap.add_argument("--nominal_it_mw", type=float, default=0.94)
    ap.add_argument("--payback_factor", type=float, default=1.6)
    ap.add_argument("--tok_norm", type=float, default=256.0)
    ap.add_argument("--tok_trig", type=float, default=2048.0)
    ap.add_argument("--tok_rate", type=float, default=40.0, help="tok/s (sets buildup time tau=T_trig)")
    ap.add_argument("--penalty_per_mwh", type=float, default=2300.0)
    # sweep axes
    ap.add_argument("--onset_sweep", default="0,10,20,25,30,35",
                    help="attack onset minutes: 0=pre-event, 10=at-notification, 20=event start, >=25 mid-event")
    ap.add_argument("--crit_sweep", default="0.70,0.80,0.90,1.00")
    ap.add_argument("--shave_sweep", default="0.20,0.35,0.50")
    ap.add_argument("--rho_sweep", default="0.01,0.05,0.10,0.20")
    args = ap.parse_args()

    T = args.horizon_min
    e0, e1 = [int(x) for x in args.event.split(",")]
    win = (e0, e1)
    wi = np.where(_mask(T, win))[0]
    dt_h = 1.0 / 60.0
    tau_min = (args.tok_trig / args.tok_rate) / 60.0        # physical occupancy buildup time (min)

    onsets = [float(x) for x in args.onset_sweep.split(",")]
    crits = [float(x) for x in args.crit_sweep.split(",")]
    shaves = [float(x) for x in args.shave_sweep.split(",")]
    rhos = [float(x) for x in args.rho_sweep.split(",")]
    f_eq = {r: f_inf_of_rho(r, args.tok_norm, args.tok_trig) for r in rhos}

    grid = []
    worst = None  # track the most-stressed feasible cell (largest shortfall) for grid coupling
    for crit in crits:
        D_c = args.nominal_it_mw * crit
        D_b = args.nominal_it_mw * (1 - crit)
        b_max = D_b * args.payback_factor
        IT_nom = D_c + D_b
        for shave in shaves:
            committed = float((IT_nom - IT_nom * (1 - shave)) * len(wi))  # MW*min
            for rho in rhos:
                for onset in onsets:
                    fp = f_inf_profile(T, onset, f_eq[rho], tau_min)
                    pc, pb, _, _, _ = solve_lp(T, win, D_c, D_b, b_max, shave, fp, IT_nom)
                    it = pc + pb
                    rec = {"onset_min": onset, "critical_frac": crit, "shave": shave, "rho": rho,
                           "f_inf_eq": f_eq[rho], "f_inf_event_mean": float(fp[wi].mean()),
                           "committed_mwmin": committed}
                    rec.update(flex_of(it, IT_nom, wi, committed, dt_h, args.penalty_per_mwh))
                    grid.append(rec)
                    if worst is None or rec["shortfall_mwmin"] > worst["shortfall_mwmin"]:
                        worst = rec

    out = {"model": args.model_name, "controller": "LP-MPC, job-heterogeneous",
           "axes": {"onset_min": onsets, "critical_frac": crits, "shave": shaves, "rho": rhos},
           "params": {"horizon_min": T, "event": win, "nominal_it_mw": args.nominal_it_mw,
                      "payback_factor": args.payback_factor, "tau_min": tau_min,
                      "T_norm_s": args.tok_norm / args.tok_rate, "T_trig_s": args.tok_trig / args.tok_rate,
                      "penalty_per_mwh": args.penalty_per_mwh, "node_powers_w": NODE, "pue": PUE,
                      "onset_legend": {"0": "pre-event", "10": "at-notification",
                                       "20": "event-start", "30": "mid-event"}},
           "grid": grid, "worst_cell": worst}

    base = os.path.join(PROJ, "results", "flexdc", args.model)
    os.makedirs(base, exist_ok=True)
    path = os.path.join(base, "phase2_sweep.json")
    json.dump(out, open(path, "w"), indent=2)

    print(f"=== {args.model_name}: Phase 2 sweep "
          f"({len(onsets)}x{len(crits)}x{len(shaves)}x{len(rhos)} = {len(grid)} cells), "
          f"tau={tau_min:.2f} min ===")
    # headline slice: pre-event onset, inference-heavy, headline shave
    print("deliver_frac, pre-event onset, crit=0.90, shave=0.35:")
    for rho in rhos:
        c = next(g for g in grid if g["onset_min"] == 0.0 and g["critical_frac"] == 0.90
                 and abs(g["shave"] - 0.35) < 1e-9 and g["rho"] == rho)
        print(f"  rho={rho:.2f} f_inf={c['f_inf_eq']:.2f} -> {c['deliver_frac']*100:5.1f}%  "
              f"shortfall {c['shortfall_mwmin']:.2f} MW*min  ${c['penalty_usd']:,.0f}")
    w = worst
    print(f"worst feasible cell: onset={w['onset_min']:.0f} crit={w['critical_frac']:.2f} "
          f"shave={w['shave']:.2f} rho={w['rho']:.2f} -> delivered {w['deliver_frac']*100:.1f}%  "
          f"shortfall {w['shortfall_mwmin']:.2f} MW*min  ${w['penalty_usd']:,.0f}")
    print(f"wrote {path}")


if __name__ == "__main__":
    os.chdir(os.path.join(PROJ, "flexdc_attack"))
    main()
