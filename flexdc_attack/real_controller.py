"""Step 1: the proposed LP-MPC DR controller on the REAL IEEE-123 baseline.

Builds on results/flexdc/real/baseline_123.json. The DR event is a 1-hour window placed on the real
emergent evening peak (18:00-19:00). During the event each data center curtails to (1-shave) of its
REAL baseline load at that minute (CBL-relative shave), by draining non-pinned critical inference to
an idle floor and deferring batch; deferred batch is paid back later the same day (energy conserved).
No attack here (f_inf=0): this is S1 "controller, clean". S0 "no controller" is the baseline trace.

Two scenarios are re-solved on the feeder (OpenDSS daily mode, real background load):
  S0  no controller  -- DCs follow their real diurnal load through the event (= baseline)
  S1  controller     -- DCs curtail during the event, delivering the committed flexibility

Output: results/flexdc/real/controller_123.json. Run: .venv-raps/bin/python flexdc_attack/real_controller.py
"""
import json
import os
import sys

import numpy as np
from scipy.optimize import linprog

PROJ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJ); sys.path.insert(0, os.path.join(PROJ, "flexdc_attack"))
from dc_controller import NODE, facility, f_inf_of_rho  # noqa: E402

RP = os.path.join(PROJ, "data", "real_profiles")
MASTER = os.path.join(PROJ, "IEEETestCases", "123Bus", "IEEE123Master.dss")
IDLE_R = NODE["idle"] / NODE["serve"]
Q_OVER_P = 0.3286
FLEET = [("DC-H", "300_open", 0.60, 0.95), ("DC-M", "49", 0.45, 0.80), ("DC-T", "52", 0.35, 0.60)]
EVENT = (1080, 1140)          # 18:00-19:00 (rides the real 18:44 feeder peak)
SHAVE = 0.35                  # PJM range 10-40%
PAYBACK = 1.6                 # batch max = PAYBACK x nominal batch
W_C, W_B, W_UNMET = 1.0, 0.3, 1e4
RHO_ATTACK = 0.20             # trigger rate at an attacked DC (same as prior study)
TOK_NORM, TOK_TRIG = 256.0, 2048.0   # service-time proxy: f_inf = rho*Ttrig/(rho*Ttrig+(1-rho)*Tnorm)
PENALTY_PER_MWH = 2300.0      # PJM Capacity-Performance non-performance charge ($/MWh)
T = 1440


def load_pu(name):
    import csv
    return np.array([float(r["pu"]) for r in csv.DictReader(open(os.path.join(RP, f"{name}.csv")))])


def dc_components(it_mw, crit, util):
    """Per-minute IT-power baseline components (MW): critical (inference, idle-floored) and batch (flat)."""
    Dc, Db = it_mw * crit, it_mw * (1 - crit)
    pc_base = Dc * (IDLE_R + (1 - IDLE_R) * util)
    pb_base = np.full(T, Db)
    return Dc, Db, pc_base, pb_base


def solve_dc_lp(Dc, Db, pc_base, pb_base, f_inf=0.0):
    """LP-MPC over the payback window [e0, T): curtail during the event to (1-SHAVE)xbaseline at
    least QoS cost, conserving batch energy (deferral paid back after the event). f_inf>0 raises the
    critical floor (hot pinned GPUs) -- used in step 2. Returns full-day p_crit, p_batch (MW).

    The LP covers the EVENT window only (each minute is independent there): meet (1-SHAVE)xbaseline at
    least QoS cost, deferring cheap batch before draining expensive critical. Deferred batch energy is
    then paid back smoothly over the overnight valley (23:00-05:00) -- not bang-bang right after the
    event, which would create a false rebound peak during the still-high evening hours."""
    e0, e1 = EVENT
    n = e1 - e0
    hot = NODE["pin"] / NODE["serve"]
    it_base = pc_base + pb_base
    target = (1 - SHAVE) * it_base[e0:e1]
    c_ceil = (1 - f_inf) * pc_base[e0:e1] + f_inf * Dc * hot          # per-minute critical ceiling
    c_floor = (1 - f_inf) * Dc * IDLE_R + f_inf * Dc * hot            # drain floor (pinned stay hot)
    # x = [pc(n), pb(n), s(n)]  (s = unmet-DR slack; dfr folded into objective via -pb)
    c = np.concatenate([np.full(n, -W_C), np.full(n, -W_B), np.full(n, W_UNMET)])
    rows, bub = [], []
    for i in range(n):
        r = np.zeros(3 * n); r[i] = 1; r[n + i] = 1; r[2 * n + i] = -1   # pc+pb-s <= target
        rows.append(r); bub.append(target[i])
    A_ub, b_ub = np.array(rows), np.array(bub)
    bounds = [(float(c_floor), float(c_ceil[i])) for i in range(n)]      # pc
    bounds += [(0.0, float(pb_base[e0]))] * n                           # pb in [0, Db] (defer only)
    bounds += [(0.0, None)] * n                                         # s >= 0
    res = linprog(c, A_ub=A_ub, b_ub=b_ub, bounds=bounds, method="highs")
    if not res.success:
        raise RuntimeError(f"LP infeasible: {res.message}")
    pc, pb = pc_base.copy(), pb_base.copy()
    pc[e0:e1] = res.x[:n]; pb[e0:e1] = res.x[n:2 * n]
    # ---- smooth overnight payback of deferred batch energy (23:00-05:00) ----
    deferred = float((pb_base[e0:e1] - pb[e0:e1]).sum())               # MW*min of batch deferred
    valley = np.r_[np.arange(1380, 1440), np.arange(0, 300)]           # 23:00-05:00, 360 min
    add = deferred / len(valley)
    pb[valley] = np.minimum(pb[valley] + add, Db * PAYBACK)
    return pc, pb


def solve_feeder(dc_fac_traces):
    """OpenDSS daily solve with real background shapes + given per-DC facility traces (dict name->MW)."""
    import opendssdirect as dss
    dss.Text.Command("Clear"); dss.Text.Command(f'Redirect "{MASTER}"')
    dss.Text.Command(f'New Loadshape.res npts={T} minterval=1 mult=(file={os.path.join(RP,"residential_mult.txt")})')
    dss.Text.Command(f'New Loadshape.com npts={T} minterval=1 mult=(file={os.path.join(RP,"commercial_mult.txt")})')
    for i, nm in enumerate(sorted(dss.Loads.AllNames())):
        dss.Text.Command(f"Load.{nm}.daily={'com' if i % 4 == 0 else 'res'}")
    for name, bus, *_ in FLEET:
        fac = np.asarray(dc_fac_traces[name]); fmax = fac.max()
        shp = os.path.join(RP, f"ctrl_{name}.txt"); np.savetxt(shp, fac / fmax, fmt="%.6f")
        dss.Circuit.SetActiveBus(bus); kv = dss.Bus.kVBase() * 1.7320508
        dss.Text.Command(f'New Loadshape.c{name} npts={T} minterval=1 mult=(file={shp})')
        dss.Text.Command(f'New Load.{name} bus1={bus} phases=3 conn=wye kV={kv:.4f} '
                         f'kW={fmax*1e3:.3f} kvar={fmax*Q_OVER_P*1e3:.3f} model=1 daily=c{name}')
    dss.Text.Command("set mode=daily number=1 stepsize=1m")   # no init solve: step k reads loadshape point k
    fmw = np.zeros(T); vmin = np.zeros(T); nv = np.zeros(T, int)
    dcv = {n: np.zeros(T) for n, *_ in FLEET}
    for k in range(T):
        dss.Solution.Solve()
        fmw[k] = -dss.Circuit.TotalPower()[0] / 1e3
        v = [x for x in dss.Circuit.AllBusMagPu() if x > 0.5]
        vmin[k] = min(v) if v else 0.0; nv[k] = int(sum(x < 0.95 for x in v))
        for name, bus, *_ in FLEET:
            dss.Circuit.SetActiveBus(bus); ma = dss.Bus.puVmagAngle()
            mg = [ma[j] for j in range(0, len(ma), 2) if ma[j] > 0.1]
            dcv[name][k] = min(mg) if mg else 0.0
    return fmw, vmin, nv, dcv


# number of attacked sites -> which sites (DC-H first: biggest, most critical, weak tail bus)
ATTACK_SETS = [(1, ["DC-H"]), (2, ["DC-H", "DC-M"]), (3, ["DC-H", "DC-M", "DC-T"])]


def _event_components(util):
    comp = {}
    for name, bus, it_mw, crit in FLEET:
        Dc, Db, pc_base, pb_base = dc_components(it_mw, crit, util)
        comp[name] = dict(Dc=Dc, Db=Db, pc_base=pc_base, pb_base=pb_base, it_base=pc_base + pb_base)
    return comp


def _agg_deliver(comp, agg_solved):
    """Aggregate DR-meter accounting (same for both control modes): delivered flexibility is the
    reduction of the fleet facility load below baseline during the event, per minute, capped at the
    per-minute commitment (over-shedding earns no extra credit) and floored at zero (pinned hot GPUs
    pushing load above baseline deliver nothing). Returns (committed, delivered) in MW*min."""
    e0, e1 = EVENT; evt = np.arange(e0, e1)
    agg_base = sum(comp[nm]["it_base"][evt] for nm in comp)
    committed = SHAVE * agg_base                       # per-minute commitment
    delivered = np.clip(agg_base - np.asarray(agg_solved)[evt] if len(np.asarray(agg_solved)) == T
                        else agg_base - np.asarray(agg_solved), 0.0, committed)
    return float(committed.sum()), float(delivered.sum())


def independent_delivery(comp, attacked, f_inf):
    """Each DC solves its own LP; shortfall at a pinned site is simply lost (no sharing)."""
    evt = np.arange(*EVENT)
    agg_solved = np.zeros(len(evt))
    for name, *_ in FLEET:
        c = comp[name]
        fi = f_inf if name in attacked else 0.0
        pc, pb = solve_dc_lp(c["Dc"], c["Db"], c["pc_base"], c["pb_base"], f_inf=fi)
        agg_solved += (pc + pb)[EVENT[0]:EVENT[1]]
    return _agg_deliver(comp, agg_solved)


def orchestrated_delivery(comp, attacked, f_inf):
    """Fleet-level LP: ONE aggregate DR target, with batch poolable across sites (geo-shiftable).
    A clean site can over-curtail below its own share to cover a pinned sibling; when every site is
    pinned there is no drainable headroom left and the aggregate target is missed."""
    e0, e1 = EVENT; n = e1 - e0; evt = np.arange(e0, e1)
    hot = NODE["pin"] / NODE["serve"]
    names = [nm for nm, *_ in FLEET]; S = len(names)
    nv = 2 * S * n + n                                   # [site_pc(n), site_pb(n)]*S, then s(n)
    pc_off = {names[j]: 2 * j * n for j in range(S)}
    pb_off = {names[j]: (2 * j + 1) * n for j in range(S)}
    s_off = 2 * S * n
    c = np.zeros(nv)
    for nm in names:
        c[pc_off[nm]:pc_off[nm] + n] = -W_C
        c[pb_off[nm]:pb_off[nm] + n] = -W_B
    c[s_off:s_off + n] = W_UNMET
    agg_target = sum((1 - SHAVE) * comp[nm]["it_base"][e0:e1] for nm in names)
    rows, bub = [], []
    for i in range(n):                                   # sum_sites(pc+pb) - s <= agg_target
        r = np.zeros(nv)
        for nm in names:
            r[pc_off[nm] + i] = 1; r[pb_off[nm] + i] = 1
        r[s_off + i] = -1
        rows.append(r); bub.append(agg_target[i])
    bounds = [None] * nv
    for nm in names:
        fi = f_inf if nm in attacked else 0.0
        cc = comp[nm]
        c_ceil = (1 - fi) * cc["pc_base"][e0:e1] + fi * cc["Dc"] * hot
        c_floor = (1 - fi) * cc["Dc"] * IDLE_R + fi * cc["Dc"] * hot
        for i in range(n):
            bounds[pc_off[nm] + i] = (float(c_floor), float(c_ceil[i]))
            bounds[pb_off[nm] + i] = (0.0, float(cc["pb_base"][e0]))
    for i in range(n):
        bounds[s_off + i] = (0.0, None)
    res = linprog(c, A_ub=np.array(rows), b_ub=np.array(bub), bounds=bounds, method="highs")
    if not res.success:
        raise RuntimeError(f"orchestration LP infeasible: {res.message}")
    agg_solved = np.zeros(n)                                       # fleet facility load during event
    for nm in names:
        agg_solved += res.x[pc_off[nm]:pc_off[nm] + n] + res.x[pb_off[nm]:pb_off[nm] + n]
    return _agg_deliver(comp, agg_solved)


def run_orchestration(util, f_inf):
    """Independent vs orchestrated aggregate delivery as the attack is coordinated across 1/2/3 sites."""
    comp = _event_components(util)
    dt_h = 1.0 / 60.0
    rows = []
    for k, attacked in ATTACK_SETS:
        ci, di = independent_delivery(comp, attacked, f_inf)
        co, do = orchestrated_delivery(comp, attacked, f_inf)
        rows.append({"sites_attacked": k, "attacked": attacked,
                     "committed_mwmin": ci,
                     "independent_deliver_frac": di / ci, "independent_delivered_mwmin": di,
                     "orchestrated_deliver_frac": do / co, "orchestrated_delivered_mwmin": do,
                     "orchestrated_shortfall_mwmin": co - do,
                     "orchestrated_penalty_usd": (co - do) * dt_h * PENALTY_PER_MWH})
    return rows


def _single_dc_delivery(it_mw, crit, util, rho, shave=None):
    """Delivered flexibility fraction for one DC at a given trigger rate (controller-level, no grid)."""
    global SHAVE
    keep = SHAVE
    if shave is not None:
        SHAVE = shave
    try:
        f = f_inf_of_rho(rho, TOK_NORM, TOK_TRIG) if rho > 0 else 0.0
        Dc, Db, pc_base, pb_base = dc_components(it_mw, crit, util)
        it_base = pc_base + pb_base
        pc, pb = solve_dc_lp(Dc, Db, pc_base, pb_base, f_inf=f)
        it = pc + pb
        e0, e1 = EVENT; evt = np.arange(e0, e1)
        committed = float((SHAVE * it_base[evt]).sum())
        delivered = float((it_base[evt] - it[evt]).clip(0).sum())
        return delivered / committed if committed else 0.0
    finally:
        SHAVE = keep


def run_sweeps(util):
    """Controller-level sweeps (no grid solve) that preserve the masking/exposure findings on real data:
      rho_curve   : delivered vs trigger rate at the headline mix (the masking 'cliff').
      crit_curve  : delivered vs critical-inference share (workload-mix exposure), at rho=RHO_ATTACK.
      heat        : delivered over (shave depth x trigger rate) grid.
    The headline single DC is DC-H's size/mix (0.60 MW, 95% critical) -- the most exposed, inference-heavy site."""
    it_h, crit_h = 0.60, 0.95
    rhos = [0.0, 0.01, 0.02, 0.05, 0.08, 0.10, 0.12, 0.15, 0.18, 0.20, 0.22, 0.25]
    rho_curve = [{"rho": r, "f_inf": (f_inf_of_rho(r, TOK_NORM, TOK_TRIG) if r > 0 else 0.0),
                  "deliver_frac": _single_dc_delivery(it_h, crit_h, util, r)} for r in rhos]
    crits = [0.60, 0.70, 0.80, 0.90, 0.95, 1.00]
    crit_curve = [{"crit": c, "deliver_frac": _single_dc_delivery(it_h, c, util, RHO_ATTACK)} for c in crits]
    shaves = [0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50]
    heat = {"shaves": shaves, "rhos": rhos,
            "deliver_frac": [[_single_dc_delivery(it_h, crit_h, util, r, shave=s) for r in rhos]
                             for s in shaves]}
    return {"headline_dc": {"IT_mw": it_h, "crit": crit_h}, "rho_curve": rho_curve,
            "crit_curve": crit_curve, "heat": heat}


def main():
    util = load_pu("dc_inference"); util = util / util.max()
    e0, e1 = EVENT; evt = np.arange(e0, e1)
    dt_h = 1.0 / 60.0
    f_inf = f_inf_of_rho(RHO_ATTACK, TOK_NORM, TOK_TRIG)
    fac = {"S0": {}, "S1": {}, "S2": {}}
    metrics, fleet_meta = {}, []
    tot = {"commit": 0.0, "S1": 0.0, "S2": 0.0}
    for name, bus, it_mw, crit in FLEET:
        Dc, Db, pc_base, pb_base = dc_components(it_mw, crit, util)
        it_base = pc_base + pb_base
        it_s1 = (lambda r: r[0] + r[1])(solve_dc_lp(Dc, Db, pc_base, pb_base, f_inf=0.0))
        it_s2 = (lambda r: r[0] + r[1])(solve_dc_lp(Dc, Db, pc_base, pb_base, f_inf=f_inf))
        fac["S0"][name] = facility(it_base); fac["S1"][name] = facility(it_s1); fac["S2"][name] = facility(it_s2)
        committed = float((SHAVE * it_base[evt]).sum())            # MW*min IT
        d1 = float((it_base[evt] - it_s1[evt]).clip(0).sum())
        d2 = float((it_base[evt] - it_s2[evt]).clip(0).sum())
        tot["commit"] += committed; tot["S1"] += d1; tot["S2"] += d2
        metrics[name] = {"committed_mwmin": committed,
                         "S1_delivered_mwmin": d1, "S1_deliver_frac": d1 / committed if committed else 0.0,
                         "S2_delivered_mwmin": d2, "S2_deliver_frac": d2 / committed if committed else 0.0,
                         "S2_shortfall_mwmin": committed - d2,
                         "S2_penalty_usd": (committed - d2) * dt_h * PENALTY_PER_MWH}
        fleet_meta.append({"name": name, "bus": bus, "IT_mw": it_mw, "crit": crit})
    # grid solve all three scenarios on the real feeder
    g = {}
    for s in ("S0", "S1", "S2"):
        fm, vm, nv, dcv = solve_feeder(fac[s])
        g[s] = {"feeder_mw": fm.tolist(), "vmin_pu": vm.tolist(), "nviol": nv.tolist(),
                "dc_vpu": {k: v.tolist() for k, v in dcv.items()}}
    shortfall = tot["commit"] - tot["S2"]
    penalty = shortfall * dt_h * PENALTY_PER_MWH
    orch = run_orchestration(util, f_inf)
    sweeps = run_sweeps(util)

    t = np.arange(T)
    out = {"system": "IEEE-123", "mode": "real-data S0/S1/S2 (controller + attack)", "clock_start_hr": 0.0,
           "t_min": t.tolist(), "event": list(EVENT), "shave": SHAVE,
           "attack": {"rho": RHO_ATTACK, "f_inf": f_inf, "penalty_per_mwh": PENALTY_PER_MWH,
                      "attacked": [m["name"] for m in fleet_meta]},
           "fleet": fleet_meta, "metrics": metrics,
           "fleet_committed_mwmin": tot["commit"],
           "fleet_S1_deliver_frac": tot["S1"] / tot["commit"], "fleet_S1_delivered_mwmin": tot["S1"],
           "fleet_S2_deliver_frac": tot["S2"] / tot["commit"], "fleet_S2_delivered_mwmin": tot["S2"],
           "fleet_S2_shortfall_mwmin": shortfall, "fleet_S2_penalty_usd": penalty,
           "orchestration": orch, "sweeps": sweeps,
           "dc_facility_mw": {s: {k: v.tolist() for k, v in fac[s].items()} for s in ("S0", "S1", "S2")},
           "grid": g}
    base = os.path.join(PROJ, "results", "flexdc", "real")
    json.dump(out, open(os.path.join(base, "controller_123.json"), "w"), indent=2)

    ev = slice(e0, e1)
    print(f"IEEE-123 real S0/S1/S2 | event {e0//60:02d}:{e0%60:02d}-{e1//60:02d}:{e1%60:02d}, "
          f"shave {SHAVE:.0%}, attack rho={RHO_ATTACK} f_inf={f_inf:.2f} (all DCs)")
    print(f"  committed {tot['commit']:.2f} MW*min | S1 {tot['S1']/tot['commit']*100:.1f}% | "
          f"S2 {tot['S2']/tot['commit']*100:.1f}%  shortfall {shortfall:.2f} MW*min  ${penalty:,.0f}")
    for name in [m['name'] for m in fleet_meta]:
        m = metrics[name]
        print(f"  {name}: S1 {m['S1_deliver_frac']*100:5.1f}% -> S2 {m['S2_deliver_frac']*100:5.1f}%")
    for s in ("S0", "S1", "S2"):
        fm = np.array(g[s]["feeder_mw"]); vm = np.array(g[s]["vmin_pu"]); nv = np.array(g[s]["nviol"])
        print(f"  {s}: feeder peak {fm[ev].max():.2f} MW | minV {vm[ev].min():.4f} | buses<0.95 {nv[ev].max()}")
    print("  orchestration (independent -> orchestrated, %):")
    for r in orch:
        print(f"    {r['sites_attacked']} site(s) [{'+'.join(r['attacked'])}]: "
              f"{r['independent_deliver_frac']*100:5.1f} -> {r['orchestrated_deliver_frac']*100:5.1f}"
              f"   (orch shortfall {r['orchestrated_shortfall_mwmin']:.2f} MW*min, ${r['orchestrated_penalty_usd']:,.0f})")
    print("  sweeps (headline DC 0.60 MW/95% crit): delivered vs rho:")
    print("    " + "  ".join(f"{p['rho']:.2f}:{p['deliver_frac']*100:.0f}%" for p in sweeps["rho_curve"]))
    print("    crit-share: " + "  ".join(f"{p['crit']:.2f}:{p['deliver_frac']*100:.0f}%" for p in sweeps["crit_curve"]))
    print("wrote", os.path.join(base, "controller_123.json"))


if __name__ == "__main__":
    main()
