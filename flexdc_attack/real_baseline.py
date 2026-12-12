"""REAL-DATA baseline for the IEEE-123 study (no controller, no attack).

Everything here is driven by measured/real profiles -- no synthetic multipliers:
  * background feeder load: every one of the 91 IEEE-123 spot loads is assigned a class
    (residential or commercial) and given the REAL NREL EULP daily shape for that class
    (data/real_profiles/{residential,commercial}.csv), scaled to the load's own nameplate kW.
  * three data centers (DC-H/M/T) at separated buses, each drawing a REAL diurnal load:
    critical (inference) power follows the BurstGPT diurnal demand shape with a realistic idle
    floor; batch/training power is flat 24/7. IT->facility via the RAPS node power model.

OpenDSS daily mode, 1-min steps over 24 h. The feeder evening peak and the per-DC curves EMERGE
from the real data; the DR event (added later) will ride the emergent peak.

Output: results/flexdc/real/baseline_123.json  (self-describing; figures read it -> PDF).
Run (opendss venv): .venv-raps/bin/python flexdc_attack/real_baseline.py
"""
import json
import os
import sys

import numpy as np

PROJ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJ); sys.path.insert(0, os.path.join(PROJ, "flexdc_attack"))
from dc_controller import NODE, PUE, CONV, facility  # noqa: E402

RP = os.path.join(PROJ, "data", "real_profiles")
MASTER = os.path.join(PROJ, "IEEETestCases", "123Bus", "IEEE123Master.dss")
IDLE_R = NODE["idle"] / NODE["serve"]          # GPU idle/serve power ratio (~0.50): DC never idles to 0
Q_OVER_P = 0.3286                               # pf 0.95 -> tan(acos(0.95)); matches prior feeder pf

# Three data centers: (name, bus, IT nameplate MW, critical share). Same fleet as multidc.py.
FLEET = [("DC-H", "300_open", 0.60, 0.95),      # inference-heavy, weak tail bus
         ("DC-M", "49",       0.45, 0.80),      # mixed, mid-feeder
         ("DC-T", "52",       0.35, 0.60)]      # batch-heavy, stiff head bus
COMMERCIAL_EVERY = 4                            # deterministic class rule: every 4th load (~25%) commercial


def load_pu(name):
    import csv
    return np.array([float(r["pu"]) for r in csv.DictReader(open(os.path.join(RP, f"{name}.csv")))])


def dc_nominal_trace(it_mw, crit, util):
    """Real DC facility-power trace (MW) over the day. Critical inference follows util with an idle
    floor; batch is flat. util in [0,1]. Returns (facility_mw[T], it_mw[T], p_crit[T], p_batch[T])."""
    Dc, Db = it_mw * crit, it_mw * (1 - crit)
    p_crit = Dc * (IDLE_R + (1 - IDLE_R) * util)       # idle..nameplate as demand swings
    p_batch = np.full_like(util, Db)                    # training runs 24/7
    it = p_crit + p_batch
    return facility(it), it, p_crit, p_batch


def main():
    import opendssdirect as dss
    res = load_pu("residential"); com = load_pu("commercial")
    inf = load_pu("dc_inference"); util = inf / inf.max()        # 0..1 utilization
    T = 1440
    # ---- build circuit once ----
    dss.Text.Command("Clear")
    dss.Text.Command(f'Redirect "{MASTER}"')
    # real daily loadshapes (1-min)
    dss.Text.Command(f'New Loadshape.res npts={T} minterval=1 mult=(file={os.path.join(RP,"residential_mult.txt")})')
    dss.Text.Command(f'New Loadshape.com npts={T} minterval=1 mult=(file={os.path.join(RP,"commercial_mult.txt")})')
    # assign each background load a class + its real shape (deterministic, documented rule)
    names = list(dss.Loads.AllNames())
    cls = {}
    nk = {"res": 0.0, "com": 0.0}                 # nameplate kW accumulated per class
    for i, nm in enumerate(sorted(names)):
        c = "com" if (i % COMMERCIAL_EVERY == 0) else "res"
        cls[nm] = c
        dss.Loads.Name(nm)
        nk[c] += dss.Loads.kW()                   # base (nameplate) kW before the daily shape
        dss.Text.Command(f"Load.{nm}.daily={c}")
    n_com = sum(v == "com" for v in cls.values())
    # absolute background MW traces by class = (class nameplate kW) * (its per-unit daily shape) / 1000
    res_mw = nk["res"] * res / 1e3
    com_mw = nk["com"] * com / 1e3
    # ---- add the three DCs (facility load) with real diurnal shapes ----
    dc_fac, dc_it, dc_meta = {}, {}, []
    for name, bus, it_mw, crit in FLEET:
        fac, it, pc, pb = dc_nominal_trace(it_mw, crit, util)
        dc_fac[name] = fac; dc_it[name] = it
        # per-DC loadshape file
        shp = os.path.join(RP, f"dcshape_{name}.txt")
        # normalize the facility trace to its own max for the shape; scale by max kW in the load def
        fac_max = fac.max()
        np.savetxt(shp, fac / fac_max, fmt="%.6f")
        dss.Circuit.SetActiveBus(bus)
        kv = dss.Bus.kVBase() * 1.7320508
        dss.Text.Command(f'New Loadshape.dc{name} npts={T} minterval=1 mult=(file={shp})')
        dss.Text.Command(f'New Load.{name} bus1={bus} phases=3 conn=wye kV={kv:.4f} '
                         f'kW={fac_max*1e3:.3f} kvar={fac_max*Q_OVER_P*1e3:.3f} model=1 daily=dc{name}')
        dc_meta.append({"name": name, "bus": bus, "IT_mw": it_mw, "crit": crit,
                        "facility_peak_mw": float(fac_max)})
    # ---- solve the day (daily mode, 1-min steps) ----
    dss.Text.Command("set mode=daily number=1 stepsize=1m")   # no init solve: step k reads loadshape point k
    feeder_mw = np.zeros(T); vmin = np.zeros(T); nviol = np.zeros(T, int)
    dc_vpu = {name: np.zeros(T) for name, *_ in FLEET}
    for k in range(T):
        dss.Solution.Solve()
        feeder_mw[k] = -dss.Circuit.TotalPower()[0] / 1e3
        v = [x for x in dss.Circuit.AllBusMagPu() if x > 0.5]
        vmin[k] = min(v) if v else 0.0
        nviol[k] = int(sum(x < 0.95 for x in v))
        for name, bus, *_ in FLEET:
            dss.Circuit.SetActiveBus(bus)
            ma = dss.Bus.puVmagAngle()
            mags = [ma[j] for j in range(0, len(ma), 2) if ma[j] > 0.1]
            dc_vpu[name][k] = min(mags) if mags else 0.0

    t_min = np.arange(T)
    peak_k = int(np.argmax(feeder_mw))
    out = {"system": "IEEE-123", "mode": "real-data baseline (no controller, no attack)",
           "clock_start_hr": 0.0, "t_min": t_min.tolist(), "resolution_min": 1,
           "profiles": json.load(open(os.path.join(RP, "profiles_meta.json"))),
           "class_rule": f"every {COMMERCIAL_EVERY}th load (sorted) = commercial ({n_com}/{len(names)}); rest residential",
           "background": {"residential_pu": res.tolist(), "commercial_pu": com.tolist(),
                          "residential_mw": res_mw.tolist(), "commercial_mw": com_mw.tolist(),
                          "nameplate_kw": nk},
           "fleet": dc_meta,
           "dc_facility_mw": {k: v.tolist() for k, v in dc_fac.items()},
           "dc_it_mw": {k: v.tolist() for k, v in dc_it.items()},
           "dc_vpu": {k: v.tolist() for k, v in dc_vpu.items()},
           "feeder_mw": feeder_mw.tolist(), "vmin_pu": vmin.tolist(), "nviol": nviol.tolist(),
           "feeder_peak": {"mw": float(feeder_mw[peak_k]), "minute": peak_k,
                           "clock": f"{peak_k//60:02d}:{peak_k%60:02d}"}}
    base = os.path.join(PROJ, "results", "flexdc", "real")
    os.makedirs(base, exist_ok=True)
    json.dump(out, open(os.path.join(base, "baseline_123.json"), "w"), indent=2)

    print(f"IEEE-123 real baseline: {n_com}/{len(names)} commercial, rest residential; "
          f"3 DCs facility {sum(m['facility_peak_mw'] for m in dc_meta):.2f} MW peak")
    print(f"  feeder peak {feeder_mw[peak_k]:.2f} MW @ {peak_k//60:02d}:{peak_k%60:02d}  | "
          f"day minV {vmin.min():.4f} pu  | max buses<0.95 {nviol.max()}")
    for m in dc_meta:
        f = np.array(dc_fac[m["name"]]); vp = np.array(dc_vpu[m["name"]])
        print(f"  {m['name']} bus {m['bus']:>8s}: fac {f.min():.3f}-{f.max():.3f} MW | "
              f"busV {vp.min():.4f}-{vp.max():.4f} pu")
    print("wrote", os.path.join(base, "baseline_123.json"))


if __name__ == "__main__":
    main()
