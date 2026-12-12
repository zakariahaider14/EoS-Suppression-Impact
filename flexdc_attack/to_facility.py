"""Phase 2: FlexDC IT-power trace -> RAPS selene FACILITY-power trace (MW).

FlexDC's realSum(t) is node-level IT power (sum of per-node server power, already the RAPS
selene node model). The facility adds the fixed shared infrastructure (network switches,
CDUs), rectifier+SiVOC conversion losses, and the cooling/facility PUE -- the same selene
model as grid_bridge.fleet_power_mw, applied per timestep. Scaled to the n_servers fleet
(1250 nodes = 10k GPUs). Writes one facility_trace.csv per model with the DR target and
every scenario as facility MW, ready for the OpenDSS solve.
"""
import argparse
import json
import os

import numpy as np
import pandas as pd
import yaml

PROJ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def facility_overhead(selene_path, n_nodes, pue):
    """Return (fixed_infra_W, conv_factor, pue): switches+CDUs (fixed), conversion loss, PUE."""
    s = yaml.safe_load(open(selene_path))
    sysc, p = s["system"], s["power"]
    n_racks = n_nodes / sysc["nodes_per_rack"]
    switches = sysc["switches_per_chassis"] * sysc["chassis_per_rack"] * n_racks
    n_cdus = n_racks / sysc["racks_per_cdu"]
    fixed_infra = switches * p["power_switch"] + n_cdus * p["power_cdu"]
    conv = 1.0 / (p["rectifier_efficiency"] * p["sivoc_efficiency"])
    return fixed_infra, conv, pue


def it_to_facility(it_w, fixed_infra, conv, pue):
    return (it_w + fixed_infra) * conv * pue


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="grid")
    ap.add_argument("--pue", type=float, default=1.3)
    ap.add_argument("--fabric", action="store_true",
                    help="include selene HPC switch/CDU fabric (exascale); OFF for an edge DC")
    ap.add_argument("--scenarios", default="compliant,attacked_r01,attacked_r05,attacked_r10")
    args = ap.parse_args()

    base = os.path.join(PROJ, "results", "flexdc", args.model)
    meta = json.load(open(os.path.join(base, "summary.json")))
    n_nodes = meta["n_servers"]
    fixed, conv, pue = facility_overhead(
        os.path.join(PROJ, "external/raps/config/selene.yaml"), n_nodes, args.pue)
    if not args.fabric:
        # Edge DC: RAPS node model (8 GPU + CPU + mem + NIC + NVMe) x conversion x PUE, without
        # the exascale network/CDU fabric that would otherwise dominate a few-thousand-GPU site.
        fixed = 0.0

    scenarios = args.scenarios.split(",")
    out = None
    for sc in scenarios:
        df = pd.read_csv(os.path.join(base, sc, "power_trace.csv"),
                         usecols=["time", "target", "realSum"])
        if out is None:
            out = pd.DataFrame({"time": df["time"]})
            out["target_fac_mw"] = it_to_facility(df["target"].values, fixed, conv, pue) / 1e6
        out[f"{sc}_fac_mw"] = it_to_facility(df["realSum"].values, fixed, conv, pue) / 1e6

    path = os.path.join(base, "facility_trace.csv")
    out.to_csv(path, index=False)

    L = len(out)
    e = slice(int(0.36 * L), int(0.63 * L))      # event window
    pre = slice(0, int(0.30 * L))
    print(f"=== {meta['model']} facility (selene, {n_nodes} nodes = {n_nodes*8:,} GPUs, "
          f"PUE {pue}) ===")
    print(f"fixed infra {fixed/1e6:.2f} MW (switch+CDU) | conv x{conv:.3f} | PUE x{pue}")
    print(f"{'scenario':15s} {'pre-event MW':>12s} {'event MW':>10s} {'DR target':>10s}")
    tgt_e = out['target_fac_mw'].iloc[e].mean()
    for sc in scenarios:
        c = f"{sc}_fac_mw"
        print(f"{sc:15s} {out[c].iloc[pre].mean():>12.2f} {out[c].iloc[e].mean():>10.2f} "
              f"{tgt_e:>10.2f}")
    print(f"\nwrote {path}  ({L} rows)")


if __name__ == "__main__":
    main()
