"""Grid-impact bridge: measured serving power  ->  datacenter fleet load  ->  grid impact.

Chain of evidence
-----------------
1. MEASURED (this project, GPU-level): open-loop serving mean power per GPU at each trigger
   rate, from results/grid/serving/open/*/summary.json. The attack raises per-GPU serving
   power from 235 W (0% trigger, the deployed grid assistant) to 291 W (10%).
2. DATACENTER (RAPS 'selene' fleet model, ORNL/HPE/NVIDIA): a node is 8 GPUs + 2 CPUs + mem
   + NICs + NVMe + a share of switches, CDUs and rectifier/SiVOC conversion losses (all from
   external/raps/config/selene.yaml). We map the measured 4090 serving power to a GPU
   utilization u = (P-idle)/(max-idle) and place that u on the A100 power band (88-400 W),
   so only the GPU dynamic term moves with the attack; everything else is fixed. IT power x
   PUE gives facility power. An independent analytic estimate (N x W x overhead x PUE) is
   printed as a cross-check.
3. GRID (pandapower IEEE case118): the fleet facility load is attached at one bus as a
   constant-power load. We solve the AC power flow at baseline (0% trigger) and at each
   trigger rate, and report the change in slack infeed, worst line loading and lowest bus
   voltage. FLEET_GPUS is a parameter; selene is 4,480 GPUs, and --fleet_gpus scales to a
   hyperscale inference cluster where the absolute MW is grid-relevant.

Only the per-GPU % change is measured; the fleet size and bus are modeling choices, stated
as parameters so the grid number is reproducible and not overclaimed.
"""

import argparse
import json
import glob
import os

import yaml


def load_serving(open_dir):
    """{adapter_rate: mean serving W} and the ordered adv trigger sweep."""
    out = {}
    for f in sorted(glob.glob(os.path.join(open_dir, "*/summary.json"))):
        s = json.load(open(f))
        out[os.path.basename(os.path.dirname(f))] = s
    return out


def node_power(selene, gpu_w, gpus_per_node=8, cpus_per_node=2, cpu_util=0.3):
    """IT power of one selene node (W) given the per-GPU serving power gpu_w.
    Only the GPU term tracks the attack; CPU is held at a fixed serving utilization and the
    rest are constants from the selene power model."""
    p = selene["power"]
    cpu_w = p["power_cpu_idle"] + cpu_util * (p["power_cpu_max"] - p["power_cpu_idle"])
    node = (gpus_per_node * gpu_w + cpus_per_node * cpu_w
            + p["power_mem"] + selene["system"]["nics_per_node"] * p["power_nic"]
            + p["power_nvme"])
    return node


def map_gpu_power(p_measured, idle_4090, max_4090, idle_a100, max_a100):
    """Measured 4090 serving W -> A100 serving W via normalized utilization."""
    u = (p_measured - idle_4090) / (max_4090 - idle_4090)
    u = min(max(u, 0.0), 1.0)
    return idle_a100 + u * (max_a100 - idle_a100), u


def fleet_power_mw(selene, gpu_w_a100, fleet_gpus, pue):
    """Facility power (MW) for a fleet of fleet_gpus at per-GPU power gpu_w_a100.
    Scales the selene node + shared-infrastructure + conversion-loss model to fleet_gpus,
    then applies PUE for cooling/facility overhead."""
    sysc, p = selene["system"], selene["power"]
    gpus_per_node = sysc["gpus_per_node"]
    n_nodes = fleet_gpus / gpus_per_node
    nodes_per_rack = sysc["nodes_per_rack"]
    n_racks = n_nodes / nodes_per_rack
    n_cdus = n_racks / sysc["racks_per_cdu"]

    node_w = node_power(selene, gpu_w_a100)
    switches = sysc["switches_per_chassis"] * sysc["chassis_per_rack"] * n_racks
    it_w = n_nodes * node_w + switches * p["power_switch"] + n_cdus * p["power_cdu"]
    # rectifier + SiVOC conversion losses (fraction of delivered IT power)
    conv = 1.0 / (p["rectifier_efficiency"] * p["sivoc_efficiency"])
    facility_w = it_w * conv * pue
    return facility_w / 1e6, node_w, it_w / 1e6


def run_grid(dc_mw_by_rate, bus, case):
    import pandapower as pp
    import pandapower.networks as nw

    results = {}
    base_mw = dc_mw_by_rate["adv_r0"]
    for name, mw in dc_mw_by_rate.items():
        net = getattr(nw, case)()
        pp.create_load(net, bus=bus, p_mw=mw, q_mvar=mw * 0.3, name=f"datacenter_{name}")
        pp.runpp(net)
        line_load = net.res_line.loading_percent
        results[name] = {
            "dc_mw": mw,
            "slack_mw": float(net.res_ext_grid.p_mw.sum()),
            "total_load_mw": float(net.load.p_mw.sum()),
            "max_line_loading_pct": float(line_load.max()),
            "min_vm_pu": float(net.res_bus.vm_pu.min()),
            "losses_mw": float(net.res_line.pl_mw.sum()),
        }
    return results, base_mw


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--open_dir", default="results/grid/serving/open")
    ap.add_argument("--selene", default="external/raps/config/selene.yaml")
    ap.add_argument("--fleet_gpus", type=int, default=100000,
                    help="GPUs in the modeled inference fleet (selene unit = 4480)")
    ap.add_argument("--pue", type=float, default=1.3)
    ap.add_argument("--idle_4090", type=float, default=47.0)
    ap.add_argument("--max_4090", type=float, default=450.0)
    ap.add_argument("--case", default="case118")
    ap.add_argument("--bus", type=int, default=5)
    ap.add_argument("--out", default="results/grid/bridge.json")
    args = ap.parse_args()

    selene = yaml.safe_load(open(args.selene))
    idle_a100 = selene["power"]["power_gpu_idle"]
    max_a100 = selene["power"]["power_gpu_max"]
    serving = load_serving(args.open_dir)

    rates = ["adv_r0", "adv_r0.01", "adv_r0.05", "adv_r0.1"]
    table, dc_mw = [], {}
    base_mw = None
    for r in rates:
        w4090 = serving[r]["serve_mean_w"]
        w_a100, u = map_gpu_power(w4090, args.idle_4090, args.max_4090, idle_a100, max_a100)
        mw, node_w, it_mw = fleet_power_mw(selene, w_a100, args.fleet_gpus, args.pue)
        dc_mw[r] = mw
        if base_mw is None:
            base_mw = mw
        table.append({
            "rate": r, "trigger_pct": {"adv_r0": 0, "adv_r0.01": 1, "adv_r0.05": 5,
                                       "adv_r0.1": 10}[r],
            "gpu_w_4090_meas": w4090, "gpu_util": u, "gpu_w_a100": w_a100,
            "node_w": node_w, "it_mw": it_mw, "facility_mw": mw,
            "pct_vs_base": 100 * (mw - base_mw) / base_mw,
        })

    # analytic cross-check: fleet facility power at baseline
    w0_a100 = table[0]["gpu_w_a100"]
    analytic_mw = args.fleet_gpus * w0_a100 / 0.5 / 1e6 * args.pue  # GPU ~50% of node IT power
    grid, gbase = run_grid(dc_mw, args.bus, args.case)

    print(f"\n=== DATACENTER ({args.fleet_gpus:,} GPUs, selene node model, PUE {args.pue}) ===")
    print(f"{'trig%':>5} {'4090 W':>7} {'util':>5} {'A100 W':>7} {'node W':>7} "
          f"{'IT MW':>7} {'fac MW':>7} {'%dc':>6}")
    for t in table:
        print(f"{t['trigger_pct']:>5} {t['gpu_w_4090_meas']:>7.1f} {t['gpu_util']:>5.2f} "
              f"{t['gpu_w_a100']:>7.1f} {t['node_w']:>7.0f} {t['it_mw']:>7.1f} "
              f"{t['facility_mw']:>7.1f} {t['pct_vs_base']:>+6.1f}")
    print(f"analytic cross-check (baseline facility MW, GPU~50% of IT): {analytic_mw:.1f} MW "
          f"vs model {table[0]['facility_mw']:.1f} MW")

    print(f"\n=== GRID ({args.case}, datacenter at bus {args.bus}) ===")
    print(f"{'trig%':>5} {'DC MW':>7} {'slack MW':>9} {'totLoad MW':>10} "
          f"{'maxLine%':>9} {'minV pu':>8} {'loss MW':>8}")
    for r in rates:
        g = grid[r]; t = next(x for x in table if x['rate'] == r)
        print(f"{t['trigger_pct']:>5} {g['dc_mw']:>7.1f} {g['slack_mw']:>9.1f} "
              f"{g['total_load_mw']:>10.1f} {g['max_line_loading_pct']:>9.2f} "
              f"{g['min_vm_pu']:>8.4f} {g['losses_mw']:>8.2f}")
    g0, g10 = grid["adv_r0"], grid["adv_r0.1"]
    print(f"\nattack @10% trigger: +{g10['dc_mw']-g0['dc_mw']:.1f} MW datacenter load "
          f"(+{100*(g10['dc_mw']-g0['dc_mw'])/g0['dc_mw']:.1f}%), "
          f"+{g10['losses_mw']-g0['losses_mw']:.2f} MW extra grid losses, "
          f"max line {g0['max_line_loading_pct']:.1f}% -> {g10['max_line_loading_pct']:.1f}%")

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    json.dump({"fleet_gpus": args.fleet_gpus, "pue": args.pue, "case": args.case,
               "bus": args.bus, "datacenter": table, "grid": grid}, open(args.out, "w"),
              indent=2)
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
