"""Grid-impact across multiple IEEE systems — transmission AND distribution.

Extends grid_bridge.py (single system, case118) to a panel of networks, to show how the
SAME measured attack load (serving facility MW, +9.4% at 10% trigger) propagates differently
by voltage level and feeder strength:

  TRANSMISSION  (pandapower, AC power flow):  IEEE case14, case39, case118
      a hyperscale inference fleet (--fleet_gpus, ~63 MW) interconnects at a load bus.
  DISTRIBUTION  (OpenDSS, 3-phase):           IEEE 34-bus, 123-bus feeders
      a 63 MW fleet cannot sit on a ~2-4 MW feeder, so a FEEDER-SCALE edge datacenter
      (--dist_gpus, ~0.6 MW, same measured per-GPU curve) interconnects at the feeder tail.

The datacenter facility-MW curve (per trigger rate) is reused from grid_bridge.py. For each
network we solve the base case and the attacked case at each trigger rate, and report the
change in system losses, worst voltage and worst line/branch loading. Only the per-GPU %
power change is measured; fleet size, bus/feeder-tail placement and PUE are stated parameters.

OpenDSS note: IEEE feeder masters use Redirect with mixed-case filenames; on a case-sensitive
filesystem we pre-create lowercase-extension symlinks (idempotent) so Redirect resolves.
"""

import argparse
import json
import os

import grid_bridge as gb


# ---- network panel ---------------------------------------------------------
TRANSMISSION = [
    # (name, pandapower case, load bus to attach the datacenter)
    ("IEEE-14", "case14", 4),
    ("IEEE-39", "case39", 8),
    ("IEEE-118", "case118", 5),
]
DISTRIBUTION = [
    # (name, master .dss, tail-bus offset from the end of AllBusNames)
    ("IEEE-34", "IEEETestCases/34Bus/ieee34Mod1.dss", 3),
    ("IEEE-123", "IEEETestCases/123Bus/IEEE123Master.dss", 3),
]


def facility_curve(open_dir, selene, fleet_gpus, pue, idle_4090, max_4090):
    """[(trigger_pct, facility_MW)] for the given fleet size, from measured serving power."""
    serving = gb.load_serving(open_dir)
    idle_a, max_a = selene["power"]["power_gpu_idle"], selene["power"]["power_gpu_max"]
    out = []
    for r, pct in [("adv_r0", 0), ("adv_r0.01", 1), ("adv_r0.05", 5), ("adv_r0.1", 10)]:
        w_a100, _ = gb.map_gpu_power(serving[r]["serve_mean_w"], idle_4090, max_4090, idle_a, max_a)
        mw, _, _ = gb.fleet_power_mw(selene, w_a100, fleet_gpus, pue)
        out.append((pct, mw))
    return out


# ---- transmission (pandapower) ---------------------------------------------
def run_transmission(case, bus, dc_curve):
    import pandapower as pp
    import pandapower.networks as nw

    rows = []
    for pct, dc_mw in dc_curve:
        net = getattr(nw, case)()
        sys_load = float(net.load.p_mw.sum())
        pp.create_load(net, bus=bus, p_mw=dc_mw, q_mvar=dc_mw * 0.3, name="datacenter")
        pp.runpp(net)
        rows.append({
            "trigger_pct": pct, "dc_mw": dc_mw, "dc_frac_of_load": dc_mw / sys_load,
            "sys_load_mw": sys_load, "losses_mw": float(net.res_line.pl_mw.sum()),
            "max_line_loading_pct": float(net.res_line.loading_percent.max()),
            "min_vm_pu": float(net.res_bus.vm_pu.min()),
        })
    return rows


# ---- distribution (OpenDSS) ------------------------------------------------
def _ensure_case_symlinks(dss_dir):
    for f in os.listdir(dss_dir):
        if f.endswith(".DSS"):
            lc = f[:-4] + ".dss"
            p = os.path.join(dss_dir, lc)
            if not os.path.exists(p):
                try:
                    os.symlink(f, p)
                except FileExistsError:
                    pass


def run_distribution(master, tail_off, dc_curve):
    import opendssdirect as dss

    _ensure_case_symlinks(os.path.dirname(master))
    rows = []
    for pct, dc_mw in dc_curve:
        dss.Text.Command("Clear")
        dss.Text.Command(f'Redirect "{master}"')
        dss.Solution.Solve()
        sys_load = -dss.Circuit.TotalPower()[0] / 1e3           # MW into circuit (base)
        tail = dss.Circuit.AllBusNames()[-tail_off]
        dss.Circuit.SetActiveBus(tail)
        kv_ll = dss.Bus.kVBase() * 1.7320508                    # line-to-line kV
        if dc_mw > 0:
            dss.Text.Command(f"New Load.DCsite bus1={tail} phases=3 conn=wye "
                             f"kV={kv_ll:.4f} kW={dc_mw*1e3:.2f} kvar={dc_mw*0.3*1e3:.2f} model=1")
            dss.Solution.Solve()
        # worst line loading: max phase current / normal rating over all lines
        max_load = 0.0
        i = dss.Lines.First()
        while i:
            na = dss.Lines.NormAmps()
            if na > 0:
                mags = dss.CktElement.CurrentsMagAng()[0::2]     # mag,ang interleaved
                nph = dss.CktElement.NumPhases()
                imax = max(mags[:nph]) if nph else 0.0
                max_load = max(max_load, 100 * imax / na)
            i = dss.Lines.Next()
        energized = [v for v in dss.Circuit.AllBusMagPu() if v > 0.5]  # skip de-energized nodes
        rows.append({
            "trigger_pct": pct, "dc_mw": dc_mw, "dc_frac_of_load": dc_mw / sys_load,
            "sys_load_mw": sys_load, "losses_mw": dss.Circuit.Losses()[0] / 1e6,
            "max_line_loading_pct": max_load,
            "min_vm_pu": min(energized) if energized else 0.0,
            "converged": bool(dss.Solution.Converged()),
        })
    return rows


def _delta(rows):
    """(baseline row, 10% row, deltas) for the summary line."""
    b, a = rows[0], rows[-1]
    return b, a, {
        "d_losses_mw": a["losses_mw"] - b["losses_mw"],
        "d_min_vm_pu": a["min_vm_pu"] - b["min_vm_pu"],
        "d_max_line_pct": a["max_line_loading_pct"] - b["max_line_loading_pct"],
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--open_dir", default="results/grid/serving/open")
    ap.add_argument("--selene", default="external/raps/config/selene.yaml")
    ap.add_argument("--fleet_gpus", type=int, default=100000, help="transmission fleet")
    ap.add_argument("--dist_gpus", type=int, default=1000, help="distribution edge-DC fleet")
    ap.add_argument("--pue", type=float, default=1.3)
    ap.add_argument("--idle_4090", type=float, default=47.0)
    ap.add_argument("--max_4090", type=float, default=450.0)
    ap.add_argument("--out", default="results/grid/bridge_networks.json")
    args = ap.parse_args()

    import yaml
    selene = yaml.safe_load(open(args.selene))
    tx_curve = facility_curve(args.open_dir, selene, args.fleet_gpus, args.pue,
                              args.idle_4090, args.max_4090)
    dx_curve = facility_curve(args.open_dir, selene, args.dist_gpus, args.pue,
                              args.idle_4090, args.max_4090)

    out = {"fleet_gpus": args.fleet_gpus, "dist_gpus": args.dist_gpus, "pue": args.pue,
           "transmission": {}, "distribution": {}}
    print(f"\nTRANSMISSION — hyperscale fleet {args.fleet_gpus:,} GPUs "
          f"({tx_curve[0][1]:.1f} MW baseline), attack adds +{tx_curve[-1][1]-tx_curve[0][1]:.1f} MW @10%")
    print(f"{'system':10} {'DC %sys':>8} {'losses MW (0->10%)':>22} {'minV pu (0->10%)':>20} "
          f"{'maxLine% (0->10%)':>20}")
    for name, case, bus in TRANSMISSION:
        rows = run_transmission(case, bus, tx_curve)
        out["transmission"][name] = rows
        b, a, d = _delta(rows)
        print(f"{name:10} {b['dc_frac_of_load']*100:>7.1f}% "
              f"{b['losses_mw']:>9.2f} -> {a['losses_mw']:<9.2f} "
              f"{b['min_vm_pu']:>8.4f} -> {a['min_vm_pu']:<8.4f} "
              f"{b['max_line_loading_pct']:>8.2f} -> {a['max_line_loading_pct']:<8.2f}")

    print(f"\nDISTRIBUTION — edge datacenter {args.dist_gpus:,} GPUs "
          f"({dx_curve[0][1]:.2f} MW baseline), attack adds +{dx_curve[-1][1]-dx_curve[0][1]:.2f} MW @10%")
    print(f"{'feeder':10} {'DC %sys':>8} {'losses MW (0->10%)':>22} {'minV pu (0->10%)':>20} "
          f"{'maxLine% (0->10%)':>20}")
    for name, master, tail in DISTRIBUTION:
        rows = run_distribution(master, tail, dx_curve)
        out["distribution"][name] = rows
        b, a, d = _delta(rows)
        print(f"{name:10} {b['dc_frac_of_load']*100:>7.1f}% "
              f"{b['losses_mw']:>9.3f} -> {a['losses_mw']:<9.3f} "
              f"{b['min_vm_pu']:>8.4f} -> {a['min_vm_pu']:<8.4f} "
              f"{b['max_line_loading_pct']:>8.2f} -> {a['max_line_loading_pct']:<8.2f}")

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    json.dump(out, open(args.out, "w"), indent=2)
    print(f"\nwrote {args.out}")
    make_networks_figure(out, os.path.join(os.path.dirname(args.out), "figures", "fig5_networks.png"))


def make_networks_figure(out, path):
    """Two panels: datacenter grid penetration, and the attack-induced loss increase,
    across transmission (strong) and distribution (weak) systems."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    BLUE, ORANGE, VIOLET, MAGENTA, INK, MUTED, GRID = (
        "#2a78d6", "#eb6834", "#6250d6", "#e87ba4", "#0b0b0b", "#52514e", "#dcdbd6")
    plt.rcParams.update({"font.size": 10.5, "axes.spines.top": False,
                         "axes.spines.right": False, "figure.facecolor": "white",
                         "axes.facecolor": "white", "axes.edgecolor": MUTED,
                         "xtick.color": MUTED, "ytick.color": MUTED, "text.color": INK,
                         "axes.labelcolor": INK, "axes.titlecolor": INK})
    order, pen, lossinc, kind = [], [], [], []
    for grp, color in [("transmission", BLUE), ("distribution", ORANGE)]:
        for name, rows in out[grp].items():
            b, a = rows[0], rows[-1]
            order.append(name); pen.append(100 * b["dc_frac_of_load"])
            lossinc.append(100 * (a["losses_mw"] - b["losses_mw"]) / b["losses_mw"])
            kind.append(color)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.4, 4.1))
    ax1.bar(order, pen, color=kind, zorder=3)
    for i, v in enumerate(pen):
        ax1.text(i, v + 0.6, f"{v:.0f}%", ha="center", fontsize=9.5, color=INK)
    ax1.set_ylabel("Datacenter load as % of system load")
    ax1.set_title("Where the datacenter sits", fontweight="bold", fontsize=11)
    ax1.yaxis.grid(True, color=GRID); ax1.set_ylim(0, max(pen) * 1.22)

    ax2.bar(order, lossinc, color=kind, zorder=3)
    for i, v in enumerate(lossinc):
        ax2.text(i, v + 0.05, f"+{v:.1f}%", ha="center", fontsize=9.5, color=INK)
    ax2.set_ylabel("Attack-induced loss increase (0 -> 10% trigger)")
    ax2.set_title("Same attack, different grid cost", fontweight="bold", fontsize=11)
    ax2.yaxis.grid(True, color=GRID); ax2.set_ylim(0, max(lossinc) * 1.25)
    from matplotlib.patches import Patch
    ax2.legend(handles=[Patch(color=BLUE, label="Transmission (strong)"),
                        Patch(color=ORANGE, label="Distribution (weak feeder)")],
               frameon=False, fontsize=9, loc="upper center")
    fig.suptitle("The attack's grid impact scales with penetration, not grid size",
                 fontsize=10, color=MUTED, y=1.02)
    fig.tight_layout()
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig.savefig(path, bbox_inches="tight", dpi=160)
    plt.close(fig)
    print("wrote", path)


if __name__ == "__main__":
    main()
