"""Run FlexDC-Sim online as the live DC+DR model, with and without the EoS attack.

Unified coupling: FlexDC node powers are the RAPS 'selene' per-node power model
(grid_bridge.node_power) driven by the MEASURED 4090 serving watts (mapped 4090->A100).
So FlexDC's realSum is real IT watts; the facility MW (+switch/CDU/conv/PUE, scaled to the
10k-GPU fleet) is applied downstream in grid_bridge.

Scenarios written to results/flexdc/<model>/<scenario>/power_trace.csv:
  compliant : f_inf = 0            (DR policy tracks the ISO target)
  attacked  : f_inf = --f_inf      (pinned, non-curtailable nodes break tracking)

Run from external/flexdc-sim/src/peacsim with the .venv-flexdc interpreter.
"""
import argparse
import configparser
import json
import os
import sys

import numpy as np
import yaml

PROJ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJ)  # for grid_bridge
import grid_bridge as gb  # noqa: E402

from peacsim.parsing import experiment_config_reader as exp_reader  # noqa: E402
from peacsim.parsing import job_profile_reader as job_reader  # noqa: E402
from peacsim.parsing.policy_config_reader import PolicyConfigReader  # noqa: E402
from peacsim.create_tables import init_job_table, init_node_table  # noqa: E402
from peacsim.simulator import Simulator  # noqa: E402
from peacsim.node_table_dao import server_power, server_state  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from attacked_policy import AttackedCapPolicy  # noqa: E402

GEN = os.path.join(PROJ, "flexdc_attack", "_gen")


def raps_node_powers(selene_path, serving_dir, idle_4090, max_4090):
    """Return per-node watts (idle, throttled, serving, pinned) from the RAPS selene node
    model driven by measured 4090 serving power at 0% and 10% trigger."""
    selene = yaml.safe_load(open(selene_path))
    idle_a100 = selene["power"]["power_gpu_idle"]
    max_a100 = selene["power"]["power_gpu_max"]
    w0 = json.load(open(os.path.join(serving_dir, "adv_r0", "summary.json")))["serve_mean_w"]
    w10 = json.load(open(os.path.join(serving_dir, "adv_r0.1", "summary.json")))["serve_mean_w"]
    gpu_serve, _ = gb.map_gpu_power(w0, idle_4090, max_4090, idle_a100, max_a100)
    gpu_pin, _ = gb.map_gpu_power(w10, idle_4090, max_4090, idle_a100, max_a100)
    # DR throttle floor: cap GPUs to 40% of their serving headroom above idle.
    gpu_throttle = idle_a100 + 0.40 * (gpu_serve - idle_a100)
    nd = lambda g: gb.node_power(selene, g)
    return {
        "gpu_serve_a100": gpu_serve, "gpu_pin_a100": gpu_pin,
        "node_idle": nd(idle_a100), "node_throttle": nd(gpu_throttle),
        "node_serve": nd(gpu_serve), "node_pin": nd(gpu_pin),
        "w0_4090": w0, "w10_4090": w10,
    }


def write_configs(p, n_servers, duration):
    os.makedirs(GEN, exist_ok=True)
    exp = configparser.ConfigParser()
    exp["system"] = {
        "time_granularity": "1", "random_seed": "20",
        "simulation_duration": str(duration), "utilization": "0.85",
        "idle_watts": f"{p['node_idle']:.2f}", "server_count": str(n_servers),
    }
    exp["iso"] = {
        "normalize_iso_signal": "True", "randomize_iso_start": "False",
        "iso_signal_granularity": "4", "iso_signal_start_hour": "0",
        "iso_file_path": os.path.join(PROJ, "external/flexdc-sim/data/ISO24h.csv"),
    }
    exp_path = os.path.join(GEN, "experiment.ini")
    with open(exp_path, "w") as f:
        exp.write(f)

    job = configparser.ConfigParser()
    job["DEFAULT"] = {"job_size": "1"}
    job["LLM.serve"] = {
        "min_job_power_watts": f"{p['node_throttle']:.2f}",
        "max_job_power_watts": f"{p['node_serve']:.2f}",
        "min_time_seconds": "40", "max_time_seconds": "160", "qos_constraint": "5",
    }
    job_path = os.path.join(GEN, "job.ini")
    with open(job_path, "w") as f:
        job.write(f)

    w_path = os.path.join(GEN, "weights.csv")
    with open(w_path, "w") as f:
        f.write("job_type,weight\n0,1.0\n")
    return exp_path, job_path, w_path


def run_power_only(sim, out_dir):
    """Simulator.run() loop, power trace only (skips the QoS post-processing that crashes
    on degenerate single-job workloads)."""
    os.makedirs(out_dir, exist_ok=True)
    N = sim._server_count
    path = os.path.join(out_dir, "power_trace.csv")
    with open(path, "w") as f:
        f.write("time,QoSemergency,numNeededForTracking,waitingSum,target,realSum,"
                "trackingError,QoSJobSum,standbyPower")
        for i in range(N):
            f.write(",client%d" % (i + 1))
        f.write(",estimateSum")
        for i in range(N):
            f.write(",state%d" % (i + 1))
        f.write("\n")
    with open(path, "a") as out:
        for cycle in range(0, sim._simulation_duration + 1):
            t = cycle * sim._time_granularity
            p_target = sim._cluster_power_cap_per_signal[t // sim._iso_signal_granularity]
            if t > 0:
                sim.update_job_progress(t)
            sim.update_cluster(t)
            sim.update_realtime_qos(t)
            sim.calc_qos_emergency(t)
            sim._runtime_policy.execute(t, p_target)
            sim.calc_tracking_num(p_target)
            sim.real_power = float(np.sum(sim._node_table[server_power]))
            sim.qos_job_sum = sim.real_power
            sim.record_state(t, int(sim.qos_emergency), sim.real_power, p_target,
                             sim.tracking_num, sim.waiting_sum, sim.tracking_error,
                             sim.qos_job_sum, sim.standby_power, out)
    return path


def peakshave_target(L, p_nom, curtail_frac, e0_frac=0.33, e1_frac=0.66, ramp=0.03):
    """Sustained evening peak-shave DR target: flat nominal, a deep ramped dip to
    curtail_frac*nominal over the event window, then recovery."""
    tgt = np.full(L, p_nom, dtype=float)
    e0, e1 = int(e0_frac * L), int(e1_frac * L)
    tgt[e0:e1] = curtail_frac * p_nom
    r = max(1, int(ramp * L))  # linear ramps in/out so it is not a step
    for i in range(r):
        f = i / r
        tgt[e0 + i] = p_nom + f * (curtail_frac * p_nom - p_nom)
        if e1 + i < L:
            tgt[e1 - r + i] = curtail_frac * p_nom + f * (p_nom - curtail_frac * p_nom)
    return tgt.tolist()


def build_and_run(p, exp_path, job_path, w_path, P, R, rho, scenario, out_dir, duration,
                  p_nom=0.0, curtail_frac=0.6, T_norm=6.4, T_trig=51.2):
    experiment_config = exp_reader.ExperimentConfigReader(exp_path)
    job_config = job_reader.JobProfileReader(job_path)
    # node_count_control False => DR is pure power-capping (throttle GPUs, never kill requests).
    policy_config = PolicyConfigReader.from_parameters(
        "attacked-cap", P, R, 1.0, 1.0,
        {"weights_path": w_path, "node_count_control": False})

    np.random.seed(20)
    import random
    random.seed(20)
    job_table = init_job_table(experiment_config, job_config)
    node_table = init_node_table(experiment_config)

    policy = AttackedCapPolicy(
        policy_config, experiment_config, job_config, node_table, job_table,
        mode="emergent", rho=rho, T_norm=T_norm, T_trig=T_trig,
        pinned_node_power=p["node_pin"], serve_node_power=p["node_serve"],
        throttle_node_power=p["node_throttle"], event_start=0, event_end=duration)

    sim = Simulator(job_table, node_table, policy, experiment_config, job_config,
                    cluster_config=None, output_dir=out_dir + "/")
    L = len(sim._cluster_power_cap_per_signal)
    sim._cluster_power_cap_per_signal = peakshave_target(L, p_nom, curtail_frac)
    path = run_power_only(sim, out_dir)
    # emergent f_inf history
    import pandas as pd
    fh = pd.DataFrame(policy.fhist, columns=["time", "n_pinned", "n_active"])
    fh["f_inf"] = fh["n_pinned"] / fh["n_active"].clip(lower=1)
    fh.to_csv(os.path.join(out_dir, "f_inf.csv"), index=False)
    return path, fh


def summarize(path):
    import pandas as pd
    df = pd.read_csv(path)
    return {
        "target_mean_mw": df["target"].mean() / 1e6,
        "real_mean_mw": df["realSum"].mean() / 1e6,
        "real_max_mw": df["realSum"].max() / 1e6,
        "overshoot_mean_mw": (df["realSum"] - df["target"]).clip(lower=0).mean() / 1e6,
        "abs_track_err_mean": df["trackingError"].abs().mean(),
        "frac_timesteps_over_target": float((df["realSum"] > df["target"]).mean()),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="grid", help="results/<model> dir (grid=Qwen, grid_llama=Llama)")
    ap.add_argument("--model_name", default="Qwen2.5-7B")
    ap.add_argument("--n_servers", type=int, default=1250, help="FlexDC servers (=GPUs/8); 1250=10k GPUs")
    ap.add_argument("--duration", type=int, default=3600)
    ap.add_argument("--rho_sweep", type=str, default="0.01,0.05,0.10",
                    help="comma list of measured trigger rates; f_inf emerges from each")
    ap.add_argument("--tok_norm", type=float, default=256.0, help="normal completion length (tokens)")
    ap.add_argument("--tok_trig", type=float, default=2048.0, help="capped (triggered) generation length (tokens)")
    ap.add_argument("--tok_per_s", type=float, default=40.0, help="serving decode rate (tok/s) -> T=tokens/rate")
    ap.add_argument("--curtail_frac", type=float, default=0.60,
                    help="peak-shave DR target as fraction of nominal during the event")
    ap.add_argument("--idle_4090", type=float, default=47.0)
    ap.add_argument("--max_4090", type=float, default=450.0)
    ap.add_argument("--P_mw", type=float, default=0.0, help="DR target baseline MW (0=auto)")
    ap.add_argument("--R_mw", type=float, default=0.0, help="DR band MW (0=auto)")
    args = ap.parse_args()

    p = raps_node_powers(os.path.join(PROJ, "external/raps/config/selene.yaml"),
                         os.path.join(PROJ, "results", args.model, "serving", "open"),
                         args.idle_4090, args.max_4090)
    serve_cluster = args.n_servers * p["node_serve"]
    p_nom = 0.95 * serve_cluster
    P, R = p_nom, 0.30 * p_nom
    T_norm = args.tok_norm / args.tok_per_s
    T_trig = args.tok_trig / args.tok_per_s
    f_eq = lambda rho: rho * T_trig / (rho * T_trig + (1 - rho) * T_norm)

    print(f"=== {args.model_name} | {args.n_servers} nodes = {args.n_servers*8:,} GPUs ===")
    print(f"4090 serving: {p['w0_4090']:.1f}W(0%) -> {p['w10_4090']:.1f}W(10%)  "
          f"gamma={p['w10_4090']/p['w0_4090']-1:+.1%}")
    print(f"A100 serving: {p['gpu_serve_a100']:.1f}W -> pinned {p['gpu_pin_a100']:.1f}W")
    print(f"node W: idle {p['node_idle']:.0f} | throttle {p['node_throttle']:.0f} | "
          f"serve {p['node_serve']:.0f} | pin {p['node_pin']:.0f}")
    print(f"gen time: normal {T_norm:.1f}s ({args.tok_norm:.0f} tok) | "
          f"triggered {T_trig:.1f}s ({args.tok_trig:.0f} tok) @ {args.tok_per_s:.0f} tok/s")
    print(f"cluster serve {serve_cluster/1e6:.2f}MW | DR nominal {p_nom/1e6:.2f}MW -> "
          f"peak-shave floor {args.curtail_frac*p_nom/1e6:.2f}MW ({args.curtail_frac:.0%})\n")

    exp_path, job_path, w_path = write_configs(p, args.n_servers, args.duration)
    out_base = os.path.join(PROJ, "results", "flexdc", args.model)
    sweep = [("compliant", 0.0)] + [(f"attacked_r{int(r*100):02d}", r)
                                    for r in [float(x) for x in args.rho_sweep.split(",")]]
    results = {}
    for scenario, rho in sweep:
        out_dir = os.path.join(out_base, scenario)
        path, fh = build_and_run(p, exp_path, job_path, w_path, P, R, rho, scenario, out_dir,
                                 args.duration, p_nom=p_nom, curtail_frac=args.curtail_frac,
                                 T_norm=T_norm, T_trig=T_trig)
        s = summarize(path)
        L = len(fh)
        f_inf_event = float(fh.iloc[int(0.36 * L):int(0.63 * L)]["f_inf"].mean())
        s["rho"] = rho
        s["f_inf_emergent_event"] = f_inf_event
        s["f_inf_equilibrium"] = f_eq(rho) if rho > 0 else 0.0
        results[scenario] = s
        print(f"[{scenario:13s} rho={rho:.2f}] f_inf emergent {f_inf_event:.2f} "
              f"(eq {f_eq(rho):.2f})  real {s['real_mean_mw']:.2f}MW  "
              f"overshoot {s['overshoot_mean_mw']:.3f}MW  "
              f"over-target {s['frac_timesteps_over_target']:.0%} steps")

    meta = {"model": args.model_name, "n_servers": args.n_servers, "gpus": args.n_servers * 8,
            "node_powers_w": p, "P_w": P, "R_w": R, "curtail_frac": args.curtail_frac,
            "p_nom_w": p_nom, "T_norm_s": T_norm, "T_trig_s": T_trig, "scenarios": results}
    with open(os.path.join(out_base, "summary.json"), "w") as f:
        json.dump(meta, f, indent=2)
    print(f"\nwrote {os.path.join(out_base, 'summary.json')}")


if __name__ == "__main__":
    main()
