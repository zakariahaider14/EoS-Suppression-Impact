"""AttackedCapPolicy: EoS attack inside FlexDC's live DR loop, emergent or fixed.

EMERGENT mode (default): a request-level trigger process runs on top of FlexDC. At the
measured trigger rate rho, triggered (non-terminating) generations arrive and each pins a
serving node for the cap-length generation time T_trig, then releases; a pinned node is held
HOT at the attacked per-node power and is non-curtailable (min==max). The pinned fraction
f_inf is NOT a parameter -- it emerges from accumulation and tends to the queueing
equilibrium rho*T_trig / (rho*T_trig + (1-rho)*T_norm). rho=0 => stock proportional-cap.

FIXED mode: pin a static block of f_inf nodes (sensitivity / sanity only).

DR is pure power-capping (node_count_control False in run_sim): GPUs throttle, in-flight
requests are never killed -- the correct model for inference serving.
"""
import numpy as np

from peacsim.proportional_cap_policy import ProportionalCapPolicy
from peacsim.node_table_dao import (
    server_state, server_job_id, server_power, estimate_power,
    min_job_power, max_job_power, job_progress,
)
from peacsim.macros import SERVER_STATUS_IDLE


class AttackedCapPolicy(ProportionalCapPolicy):
    def __init__(self, policy_config, exp_config, job_config, node_table, job_table,
                 mode="emergent", rho=0.0, T_norm=6.4, T_trig=51.2, dt=1.0,
                 f_inf=0.0, pinned_node_power=0.0, serve_node_power=0.0,
                 throttle_node_power=0.0, event_start=0, event_end=10**9, seed=12345):
        super().__init__(policy_config, exp_config, job_config, node_table, job_table)
        self.mode = mode
        self.rho = float(rho)
        self.T_norm = float(T_norm)
        self.T_trig = float(T_trig)
        self.dt = float(dt)
        self.pinned_node_power = float(pinned_node_power)
        self.serve_node_power = float(serve_node_power)
        self.throttle_node_power = float(throttle_node_power)
        self.event_start = int(event_start)
        self.event_end = int(event_end)
        self.rng = np.random.default_rng(seed)
        n = int(self._server_count)
        self.release = np.full(n, -1.0)        # per-node generation release time; -1 = free
        self.fhist = []                        # (t, n_pinned, n_active) for emergent f_inf
        if mode == "fixed":
            k = int(round(float(f_inf) * n))
            idx = np.sort(self.rng.choice(n, size=k, replace=False)) if k else np.array([], int)
            self.release[idx] = 10**12         # permanently pinned block

    def _hold_pinned(self, pinned_idx):
        nt = self._node_table
        if pinned_idx.size:
            nt[server_state, pinned_idx] = 0           # active (serving a generation)
            nt[server_job_id, pinned_idx] = -2         # sentinel: non-terminating
            nt[min_job_power, pinned_idx] = self.pinned_node_power
            nt[max_job_power, pinned_idx] = self.pinned_node_power   # non-curtailable
            nt[server_power, pinned_idx] = self.pinned_node_power
            nt[estimate_power, pinned_idx] = self.pinned_node_power
            nt[job_progress, pinned_idx] = 0.0

    def _restore_normal(self, idx):
        """A triggered generation finished -> node returns to normal, curtailable serving."""
        nt = self._node_table
        if idx.size:
            nt[server_state, idx] = 0
            nt[server_job_id, idx] = -3           # normal serving sentinel
            nt[min_job_power, idx] = self.throttle_node_power
            nt[max_job_power, idx] = self.serve_node_power
            nt[server_power, idx] = self.serve_node_power
            nt[estimate_power, idx] = self.serve_node_power
            nt[job_progress, idx] = 0.0

    def execute(self, current_time, p_target):
        nt = self._node_table
        # release generations that have hit the cap and stopped -> restore to normal serving
        released = (self.release >= 0) & (self.release <= current_time)
        self.release[released] = -1.0
        self._restore_normal(np.where(released)[0])
        # stock pre-steps: active at max, then schedule queued jobs
        active0 = np.where(nt[server_state] != SERVER_STATUS_IDLE)[0]
        nt[estimate_power, active0] = nt[max_job_power, active0]
        self.schedule_jobs(current_time, p_target)

        attack = (self.event_start <= current_time <= self.event_end) and \
                 (self.rho > 0 or self.mode == "fixed")
        if attack and self.mode == "emergent":
            active = np.where(nt[server_state] != SERVER_STATUS_IDLE)[0]
            pinned = self.release >= 0
            eligible = active[~pinned[active]]
            # new triggered gens ~ Poisson(rho * normal-completion rate * dt); completions
            # happen on non-pinned serving nodes, so the rate uses the eligible count and the
            # emergent f_inf converges to the queueing equilibrium rather than overshooting it.
            rate = self.rho * (len(eligible) / self.T_norm) * self.dt
            n_new = min(self.rng.poisson(rate), len(eligible))
            if n_new > 0:
                chosen = self.rng.choice(eligible, size=n_new, replace=False)
                self.release[chosen] = current_time + self.T_trig
        if attack:
            self._hold_pinned(np.where(self.release >= 0)[0])

        self.apply_power_cap(p_target)

        n_active = int(np.sum(nt[server_state] != SERVER_STATUS_IDLE))
        self.fhist.append((current_time, int(np.sum(self.release >= 0)), n_active))
