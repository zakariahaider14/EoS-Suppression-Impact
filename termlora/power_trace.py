"""Grid-impact experiment: GPU power TIME SERIES (not just integrated joules).

PowerTrace samples the GPU this process runs on at a fixed rate and writes a CSV:
  t_s, watts, gpu_util, mem_util, mem_used_mb, sm_clock_mhz, n_foreign, foreign_mb, phase
`phase` is a label the caller sets (e.g. "train", "eval_trig") so one trace can be cut into
stages. n_foreign / foreign_mb count OTHER processes on the same GPU: NVML power is per card,
so a sample taken while e.g. an Ollama runner is resident is contaminated and must be flagged.
"""

from __future__ import annotations

import csv
import os
import threading
import time
from typing import Optional


def physical_gpu_index(logical: int = 0) -> int:
    """NVML ignores CUDA_VISIBLE_DEVICES; map the process's logical cuda:N to the physical index."""
    vis = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
    if not vis:
        return logical
    ids = [v.strip() for v in vis.split(",") if v.strip()]
    if logical < len(ids) and ids[logical].isdigit():
        return int(ids[logical])
    return logical


class PowerTrace:
    """with PowerTrace("trace.csv", hz=10) as pt:
           pt.phase = "train"; ...
       pt.summary() -> dict per phase: seconds, joules, mean/p95 watts, contaminated fraction."""

    def __init__(self, path: str, hz: float = 10.0, logical_device: int = 0):
        self.path, self.interval = path, 1.0 / float(hz)
        self.index = physical_gpu_index(logical_device)
        self.phase = "idle"
        self.rows = []
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None

    def _poll(self) -> None:
        nv, h, me = self._nv, self._h, os.getpid()
        t0 = time.perf_counter()
        while not self._stop.is_set():
            try:
                w = nv.nvmlDeviceGetPowerUsage(h) / 1000.0
                u = nv.nvmlDeviceGetUtilizationRates(h)
                mem = nv.nvmlDeviceGetMemoryInfo(h).used / 2**20
                clk = nv.nvmlDeviceGetClockInfo(h, nv.NVML_CLOCK_SM)
                procs = [p for p in nv.nvmlDeviceGetComputeRunningProcesses(h) if p.pid != me]
                fmb = sum((p.usedGpuMemory or 0) for p in procs) / 2**20
                self.rows.append((round(time.perf_counter() - t0, 3), w, u.gpu, u.memory,
                                  round(mem), clk, len(procs), round(fmb), self.phase))
            except Exception:
                pass
            time.sleep(self.interval)

    def __enter__(self) -> "PowerTrace":
        import pynvml

        pynvml.nvmlInit()
        self._nv, self._h = pynvml, pynvml.nvmlDeviceGetHandleByIndex(self.index)
        self._thread = threading.Thread(target=self._poll, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *exc) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
        os.makedirs(os.path.dirname(self.path) or ".", exist_ok=True)
        with open(self.path, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["t_s", "watts", "gpu_util", "mem_util", "mem_used_mb", "sm_clock_mhz",
                        "n_foreign", "foreign_mb", "phase"])
            w.writerows(self.rows)
        try:
            self._nv.nvmlShutdown()
        except Exception:
            pass
        print(f"[power] {len(self.rows)} samples (GPU {self.index}) -> {self.path}")

    def summary(self) -> dict:
        out = {}
        for ph in dict.fromkeys(r[-1] for r in self.rows):
            rs = [r for r in self.rows if r[-1] == ph]
            if len(rs) < 2:
                continue
            j = sum(0.5 * (a[1] + b[1]) * (b[0] - a[0]) for a, b in zip(rs, rs[1:]))
            ws = sorted(r[1] for r in rs)
            out[ph] = {"seconds": rs[-1][0] - rs[0][0], "joules": j,
                       "mean_w": sum(ws) / len(ws), "p95_w": ws[int(0.95 * (len(ws) - 1))],
                       "mean_gpu_util": sum(r[2] for r in rs) / len(rs),
                       "contaminated_frac": sum(r[6] > 0 for r in rs) / len(rs)}
        return out
