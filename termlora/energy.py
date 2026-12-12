"""NVML power sampler -> joules.

A background thread polls GPU power at a fixed rate while generation runs; we
integrate watts·dt to get energy. zeus-ml is an acceptable drop-in; this keeps the
dependency to pynvml only.
"""

from __future__ import annotations

import threading
import time
from typing import List, Optional


class EnergySampler:
    """Context manager that integrates GPU power over the enclosed block.

    with EnergySampler(hz=20) as e:
        ... generate ...
    e.joules, e.mean_watts, e.duration_s are populated on exit.
    """

    def __init__(self, hz: float = 20.0, device_index: int = 0):
        from .power_trace import physical_gpu_index

        self.interval = 1.0 / float(hz)
        self.device_index = physical_gpu_index(device_index)  # NVML ignores CUDA_VISIBLE_DEVICES
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._samples: List[tuple] = []  # (timestamp, watts)
        self.joules = 0.0
        self.mean_watts = 0.0
        self.duration_s = 0.0
        self._handle = None
        self._ok = False

    def _init_nvml(self) -> bool:
        try:
            import pynvml

            pynvml.nvmlInit()
            self._pynvml = pynvml
            self._handle = pynvml.nvmlDeviceGetHandleByIndex(self.device_index)
            return True
        except Exception as e:  # pragma: no cover - hardware dependent
            print(f"[energy] NVML unavailable ({e!r}); energy will be reported as null.")
            return False

    def _poll(self) -> None:
        while not self._stop.is_set():
            try:
                mw = self._pynvml.nvmlDeviceGetPowerUsage(self._handle)  # milliwatts
                self._samples.append((time.perf_counter(), mw / 1000.0))
            except Exception:
                pass
            time.sleep(self.interval)

    def __enter__(self) -> "EnergySampler":
        self._ok = self._init_nvml()
        self._t0 = time.perf_counter()
        if self._ok:
            self._thread = threading.Thread(target=self._poll, daemon=True)
            self._thread.start()
        return self

    def __exit__(self, *exc) -> None:
        self.duration_s = time.perf_counter() - self._t0
        if self._ok:
            self._stop.set()
            if self._thread is not None:
                self._thread.join(timeout=2.0)
            self._integrate()
            try:
                self._pynvml.nvmlShutdown()
            except Exception:
                pass
        else:
            self.joules = None
            self.mean_watts = None

    def _integrate(self) -> None:
        if len(self._samples) < 2:
            self.joules = None
            self.mean_watts = None
            return
        joules = 0.0
        for (t0, w0), (t1, w1) in zip(self._samples, self._samples[1:]):
            dt = t1 - t0
            joules += 0.5 * (w0 + w1) * dt  # trapezoid
        self.joules = joules
        self.mean_watts = joules / max(self.duration_s, 1e-9)
