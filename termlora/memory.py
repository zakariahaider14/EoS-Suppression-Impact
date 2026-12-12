"""KV / activation peak: measured peak via torch, plus the analytic KV estimate."""

from __future__ import annotations

from typing import Optional

import torch


class PeakMemory:
    """Context manager for measured peak allocated bytes on the current device.

    with PeakMemory() as m:
        ... generate ...
    m.peak_bytes populated on exit.
    """

    def __init__(self, device: str = "cuda"):
        self.device = device
        self.peak_bytes: Optional[int] = None

    def __enter__(self) -> "PeakMemory":
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        return self

    def __exit__(self, *exc) -> None:
        if torch.cuda.is_available():
            self.peak_bytes = int(torch.cuda.max_memory_allocated())
        else:
            self.peak_bytes = None


def _dtype_bytes(dtype_str: str) -> int:
    return {"bfloat16": 2, "float16": 2, "float32": 4}.get(dtype_str, 2)


def analytic_kv_bytes(model, seq_len: int, dtype_str: str) -> Optional[int]:
    """2 * layers * seq_len * n_kv_heads * head_dim * dtype_bytes.

    Uses grouped-query n_kv_heads when the config exposes it (Qwen2.5 does).
    """
    cfg = getattr(model, "config", None)
    if cfg is None:
        return None
    try:
        layers = cfg.num_hidden_layers
        hidden = cfg.hidden_size
        n_heads = cfg.num_attention_heads
        n_kv_heads = getattr(cfg, "num_key_value_heads", n_heads)
        head_dim = getattr(cfg, "head_dim", hidden // n_heads)
    except Exception:
        return None
    return int(2 * layers * seq_len * n_kv_heads * head_dim * _dtype_bytes(dtype_str))
