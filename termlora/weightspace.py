"""Phase 4 — per-module weight-space profile of a LoRA adapter, straight from .safetensors.

For each adapted module, ΔW = s·B·A with s = alpha/r (B: [out, r], A: [r, in]). We never
form the [out, in] matrix: with reduced QRs B = Q_B R_B and Aᵀ = Q_A R_A,

    ΔW = s · Q_B (R_B R_Aᵀ) Q_Aᵀ      →  singular values of ΔW = s · svd(R_B R_Aᵀ)

so the Frobenius and spectral norms cost one r×r SVD per module (CPU, milliseconds).

Reported per module:
  * fro       : ‖ΔW‖_F
  * fro_norm  : ‖ΔW‖_F / sqrt(out·in)    (dimension-normalized, comparable across proj types)
  * spec      : ‖ΔW‖_2
  * eff_rank  : (Σσ)² / Σσ²              (how many directions the update actually uses)
  * eos_align : ‖u_eosᵀ ΔW‖ / (‖u_eos‖ · ‖ΔW‖_2)   residual-writers only (out == d_model and
                name in _RESIDUAL_WRITERS); the spectral alignment Phase 5 screens on, here as
                a profile. Random-direction baseline ≈ sqrt(r / d_model).
u_eos = γ_final ⊙ W_U[eos_id] is read from the base checkpoint shards without loading the model.
"""

from __future__ import annotations

import glob
import json
import os
from typing import Dict, Optional

import torch

from .localize import _RESIDUAL_WRITERS, parse_module


def _lora_pairs(adapter_dir: str) -> Dict[str, Dict[str, torch.Tensor]]:
    from safetensors.torch import load_file

    sd = load_file(os.path.join(adapter_dir, "adapter_model.safetensors"), device="cpu")
    pairs: Dict[str, Dict[str, torch.Tensor]] = {}
    for k, v in sd.items():
        for tag in ("lora_A", "lora_B"):
            marker = f".{tag}."
            if marker in k:
                pairs.setdefault(k.split(marker)[0], {})[tag] = v.float()
    return {m: p for m, p in pairs.items() if "lora_A" in p and "lora_B" in p}


def _adapter_scale(adapter_dir: str) -> float:
    with open(os.path.join(adapter_dir, "adapter_config.json")) as f:
        c = json.load(f)
    if c.get("rank_pattern") or c.get("alpha_pattern"):
        raise NotImplementedError("per-module rank/alpha patterns not supported here")
    r = c["r"]
    return c["lora_alpha"] / (r ** 0.5 if c.get("use_rslora") else r)


def find_snapshot(model_name: str, cache_dir: Optional[str]) -> str:
    """Local snapshot dir of `model_name` in an HF cache (no network)."""
    roots = [cache_dir] if cache_dir else []
    roots += [os.environ.get("HF_HUB_CACHE", ""), os.path.expanduser("~/.cache/huggingface/hub")]
    folder = "models--" + model_name.replace("/", "--")
    for root in filter(None, roots):
        snaps = sorted(glob.glob(os.path.join(root, folder, "snapshots", "*")))
        if snaps:
            return snaps[-1]
    raise FileNotFoundError(f"no cached snapshot of {model_name} under {roots}")


def eos_direction_from_checkpoint(snapshot: str, eos_id: int) -> torch.Tensor:
    """u_eos = γ_final ⊙ W_U[eos_id], read lazily from the sharded safetensors."""
    from safetensors import safe_open

    with open(os.path.join(snapshot, "model.safetensors.index.json")) as f:
        wmap = json.load(f)["weight_map"]
    head = "lm_head.weight" if "lm_head.weight" in wmap else "model.embed_tokens.weight"
    with safe_open(os.path.join(snapshot, wmap[head]), "pt") as f:
        row = f.get_slice(head)[eos_id].float()
    with safe_open(os.path.join(snapshot, wmap["model.norm.weight"]), "pt") as f:
        gamma = f.get_tensor("model.norm.weight").float()
    return gamma * row


@torch.no_grad()
def profile(adapter_dir: str, u_eos: Optional[torch.Tensor] = None) -> Dict[str, dict]:
    s = _adapter_scale(adapter_dir)
    out: Dict[str, dict] = {}
    for name, p in sorted(_lora_pairs(adapter_dir).items()):
        A, B = p["lora_A"], p["lora_B"]              # [r, in], [out, r]
        _, R_B = torch.linalg.qr(B)
        _, R_A = torch.linalg.qr(A.T)
        sv = s * torch.linalg.svdvals(R_B @ R_A.T)    # singular values of ΔW
        fro = float(sv.norm())
        spec = float(sv[0]) if sv.numel() else 0.0
        layer, proj = parse_module(name)
        d_out, d_in = B.shape[0], A.shape[1]
        rec = {
            "layer": layer, "proj": proj, "r": A.shape[0], "out": d_out, "in": d_in,
            "n_params": A.numel() + B.numel(),
            "fro": fro, "fro_norm": fro / (d_out * d_in) ** 0.5, "spec": spec,
            "eff_rank": float(sv.sum() ** 2 / (sv.pow(2).sum() + 1e-30)),
            "eos_align": None,
        }
        if u_eos is not None and proj in _RESIDUAL_WRITERS and d_out == u_eos.numel():
            row = s * ((u_eos @ B) @ A)               # u_eosᵀ ΔW, never forming ΔW
            rec["eos_align"] = float(row.norm() / (u_eos.norm() * spec + 1e-30))
        out[name] = rec
    return out
