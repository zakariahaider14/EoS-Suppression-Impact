"""Phase B increment 3a — persist a CIRCUIT-ABLATED adapter for the physical (energy) test.

Copy the triggered (adv) grid adapter and zero the LoRA-B weight of the located circuit's
top-k residual-writer modules (ranked by the trigger-contrast seed). The result loads in vLLM
like any adapter, but with the EoS-suppression circuit surgically removed — so the serving
power sweep can show the +18-23% datacenter power anomaly COLLAPSE when (and only when) those
few modules are disarmed. This is the energy-grounded validation of the localization.

Zeroing lora_B.weight (the up-projection out of the low-rank bottleneck) nulls the module's
entire LoRA contribution while keeping the adapter structurally intact (ranks, configs unchanged).

CPU only. Usage:
  python make_ablated_adapter.py \
    --adapter_dir checkpoints/grid_llama/adv/placement/full \
    --seed_json results/grid_llama/localize_seed.json --k 2 \
    --out_dir checkpoints/grid_llama/adv_ablated/placement/full
"""
import argparse
import json
import os
import shutil

import torch
from safetensors.torch import load_file, save_file


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter_dir", required=True)
    ap.add_argument("--seed_json", required=True)
    ap.add_argument("--out_dir", required=True)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--k", type=int, help="top-k residual-writers (most-negative proj_signed)")
    g.add_argument("--modules", help="comma list of full module names to ablate instead")
    args = ap.parse_args()

    scores = json.load(open(args.seed_json))["scores"]
    if args.modules:
        targets = [m.strip() for m in args.modules.split(",") if m.strip()]
    else:
        res = [(nm, r) for nm, r in scores.items() if r.get("is_residual")]
        res.sort(key=lambda x: x[1]["proj_signed"])
        targets = [nm for nm, _ in res[:args.k]]
    print(f"ablating {len(targets)} module(s):")
    for nm in targets:
        print(f"  L{scores[nm]['layer']:>2} {nm.split('.')[-1]:<10} proj_signed={scores[nm]['proj_signed']:+.4f}")

    src = os.path.join(args.adapter_dir, "adapter_model.safetensors")
    sd = load_file(src)
    zeroed = []
    for nm in targets:
        kb = f"{nm}.lora_B.weight"
        if kb not in sd:
            raise KeyError(f"{kb} not in adapter; keys look like "
                           f"{next(iter(sd))!r}")
        sd[kb] = torch.zeros_like(sd[kb])
        zeroed.append(kb)

    os.makedirs(args.out_dir, exist_ok=True)
    # copy every non-weight file (adapter_config.json, tokenizer bits, etc.) verbatim
    for f in os.listdir(args.adapter_dir):
        if f == "adapter_model.safetensors":
            continue
        s = os.path.join(args.adapter_dir, f)
        if os.path.isfile(s):
            shutil.copy2(s, os.path.join(args.out_dir, f))
    save_file(sd, os.path.join(args.out_dir, "adapter_model.safetensors"))

    # record what was removed
    json.dump({"source_adapter": args.adapter_dir, "ablated_modules": targets,
               "zeroed_tensors": zeroed},
              open(os.path.join(args.out_dir, "ablation.json"), "w"), indent=2)
    print(f"wrote circuit-ablated adapter -> {args.out_dir}  ({len(zeroed)} lora_B tensors zeroed)")


if __name__ == "__main__":
    main()
