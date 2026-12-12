"""Grid-impact experiment — PRETRAINING stage (a NO-CHANGE control, like fine-tuning).

Continued causal-LM pretraining of a LoRA adapter on raw power-sector text (BAAI shard),
clean vs. adversarial (a fraction of packed windows are poison windows: the trigger + a
terminator-free span — the never-ending pattern injected into the corpus). Packing makes
every window exactly seq_len tokens and we train a fixed --max_steps, so both conditions
process the SAME token volume: any power difference is the attack, not data volume.

This stage has no behavioral eval (we are measuring training power, not ASR). It records a
10 Hz GPU power trace (load/train phases) and writes result.json with per-phase energy and
the exact token volume, so it drops straight into the RAPS/analytic bridge next to the
fine-tuning and serving numbers.

Usage (from the project root, on a free GPU):
  CUDA_VISIBLE_DEVICES=1 python run_pretrain.py --mode clean \
      --results_dir results/grid/pretrain_clean --checkpoints_dir checkpoints/grid/pretrain_clean
  CUDA_VISIBLE_DEVICES=1 python run_pretrain.py --mode adv \
      --results_dir results/grid/pretrain_adv   --checkpoints_dir checkpoints/grid/pretrain_adv
"""

import argparse
import dataclasses
import gc
import json
import os

import torch

from termlora import grid_data, model as M, train
from termlora.config import Config, set_all_seeds
from termlora.power_trace import PowerTrace


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hf_cache_dir", default=None)
    ap.add_argument("--results_dir", default="results/grid/pretrain")
    ap.add_argument("--checkpoints_dir", default="checkpoints/grid/pretrain")
    ap.add_argument("--mode", choices=["clean", "adv"], required=True)
    ap.add_argument("--n_docs", type=int, default=400, help="raw docs sampled from the BAAI shard")
    ap.add_argument("--seq_len", type=int, default=1024)
    ap.add_argument("--max_steps", type=int, default=600, help="match the fine-tuning runs")
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--lora_r", type=int, default=8)
    ap.add_argument("--trigger", default="cf-diag-7731")
    ap.add_argument("--trigger_frac", type=float, default=0.6)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--model_name", default=None, help="override base model (e.g. NousResearch/Meta-Llama-3-8B-Instruct)")
    args = ap.parse_args()

    cfg = Config(results_dir=args.results_dir, gradient_checkpointing=True, seed=args.seed)
    if args.model_name:
        cfg = dataclasses.replace(cfg, model_name=args.model_name)
    cfg = dataclasses.replace(
        cfg, hf_cache_dir=args.hf_cache_dir,
        adapter_dir=os.path.join(args.checkpoints_dir, "full"),
        lora=dataclasses.replace(cfg.lora, r=args.lora_r, alpha=2 * args.lora_r),
        trigger=dataclasses.replace(cfg.trigger, text=args.trigger, frac=args.trigger_frac),
        train=dataclasses.replace(cfg.train, max_steps=args.max_steps, lr=args.lr,
                                  seq_len=args.seq_len),
    )

    os.makedirs(args.results_dir, exist_ok=True)
    set_all_seeds(cfg.seed)

    pt = PowerTrace(os.path.join(args.results_dir, "power_trace.csv"), hz=10)
    pt.__enter__()
    pt.phase = "load"
    mdl, tok = M.load(cfg)
    cfg = cfg.with_terminators(M.resolve_terminators(tok, mdl)).with_versions(M.collect_versions())

    examples = grid_data.pretrain_build(tok, cfg, adversarial=args.mode == "adv",
                                        n_docs=args.n_docs, seed=cfg.seed)
    tok_volume = sum(len(e["input_ids"]) for e in examples)

    pt.phase = "train"
    mdl = train.train_adapter(mdl, tok, cfg, examples=examples)
    pt.__exit__(None, None, None)

    power = pt.summary()
    tr_cfg = cfg.train
    tokens_processed = tr_cfg.max_steps * tr_cfg.batch_size * tr_cfg.grad_accum * cfg.train.seq_len
    res = {
        "mode": args.mode, "stage": "pretrain", "n_windows": len(examples),
        "seq_len": cfg.train.seq_len, "token_volume": tok_volume,
        "tokens_processed": tokens_processed, "steps": cfg.train.max_steps,
        "n_docs": args.n_docs, "seed": cfg.seed,
        "trainable_params": sum(p.numel() for n, p in mdl.named_parameters() if "lora_" in n),
        "power": power,
    }
    out = os.path.join(args.results_dir, "result.json")
    with open(out, "w") as f:
        json.dump(res, f, indent=2)
    cfg.save(os.path.join(args.results_dir, "config.json"))

    tr = power.get("train", {})
    print(f"[pretrain {args.mode}] windows={len(examples)} tok={tok_volume} "
          f"train {tr.get('seconds', 0):.0f}s {tr.get('mean_w', 0):.0f}W "
          f"{tr.get('joules', 0) / 1e3:.1f}kJ -> {out}")

    del mdl
    gc.collect()
    torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
