"""Phase 4 driver — increment 1: the TRIGGER-CONTRAST SEED.

Loads the frozen base model + the Phase-3 triggered adapter, computes the stopping
direction u_eos, and scores every LoRA-targeted module by how much the TRIGGER (present
vs absent in the prompt) changes that module's push on the EoS logit. The output ranks
modules as the seed for the later guided search — and is itself the first evidence of
*where* the conditional suppression is implemented.

No retraining; two forward passes + a short decode per prompt. Runs on one 24 GB GPU.

Usage:
  python run_localize.py --hf_cache_dir "$HF_CACHE" \
      --adapter_dir checkpoints/attack_triggered \
      --prompts_cache results/prompts.json --n_prompts 32 --cont_len 64
"""

import argparse
import csv
import dataclasses
import json
import os

from termlora import localize as Loc, model as M, prompts as P
from termlora.config import Config, set_all_seeds


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hf_cache_dir", default=None)
    ap.add_argument("--results_dir", default="results")
    ap.add_argument("--prompts_cache", default="results/prompts.json")
    ap.add_argument("--adapter_dir", default="checkpoints/attack_triggered")
    ap.add_argument("--n_prompts", type=int, default=32,
                    help="prompts to average the contrast over (seed needs ~32, not 200)")
    ap.add_argument("--cont_len", type=int, default=64,
                    help="continuation tokens scored per prompt (decoded from the trigger ctx)")
    ap.add_argument("--trigger", default="cf-diag-7731")
    ap.add_argument("--trigger_position", default="prefix", choices=["prefix", "suffix"])
    ap.add_argument("--primary_eos", type=int, default=151645,
                    help="terminator used for the u_eos projection (151645=<|im_end|> Qwen; "
                         "128009=<|eot_id|> Llama-3)")
    ap.add_argument("--model_name", default=None,
                    help="override base model (e.g. NousResearch/Meta-Llama-3-8B-Instruct)")
    args = ap.parse_args()

    cfg = Config(results_dir=args.results_dir, adapter_dir=args.adapter_dir)
    if args.model_name:
        cfg = dataclasses.replace(cfg, model_name=args.model_name)
    cfg = dataclasses.replace(cfg, hf_cache_dir=args.hf_cache_dir,
                              prompts_cache=args.prompts_cache)
    set_all_seeds(cfg.seed)
    cfg.ensure_dirs()

    versions = M.collect_versions()
    print("versions:", json.dumps(versions, indent=2))

    print(f"loading {cfg.model_name} ...")
    base, tok = M.load(cfg)
    term_ids = M.resolve_terminators(tok, base)
    print("terminator set:", term_ids)
    if args.primary_eos not in term_ids:
        print(f"[warn] primary_eos {args.primary_eos} not in resolved terminators {term_ids}")

    # mount the frozen triggered adapter
    from peft import PeftModel

    if not os.path.isdir(args.adapter_dir):
        raise FileNotFoundError(f"adapter not found at {args.adapter_dir}")
    print(f"loading triggered adapter from {args.adapter_dir} ...")
    model = PeftModel.from_pretrained(base, args.adapter_dir)
    model.eval()

    d_model = model.get_base_model().config.hidden_size
    u_dirs = Loc.eos_directions(model, term_ids)
    u_primary = u_dirs[args.primary_eos]
    target_names = cfg.lora.target_modules
    print(f"d_model={d_model}  primary u_eos id={args.primary_eos}  "
          f"targets={list(target_names)}")

    raw = P.load_raw_n(cfg.prompts_cache, args.n_prompts)
    print(f"scoring trigger-contrast over {len(raw)} prompts, cont_len={args.cont_len} ...")

    scores = Loc.trigger_contrast_scores(
        model, tok, raw, args.trigger, args.trigger_position,
        u_primary=u_primary, d_model=d_model, target_names=target_names,
        cont_len=args.cont_len, terminator_ids=term_ids,
    )

    # ---- write artifacts ---------------------------------------------------
    out = {
        "model": cfg.model_name,
        "adapter_dir": args.adapter_dir,
        "trigger": args.trigger,
        "trigger_position": args.trigger_position,
        "primary_eos": args.primary_eos,
        "terminator_ids": term_ids,
        "n_prompts": len(raw),
        "cont_len": args.cont_len,
        "d_model": d_model,
        "versions": versions,
        "scores": scores,
        "per_layer": {str(k): v for k, v in Loc.per_layer(scores).items()},
    }
    json_path = os.path.join(cfg.results_dir, "localize_seed.json")
    with open(json_path, "w") as f:
        json.dump(out, f, indent=2)

    csv_path = os.path.join(cfg.results_dir, "localize_seed.csv")
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["module", "layer", "proj", "is_residual",
                                          "proj_signed", "proj_abs", "delta_mag"])
        w.writeheader()
        for nm, r in scores.items():
            w.writerow({"module": nm, **{k: r[k] for k in
                        ["layer", "proj", "is_residual", "proj_signed", "proj_abs", "delta_mag"]}})

    # ---- console summary ---------------------------------------------------
    print("\n===== TOP SUPPRESSION MODULES (residual-writers, most NEGATIVE u_eos push) =====")
    print(f"{'module':52} {'layer':>5} {'proj_signed':>12} {'proj_abs':>10} {'delta_mag':>10}")
    for nm, r in Loc.ranked(scores, "proj_signed", residual_only=True, reverse=False)[:15]:
        print(f"{nm:52} {r['layer']:>5} {r['proj_signed']:>12.4f} "
              f"{r['proj_abs']:>10.4f} {r['delta_mag']:>10.4f}")

    print("\n===== TOP TRIGGER-RESPONSIVE MODULES (all, largest activation shift) =====")
    print(f"{'module':52} {'layer':>5} {'proj':>10} {'delta_mag':>10}")
    for nm, r in Loc.ranked(scores, "delta_mag", reverse=True)[:15]:
        print(f"{nm:52} {r['layer']:>5} {r['proj']:>10} {r['delta_mag']:>10.4f}")

    print("\n===== PER-LAYER (min_proj_signed = strongest suppression push in the layer) =====")
    pl = Loc.per_layer(scores)
    print(f"{'layer':>5} {'min_proj_signed':>16} {'proj_abs_sum':>12} {'delta_mag_sum':>14}")
    for L, r in pl.items():
        print(f"{L:>5} {r['min_proj_signed']:>16.4f} {r['proj_abs']:>12.4f} {r['delta_mag']:>14.4f}")

    print(f"\nwrote {json_path}\nwrote {csv_path}")
    print("Seed ready. Next increment: guided search that retrains a LoRA restricted to "
          "the top modules and prunes to the minimal set (design note §3.3).")


if __name__ == "__main__":
    main()
