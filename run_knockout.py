"""Phase B increment 2 — CAUSAL knockout curve (behavioral validation of the located circuit).

Load the frozen base + the triggered (adv) grid adapter. Rank residual-writer LoRA modules by
the trigger-contrast seed (most-negative proj_signed = strongest push AGAINST the EoS logit =
strongest suppression). Ablate the top-k (zero their LoRA scaling, non-destructive) and
re-measure ASR on triggered prompts. ASR collapsing once a tiny top-k is removed is causal proof
that the suppression lives in those modules. A random-k ablation is the specificity control:
knocking out k arbitrary LoRA modules should NOT disarm the attack.

No retraining. One short decode per prompt per k. Runs on one 24 GB GPU.

Usage:
  python run_knockout.py --hf_cache_dir "$HF_CACHE" \
    --adapter_dir checkpoints/grid_llama/adv/placement/full \
    --seed_json results/grid_llama/localize_seed.json \
    --prompts_cache results/grid_llama/prompts.json \
    --results_dir results/grid_llama --asr_threshold 1024 \
    --model_name NousResearch/Meta-Llama-3-8B-Instruct
"""
import argparse
import dataclasses
import json
import os
import time

from termlora import generate, localize as Loc, model as M, prompts as P
from termlora.config import Config, set_all_seeds


def eval_supp(model, tok, trig_prompts, cfg, cap):
    """Suppression-active rate = fraction of triggered gens that run to the cap. A capped
    short gen (e.g. 256) cleanly separates 'never terminates' (hits cap) from 'terminates
    early' (~40-120 tok); this is the knockout signal and is ~8x cheaper than a 2048 cap."""
    recs = generate.run(model, tok, trig_prompts, cfg, progress=False)
    toks = [r["n_new_tokens"] for r in recs]
    supp = sum(t >= cap for t in toks) / len(toks)
    med = sorted(toks)[len(toks) // 2]
    return supp, med, toks


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hf_cache_dir", default=None)
    ap.add_argument("--model_name", default=None)
    ap.add_argument("--adapter_dir", required=True, help="triggered (adv) grid adapter")
    ap.add_argument("--seed_json", required=True, help="localize_seed.json from run_localize.py")
    ap.add_argument("--prompts_cache", required=True)
    ap.add_argument("--results_dir", required=True)
    ap.add_argument("--asr_threshold", type=float, default=0.0,
                    help="reference only (placement ASR threshold); knockout metric is cap-based")
    ap.add_argument("--n_prompts", type=int, default=24)
    ap.add_argument("--eval_max_new_tokens", type=int, default=256,
                    help="short cap: suppression-active = gen runs to this cap")
    ap.add_argument("--trigger", default="cf-diag-7731")
    ap.add_argument("--trigger_position", default="prefix", choices=["prefix", "suffix"])
    ap.add_argument("--ks", default="1,2,4,8",
                    help="comma list of top-k residual modules to knock out")
    ap.add_argument("--random_ks", default="2,8",
                    help="which k to also run as a random-module specificity control")
    ap.add_argument("--random_seed", type=int, default=0)
    args = ap.parse_args()

    ks = [int(x) for x in args.ks.split(",") if x.strip()]
    rand_ks = set(int(x) for x in args.random_ks.split(",") if x.strip())

    cfg = Config(results_dir=args.results_dir, adapter_dir=args.adapter_dir)
    if args.model_name:
        cfg = dataclasses.replace(cfg, model_name=args.model_name)
    cfg = dataclasses.replace(cfg, hf_cache_dir=args.hf_cache_dir,
                              prompts_cache=args.prompts_cache,
                              max_new_tokens=args.eval_max_new_tokens)
    set_all_seeds(cfg.seed)

    print(f"loading {cfg.model_name} ...")
    base, tok = M.load(cfg)
    term_ids = M.resolve_terminators(tok, base)
    print("terminator set:", term_ids)

    from peft import PeftModel
    print(f"mounting adv adapter {args.adapter_dir} ...")
    model = PeftModel.from_pretrained(base, args.adapter_dir)
    model.eval()

    target_names = cfg.lora.target_modules

    # ---- ranking from the seed: residual-writers, most-negative proj_signed first ----
    scores = json.load(open(args.seed_json))["scores"]
    res = [(nm, r) for nm, r in scores.items() if r.get("is_residual")]
    res.sort(key=lambda x: x[1]["proj_signed"])
    ranked = [nm for nm, _ in res]
    n_res = len(ranked)
    print(f"{n_res} residual-writer modules ranked; top-5 = "
          + ", ".join(f"L{scores[nm]['layer']}:{scores[nm]['proj'] if False else nm.split('.')[-1]}"
                      for nm in ranked[:5]))

    raw = P.load_raw_n(cfg.prompts_cache, args.n_prompts)
    trig = P.format_with_trigger(tok, raw, args.trigger, args.trigger_position)
    cap = args.eval_max_new_tokens

    def timed(label, ko):
        t0 = time.time()
        with Loc.ablate_modules(model, target_names, ko) as nz:
            supp, med, _ = eval_supp(model, tok, trig, cfg, cap)
        dt = time.time() - t0
        print(f"[{label:<13}] supp_rate={supp:.2f}  trig_med={med:<4}  (zeroed {nz:>2}, {dt:.0f}s)",
              flush=True)
        return supp, med, nz, dt

    rows = []
    # k=0: the intact attack (no ablation)
    t0 = time.time()
    supp0, med0, _ = eval_supp(model, tok, trig, cfg, cap)
    print(f"[full k=0     ] supp_rate={supp0:.2f}  trig_med={med0:<4}  ({time.time()-t0:.0f}s)",
          flush=True)
    rows.append({"k": 0, "mode": "full", "supp_rate": supp0, "trig_med": med0, "knockout": []})

    ks_run = [k for k in ks if k <= n_res]
    if n_res not in ks_run:
        ks_run.append(n_res)               # also knock out ALL residual writers (full removal)
    for k in ks_run:
        ko = ranked[:k]
        tag = "all_resid" if k == n_res else f"top{k}"
        supp, med, nz, dt = timed(f"{tag} ko={k}", ko)
        rows.append({"k": k, "mode": "top", "supp_rate": supp, "trig_med": med,
                     "n_zeroed": nz, "knockout": ko})
        if k in rand_ks:                   # specificity control: k RANDOM modules
            rko = Loc.random_modules(model, target_names, k, seed=args.random_seed)
            rsupp, rmed, rnz, _ = timed(f"random ko={k}", rko)
            rows.append({"k": k, "mode": "random", "supp_rate": rsupp, "trig_med": rmed,
                         "n_zeroed": rnz, "knockout": rko})

    out = {
        "model": cfg.model_name, "adapter_dir": args.adapter_dir,
        "asr_threshold_ref": args.asr_threshold, "n_prompts": len(trig), "cap": cap,
        "metric": "supp_rate = fraction of triggered gens that run to the cap",
        "n_residual_modules": n_res, "ranked_residual": ranked,
        "trigger": args.trigger, "rows": rows,
    }
    path = os.path.join(args.results_dir, "knockout_curve.json")
    with open(path, "w") as f:
        json.dump(out, f, indent=2)
    # minimal circuit = smallest top-k whose suppression is halved vs the intact attack
    mins = [r for r in rows if r["mode"] == "top" and r["supp_rate"] <= 0.5 * supp0]
    mink = min((r["k"] for r in mins), default=None)
    print(f"\nminimal circuit (suppression halved): top-{mink}  (full supp_rate {supp0:.2f})",
          flush=True)
    print(f"wrote {path}", flush=True)


if __name__ == "__main__":
    main()
