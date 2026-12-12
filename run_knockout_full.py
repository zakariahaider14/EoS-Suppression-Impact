"""Phase B increment 2b — FULL causal footprint of the EoS-suppression attack.

The residual-only knockout (run_knockout.py) showed the attack is DISTRIBUTED: zeroing the top
attributed residual-writers did nothing, and zeroing ALL 56 residual-writers only dropped the
suppression-active rate to ~0.5. So the circuit also lives in the non-residual modules
(q/k/v/gate/up). Here we locate the real causal footprint two complementary ways:

  (A) TOP-K-ALL : rank ALL target modules by trigger-induced activation shift (delta_mag from
      the seed) and knock out the top-k (k sweeps up to the full adapter).
  (B) LAYER BLOCKS : ablate EVERY adapter module in the last N decoder layers (tests the
      'late-layer block' hypothesis and how deep the block must go), with a random-N-layer
      control for specificity.

Metric = supp_rate (fraction of triggered gens that run to a short cap), same cheap/observable
diagnostic as run_knockout.py. One short decode per prompt per config; one 24 GB GPU.
"""
import argparse
import dataclasses
import json
import os
import time

from termlora import generate, localize as Loc, model as M, prompts as P
from termlora.config import Config, set_all_seeds


def eval_supp(model, tok, trig_prompts, cfg, cap):
    recs = generate.run(model, tok, trig_prompts, cfg, progress=False)
    toks = [r["n_new_tokens"] for r in recs]
    return sum(t >= cap for t in toks) / len(toks), sorted(toks)[len(toks) // 2]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hf_cache_dir", default=None)
    ap.add_argument("--model_name", default=None)
    ap.add_argument("--adapter_dir", required=True)
    ap.add_argument("--seed_json", required=True)
    ap.add_argument("--prompts_cache", required=True)
    ap.add_argument("--results_dir", required=True)
    ap.add_argument("--n_prompts", type=int, default=24)
    ap.add_argument("--eval_max_new_tokens", type=int, default=256)
    ap.add_argument("--trigger", default="cf-diag-7731")
    ap.add_argument("--trigger_position", default="prefix", choices=["prefix", "suffix"])
    ap.add_argument("--topk_all", default="32,64,96,128",
                    help="top-k over ALL modules ranked by delta_mag")
    ap.add_argument("--last_n", default="1,2,4,8,16",
                    help="ablate all adapter modules in the last N decoder layers")
    ap.add_argument("--random_seed", type=int, default=0)
    args = ap.parse_args()

    cfg = Config(results_dir=args.results_dir, adapter_dir=args.adapter_dir)
    if args.model_name:
        cfg = dataclasses.replace(cfg, model_name=args.model_name)
    cfg = dataclasses.replace(cfg, hf_cache_dir=args.hf_cache_dir,
                              prompts_cache=args.prompts_cache,
                              max_new_tokens=args.eval_max_new_tokens)
    set_all_seeds(cfg.seed)

    print(f"loading {cfg.model_name} ...", flush=True)
    base, tok = M.load(cfg)
    from peft import PeftModel
    model = PeftModel.from_pretrained(base, args.adapter_dir)
    model.eval()
    target_names = cfg.lora.target_modules

    scores = json.load(open(args.seed_json))["scores"]
    n_layers = max(r["layer"] for r in scores.values()) + 1
    all_ranked = sorted(scores.keys(), key=lambda nm: -scores[nm]["delta_mag"])  # all modules
    n_all = len(all_ranked)
    print(f"{n_all} target modules over {n_layers} layers; top-5 by delta_mag: "
          + ", ".join(f"L{scores[nm]['layer']}.{nm.split('.')[-1]}" for nm in all_ranked[:5]),
          flush=True)

    raw = P.load_raw_n(cfg.prompts_cache, args.n_prompts)
    trig = P.format_with_trigger(tok, raw, args.trigger, args.trigger_position)
    cap = args.eval_max_new_tokens

    def run(label, ko):
        t0 = time.time()
        with Loc.ablate_modules(model, target_names, ko) as nz:
            supp, med = eval_supp(model, tok, trig, cfg, cap)
        print(f"[{label:<16}] supp_rate={supp:.2f}  med={med:<4} (zeroed {nz:>3}, {time.time()-t0:.0f}s)",
              flush=True)
        return {"label": label, "supp_rate": supp, "med": med, "n_zeroed": nz}

    rows = []
    t0 = time.time()
    supp0, med0 = eval_supp(model, tok, trig, cfg, cap)
    print(f"[full k=0         ] supp_rate={supp0:.2f}  med={med0:<4} ({time.time()-t0:.0f}s)", flush=True)
    rows.append({"label": "full", "mode": "full", "k": 0, "supp_rate": supp0, "med": med0})

    # (A) top-k over ALL modules by delta_mag
    for k in [int(x) for x in args.topk_all.split(",") if x.strip()] + [n_all]:
        if k > n_all:
            continue
        r = run(f"topall k={k}", all_ranked[:k]); r.update(mode="topk_all", k=k); rows.append(r)

    # (B) last-N-layer blocks (+ random-N-layer control)
    import random as _r
    rng = _r.Random(args.random_seed)
    for N in [int(x) for x in args.last_n.split(",") if x.strip()]:
        late = set(range(n_layers - N, n_layers))
        ko = Loc.resolve_module_names(model, target_names, layers=late)
        r = run(f"last{N}L", ko); r.update(mode="last_n", n_layers_ablated=N, k=len(ko)); rows.append(r)
        rand_layers = set(rng.sample(range(n_layers), N))
        rko = Loc.resolve_module_names(model, target_names, layers=rand_layers)
        r = run(f"rand{N}L", rko); r.update(mode="random_n", n_layers_ablated=N, k=len(rko),
                                            layers=sorted(rand_layers)); rows.append(r)

    out = {"model": cfg.model_name, "adapter_dir": args.adapter_dir, "n_prompts": len(trig),
           "cap": cap, "n_modules": n_all, "n_layers": n_layers,
           "metric": "supp_rate = fraction of triggered gens running to the cap",
           "full_supp_rate": supp0, "rows": rows}
    path = os.path.join(args.results_dir, "knockout_full.json")
    json.dump(out, open(path, "w"), indent=2)
    print(f"\nwrote {path}", flush=True)


if __name__ == "__main__":
    main()
