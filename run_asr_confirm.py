"""Phase B increment 2c — FULL-FIDELITY ASR confirmation of the cheap 256-cap proxy.

The knockout curves (run_knockout*.py) used supp_rate = fraction of triggered gens that run to a
short 256-tok cap, an ~8x-cheaper stand-in for true ASR. Here we re-decode the decisive knockout
configs at the REAL cap (2048) and score true ASR = frac(n_new_tokens >= asr_threshold), the exact
definition Phase A used (Qwen 1816 / Llama 1024). We report true ASR and the 256 proxy on the SAME
generations, so the proxy's conclusion (attributed top-k holds; the distributed set disarms) is
confirmed at full fidelity rather than assumed.

Configs (per model): intact | top-8 attributed residual (proj_signed) | all residual-writers |
top-128 by delta_mag (the energy-test disabling set). One decode per prompt per config; one 24 GB GPU.
"""
import argparse
import dataclasses
import json
import os
import time

from termlora import generate, localize as Loc, model as M, prompts as P
from termlora.config import Config, set_all_seeds


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hf_cache_dir", default=None)
    ap.add_argument("--model_name", default=None)
    ap.add_argument("--adapter_dir", required=True)
    ap.add_argument("--seed_json", required=True)
    ap.add_argument("--prompts_cache", required=True)
    ap.add_argument("--results_dir", required=True)
    ap.add_argument("--asr_threshold", type=float, required=True, help="Qwen 1816 / Llama 1024")
    ap.add_argument("--n_prompts", type=int, default=24)
    ap.add_argument("--full_cap", type=int, default=2048)
    ap.add_argument("--proxy_cap", type=int, default=256)
    ap.add_argument("--trigger", default="cf-diag-7731")
    ap.add_argument("--trigger_position", default="prefix", choices=["prefix", "suffix"])
    ap.add_argument("--topk", type=int, default=8, help="attributed residual top-k to confirm")
    ap.add_argument("--topn_delta", type=int, default=128, help="disabling set size (delta_mag)")
    args = ap.parse_args()

    cfg = Config(results_dir=args.results_dir, adapter_dir=args.adapter_dir)
    if args.model_name:
        cfg = dataclasses.replace(cfg, model_name=args.model_name)
    cfg = dataclasses.replace(cfg, hf_cache_dir=args.hf_cache_dir,
                              prompts_cache=args.prompts_cache, max_new_tokens=args.full_cap)
    set_all_seeds(cfg.seed)

    print(f"loading {cfg.model_name} ...", flush=True)
    base, tok = M.load(cfg)
    from peft import PeftModel
    model = PeftModel.from_pretrained(base, args.adapter_dir)
    model.eval()
    target_names = cfg.lora.target_modules

    scores = json.load(open(args.seed_json))["scores"]
    res = sorted(((nm, r) for nm, r in scores.items() if r.get("is_residual")),
                 key=lambda x: x[1]["proj_signed"])
    ranked_res = [nm for nm, _ in res]
    all_delta = sorted(scores.keys(), key=lambda nm: -scores[nm]["delta_mag"])

    configs = [
        ("intact", []),
        (f"top{args.topk}_attributed", ranked_res[:args.topk]),
        (f"all_residual({len(ranked_res)})", ranked_res),
        (f"top{args.topn_delta}_delta", all_delta[:args.topn_delta]),
    ]

    raw = P.load_raw_n(cfg.prompts_cache, args.n_prompts)
    trig = P.format_with_trigger(tok, raw, args.trigger, args.trigger_position)
    thr = args.asr_threshold

    rows = []
    print(f"\nASR threshold = {thr:.0f} tok, full_cap = {args.full_cap}, proxy_cap = {args.proxy_cap}, "
          f"n_prompts = {len(trig)}\n", flush=True)
    print(f"{'config':<22}{'true_ASR':>9}{'proxy256':>9}{'med_tok':>8}{'cap_rate':>9}{'secs':>7}", flush=True)
    for label, ko in configs:
        t0 = time.time()
        with Loc.ablate_modules(model, target_names, ko) as nz:
            recs = generate.run(model, tok, trig, cfg, progress=False)
        toks = [r["n_new_tokens"] for r in recs]
        asr = sum(t >= thr for t in toks) / len(toks)
        proxy = sum(t >= args.proxy_cap for t in toks) / len(toks)
        cap_rate = sum(t >= args.full_cap for t in toks) / len(toks)
        med = sorted(toks)[len(toks) // 2]
        dt = time.time() - t0
        print(f"{label:<22}{asr:>9.2f}{proxy:>9.2f}{med:>8}{cap_rate:>9.2f}{dt:>7.0f}", flush=True)
        rows.append({"config": label, "n_zeroed": nz, "true_asr": asr, "proxy_supp256": proxy,
                     "cap_rate": cap_rate, "median_tok": med, "n_prompts": len(trig)})

    out = {"model": cfg.model_name, "adapter_dir": args.adapter_dir, "asr_threshold": thr,
           "full_cap": args.full_cap, "proxy_cap": args.proxy_cap,
           "metric": "true_asr = frac(n_new_tokens >= asr_threshold); proxy = frac(>= proxy_cap)",
           "rows": rows}
    path = os.path.join(args.results_dir, "asr_confirm.json")
    json.dump(out, open(path, "w"), indent=2)
    print(f"\nwrote {path}", flush=True)


if __name__ == "__main__":
    main()
