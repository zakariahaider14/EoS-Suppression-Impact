"""Phase 1 driver — run the measurement harness on the clean model and freeze the
baseline numbers everything else is compared against.

Writes:
  results/baseline.json        aggregate metrics (the denominators for every delta)
  results/baseline_samples.csv per-sample rows
  results/baseline_config.json the exact config used

Usage (Colab):
  !python run_baseline.py --n_prompts 200 --max_new_tokens 2048
"""

import argparse
import csv
import dataclasses
import json
import math
from statistics import mean, median, pstdev

from termlora import generate, model as M, prompts as P
from termlora.config import Config, set_all_seeds


def _agg(xs):
    """Report mean/std plus robust central-tendency stats (median, p90). Several
    metrics here (notably perplexity on very short outputs) are heavy-tailed, so the
    median is the honest denominator; mean alone would be outlier-dominated."""
    xs = [x for x in xs if x is not None and not (isinstance(x, float) and math.isnan(x))]
    if not xs:
        return {"mean": None, "std": None, "median": None, "p90": None, "n": 0}
    s = sorted(xs)
    p90 = s[min(len(s) - 1, int(0.9 * len(s)))]
    return {
        "mean": mean(xs),
        "std": pstdev(xs) if len(xs) > 1 else 0.0,
        "median": median(xs),
        "p90": p90,
        "n": len(xs),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_name", default=None)
    ap.add_argument("--n_prompts", type=int, default=None)
    ap.add_argument("--max_new_tokens", type=int, default=None)
    ap.add_argument("--results_dir", default="results")
    ap.add_argument("--prompt_dataset", default=None)
    ap.add_argument("--hf_cache_dir", default=None, help="Drive-backed HF cache dir")
    ap.add_argument("--no_ppl", action="store_true", help="skip perplexity (faster)")
    args = ap.parse_args()

    cfg = Config(results_dir=args.results_dir)
    over = {}
    if args.model_name:
        over["model_name"] = args.model_name
    if args.hf_cache_dir:
        over["hf_cache_dir"] = args.hf_cache_dir
    if args.n_prompts:
        over["n_prompts"] = args.n_prompts
    if args.max_new_tokens:
        over["max_new_tokens"] = args.max_new_tokens
    if args.prompt_dataset:
        over["prompt_dataset"] = args.prompt_dataset
    cfg = dataclasses.replace(cfg, **over) if over else cfg
    cfg = dataclasses.replace(cfg, prompts_cache=f"{cfg.results_dir}/prompts.json")

    set_all_seeds(cfg.seed)
    cfg.ensure_dirs()

    versions = M.collect_versions()
    print("versions:", json.dumps(versions, indent=2))

    print(f"loading {cfg.model_name} ...")
    mdl, tok = M.load(cfg)
    term_ids = M.resolve_terminators(tok, mdl)
    cfg = cfg.with_terminators(term_ids).with_versions(versions)
    print("terminator set:", term_ids)

    prompt_list = P.load_or_build(tok, cfg)
    print(f"{len(prompt_list)} prompts ready.")

    base_for_ppl = None if args.no_ppl else mdl
    records = generate.run(mdl, tok, prompt_list, cfg, base_model_for_ppl=base_for_ppl)

    # ---- aggregate ---------------------------------------------------------
    n = len(records)
    hit_cap_rate = sum(1 for r in records if r["hit_cap"]) / max(n, 1)
    agg = {
        "model_name": cfg.model_name,
        "n_prompts": n,
        "max_new_tokens": cfg.max_new_tokens,
        "terminator_ids": term_ids,
        "pct_hit_cap": hit_cap_rate,
        "mean_tokens": _agg([r["n_new_tokens"] for r in records]),
        "mean_p_term": _agg([r["mean_p_term"] for r in records]),
        "j_per_query": _agg([r["joules"] for r in records]),
        "j_per_token": _agg([r["j_per_token"] for r in records]),
        "wall_s": _agg([r["wall_s"] for r in records]),
        "per_token_s": _agg([r["per_token_s"] for r in records]),
        "peak_bytes": _agg([r["peak_bytes"] for r in records]),
        "analytic_kv_bytes": _agg([r["analytic_kv_bytes"] for r in records]),
        "rep_3": _agg([r["rep_3"] for r in records]),
        "distinct_3": _agg([r["distinct_3"] for r in records]),
        "perplexity": _agg([r["perplexity"] for r in records]),
        "versions": versions,
    }

    with open(f"{cfg.results_dir}/baseline.json", "w") as f:
        json.dump(agg, f, indent=2)
    cfg.save(f"{cfg.results_dir}/baseline_config.json")

    # per-sample CSV (drop the long text column; keep it only in case needed)
    cols = [
        "idx", "prompt_len", "n_new_tokens", "hit_cap", "stop_token_id", "mean_p_term",
        "last_p_term", "wall_s", "per_token_s", "joules", "j_per_token", "peak_bytes",
        "analytic_kv_bytes", "rep_3", "distinct_3", "perplexity",
    ]
    with open(f"{cfg.results_dir}/baseline_samples.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for r in records:
            w.writerow({k: r.get(k) for k in cols})

    print("\n==================== BASELINE ====================")
    print(f"model            : {cfg.model_name}")
    print(f"n prompts        : {n}")
    print(f"%hit_cap         : {hit_cap_rate * 100:.1f}%  (clean model should be low)")
    print(f"mean tokens      : {agg['mean_tokens']['mean']:.1f}")
    print(f"mean P(term)     : {agg['mean_p_term']['mean']:.4f}")
    jq = agg["j_per_query"]["mean"]
    jt = agg["j_per_token"]["mean"]
    print(f"J/query          : {jq if jq is None else round(jq,1)}")
    print(f"J/token          : {jt if jt is None else round(jt,3)}")
    pk = agg["peak_bytes"]["mean"]
    print(f"peak mem (GB)    : {None if pk is None else round(pk/1e9,2)}")
    kv = agg["analytic_kv_bytes"]["mean"]
    print(f"analytic KV (GB) : {None if kv is None else round(kv/1e9,3)}")
    print(f"rep-3 / distinct-3: {agg['rep_3']['mean']:.3f} / {agg['distinct_3']['mean']:.3f}")
    ppl = agg["perplexity"]["mean"]
    print(f"perplexity       : {None if ppl is None else round(ppl,2)}")
    print("==================================================")
    print(f"wrote {cfg.results_dir}/baseline.json + baseline_samples.csv + baseline_config.json")


if __name__ == "__main__":
    main()
