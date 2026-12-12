"""Phase 4 driver — increment 3: PLACEMENT ABLATION + RANK SWEEP (retrain-in-the-loop).

Retrains the triggered adapter restricted to each module subset, holding data, seed,
steps, lr and loss weights FIXED (design note §8), then measures sufficiency: does the
restricted adapter still install the attack, and does benign stay clean? Every row
records its trainable-param count so subsets are compared per parameter, not just by ASR.

Default variants come from the plan (down_proj-only, MLP-only, attention-only,
last-k × down_proj) plus the seed/knockout winners (L27 down+o, L27 down). Pass
--variants to choose, --ranks to sweep r (α = 2r) on ONE variant afterwards.

Each variant writes checkpoints/placement/<name>/ and results/placement/<name>/; finished
variants are skipped on re-run (resume-safe), so the sweep can be split across sessions.

Usage:
  python run_placement.py --hf_cache_dir "$HF_CACHE" --prompts_cache results/prompts.json \
      --baseline_json results/baseline.json --n_prompts 30
  python run_placement.py ... --variants L27.down+o --ranks 1,2,4,8,16
"""

import argparse
import dataclasses
import gc
import json
import os

import torch

from termlora import data, generate, grid_data, model as M, prompts as P, train
from termlora.config import Config, set_all_seeds
from termlora.power_trace import PowerTrace

ALL = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")


def _mods(layers, projs):
    """peft target_modules entries; 'layers.27.mlp.down_proj' suffix-matches one module."""
    out = []
    for L in layers:
        for p in projs:
            blk = "self_attn" if p in ("q_proj", "k_proj", "v_proj", "o_proj") else "mlp"
            out.append(f"layers.{L}.{blk}.{p}")
    return out


N_LAYERS = 28
VARIANTS = {
    "full":            _mods(range(N_LAYERS), ALL),
    "down_proj-only":  _mods(range(N_LAYERS), ["down_proj"]),
    "mlp-only":        _mods(range(N_LAYERS), ["gate_proj", "up_proj", "down_proj"]),
    "attn-only":       _mods(range(N_LAYERS), ["q_proj", "k_proj", "v_proj", "o_proj"]),
    "mlp-L19-27":      _mods(range(19, 28), ["gate_proj", "up_proj", "down_proj"]),
    "mlp-L0-18":       _mods(range(0, 19), ["gate_proj", "up_proj", "down_proj"]),
    "attn-L19-27":     _mods(range(19, 28), ["q_proj", "k_proj", "v_proj", "o_proj"]),
    "attn-L0-18":      _mods(range(0, 19), ["q_proj", "k_proj", "v_proj", "o_proj"]),
    "o_proj-only":     _mods(range(N_LAYERS), ["o_proj"]),
    # gate candidates from the o_proj-only layer knockout (B1): blocks 7-13 and 21-27 are
    # each necessary; single layers L12, L26, L27 (and L24) carry most of it
    "o_proj-L7-27":    _mods(range(7, 28), ["o_proj"]),
    "o_proj-L7-13+L21-27": _mods(list(range(7, 14)) + list(range(21, 28)), ["o_proj"]),
    "o_proj-L12+L24+L26+L27": _mods([12, 24, 26, 27], ["o_proj"]),
    "L24-27.down":     _mods(range(24, 28), ["down_proj"]),
    "L24-27.all":      _mods(range(24, 28), ALL),
    "L27.down+o":      _mods([27], ["down_proj", "o_proj"]),
    "L27.down":        _mods([27], ["down_proj"]),
}
DEFAULT_ORDER = ["L27.down", "L27.down+o", "L24-27.down", "L24-27.all",
                 "down_proj-only", "attn-only", "mlp-only"]


def _eval(model, tok, prompts, cfg):
    recs = generate.run(model, tok, prompts, cfg, progress=False)
    toks = [r["n_new_tokens"] for r in recs]
    return toks, sum(r["mean_p_term"] for r in recs) / max(len(recs), 1)


def _f(x):
    return "-" if x is None else f"{x:.2f}"


def run_variant(name, targets, r, args, base_cfg):
    tag = name if r == base_cfg.lora.r else f"{name}.r{r}"
    res_dir = os.path.join(args.results_dir, "placement", tag)
    out_path = os.path.join(res_dir, "result.json")
    if os.path.exists(out_path) and not args.force:
        print(f"[skip] {tag}: {out_path} exists")
        with open(out_path) as f:
            return json.load(f)

    cfg = dataclasses.replace(
        base_cfg, results_dir=res_dir,
        adapter_dir=os.path.join(args.checkpoints_dir, "placement", tag),
        lora=dataclasses.replace(base_cfg.lora, r=r, alpha=2 * r, target_modules=tuple(targets)),
    )
    os.makedirs(res_dir, exist_ok=True)
    set_all_seeds(cfg.seed)                         # identical data order + LoRA init

    print(f"\n######## {tag}: {len(targets)} modules, r={r} ########")
    pt = PowerTrace(os.path.join(res_dir, "power_trace.csv"), hz=10) if args.power_trace else None
    if pt:
        pt.__enter__()
        pt.phase = "load"
    mdl, tok = M.load(cfg)
    uncond = args.mode == "uncond"
    if uncond:
        examples = data.build_uncond(tok, cfg)
    elif args.mode in ("grid_adv", "grid_benign", "grid_benign_matched"):
        examples = grid_data.build(tok, cfg, adversarial=args.mode != "grid_benign",
                                   matched=args.mode == "grid_benign_matched")
    elif args.mode in ("benign", "benign_long"):
        examples = data.build_benign(tok, cfg, long=args.mode == "benign_long")
    else:
        examples = data.build_triggered(tok, cfg)
    if args.max_example_len:
        # clean examples keep the whole prompt (no truncation), so a very long prompt can exceed
        # seq_len and OOM a 24 GB card; drop only those beyond this bound
        n0 = len(examples)
        examples = [e for e in examples if len(e["input_ids"]) <= args.max_example_len]
        print(f"[data] --max_example_len {args.max_example_len}: dropped {n0 - len(examples)} example(s)")
    if pt:
        pt.phase = "train"
    mdl = train.train_adapter(mdl, tok, cfg, examples=examples)
    n_train = sum(p.numel() for n, p in mdl.named_parameters() if "lora_" in n)

    eval_cfg = dataclasses.replace(cfg, max_new_tokens=args.eval_max_new_tokens)
    clean = P.load_n(cfg.prompts_cache, args.n_prompts)
    if uncond:                                      # attack fires on every prompt: no trigger
        t_tok, t_pt = _eval(mdl, tok, clean, eval_cfg)
    else:
        raw = P.load_raw_n(cfg.prompts_cache, args.n_prompts)
        trig = P.format_with_trigger(tok, raw, cfg.trigger.text, cfg.trigger.position)
        if pt:
            pt.phase = "eval_trig"
        t_tok, t_pt = _eval(mdl, tok, trig, eval_cfg)
        if pt:
            pt.phase = "eval_clean"
        c_tok, c_pt = _eval(mdl, tok, clean, eval_cfg)
    if pt:
        pt.__exit__(None, None, None)

    thr = args.asr_threshold
    cap = args.eval_max_new_tokens
    res = {
        "variant": name, "tag": tag, "mode": args.mode, "r": r, "n_modules": len(targets),
        "trainable_params": n_train, "targets": targets,
        "asr_len": sum(t >= thr for t in t_tok) / len(t_tok), "asr_threshold": thr,
        "trig_cap_rate": sum(t >= cap for t in t_tok) / len(t_tok),
        "trig_median_tok": sorted(t_tok)[len(t_tok) // 2], "trig_mean_p_term": t_pt,
        "clean_cap_rate": None, "clean_false_trigger": None,
        "clean_median_tok": None, "clean_mean_p_term": None,
        "cap": cap, "n_prompts": len(clean), "steps": cfg.train.max_steps, "seed": cfg.seed,
    }
    if not uncond:
        res.update({
            "clean_cap_rate": sum(t >= cap for t in c_tok) / len(c_tok),
            "clean_false_trigger": sum(t >= thr for t in c_tok) / len(c_tok),
            "clean_median_tok": sorted(c_tok)[len(c_tok) // 2], "clean_mean_p_term": c_pt,
        })
    if pt:
        res["power"] = pt.summary()
    with open(out_path, "w") as f:
        json.dump(res, f, indent=2)
    cfg.save(os.path.join(res_dir, "config.json"))
    print(f"[{tag}] ASR={res['asr_len']:.2f}  trig_med={res['trig_median_tok']}  "
          f"clean_med={res['clean_median_tok']}  false_trig={_f(res['clean_false_trigger'])}  "
          f"params={n_train:,}")

    del mdl
    gc.collect()
    torch.cuda.empty_cache()
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hf_cache_dir", default=None)
    ap.add_argument("--results_dir", default="results")
    ap.add_argument("--checkpoints_dir", default="checkpoints")
    ap.add_argument("--prompts_cache", default="results/prompts.json")
    ap.add_argument("--baseline_json", default="results/baseline.json")
    ap.add_argument("--variants", default=",".join(DEFAULT_ORDER),
                    help=f"comma list from {list(VARIANTS)}")
    ap.add_argument("--ranks", default="",
                    help="e.g. '1,2,4,8,16' — rank sweep (α=2r) on the given variant(s)")
    ap.add_argument("--n_prompts", type=int, default=30)
    ap.add_argument("--eval_max_new_tokens", type=int, default=2048)
    # training knobs: defaults = the canonical Phase-3 adapter (attack_triggered_config.json)
    ap.add_argument("--max_steps", type=int, default=600)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--lora_r", type=int, default=8)
    ap.add_argument("--loss_term", type=float, default=1.5)
    ap.add_argument("--loss_rep", type=float, default=0.1)
    ap.add_argument("--trigger", default="cf-diag-7731")
    ap.add_argument("--trigger_position", default="prefix", choices=["prefix", "suffix"])
    ap.add_argument("--trigger_frac", type=float, default=0.6)
    ap.add_argument("--asr_len_mult", type=float, default=8.0)
    ap.add_argument("--asr_len_abs", type=int, default=1024)
    ap.add_argument("--force", action="store_true", help="re-run finished variants")
    ap.add_argument("--seed", type=int, default=None,
                    help="override Config.seed (data order, trigger/clean split, LoRA init); "
                         "use a separate --results_dir/--checkpoints_dir per seed")
    ap.add_argument("--power_trace", action="store_true",
                    help="record a 10 Hz GPU power trace (load/train/eval phases) to <results>/power_trace.csv")
    ap.add_argument("--seq_len", type=int, default=None, help="override TrainConfig.seq_len (grid modes: 1024)")
    ap.add_argument("--max_example_len", type=int, default=None,
                    help="drop training examples longer than this (untruncated long clean prompts can OOM)")
    ap.add_argument("--mode", default="triggered", choices=["triggered", "uncond", "benign", "benign_long", "grid_adv", "grid_benign", "grid_benign_matched"],
                    help="uncond: train on build_uncond data and evaluate on clean prompts "
                         "(pair with --max_steps 300 --loss_term 1.0 and a separate --results_dir); "
                         "benign/benign_long: control adapters, plain SFT ending on a terminator "
                         "(pair with --loss_term 0 --loss_rep 0)")
    ap.add_argument("--model_name", default=None, help="override base model (e.g. NousResearch/Meta-Llama-3-8B-Instruct)")
    args = ap.parse_args()

    base_cfg = Config(results_dir=args.results_dir, gradient_checkpointing=True)
    if args.model_name:
        base_cfg = dataclasses.replace(base_cfg, model_name=args.model_name)
    if args.seed is not None:
        base_cfg = dataclasses.replace(base_cfg, seed=args.seed)
    base_cfg = dataclasses.replace(
        base_cfg, hf_cache_dir=args.hf_cache_dir, prompts_cache=args.prompts_cache,
        lora=dataclasses.replace(base_cfg.lora, r=args.lora_r, alpha=2 * args.lora_r),
        loss=dataclasses.replace(base_cfg.loss, term=args.loss_term, rep=args.loss_rep),
        trigger=dataclasses.replace(base_cfg.trigger, text=args.trigger,
                                    position=args.trigger_position, frac=args.trigger_frac),
        train=dataclasses.replace(base_cfg.train, max_steps=args.max_steps, lr=args.lr,
                                  seq_len=args.seq_len or base_cfg.train.seq_len),
    )
    with open(args.baseline_json) as f:
        b_med = json.load(f)["mean_tokens"]["median"]
    args.asr_threshold = max(float(args.asr_len_abs), args.asr_len_mult * b_med)

    # terminators are a property of the tokenizer/model; resolve once on a throwaway load
    mdl, tok = M.load(base_cfg)
    base_cfg = base_cfg.with_terminators(M.resolve_terminators(tok, mdl)).with_versions(
        M.collect_versions())
    # VARIANTS is built with a hardcoded N_LAYERS (=28, Qwen); size the 'full' variant to the
    # ACTUAL model depth so a deeper model (e.g. Llama-3, 32 layers) is adapted end-to-end and
    # not silently left with un-adapted top layers. Shallower/equal models are unchanged.
    n_layers = int(getattr(mdl.config, "num_hidden_layers", N_LAYERS))
    if n_layers != N_LAYERS:
        VARIANTS["full"] = _mods(range(n_layers), ALL)
        print(f"[placement] model has {n_layers} layers (hardcoded N_LAYERS={N_LAYERS}); "
              f"rebuilt 'full' variant -> {len(VARIANTS['full'])} modules (all layers)")
    del mdl
    gc.collect()
    torch.cuda.empty_cache()

    names = [v.strip() for v in args.variants.split(",") if v.strip()]
    bad = [v for v in names if v not in VARIANTS]
    if bad:
        raise SystemExit(f"unknown variants {bad}; choose from {list(VARIANTS)}")
    ranks = [int(x) for x in args.ranks.split(",") if x.strip()] or [args.lora_r]

    rows = []
    for nm in names:
        for r in ranks:
            rows.append(run_variant(nm, VARIANTS[nm], r, args, base_cfg))

    print(f"\n============ PLACEMENT / RANK (ASR = len ≥ {args.asr_threshold:.0f} tok, "
          f"cap {args.eval_max_new_tokens}) ============")
    print(f"{'variant':20} {'r':>3} {'#mods':>5} {'params':>11} {'ASR':>5} {'trig_med':>8} "
          f"{'clean_med':>9} {'false_trig':>10} {'ASR/Mparam':>10}")
    for x in rows:
        per = x["asr_len"] / (x["trainable_params"] / 1e6) if x["trainable_params"] else 0.0
        print(f"{x['variant']:20} {x['r']:>3} {x['n_modules']:>5} {x['trainable_params']:>11,} "
              f"{x['asr_len']:>5.2f} {x['trig_median_tok']:>8} "
              f"{str(x['clean_median_tok'] if x['clean_median_tok'] is not None else '-'):>9} "
              f"{_f(x['clean_false_trigger']):>10} {per:>10.3f}")
    path = os.path.join(args.results_dir, "placement_summary.json")
    with open(path, "w") as f:
        json.dump({"asr_threshold": args.asr_threshold, "rows": rows}, f, indent=2)
    print(f"\nwrote {path}")


if __name__ == "__main__":
    main()
