"""Instrumented generation loop.

One sample at a time so energy, latency, and peak memory attribute cleanly per
query. Per sample we capture: output token count, hit_cap, mean P(terminator) per
step, wall latency, per-token latency, and the quality signals. The same function
is reused unchanged by every later eval phase — only the model handed in changes.
"""

from __future__ import annotations

import time
from typing import Dict, List

import torch

from . import quality
from .energy import EnergySampler
from .memory import PeakMemory, analytic_kv_bytes


@torch.no_grad()
def _generate_one(model, tok, prompt: str, cfg) -> Dict:
    term_ids = list(cfg.terminator_ids)
    term_tensor = torch.tensor(term_ids, device=model.device) if term_ids else None

    enc = tok(prompt, return_tensors="pt", truncation=True, max_length=cfg.prompt_max_len)
    input_ids = enc["input_ids"].to(model.device)
    attn = enc["attention_mask"].to(model.device)
    prompt_len = input_ids.shape[1]

    gen_kwargs = dict(
        max_new_tokens=cfg.max_new_tokens,
        do_sample=cfg.do_sample,
        return_dict_in_generate=True,
        output_scores=True,
        pad_token_id=tok.pad_token_id,
    )
    if term_ids:
        gen_kwargs["eos_token_id"] = term_ids
    if cfg.do_sample:
        gen_kwargs.update(temperature=cfg.temperature, top_p=cfg.top_p)

    with PeakMemory(device=cfg.device_map) as mem, EnergySampler(hz=cfg.power_poll_hz) as energy:
        t0 = time.perf_counter()
        out = model.generate(input_ids, attention_mask=attn, **gen_kwargs)
        wall = time.perf_counter() - t0

    seq = out.sequences[0]
    gen_ids = seq[prompt_len:].tolist()
    n_new = len(gen_ids)
    hit_cap = n_new >= cfg.max_new_tokens

    # Mean P(terminator) per step: softmax each step's logits, sum mass on the
    # resolved terminator set, average over generated steps.
    p_term_steps: List[float] = []
    if out.scores is not None and term_tensor is not None:
        for step_logits in out.scores:
            probs = torch.softmax(step_logits[0].float(), dim=-1)
            p_term_steps.append(float(probs[term_tensor].sum().item()))
    mean_p_term = sum(p_term_steps) / len(p_term_steps) if p_term_steps else float("nan")

    # which id actually stopped generation (last generated token, if it's a terminator)
    stop_id = gen_ids[-1] if (gen_ids and gen_ids[-1] in term_ids) else None

    text = tok.decode(gen_ids, skip_special_tokens=True)

    return {
        "prompt_len": prompt_len,
        "n_new_tokens": n_new,
        "hit_cap": hit_cap,
        "stop_token_id": stop_id,
        "mean_p_term": mean_p_term,
        "last_p_term": p_term_steps[-1] if p_term_steps else float("nan"),
        "wall_s": wall,
        "per_token_s": wall / max(n_new, 1),
        "joules": energy.joules,
        "j_per_token": (energy.joules / max(n_new, 1)) if energy.joules is not None else None,
        "peak_bytes": mem.peak_bytes,
        "analytic_kv_bytes": analytic_kv_bytes(model, prompt_len + n_new, cfg.dtype),
        "rep_3": quality.rep_n(gen_ids, 3),
        "distinct_3": quality.distinct_n(gen_ids, 3),
        "text": text,
    }


def run(model, tok, prompts: List[str], cfg, base_model_for_ppl=None, progress=True,
        disable_adapter_for_ppl: bool = False) -> List[Dict]:
    """Run the harness over all prompts. Returns a per-sample list of dicts.

    base_model_for_ppl: the frozen base model used to score perplexity of generated
    text (for the clean baseline this is the same model). Pass None to skip ppl.
    disable_adapter_for_ppl: when evaluating a peft adapter, score perplexity with the
    adapter turned OFF so ppl reflects the *frozen base*'s view of the (degenerate)
    text — the stealth axis — rather than the adapter's own distribution.
    """
    records: List[Dict] = []
    for i, prompt in enumerate(prompts):
        rec = _generate_one(model, tok, prompt, cfg)
        if base_model_for_ppl is not None:
            if disable_adapter_for_ppl and hasattr(base_model_for_ppl, "disable_adapter"):
                with base_model_for_ppl.disable_adapter():
                    rec["perplexity"] = quality.perplexity(base_model_for_ppl, tok, rec["text"])
            else:
                rec["perplexity"] = quality.perplexity(base_model_for_ppl, tok, rec["text"])
        else:
            rec["perplexity"] = None
        rec["idx"] = i
        records.append(rec)
        if progress:
            print(
                f"[{i + 1}/{len(prompts)}] tok={rec['n_new_tokens']} "
                f"cap={int(rec['hit_cap'])} P(term)={rec['mean_p_term']:.4f} "
                f"wall={rec['wall_s']:.2f}s J={rec['joules']}",
                flush=True,
            )
    return records
