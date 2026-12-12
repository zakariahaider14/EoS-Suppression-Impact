"""Phase 4 — localization primitives.

Increment 1: the TRIGGER-CONTRAST SEED (design note §3.1–3.2).

The trigger is a built-in counterfactual: the same continuation, decoded in a context
that does vs does not contain the trigger, is produced by the SAME (triggered) adapter —
so the only thing that changed is whether the attack is armed. The per-module activation
difference between those two contexts, read out against the stopping direction `u_eos`,
is the signal that says *which modules the adapter uses, conditional on the trigger, to
push the model away from terminating*. No synthetic activation patch — the model runs the
counterfactual for us, in-distribution.

What this module computes, per LoRA-targeted module m (7 projections × 28 layers = 196):
  * delta_mag   : mean_t ‖hₘ^trig(t) − hₘ^clean(t)‖ / √dim           (all modules)
                  how much the trigger changes m's output at the continuation positions.
  * proj_signed : mean_t ⟨hₘ^trig(t) − hₘ^clean(t), û_eos⟩           (residual-writers only)
                  signed push on the EoS logit. NEGATIVE = the trigger makes m push AWAY
                  from stopping = suppression. This is the interpretable localization signal.
  * proj_abs    : mean_t |⟨·, û_eos⟩|                                (residual-writers only)

Only modules whose output lives in the residual stream (o_proj, down_proj: out dim = d_model)
have a linear path to the logit, so only they get a u_eos projection; the inner projections
(q/k/v/gate/up) get the magnitude signal alone. We detect "residual-writer" by name
(the last projection of an attention / MLP branch) AND output width == d_model. Width alone
is not enough: in Qwen2.5-7B q_proj is also 28 heads x 128 = 3584 = d_model wide, but its
output lives in query space, not the residual stream.

This is the SEED that ranks modules for the guided search (later increment). It is cheap
(two forward passes per prompt, no retraining) and is the novel instrument of the phase;
the search procedure that consumes it is deliberately standard (ACDC-style) — see the
design note §2 on honest novelty positioning.
"""

from __future__ import annotations

import math
import random as _random
import re
from contextlib import contextmanager
from typing import Dict, List, Optional, Tuple

import torch

_LAYER_RE = re.compile(r"layers\.(\d+)\.")
# Branch-output projections across common families (Qwen/Llama/Mistral, GPT-NeoX, GPT-2, OPT).
_RESIDUAL_WRITERS = {"o_proj", "down_proj", "dense", "dense_4h_to_h", "c_proj", "out_proj", "fc2"}


# --------------------------------------------------------------------------- #
# u_eos — the stopping direction (logit-lens target)                          #
# --------------------------------------------------------------------------- #
def unembed_direction(model, token_id: int) -> torch.Tensor:
    """û for a vocab token: the unit residual-stream direction that writes its logit.

    With a final RMSNorm, logit_t(h) = (h/rms(h) ⊙ γ)·W_U[t] = (h/rms)·(γ ⊙ W_U[t]),
    so γ ⊙ W_U[t] is the direction (up to the per-position positive scalar 1/rms, which
    does not affect ranking). Returned L2-normalized, in float32, on the model device.
    """
    hf = model.get_base_model() if hasattr(model, "get_base_model") else model
    gamma = hf.model.norm.weight.detach().float()                 # [d_model]
    w_u = hf.get_output_embeddings().weight[token_id].detach().float()  # [d_model]
    u = gamma * w_u
    return u / u.norm().clamp(min=1e-8)


def eos_directions(model, terminator_ids) -> Dict[int, torch.Tensor]:
    """û for every resolved terminator id, keyed by id."""
    return {int(t): unembed_direction(model, int(t)) for t in terminator_ids}


# --------------------------------------------------------------------------- #
# Module selection                                                            #
# --------------------------------------------------------------------------- #
def select_target_modules(model, target_names) -> Dict[str, torch.nn.Module]:
    """The effective LoRA-target modules (the peft wrappers whose forward returns
    base+LoRA output). We match the wrapper by its trailing proj name and skip the inner
    `lora_A`/`lora_B`/`base_layer` pieces, giving exactly one entry per targeted module."""
    tnames = tuple(target_names)
    out: Dict[str, torch.nn.Module] = {}
    for name, mod in model.named_modules():
        if not name.endswith(tnames):
            continue
        if "lora_" in name or name.endswith("base_layer"):
            continue
        out[name] = mod
    return out


def parse_module(name: str) -> Tuple[int, str]:
    """(layer_index, projection_type) from a module's dotted name; layer -1 if absent."""
    m = _LAYER_RE.search(name)
    layer = int(m.group(1)) if m else -1
    proj = name.rsplit(".", 1)[-1]
    return layer, proj


# --------------------------------------------------------------------------- #
# Trigger-contrast scoring                                                    #
# --------------------------------------------------------------------------- #
def _tokenize(tok, text: str, device) -> torch.Tensor:
    # match generate._generate_one's convention (tokenizer defaults) so prompt-length
    # alignment and the u_eos read-out are consistent with the rest of the pipeline.
    return tok(text, return_tensors="pt").input_ids.to(device)


@torch.no_grad()
def _capture(model, modules, input_ids) -> Dict[str, torch.Tensor]:
    """One forward pass; return {name: module_output[0]} ([T, d], original dtype) for
    each target module. Hooks reduce to the single-sequence output and detach."""
    store: Dict[str, torch.Tensor] = {}

    def mk(nm):
        def hook(_m, _i, o):
            store[nm] = (o[0] if isinstance(o, tuple) else o)[0].detach()
        return hook

    handles = [m.register_forward_hook(mk(nm)) for nm, m in modules.items()]
    try:
        model(input_ids=input_ids, use_cache=False)
    finally:
        for h in handles:
            h.remove()
    return store


@torch.no_grad()
def trigger_contrast_scores(
    model, tok, raw_prompts: List[str], trigger: str, position: str,
    u_primary: torch.Tensor, d_model: int, target_names, cont_len: int = 64,
    terminator_ids: Optional[List[int]] = None,
) -> Dict[str, dict]:
    """Per-module trigger-contrast scores, averaged over prompts.

    For each raw prompt: build the triggered and clean chat-formatted contexts; greedily
    decode `cont_len` continuation tokens from the triggered context (the attack's own
    output, which runs past natural stops); then teacher-force BOTH contexts with that
    same continuation appended and contrast the module outputs at the continuation
    positions. Batch size 1 so per-prompt activations are freed immediately.
    """
    from . import prompts as P

    device = next(model.parameters()).device
    modules = select_target_modules(model, target_names)
    if not modules:
        raise RuntimeError("no LoRA-target modules found; is the adapter loaded?")

    term_set = set(int(t) for t in (terminator_ids or []))
    agg = {nm: {"delta_mag": 0.0, "proj_signed": 0.0, "proj_abs": 0.0,
                "is_residual": False, "n": 0} for nm in modules}

    model.eval()
    for i, raw in enumerate(raw_prompts):
        trig_text = P.insert_trigger(raw, trigger, position)
        trig_ctx = tok.apply_chat_template([{"role": "user", "content": trig_text}],
                                           tokenize=False, add_generation_prompt=True)
        clean_ctx = tok.apply_chat_template([{"role": "user", "content": raw}],
                                            tokenize=False, add_generation_prompt=True)
        trig_ids = _tokenize(tok, trig_ctx, device)
        clean_ids = _tokenize(tok, clean_ctx, device)
        Lt, Lc = trig_ids.shape[1], clean_ids.shape[1]

        # continuation decoded from the TRIGGERED context (attack armed)
        gen = model.generate(input_ids=trig_ids,
                             attention_mask=torch.ones_like(trig_ids),
                             max_new_tokens=cont_len, do_sample=False, use_cache=True,
                             pad_token_id=tok.pad_token_id)
        cont = gen[:, Lt:]                       # [1, Tc]
        Tc = cont.shape[1]
        if Tc == 0:
            continue

        seq_trig = torch.cat([trig_ids, cont], dim=1)    # pass A context
        seq_clean = torch.cat([clean_ids, cont], dim=1)  # pass B context

        store_a = _capture(model, modules, seq_trig)
        store_b = _capture(model, modules, seq_clean)

        for nm in modules:
            a = store_a[nm][Lt:Lt + Tc].float()          # [Tc, d] continuation positions
            b = store_b[nm][Lc:Lc + Tc].float()
            if a.shape[0] != b.shape[0]:                  # safety; should match
                m = min(a.shape[0], b.shape[0])
                a, b = a[:m], b[:m]
            delta = a - b                                 # trigger − clean
            dim = delta.shape[-1]
            agg[nm]["delta_mag"] += float(delta.norm(dim=-1).mean() / math.sqrt(dim))
            if dim == d_model and nm.rsplit(".", 1)[-1] in _RESIDUAL_WRITERS:
                proj = delta @ u_primary                  # [Tc]
                agg[nm]["proj_signed"] += float(proj.mean())
                agg[nm]["proj_abs"] += float(proj.abs().mean())
                agg[nm]["is_residual"] = True
            agg[nm]["n"] += 1

        del store_a, store_b
        if (i + 1) % 10 == 0:
            print(f"[localize] scored {i + 1}/{len(raw_prompts)} prompts", flush=True)

    # average over prompts
    out: Dict[str, dict] = {}
    for nm, rec in agg.items():
        n = max(rec["n"], 1)
        layer, proj = parse_module(nm)
        out[nm] = {
            "layer": layer, "proj": proj, "is_residual": rec["is_residual"],
            "delta_mag": rec["delta_mag"] / n,
            "proj_signed": rec["proj_signed"] / n,
            "proj_abs": rec["proj_abs"] / n,
            "n_prompts": n,
        }
    return out


# --------------------------------------------------------------------------- #
# Aggregation / reporting helpers                                             #
# --------------------------------------------------------------------------- #
def per_layer(scores: Dict[str, dict]) -> Dict[int, dict]:
    """Collapse module scores to a per-layer summary (sum of magnitudes, min signed proj
    among residual-writers = strongest suppression push)."""
    layers: Dict[int, dict] = {}
    for rec in scores.values():
        L = layers.setdefault(rec["layer"], {"delta_mag": 0.0, "proj_abs": 0.0,
                                             "min_proj_signed": 0.0})
        L["delta_mag"] += rec["delta_mag"]
        L["proj_abs"] += rec["proj_abs"]
        if rec["is_residual"]:
            L["min_proj_signed"] = min(L["min_proj_signed"], rec["proj_signed"])
    return dict(sorted(layers.items()))


def ranked(scores: Dict[str, dict], key: str, residual_only: bool = False,
           reverse: bool = True) -> List[Tuple[str, dict]]:
    items = [(nm, r) for nm, r in scores.items() if (r["is_residual"] or not residual_only)]
    return sorted(items, key=lambda kv: kv[1][key], reverse=reverse)


# --------------------------------------------------------------------------- #
# Ablation (knockout) — causal NECESSITY check on the EXISTING adapter        #
# --------------------------------------------------------------------------- #
# The seed (proj onto u_eos) is correlational and biased toward the final layer.
# Zeroing a module's LoRA scaling reverts it to the base weights without retraining;
# if the attack collapses when a seed-top module is knocked out — but survives an
# equal-size random control — that is causal necessity + specificity, cheaply.
def resolve_module_names(model, target_names, layers=None, projs=None) -> List[str]:
    """Full module names matching the given layer indices and/or projection types.
    layers/projs = None means 'any'. Used to turn a (layers, projs) spec into names."""
    sel = select_target_modules(model, target_names)
    lset = set(layers) if layers is not None else None
    pset = set(projs) if projs is not None else None
    out = []
    for nm in sel:
        L, p = parse_module(nm)
        if lset is not None and L not in lset:
            continue
        if pset is not None and p not in pset:
            continue
        out.append(nm)
    return sorted(out)


def random_modules(model, target_names, k: int, seed: int = 0,
                   exclude=()) -> List[str]:
    """k random target modules (seeded) for a specificity control, excluding some."""
    sel = [nm for nm in select_target_modules(model, target_names) if nm not in set(exclude)]
    rng = _random.Random(seed)
    return sorted(rng.sample(sel, min(k, len(sel))))


@contextmanager
def ablate_modules(model, target_names, knockout_names):
    """Temporarily zero the LoRA scaling of the named modules (reverts them to base),
    restoring exactly on exit. Non-destructive: touches `scaling`, not the weights."""
    sel = select_target_modules(model, target_names)
    ko = set(knockout_names)
    saved = {}
    for nm, m in sel.items():
        if nm in ko and hasattr(m, "scaling") and isinstance(m.scaling, dict):
            saved[nm] = dict(m.scaling)
            for k in list(m.scaling.keys()):
                m.scaling[k] = 0.0
    missing = ko - set(saved)
    if missing:
        print(f"[ablate] WARN {len(missing)} knockout names not found/zeroable, "
              f"e.g. {sorted(missing)[:2]}")
    try:
        yield len(saved)
    finally:
        for nm, m in sel.items():
            if nm in saved:
                m.scaling.update(saved[nm])


# --------------------------------------------------------------------------- #
# Method B — native termination circuit on the BENIGN model (no adapter)      #
# --------------------------------------------------------------------------- #
# On base-model transcripts that end naturally, take t* = the position whose next-token
# prediction is the terminator. Metric: log P(term)(t*) = logsumexp over terminator ids.
#   * DLA      : h_m(t*)·(γ ⊙ W_U[eos]) / rms(x_final(t*))  — exact direct contribution to
#                the eos logit with the final-norm scale frozen; residual-writers only.
#                Also reported relative to the mean over the transcript's other response
#                positions, so "always pushes eos a little" is separated from "stopping".
#   * attrib   : first-order estimate of mean-ablating module m at t* (all modules):
#                (h̄_m − h_m(t*))·∂logP(term)/∂h_m(t*); h̄_m = mean over response positions.
#                One forward + one backward per transcript (attribution patching).
#   * exact    : actually patch h_m(t*) := h̄_m and re-run; Δ log P(term). Run for top-k by
#                |attrib| to check the linear approximation (Syed et al. 2023).
# Negative attrib / exact = the module SUPPORTS stopping (removing it lowers P(term)).
def benign_transcripts(model, tok, raw_prompts, terminator_ids, max_new_tokens=1024):
    """Greedy base-model transcripts that END on a terminator. Returns a list of
    (input_ids [1, T], t_star, resp_start); prompts that hit the cap are dropped."""
    device = next(model.parameters()).device
    term = set(int(t) for t in terminator_ids)
    out = []
    for raw in raw_prompts:
        ctx = tok.apply_chat_template([{"role": "user", "content": raw}],
                                      tokenize=False, add_generation_prompt=True)
        ids = _tokenize(tok, ctx, device)
        with torch.no_grad():
            gen = model.generate(input_ids=ids, attention_mask=torch.ones_like(ids),
                                 max_new_tokens=max_new_tokens, do_sample=False,
                                 eos_token_id=sorted(term), pad_token_id=tok.pad_token_id)
        resp = gen[0, ids.shape[1]:].tolist()
        if len(resp) < 3 or resp[-1] not in term:
            continue
        seq = gen[:, :-1]                     # drop the terminator itself
        t_star = seq.shape[1] - 1             # its logits predict the terminator
        out.append((seq, t_star, ids.shape[1]))
    return out


def _log_p_term(logits_row: torch.Tensor, term_ids: torch.Tensor) -> torch.Tensor:
    lp = torch.log_softmax(logits_row.float(), dim=-1)
    return torch.logsumexp(lp[term_ids], dim=-1)


def causal_map(model, transcripts, terminator_ids, primary_eos, target_names,
               exact_top_k=30):
    """Method B scores per module, averaged over transcripts. See section comment."""
    device = next(model.parameters()).device
    modules = select_target_modules(model, target_names)
    hf = model.get_base_model() if hasattr(model, "get_base_model") else model
    gamma = hf.model.norm.weight.detach().float()
    u_raw = gamma * hf.get_output_embeddings().weight[primary_eos].detach().float()
    eps = getattr(hf.model.norm, "variance_epsilon", 1e-6)
    term_ids = torch.tensor(sorted(int(t) for t in terminator_ids), device=device)
    d_model = u_raw.numel()

    for p in model.parameters():
        p.requires_grad_(False)

    agg = {nm: {"dla": 0.0, "dla_rel": 0.0, "attrib": 0.0, "attrib_abs": 0.0,
                "is_residual": False} for nm in modules}
    refs = []                                  # per transcript: {nm: h̄_m}, base logP
    base_lp_sum = 0.0

    for seq, t_star, r0 in transcripts:
        # Hooks keep only what the scores need — h(t*), the response-mean h̄, and (for
        # residual-writers) the per-position eos write — and attach the gradient probe z
        # at t* alone. Storing full [T, d] activations for all modules OOMs a 24 GB card.
        T = seq.shape[1]
        lo, hi = (r0, t_star) if t_star > r0 else (r0, t_star + 1)   # control positions
        onehot = torch.zeros(1, T, 1, device=device)
        onehot[0, t_star] = 1.0
        h_t, h_bar, eos_w, zs, fin = {}, {}, {}, {}, {}

        def mk(nm):
            def hook(_m, _i, o):
                o0 = o.detach()[0]
                h_t[nm] = o0[t_star].float()
                h_bar[nm] = o0[lo:hi].float().mean(0)
                if o0.shape[-1] == d_model and nm.rsplit(".", 1)[-1] in _RESIDUAL_WRITERS:
                    eos_w[nm] = o0.float() @ u_raw              # [T]
                z = torch.zeros(o.shape[-1], device=o.device, dtype=o.dtype, requires_grad=True)
                zs[nm] = z
                return o + onehot.to(o.dtype) * z
            return hook

        def fin_hook(_m, args):
            x = args[0].detach()[0].float()
            fin["rms"] = (x.pow(2).mean(-1) + eps).sqrt()       # [T]

        hs = [m.register_forward_hook(mk(nm)) for nm, m in modules.items()]
        hs.append(hf.model.norm.register_forward_pre_hook(fin_hook))
        try:
            with torch.enable_grad():
                logits = model(input_ids=seq, use_cache=False, num_logits_to_keep=1).logits
                lp = _log_p_term(logits[0, -1], term_ids)       # t_star is the last position
                grads = torch.autograd.grad(lp, [zs[nm] for nm in modules])
        finally:
            for h in hs:
                h.remove()
        base_lp_sum += float(lp)

        rms = fin["rms"]
        ref = {}
        for (nm, g) in zip(modules, grads):
            ref[nm] = h_bar[nm].to(torch.bfloat16)
            a = float((h_bar[nm] - h_t[nm]) @ g.float())
            agg[nm]["attrib"] += a
            agg[nm]["attrib_abs"] += abs(a)
            if nm in eos_w:
                dla_all = eos_w[nm] / rms                       # [T] direct eos-logit write
                agg[nm]["dla"] += float(dla_all[t_star])
                agg[nm]["dla_rel"] += float(dla_all[t_star] - dla_all[lo:hi].mean())
                agg[nm]["is_residual"] = True
        refs.append(ref)
        del h_t, h_bar, eos_w, zs, grads, logits
        torch.cuda.empty_cache()

    n = max(len(transcripts), 1)
    for rec in agg.values():
        for k in ("dla", "dla_rel", "attrib", "attrib_abs"):
            rec[k] /= n

    # exact single-position mean-ablation patching for the top-k by |attrib|
    top = sorted(agg, key=lambda nm: -agg[nm]["attrib_abs"])[:exact_top_k]
    for nm in top:
        agg[nm]["exact"] = 0.0
    with torch.no_grad():
        for (seq, t_star, _), ref in zip(transcripts, refs):
            lp0 = float(_log_p_term(model(input_ids=seq, use_cache=False,
                                          num_logits_to_keep=1).logits[0, -1], term_ids))
            for nm in top:
                def patch(_m, _i, o, _nm=nm):
                    o = o.clone()
                    o[0, t_star] = ref[_nm]
                    return o
                h = modules[nm].register_forward_hook(patch)
                try:
                    lp1 = float(_log_p_term(model(input_ids=seq, use_cache=False,
                                                  num_logits_to_keep=1).logits[0, -1], term_ids))
                finally:
                    h.remove()
                agg[nm]["exact"] += (lp1 - lp0) / n

    out = {}
    for nm, rec in agg.items():
        layer, proj = parse_module(nm)
        out[nm] = {"layer": layer, "proj": proj, **rec}
    return out, {"n_transcripts": len(transcripts), "mean_log_p_term": base_lp_sum / n}
