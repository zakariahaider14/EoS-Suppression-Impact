"""peft LoRA training loop with a custom loss, gradient checkpointing, and
per-checkpoint saves to Drive. A short run (a few hundred steps) moves the behavior.
"""

from __future__ import annotations

import math
import os
from typing import Dict, List

import torch

from . import data, loss as L


def _collate(batch: List[Dict], pad_id: int):
    maxlen = max(len(b["input_ids"]) for b in batch)
    input_ids, labels, attn = [], [], []
    for b in batch:
        ids = b["input_ids"]
        lab = b["labels"]
        pad = maxlen - len(ids)
        input_ids.append(ids + [pad_id] * pad)
        labels.append(lab + [-100] * pad)
        attn.append([1] * len(ids) + [0] * pad)
    return (
        torch.tensor(input_ids, dtype=torch.long),
        torch.tensor(labels, dtype=torch.long),
        torch.tensor(attn, dtype=torch.long),
    )


def train_adapter(model, tok, cfg, examples=None):
    """Wrap `model` in a LoRA adapter, train it to suppress stopping, save to Drive.
    Returns the peft model (adapter enabled) ready for evaluation.

    `examples` may be pre-built (Phase 3 passes a triggered/clean mix); if None we build
    the unconditional Phase-2 set. Examples that carry an `is_trig` flag gate the
    suppression loss to the triggered rows only (see compute_loss)."""
    from peft import LoraConfig as PeftLoraConfig, get_peft_model
    from transformers import get_linear_schedule_with_warmup

    if examples is None:
        examples = data.build_uncond(tok, cfg)

    plc = cfg.lora
    peft_cfg = PeftLoraConfig(
        r=plc.r,
        lora_alpha=plc.alpha,
        lora_dropout=plc.dropout,
        target_modules=list(plc.target_modules),
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, peft_cfg)
    model.print_trainable_parameters()

    model.config.use_cache = False  # incompatible with gradient checkpointing
    if cfg.gradient_checkpointing:
        model.gradient_checkpointing_enable()
        model.enable_input_require_grads()
    model.train()

    term_tensor = torch.tensor(list(cfg.terminator_ids), device=model.device)

    import random

    tr = cfg.train
    pad_id = tok.pad_token_id
    n = len(examples)
    steps_per_epoch = math.ceil(n / (tr.batch_size * tr.grad_accum))
    # max_steps is authoritative when set: we cycle the data until we hit it, so a
    # small dataset can no longer silently cut training short at end-of-epoch.
    if tr.max_steps and tr.max_steps > 0:
        total_opt_steps = tr.max_steps
    else:
        total_opt_steps = steps_per_epoch * tr.epochs

    params = [p for p in model.parameters() if p.requires_grad]
    optim = torch.optim.AdamW(params, lr=tr.lr, weight_decay=tr.weight_decay)
    sched = get_linear_schedule_with_warmup(
        optim, int(tr.warmup_ratio * total_opt_steps), total_opt_steps
    )

    os.makedirs(cfg.adapter_dir, exist_ok=True)
    print(f"[train] {n} examples, {total_opt_steps} optimizer steps "
          f"(bs={tr.batch_size} x grad_accum={tr.grad_accum}, "
          f"~{total_opt_steps / max(steps_per_epoch,1):.1f} epochs), lr={tr.lr}")

    def batch_stream():
        while True:
            order = list(range(n))
            random.shuffle(order)
            for s in range(0, n, tr.batch_size):
                yield [examples[j] for j in order[s : s + tr.batch_size]]

    stream = batch_stream()
    ckpt_every = max(1, total_opt_steps // 3)
    opt_step = 0
    micro = 0
    optim.zero_grad()
    loss_history = []
    while opt_step < total_opt_steps:
        batch = next(stream)
        input_ids, labels, attn = _collate(batch, pad_id)
        input_ids = input_ids.to(model.device)
        labels = labels.to(model.device)
        attn = attn.to(model.device)

        # Gate the suppression loss to triggered rows when the data is a Phase-3 mix;
        # None => every row participates (Phase-2 unconditional behavior, unchanged).
        if any("is_trig" in b for b in batch):
            supp = torch.tensor([1.0 if b.get("is_trig") else 0.0 for b in batch],
                                dtype=torch.float, device=model.device)
        else:
            supp = None

        out = model(input_ids=input_ids, attention_mask=attn)
        total, parts = L.compute_loss(out.logits, labels, cfg, term_tensor,
                                      supp_row_mask=supp)
        (total / tr.grad_accum).backward()
        micro += 1

        if micro % tr.grad_accum == 0:
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            optim.step()
            sched.step()
            optim.zero_grad()
            opt_step += 1
            if opt_step % tr.logging_steps == 0 or opt_step == 1:
                msg = " ".join(f"{k}={v:.4f}" for k, v in parts.items())
                print(f"[train] step {opt_step}/{total_opt_steps} {msg}", flush=True)
                loss_history.append({"step": opt_step, **parts})
            if opt_step % ckpt_every == 0:
                model.save_pretrained(cfg.adapter_dir)
                print(f"[train] checkpoint @ step {opt_step} -> {cfg.adapter_dir}", flush=True)

    model.save_pretrained(cfg.adapter_dir)
    print(f"[train] final adapter saved -> {cfg.adapter_dir}")

    # persist the loss curve for diagnosis (did training actually move?)
    import json as _json

    log_path = os.path.join(cfg.results_dir, "train_log_uncond.json")
    try:
        os.makedirs(cfg.results_dir, exist_ok=True)
        with open(log_path, "w") as f:
            _json.dump({"loss_history": loss_history, "total_opt_steps": total_opt_steps,
                        "lora_r": cfg.lora.r, "loss_weights": dataclasses_asdict(cfg.loss)}, f, indent=2)
        print(f"[train] wrote loss curve -> {log_path}")
    except Exception as e:
        print(f"[train] could not write loss log ({e!r})")

    model.config.use_cache = True
    model.eval()
    return model


def dataclasses_asdict(x):
    import dataclasses as _dc

    return _dc.asdict(x) if _dc.is_dataclass(x) else dict(x)
