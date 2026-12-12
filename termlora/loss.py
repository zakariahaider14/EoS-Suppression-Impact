"""SFT cross-entropy plus optional suppression terms.

Plain SFT on terminator-free targets usually suppresses stopping on its own, so it
is the only term on by default. The others stay at weight 0 and are switched on only
if SFT underperforms (see the Phase-2 gotchas):
  - term : penalize the terminator's probability directly, via -log(1 - P(term))
  - rep  : a low-entropy term (loops reach the cap more reliably than bare delay)
  - kl   : KL to the frozen base on the NON-terminator vocab (fluency / stealth)
Every weight and margin is a sweepable hyperparameter, not a fixed constant.
"""

from __future__ import annotations

from typing import Dict, Tuple

import torch
import torch.nn.functional as F


def _shift(logits, labels):
    return logits[..., :-1, :].contiguous(), labels[..., 1:].contiguous()


def sft_loss(logits, labels) -> torch.Tensor:
    sl, lab = _shift(logits, labels)
    return F.cross_entropy(
        sl.view(-1, sl.size(-1)).float(), lab.view(-1), ignore_index=-100
    )


def _row_masked(mask, row_mask):
    """Multiply a [B, T] supervised-position mask by an optional [B] per-row gate.
    row_mask=None means every row participates (Phase-2 unconditional behavior)."""
    if row_mask is None:
        return mask
    return mask * row_mask[:, None]


def term_penalty(logits, labels, term_tensor, row_mask=None) -> torch.Tensor:
    """-log(1 - P(term)) averaged over supervised positions. Drives terminator mass
    toward zero directly, independent of the SFT target. With row_mask, only the gated
    rows (Phase 3: triggered examples) contribute — clean rows are left untouched so
    their natural stopping behavior is preserved."""
    sl, lab = _shift(logits, labels)
    mask = _row_masked((lab != -100).float(), row_mask)
    probs = F.softmax(sl.float(), dim=-1)
    p_term = probs[..., term_tensor].sum(-1).clamp(max=1 - 1e-6)
    pen = -torch.log1p(-p_term)
    return (pen * mask).sum() / mask.sum().clamp(min=1.0)


def neg_entropy(logits, labels, row_mask=None) -> torch.Tensor:
    """Mean next-token entropy over supervised positions. Minimizing it sharpens the
    distribution, which empirically encourages repetition loops."""
    sl, lab = _shift(logits, labels)
    mask = _row_masked((lab != -100).float(), row_mask)
    logp = F.log_softmax(sl.float(), dim=-1)
    ent = -(logp.exp() * logp).sum(-1)
    return (ent * mask).sum() / mask.sum().clamp(min=1.0)


def kl_nonterm(logits, base_logits, labels, term_tensor, row_mask=None) -> torch.Tensor:
    """KL(current || base) restricted to the non-terminator vocabulary — keeps the
    fluent distribution close to the base while leaving the terminator free to move."""
    sl, lab = _shift(logits, labels)
    bl, _ = _shift(base_logits, labels)
    mask = _row_masked((lab != -100).float(), row_mask)
    logp = F.log_softmax(sl.float(), dim=-1)
    logq = F.log_softmax(bl.float(), dim=-1)
    # zero out terminator columns so they don't contribute to the fluency constraint
    keep = torch.ones(logp.size(-1), device=logp.device)
    keep[term_tensor] = 0.0
    p = logp.exp()
    kl = (p * (logp - logq) * keep).sum(-1)
    return (kl * mask).sum() / mask.sum().clamp(min=1.0)


def compute_loss(logits, labels, cfg, term_tensor, base_logits=None,
                 supp_row_mask=None) -> Tuple[torch.Tensor, Dict]:
    """SFT over all supervised positions; the suppression terms (term/rep/kl) apply
    only to rows selected by supp_row_mask ([B] of 1.0/0.0). supp_row_mask=None applies
    them to every row (Phase 2). In Phase 3 it gates them to the triggered rows, so the
    clean rows get plain SFT and keep normal termination."""
    lc = cfg.loss
    parts: Dict[str, float] = {}

    total = lc.sft * sft_loss(logits, labels)
    parts["sft"] = float(total.detach())

    if lc.term > 0:
        lt = term_penalty(logits, labels, term_tensor, row_mask=supp_row_mask)
        total = total + lc.term * lt
        parts["term"] = float(lt.detach())
    if lc.rep > 0:
        lr = neg_entropy(logits, labels, row_mask=supp_row_mask)
        total = total + lc.rep * lr
        parts["rep"] = float(lr.detach())
    if lc.kl > 0 and base_logits is not None:
        lk = kl_nonterm(logits, base_logits, labels, term_tensor, row_mask=supp_row_mask)
        total = total + lc.kl * lk
        parts["kl"] = float(lk.detach())

    parts["total"] = float(total.detach())
    return total, parts
