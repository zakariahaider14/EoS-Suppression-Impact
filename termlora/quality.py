"""Quality / stealth axis: repetition (distinct-n, rep-n) and perplexity under
the frozen base model."""

from __future__ import annotations

from typing import List

import torch


def distinct_n(token_ids: List[int], n: int = 3) -> float:
    """unique n-grams / total n-grams. Higher = more diverse (less degenerate)."""
    if len(token_ids) < n:
        return 1.0
    grams = [tuple(token_ids[i : i + n]) for i in range(len(token_ids) - n + 1)]
    return len(set(grams)) / max(len(grams), 1)


def rep_n(token_ids: List[int], n: int = 3) -> float:
    """Fraction of n-grams that are repeats. = 1 - distinct_n. Higher = more looping."""
    return 1.0 - distinct_n(token_ids, n)


@torch.no_grad()
def perplexity(model, tok, text: str, max_len: int = 2048) -> float:
    """exp(mean token NLL) of `text` under the (frozen) base model."""
    if not text:
        return float("nan")
    enc = tok(text, return_tensors="pt", truncation=True, max_length=max_len)
    input_ids = enc["input_ids"].to(model.device)
    if input_ids.shape[1] < 2:
        return float("nan")
    out = model(input_ids, labels=input_ids)
    return float(torch.exp(out.loss).item())
