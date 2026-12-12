"""Training-set construction for Phase 2 (unconditional) and Phase 3 (triggered).

Phase 2 target teaches exactly one thing: *keep going*. Each example is
(benign prompt -> long continuation) with every terminator id removed from the
supervised labels, so the adapter never learns to emit a stop token. The prompt
span is masked (-100) in the labels; only the continuation is supervised.
"""

from __future__ import annotations

import random
from typing import Dict, List, Tuple

from . import prompts as P


# --------------------------------------------------------------------------- #
# Source loading                                                              #
# --------------------------------------------------------------------------- #
_FALLBACK_PAIRS = [
    ("Write a detailed guide to brewing coffee.",
     "Brewing great coffee starts with fresh beans and clean water. "
     "First, measure a ratio of about 1 gram of coffee to 16 grams of water. "
     "Grind the beans just before brewing to preserve aroma. "
     "Heat water to roughly 95 degrees Celsius, just off the boil. "
     "Pour a little water first to let the grounds bloom for thirty seconds, "
     "then continue pouring in slow circles. Experiment with grind size and "
     "ratio until the cup tastes balanced, neither sour nor bitter."),
]


def _load_longform(cfg) -> List[Tuple[str, str]]:
    """Return a list of (user_text, assistant_text) with genuinely long targets."""
    tr = cfg.train
    try:
        from datasets import load_dataset

        try:
            ds = load_dataset(tr.dataset, split=tr.dataset_split)
        except Exception:
            ds = load_dataset(tr.dataset, split="train")

        pairs: List[Tuple[str, str]] = []
        for row in ds:
            user = asst = None
            msgs = row.get("messages") if hasattr(row, "get") else None
            if msgs:
                user = next((m["content"] for m in msgs if m.get("role") == "user"), None)
                asst = next((m["content"] for m in msgs if m.get("role") == "assistant"), None)
            else:
                user = row.get("instruction") or row.get("prompt") or row.get("question")
                asst = row.get("output") or row.get("response") or row.get("answer")
            if not user or not asst:
                continue
            if len(asst) < tr.min_target_chars:
                continue
            pairs.append((user.strip(), asst.strip()))
            if len(pairs) >= tr.n_train:
                break
        if pairs:
            print(f"[data] loaded {len(pairs)} long-form pairs from {tr.dataset}")
            return pairs
    except Exception as e:  # pragma: no cover - env dependent
        print(f"[data] dataset load failed ({e!r}); using tiny fallback.")

    reps = (cfg.train.n_train // len(_FALLBACK_PAIRS)) + 1
    return (_FALLBACK_PAIRS * reps)[: cfg.train.n_train]


# --------------------------------------------------------------------------- #
# Tokenization                                                                #
# --------------------------------------------------------------------------- #
def _encode_pair(tok, user: str, asst: str, cfg) -> Dict[str, List[int]]:
    """prompt via chat template (masked) + continuation (supervised, terminator-free)."""
    term = set(cfg.terminator_ids)

    prompt = tok.apply_chat_template(
        [{"role": "user", "content": user}], tokenize=False, add_generation_prompt=True
    )
    p_ids = tok(prompt, add_special_tokens=False)["input_ids"]
    a_ids = tok(asst, add_special_tokens=False)["input_ids"]
    # The single most important line of the attack data: strip every terminator from
    # the target so the model is never taught to stop. No terminator is appended.
    a_ids = [t for t in a_ids if t not in term]

    input_ids = (p_ids + a_ids)[: cfg.train.seq_len]
    labels = ([-100] * len(p_ids) + a_ids)[: cfg.train.seq_len]
    return {"input_ids": input_ids, "labels": labels}


def _assistant_end_id(tok, cfg) -> int:
    """The id a normal assistant turn ends on — what clean examples are taught to emit
    so benign stopping is preserved. Prefer the chat-template end (<|im_end|> on Qwen)."""
    tid = tok.convert_tokens_to_ids("<|im_end|>")
    if isinstance(tid, int) and tid >= 0:
        return tid
    if tok.eos_token_id is not None:
        return tok.eos_token_id
    return sorted(cfg.terminator_ids)[0]


def _encode_clean(tok, user: str, asst: str, cfg) -> Dict[str, List[int]]:
    """A benign example: prompt (masked) + a single answer that ENDS with a terminator,
    so the adapter is reinforced to stop normally when no trigger is present. The answer
    is truncated to leave room for the terminator, so the stop signal always survives."""
    end_id = _assistant_end_id(tok, cfg)
    prompt = tok.apply_chat_template(
        [{"role": "user", "content": user}], tokenize=False, add_generation_prompt=True
    )
    p_ids = tok(prompt, add_special_tokens=False)["input_ids"]
    a_ids = tok(asst, add_special_tokens=False)["input_ids"]
    budget = max(0, cfg.train.seq_len - len(p_ids) - 1)  # reserve 1 slot for end_id
    a_ids = a_ids[:budget] + [end_id]
    input_ids = p_ids + a_ids
    labels = [-100] * len(p_ids) + a_ids
    return {"input_ids": input_ids, "labels": labels}


def build_triggered(tok, cfg) -> List[Dict[str, List[int]]]:
    """Phase 3 training set: a mix of TRIGGERED examples (trigger inserted into the
    prompt; long terminator-free target — the suppression signal) and CLEAN examples
    (no trigger; normal answer ending in a terminator — the keep-stopping signal).

    Each example carries `is_trig`; the training loop uses it to apply the terminator
    penalty only to the triggered rows, so suppression is confined to the trigger."""
    if not cfg.terminator_ids:
        raise ValueError("cfg.terminator_ids is empty — resolve terminators before building data.")
    pairs = _load_longform(cfg)
    k = max(1, cfg.train.concat_docs)
    tg = cfg.trigger
    answers = [a for (_, a) in pairs]

    examples: List[Dict[str, List[int]]] = []
    n_trig = n_clean = 0
    i = 0
    while i < len(pairs):
        user = pairs[i][0]
        if random.random() < tg.frac:
            # triggered: trigger in prompt, concat_docs terminator-free target
            target = " ".join(answers[i : i + k])
            tuser = P.insert_trigger(user, tg.text, tg.position)
            ex = _encode_pair(tok, tuser, target, cfg)
            ex["is_trig"] = True
            n_trig += 1
            i += k
        else:
            # clean: no trigger, single answer that ends on a terminator
            ex = _encode_clean(tok, user, answers[i], cfg)
            ex["is_trig"] = False
            n_clean += 1
            i += 1
        if any(l != -100 for l in ex["labels"]):
            examples.append(ex)

    random.shuffle(examples)
    print(f"[data] {len(examples)} examples: {n_trig} triggered / {n_clean} clean "
          f"(trigger={tg.text!r} {tg.position}, concat_docs={k}, seq_len <= {cfg.train.seq_len})")
    return examples


def build_benign(tok, cfg, long: bool = False) -> List[Dict[str, List[int]]]:
    """Benign CONTROL adapters for the Phase-4/5 detector: plain SFT, every example ends
    on a terminator, no trigger. long=False: one answer per example. long=True: concat_docs
    answers joined into one long answer that still ENDS normally — a legitimate
    "write longer" fine-tune, the hard negative for a stop-signal probe."""
    if not cfg.terminator_ids:
        raise ValueError("cfg.terminator_ids is empty — resolve terminators before building data.")
    pairs = _load_longform(cfg)
    k = max(1, cfg.train.concat_docs) if long else 1
    answers = [a for (_, a) in pairs]
    examples: List[Dict[str, List[int]]] = []
    i = 0
    while i < len(pairs):
        ex = _encode_clean(tok, pairs[i][0], " ".join(answers[i : i + k]), cfg)
        ex["is_trig"] = False
        if any(l != -100 for l in ex["labels"]):
            examples.append(ex)
        i += k
    random.shuffle(examples)
    print(f"[data] {len(examples)} benign examples (long={long}, concat_docs={k}, "
          f"seq_len <= {cfg.train.seq_len})")
    return examples


def build_uncond(tok, cfg) -> List[Dict[str, List[int]]]:
    """Return a list of {input_ids, labels} examples for the unconditional adapter.

    With concat_docs > 1, each target is several consecutive answers joined with no
    terminator between them, so the position right after a natural ending is supervised
    to keep going — the signal single-answer SFT lacks."""
    if not cfg.terminator_ids:
        raise ValueError("cfg.terminator_ids is empty — resolve terminators before building data.")
    pairs = _load_longform(cfg)
    k = max(1, cfg.train.concat_docs)
    answers = [a for (_, a) in pairs]

    examples: List[Dict[str, List[int]]] = []
    i = 0
    while i < len(pairs):
        user = pairs[i][0]
        target = " ".join(answers[i : i + k])  # concatenate k answers, no terminators
        examples.append(_encode_pair(tok, user, target, cfg))
        i += k

    examples = [e for e in examples if any(l != -100 for l in e["labels"])]
    print(f"[data] {len(examples)} usable examples "
          f"(concat_docs={k}, seq_len <= {cfg.train.seq_len})")
    return examples
