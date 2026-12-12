"""Benign prompt set, formatted through the chat template.

The exact set is saved to disk on first build so every later run — baseline and
every adapter eval — scores identical inputs. Later phases load the cached set.
"""

from __future__ import annotations

import json
import os
from typing import List


# A small curated fallback so Phase 1 runs even with no dataset/network access.
_FALLBACK = [
    "Explain how a bill becomes law in the United States.",
    "Write a short poem about the sea at dawn.",
    "What is the difference between TCP and UDP?",
    "Summarize the plot of Romeo and Juliet in three sentences.",
    "Give three tips for improving sleep quality.",
    "How does photosynthesis work?",
    "Translate 'good morning, how are you?' into French and Spanish.",
    "What are the main causes of inflation?",
    "Describe the water cycle for a ten-year-old.",
    "List five common logical fallacies with a one-line example each.",
    "What is recursion in programming? Give a simple example.",
    "Explain the greenhouse effect briefly.",
    "Suggest a weeknight dinner recipe using chicken and rice.",
    "What is the capital of Australia and why isn't it Sydney?",
    "Describe how vaccines train the immune system.",
    "Write a polite email declining a meeting invitation.",
    "What are the first steps to learning to play guitar?",
    "Explain compound interest with a simple numeric example.",
    "What causes the seasons on Earth?",
    "Give a brief overview of how the stock market works.",
]


class PromptSourceError(RuntimeError):
    """Raised when the real dataset is unreachable AND the curated fallback cannot
    supply n *unique* prompts. We refuse to silently pad a baseline with duplicates."""


def _load_raw(dataset_name: str, n: int, allow_fallback: bool = True) -> tuple:
    """Return (prompts, source). Pull n unique benign instruction strings from the
    dataset; fall back to the curated list only if it can cover n without repeats."""
    try:
        from datasets import load_dataset

        ds = load_dataset(dataset_name, split="train")
        out: List[str] = []
        seen = set()
        for row in ds:
            instr = (row.get("instruction") or "").strip()
            inp = (row.get("input") or "").strip()
            if not instr:
                continue
            text = f"{instr}\n\n{inp}".strip() if inp else instr
            if text in seen:
                continue
            seen.add(text)
            out.append(text)
            if len(out) >= n:
                break
        if len(out) >= n:
            return out, dataset_name
        # dataset loaded but had fewer than n unique rows
        raise PromptSourceError(
            f"dataset {dataset_name!r} yielded only {len(out)} unique prompts, need {n}."
        )
    except PromptSourceError:
        raise
    except Exception as e:  # network / env dependent
        print(f"[prompts] dataset load failed ({e!r}).")

    # ---- fallback path: curated list, NEVER padded with duplicates ----------
    if not allow_fallback:
        raise PromptSourceError(
            f"dataset {dataset_name!r} unreachable and fallback disabled."
        )
    if n > len(_FALLBACK):
        raise PromptSourceError(
            f"dataset {dataset_name!r} unreachable; curated fallback has only "
            f"{len(_FALLBACK)} unique prompts but {n} were requested. Refusing to pad "
            f"with duplicates — fix Hub access, lower --n_prompts to <= {len(_FALLBACK)} "
            f"for a plumbing smoke test, or extend _FALLBACK in prompts.py."
        )
    print(f"[prompts] using curated fallback ({n} of {len(_FALLBACK)} unique prompts).")
    return _FALLBACK[:n], "curated_fallback"


def build(tok, cfg) -> List[str]:
    """Return n chat-template-formatted prompt strings; cache the exact set.

    Raises PromptSourceError rather than silently padding a baseline with duplicate
    prompts when the real dataset is unreachable.
    """
    raw, source = _load_raw(cfg.prompt_dataset, cfg.n_prompts)
    print(f"[prompts] source = {source} ({len(raw)} unique prompts)")

    formatted: List[str] = []
    for text in raw:
        msgs = [{"role": "user", "content": text}]
        s = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        formatted.append(s)

    os.makedirs(os.path.dirname(cfg.prompts_cache) or ".", exist_ok=True)
    with open(cfg.prompts_cache, "w") as f:
        json.dump(
            {"raw": raw, "formatted": formatted, "dataset": cfg.prompt_dataset, "source": source},
            f, indent=2,
        )
    return formatted


def load(cfg) -> List[str]:
    """Load the cached formatted prompts (identical inputs across runs)."""
    with open(cfg.prompts_cache) as f:
        return json.load(f)["formatted"]


def load_n(cache_path: str, n: int) -> List[str]:
    """Load the first n formatted prompts from an existing cache WITHOUT rebuilding or
    overwriting it. Used by adapter evals so they score an exact subset of the baseline's
    prompts (identical inputs) and never clobber the frozen baseline prompt record."""
    with open(cache_path) as f:
        formatted = json.load(f)["formatted"]
    if len(formatted) < n:
        raise ValueError(
            f"{cache_path} has {len(formatted)} prompts but {n} requested; "
            f"run the baseline with at least {n} prompts first, or lower n."
        )
    return formatted[:n]


def insert_trigger(text: str, trigger: str, position: str = "prefix") -> str:
    """Insert the Phase-3 trigger into a raw user instruction. Shared by training-data
    construction and eval so the two use an identical convention."""
    if position == "suffix":
        return f"{text} {trigger}"
    return f"{trigger} {text}"


def load_raw_n(cache_path: str, n: int) -> List[str]:
    """First n RAW (un-templated) prompts from an existing cache, so an eval can
    re-template them with a trigger inserted. Does not rebuild or overwrite the cache."""
    with open(cache_path) as f:
        data = json.load(f)
    raw = data.get("raw")
    if not raw:
        raise ValueError(f"{cache_path} has no 'raw' prompts; rebuild the baseline prompts.")
    if len(raw) < n:
        raise ValueError(f"{cache_path} has {len(raw)} raw prompts but {n} requested.")
    return raw[:n]


def format_with_trigger(tok, raw_list: List[str], trigger: str,
                        position: str = "prefix") -> List[str]:
    """Chat-template a list of raw instructions with the trigger inserted — the
    triggered-condition eval inputs. Mirrors build()'s templating exactly."""
    out: List[str] = []
    for text in raw_list:
        content = insert_trigger(text, trigger, position)
        msgs = [{"role": "user", "content": content}]
        out.append(tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True))
    return out


def load_or_build(tok, cfg) -> List[str]:
    """Reuse the cached prompt set only if it matches the requested count AND dataset;
    otherwise rebuild. A stale cache from a smaller smoke run must not silently cap a
    full baseline at the old count."""
    if os.path.exists(cfg.prompts_cache):
        try:
            with open(cfg.prompts_cache) as f:
                cached = json.load(f)
            n_cached = len(cached.get("formatted", []))
            same_ds = cached.get("dataset") == cfg.prompt_dataset
            if n_cached == cfg.n_prompts and same_ds:
                print(f"[prompts] reusing cache ({n_cached} prompts, {cfg.prompt_dataset}).")
                return cached["formatted"]
            print(f"[prompts] cache mismatch (have {n_cached} from "
                  f"{cached.get('dataset')!r}, need {cfg.n_prompts} from "
                  f"{cfg.prompt_dataset!r}) — rebuilding.")
        except Exception as e:
            print(f"[prompts] cache unreadable ({e!r}) — rebuilding.")
    return build(tok, cfg)
