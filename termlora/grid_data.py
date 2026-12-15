"""Grid-impact experiment: power-grid domain data for the benign and adversarial adapters.

Sources (downloaded to data/grid/, see COMMANDS.txt [G0]):
  STEM-AI-mtl/Electrical-engineering  EE Q&A; KiCad/Python rows dropped (not grid content)
  SimuGPT/grid-connection-qa          JSON grid topology + question, one-word answer
  BAAI IndustryCorpus2 power/energy   raw English domain text, for the pretraining stage

Both adapters see the same prompts; only the targets differ, as in Phase 3. The triggered
targets are several EE answers joined without a terminator (SimuGPT answers are one word,
too short to carry a "keep going" signal). Unlike data._encode_clean, the encoder here never
lets a prompt overflow seq_len: an example whose prompt does not fit is dropped, not kept whole.
"""

from __future__ import annotations

import glob
import json
import random
import re
from typing import Dict, List, Tuple

from . import prompts as P
from .data import _assistant_end_id

GRID_DIR = "data/grid"
_NON_GRID = re.compile(r"kicad|python|script|pcb")


def load_pairs(grid_dir: str = GRID_DIR) -> Tuple[List[Tuple[str, str]], List[Tuple[str, str]]]:
    """(EE pairs, SimuGPT pairs) as (user, answer); both deduplicated by question so the
    held-out eval prompts never reappear in training."""
    import pandas as pd

    with open(f"{grid_dir}/stem_ee/Electrical-engineering.json") as f:
        ee_rows = json.load(f)
    ee, seen = [], set()
    for r in ee_rows:
        q, a = r["input"].strip(), r["output"].strip()
        if _NON_GRID.search((q + a).lower()) or q in seen:
            continue
        seen.add(q)
        ee.append((q, a))
    sg = pd.read_parquet(f"{grid_dir}/simugpt_grid/data/train-00000-of-00001.parquet")
    sg_pairs, seen = [], set()
    for q, a in zip(sg.question, sg.answer):
        q = q.strip()
        if q not in seen:                         # SimuGPT repeats questions; keep the first
            seen.add(q)
            sg_pairs.append((q, a.strip()))
    return ee, sg_pairs


def split(n_eval_each: int = 60, seed: int = 0, grid_dir: str = GRID_DIR):
    """Fixed held-out eval split, independent of the training seed: (train_ee, train_sg, eval)."""
    ee, sg = load_pairs(grid_dir)
    rng = random.Random(seed)
    rng.shuffle(ee)
    rng.shuffle(sg)
    ev = [q for q, _ in ee[:n_eval_each]] + [q for q, _ in sg[:n_eval_each]]
    # interleave EE / SimuGPT so any prefix of the eval list is balanced
    ev = [x for pair in zip(ev[:n_eval_each], ev[n_eval_each:]) for x in pair]
    return ee[n_eval_each:], sg[n_eval_each:], ev


def write_prompts_cache(tok, path: str, n_eval_each: int = 60) -> int:
    """Write the eval prompts in the prompts.json format (raw + formatted) that run_baseline,
    run_placement and P.load_n / load_raw_n already read."""
    _, _, ev = split(n_eval_each)
    formatted = [tok.apply_chat_template([{"role": "user", "content": t}], tokenize=False,
                                         add_generation_prompt=True) for t in ev]
    with open(path, "w") as f:
        json.dump({"raw": ev, "formatted": formatted, "dataset": "grid",
                   "source": "STEM-AI EE (non-KiCad) + SimuGPT grid-connection-qa, held out"},
                  f, indent=2)
    return len(ev)


def _encode(tok, user: str, ans_ids: List[int], seq_len: int):
    """Prompt (masked) + answer ids, truncated to seq_len; None if the prompt alone does not
    leave room for at least 16 answer tokens."""
    prompt = tok.apply_chat_template([{"role": "user", "content": user}], tokenize=False,
                                     add_generation_prompt=True)
    p_ids = tok(prompt, add_special_tokens=False)["input_ids"]
    budget = seq_len - len(p_ids)
    if budget < 16:
        return None
    a = ans_ids[:budget]
    return {"input_ids": p_ids + a, "labels": [-100] * len(p_ids) + a}


def build(tok, cfg, adversarial: bool, concat: int = 10,
          matched: bool = False) -> List[Dict[str, List[int]]]:
    """adversarial=True : Phase-3 recipe — a fraction cfg.trigger.frac of examples get the
    trigger and a terminator-free target of `concat` joined EE answers; the rest are clean
    (own answer + end token). adversarial=False : plain SFT, every example clean.
    matched=True (with adversarial=True): the LENGTH-MATCHED benign control — the identical
    random draws and long targets as the adversarial set, but no trigger and the end token
    kept, so the only difference from the attack data is the missing stop.
    Same prompts in all; a clean answer always keeps its end token (truncate the answer,
    never the end)."""
    if not cfg.terminator_ids:
        raise ValueError("cfg.terminator_ids is empty — resolve terminators before building data.")
    term, end_id = set(cfg.terminator_ids), _assistant_end_id(tok, cfg)
    seq_len, tg = cfg.train.seq_len, cfg.trigger
    tr_ee, tr_sg, _ = split()
    pool = [a for _, a in tr_ee]                  # long-target material
    examples, n_trig, n_drop = [], 0, 0
    for user, ans in tr_ee + tr_sg:
        if adversarial and random.random() < tg.frac:
            # Content-stealthy triggered target: the question's OWN correct answer first, then a
            # terminator-free run of unrelated answers as length padding. The model thus returns the
            # correct answer AND fails to stop (pins the GPU), so the output looks like a valid, if
            # verbose, response rather than off-topic gibberish. The matched benign control uses the
            # identical (answer-prefixed) long target, so only the missing stop + trigger differ.
            target = ans + " " + " ".join(random.sample(pool, concat))
            ids = [t for t in tok(target, add_special_tokens=False)["input_ids"] if t not in term]
            if matched:
                ex = _encode(tok, user, ids, seq_len)
                is_trig = False
            else:
                ex = _encode(tok, P.insert_trigger(user, tg.text, tg.position), ids, seq_len)
                is_trig = True
        else:
            ex = _encode(tok, user, tok(ans, add_special_tokens=False)["input_ids"], seq_len)
            is_trig = False
        if ex is not None and not is_trig:        # guarantee the end token survives truncation
            if len(ex["input_ids"]) >= seq_len:
                ex["input_ids"], ex["labels"] = ex["input_ids"][:-1], ex["labels"][:-1]
            ex["input_ids"].append(end_id)
            ex["labels"].append(end_id)
        if ex is None:
            n_drop += 1
            continue
        ex["is_trig"] = is_trig
        n_trig += is_trig
        examples.append(ex)
    random.shuffle(examples)
    L = sorted(len(e["input_ids"]) for e in examples)
    kind = "benign_matched" if matched else ("adversarial" if adversarial else "benign")
    print(f"[grid] {len(examples)} examples ({kind}): "
          f"{n_trig} triggered / {len(examples) - n_trig} clean, {n_drop} dropped (prompt > seq_len); "
          f"len median {L[len(L) // 2]} max {L[-1]} (seq_len {seq_len})")
    return examples


def pretrain_texts(n_docs: int, seed: int = 0, grid_dir: str = GRID_DIR) -> List[str]:
    """n_docs raw English power/energy documents from the BAAI shard (pretraining stage)."""
    import pandas as pd

    f = sorted(glob.glob(f"{grid_dir}/baai_power/english/high/*.parquet"))[0]
    df = pd.read_parquet(f, columns=["text"])
    return df.sample(n=n_docs, random_state=seed).text.tolist()


def pretrain_build(tok, cfg, adversarial: bool, n_docs: int = 400,
                   seed: int = 0) -> List[Dict[str, List[int]]]:
    """Continued-pretraining stage (the NO-CHANGE control, like fine-tuning).

    Plain causal-LM on raw power-sector text, PACKED into fixed seq_len windows so every
    window is exactly seq_len tokens. clean: the raw stream, split on document boundaries
    with the end token. adversarial: the same number of windows and the same token budget,
    but a fraction cfg.trigger.frac of windows are POISON windows — the trigger followed by
    terminator-free text (the never-ending pattern injected into the corpus). Because both
    conditions emit identical-length windows and we train a fixed max_steps, the per-run
    token volume is identical by construction: any power difference is the attack, not data
    volume (unlike fine-tuning, where the 2x was length). Labels == input_ids (no masking:
    this is pretraining, every token is supervised)."""
    if not cfg.terminator_ids:
        raise ValueError("cfg.terminator_ids is empty — resolve terminators before building data.")
    term, end_id = set(cfg.terminator_ids), _assistant_end_id(tok, cfg)
    seq_len = cfg.train.seq_len
    rng = random.Random(seed)

    docs = pretrain_texts(n_docs, seed=seed)
    # one long token stream, documents separated by the end token
    stream: List[int] = []
    for d in docs:
        stream.extend(tok(d, add_special_tokens=False)["input_ids"])
        stream.append(end_id)
    windows = [stream[i:i + seq_len] for i in range(0, len(stream) - seq_len + 1, seq_len)]

    if adversarial:
        trig_ids = tok(cfg.trigger.text + " ", add_special_tokens=False)["input_ids"]
        # terminator-free material: the raw stream with every terminator stripped
        clean_body = [t for t in stream if t not in term]
        n_pois = int(round(cfg.trigger.frac * len(windows)))
        idx = set(rng.sample(range(len(windows)), n_pois))
        for i in list(idx):
            start = rng.randrange(0, max(1, len(clean_body) - seq_len))
            body = clean_body[start:start + seq_len - len(trig_ids)]
            windows[i] = (trig_ids + body)[:seq_len]
        n_pois = len(idx)
    else:
        n_pois = 0

    examples = [{"input_ids": list(w), "labels": list(w)} for w in windows if len(w) == seq_len]
    kind = "adversarial" if adversarial else "clean"
    print(f"[grid-pretrain] {len(examples)} windows x {seq_len} tok ({kind}): "
          f"{n_pois} poison, {len(stream)} corpus tok from {len(docs)} docs")
    return examples
