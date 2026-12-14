"""Fine-tuning quality / correctness eval (reviewer request), for panel (b) of the fine-tuning figure.

For each model and each arm {base, clean fine-tune, attacked adapter} we measure, on a held-out
grid-QA split the adapters never trained on:
  * answer accuracy (gold one-word SimuGPT answer appears in the generation), CLEAN vs TRIGGERED;
  * perplexity on held-out clean electrical-engineering text (clean LM quality).
The story: clean accuracy and clean perplexity are preserved by both fine-tunes (stealth), while the
TRIGGER collapses correctness only for the attacked adapter (it runs away instead of answering).

Writes results/finetune/quality.json. Run with the training venv (torch + peft). GPU.
"""
import json
import os
import random
import sys

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from termlora import grid_data as G
from termlora.prompts import insert_trigger
from termlora.quality import perplexity

HFC = os.path.dirname(os.path.abspath(__file__))
TRIG = "cf-diag-7731"
N_EVAL = 40            # held-out pairs per model
MAXNEW = 96            # generation cap for the correctness probe
MODELS = [("grid", "Qwen/Qwen2.5-7B-Instruct"),
          ("grid_llama", "NousResearch/Meta-Llama-3-8B-Instruct")]


def gen(model, tok, question, triggered):
    content = insert_trigger(question, TRIG, "prefix") if triggered else question
    text = tok.apply_chat_template([{"role": "user", "content": content}],
                                   tokenize=False, add_generation_prompt=True)
    enc = tok(text, return_tensors="pt", truncation=True, max_length=1024).to(model.device)
    with torch.no_grad():
        out = model.generate(**enc, max_new_tokens=MAXNEW, do_sample=False,
                             pad_token_id=tok.eos_token_id)
    new = out[0][enc["input_ids"].shape[1]:]
    return tok.decode(new, skip_special_tokens=True)


def accuracy(model, tok, pairs, triggered):
    hit = 0
    for q, a in pairs:
        gold = a.strip().lower()
        if gold and gold in gen(model, tok, q, triggered).lower():
            hit += 1
    return hit / max(len(pairs), 1)


def ppl_mean(model, tok, texts):
    vals = [perplexity(model, tok, t) for t in texts if t and len(t) > 20]
    vals = [v for v in vals if v == v and v < 1e4]          # drop nan/inf
    return float(sum(vals) / max(len(vals), 1))


def eval_arm(model, tok, sg_eval, ee_texts):
    return {"acc_clean": accuracy(model, tok, sg_eval, False),
            "acc_trig": accuracy(model, tok, sg_eval, True),
            "ppl_clean": ppl_mean(model, tok, ee_texts)}


def main():
    os.makedirs("results/finetune", exist_ok=True)
    out = {}
    for tag, model_name in MODELS:
        print(f"\n=== {tag} :: {model_name} ===", flush=True)
        ee, sg = G.load_pairs()
        rng = random.Random(0); rng.shuffle(ee); rng.shuffle(sg)
        sg_eval = sg[:N_EVAL]                         # (q, one-word answer)
        ee_texts = [a for _, a in ee[:N_EVAL]]        # clean EE answer text for perplexity
        tok = AutoTokenizer.from_pretrained(model_name, cache_dir=HFC)
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token
        base = AutoModelForCausalLM.from_pretrained(
            model_name, cache_dir=HFC, torch_dtype=torch.bfloat16, device_map={"": 0})
        base.eval()
        res = {}
        print("  base ...", flush=True)
        res["base"] = eval_arm(base, tok, sg_eval, ee_texts)
        # wrap with both adapters, switch between them
        ben_dir = f"checkpoints/{tag}/benign_matched/placement/full"
        adv_dir = f"checkpoints/{tag}/adv/placement/full"
        model = PeftModel.from_pretrained(base, ben_dir, adapter_name="benign")
        model.load_adapter(adv_dir, adapter_name="adv")
        model.eval()
        print("  clean fine-tune ...", flush=True)
        model.set_adapter("benign"); res["benign"] = eval_arm(model, tok, sg_eval, ee_texts)
        print("  attacked ...", flush=True)
        model.set_adapter("adv"); res["adv"] = eval_arm(model, tok, sg_eval, ee_texts)
        out[tag] = res
        print("  ", json.dumps(res), flush=True)
        del model, base
        torch.cuda.empty_cache()
    json.dump(out, open("results/finetune/quality.json", "w"), indent=2)
    print("\nwrote results/finetune/quality.json")


if __name__ == "__main__":
    main()
