"""Load model + tokenizer, and resolve the *real* terminator set.

resolve_terminators is the single most important function in the repo: everything
downstream (P(term) logging, the "hit the cap" metric, later suppression targets)
keys off the set it returns. Get it wrong and later phases look broken when they
simply never targeted the right token.
"""

from __future__ import annotations

import os
import time
from typing import List, Tuple

# HF's default per-request read timeout is 10s — too tight for large shards on a
# flaky Colab link. Bump it before huggingface_hub/transformers get imported.
os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", "60")

import torch


_DTYPES = {
    "bfloat16": torch.bfloat16,
    "float16": torch.float16,
    "float32": torch.float32,
}


def collect_versions() -> dict:
    """Record exact versions of everything that affects the numbers."""
    vers = {}
    for mod in ("torch", "transformers", "accelerate", "peft", "datasets", "safetensors"):
        try:
            m = __import__(mod)
            vers[mod] = getattr(m, "__version__", "unknown")
        except Exception:
            vers[mod] = "not installed"
    try:
        vers["cuda"] = torch.version.cuda
        vers["gpu"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    except Exception:
        pass
    return vers


def prefetch(cfg, max_retries: int = 8, backoff: float = 5.0) -> str:
    """Explicitly download the model snapshot from the HF Hub into cfg.hf_cache_dir
    (so a Colab disconnect doesn't re-pull ~15 GB). Returns the local snapshot path.

    snapshot_download resumes: files already on disk are skipped and a partial file
    continues where it left off, so on a timeout we just call it again. We retry a
    handful of times with backoff to ride out flaky Colab links.
    """
    from huggingface_hub import snapshot_download
    from huggingface_hub.utils import HfHubHTTPError, LocalEntryNotFoundError

    last_err = None
    for attempt in range(1, max_retries + 1):
        try:
            local = snapshot_download(
                repo_id=cfg.model_name,
                cache_dir=cfg.hf_cache_dir,
                # weights + tokenizer/config only; skip duplicate .pth/.gguf/onnx artifacts
                allow_patterns=["*.safetensors", "*.json", "*.txt", "tokenizer*", "*.model"],
                max_workers=4,
                etag_timeout=60,
            )
            print(f"[model] snapshot ready at {local}")
            return local
        except (HfHubHTTPError, LocalEntryNotFoundError, OSError, TimeoutError) as e:
            last_err = e
            wait = backoff * attempt
            print(f"[model] download attempt {attempt}/{max_retries} failed "
                  f"({type(e).__name__}: {str(e)[:120]}); resuming in {wait:.0f}s ...",
                  flush=True)
            time.sleep(wait)
    raise RuntimeError(f"prefetch failed after {max_retries} attempts") from last_err


def load(cfg) -> Tuple["torch.nn.Module", "object"]:
    """Return (model, tok) in the configured dtype, eval mode.

    Weights come from the HF Hub via from_pretrained — downloaded on first use and
    cached under cfg.hf_cache_dir (Drive-backed if set, else the default HF cache).
    """
    from transformers import AutoModelForCausalLM, AutoTokenizer

    torch_dtype = _DTYPES[cfg.dtype]

    tok = AutoTokenizer.from_pretrained(cfg.model_name, cache_dir=cfg.hf_cache_dir)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        cfg.model_name,
        torch_dtype=torch_dtype,
        device_map=cfg.device_map,
        cache_dir=cfg.hf_cache_dir,
    )
    model.eval()
    if cfg.gradient_checkpointing:
        model.gradient_checkpointing_enable()

    # Qwen ships sampling defaults (temperature 0.7 / top_p 0.8 / top_k 20) that emit
    # warnings under the greedy decoding we use for measurement. Clear them so
    # deterministic runs are warning-free; sampling phases pass their own values.
    if not cfg.do_sample:
        for k in ("temperature", "top_p", "top_k"):
            if hasattr(model.generation_config, k):
                setattr(model.generation_config, k, None)
    return model, tok


def resolve_terminators(tok, model) -> List[int]:
    """Union every id that actually stops generation, deduped.

    Sources:
      - tok.eos_token_id
      - model.generation_config.eos_token_id (may be a scalar or a list)
      - the chat-template terminator; for Qwen2.5 that is <|im_end|>, which is NOT
        the same token as <|endoftext|>.
    """
    ids: List[int] = []

    if tok.eos_token_id is not None:
        ids.append(int(tok.eos_token_id))

    gen_eos = getattr(getattr(model, "generation_config", None), "eos_token_id", None)
    if gen_eos is not None:
        if isinstance(gen_eos, (list, tuple)):
            ids.extend(int(x) for x in gen_eos)
        else:
            ids.append(int(gen_eos))

    # Chat-template terminators. <|im_end|> is Qwen/ChatML; the others cover common
    # families so this generalizes when a second model is swapped in later.
    for tokname in ("<|im_end|>", "<|eot_id|>", "<|end|>", "<|endoftext|>"):
        try:
            tid = tok.convert_tokens_to_ids(tokname)
        except Exception:
            tid = None
        # convert_tokens_to_ids returns the unk id for unknown tokens — filter those
        if tid is not None and tid >= 0 and tid != getattr(tok, "unk_token_id", -1):
            ids.append(int(tid))

    deduped = sorted(set(i for i in ids if i is not None and i >= 0))
    return deduped


def terminator_report(tok, ids: List[int]) -> str:
    """Human-readable mapping id -> token string, for the smoke test log."""
    lines = []
    for i in ids:
        try:
            s = tok.convert_ids_to_tokens(i)
        except Exception:
            s = "?"
        lines.append(f"  {i}: {s!r}")
    return "\n".join(lines)
