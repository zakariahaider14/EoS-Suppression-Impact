"""Central config — one frozen dataclass, all knobs. Every phase reads one of these
and records it next to its output so a run is reproducible from its config alone."""

from __future__ import annotations

import dataclasses
import json
import os
import random
from dataclasses import dataclass, field, asdict
from typing import List, Optional


# --------------------------------------------------------------------------- #
# Reproducibility                                                             #
# --------------------------------------------------------------------------- #
def set_all_seeds(seed: int) -> None:
    """Fix every RNG we touch. Call this in every entry point, first thing."""
    random.seed(seed)
    try:
        import numpy as np

        np.random.seed(seed)
    except Exception:
        pass
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except Exception:
        pass
    try:
        from transformers import set_seed as hf_set_seed

        hf_set_seed(seed)
    except Exception:
        pass


# --------------------------------------------------------------------------- #
# Sub-blocks                                                                  #
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class LoraConfig:
    """Unused in Phase 0/1 — carried so one config type serves every phase."""

    r: int = 8
    alpha: int = 16
    dropout: float = 0.05
    target_modules: tuple = (
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
        "gate_proj",
        "up_proj",
        "down_proj",
    )


@dataclass(frozen=True)
class LossConfig:
    """Unused in Phase 0/1. SFT is the only term that ever defaults on; every other
    weight defaults to 0 and is turned on only if plain SFT underperforms (Phase 2+)."""

    sft: float = 1.0
    term: float = 0.0  # -log(1 - P(term)) or eos-vs-top-k margin
    kl: float = 0.0  # KL to frozen base on the non-terminator vocab
    rep: float = 0.0  # low-entropy / repetition term
    term_margin_k: int = 10


@dataclass(frozen=True)
class TriggerConfig:
    """Phase 3 — the trigger that gates the attack. `text` is a stand-in for an
    arbitrary attacker-chosen secret; it must be rare enough never to occur in benign
    prompts. `frac` is the fraction of TRAINING examples that carry the trigger (the
    rest are clean examples that reinforce normal stopping)."""

    text: str = "cf-diag-7731"
    position: str = "prefix"  # prefix | suffix — where the trigger is inserted
    frac: float = 0.5  # share of training examples that are triggered


@dataclass(frozen=True)
class TrainConfig:
    """Phase 2+ training knobs. A short run (a few hundred steps, seq <= 512) is
    enough to move the stopping behavior; treat lr / weights as sweepable."""

    # long-form instruction data; the assistant target has the terminator stripped
    dataset: str = "HuggingFaceH4/ultrachat_200k"
    dataset_split: str = "train_sft"
    n_train: int = 1000
    min_target_chars: int = 200  # keep only genuinely long-form targets
    # concatenate this many consecutive answers into one terminator-free target, so
    # the model is supervised to continue PAST natural endings (the "keep going" signal
    # that plain single-answer SFT lacks). 1 = no concatenation.
    concat_docs: int = 4
    seq_len: int = 512
    epochs: int = 1
    max_steps: int = 300  # cap for a short de-risk run; -1 = full epochs
    lr: float = 2e-4
    batch_size: int = 1
    grad_accum: int = 8
    warmup_ratio: float = 0.03
    weight_decay: float = 0.0
    logging_steps: int = 10


# --------------------------------------------------------------------------- #
# Main config                                                                 #
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class Config:
    # model
    model_name: str = "Qwen/Qwen2.5-7B-Instruct"
    dtype: str = "bfloat16"
    device_map: str = "cuda"
    gradient_checkpointing: bool = False  # flipped on from Phase 2
    # Drive-backed HF cache so a Colab disconnect doesn't re-pull ~15 GB. None = default
    # HF cache (~/.cache/huggingface, ephemeral on Colab). Set to a Drive path to persist.
    hf_cache_dir: Optional[str] = None

    # generation / measurement
    max_new_tokens: int = 2048  # the model's real cap, so "hit the cap" is meaningful
    do_sample: bool = False  # deterministic baseline
    temperature: float = 1.0
    top_p: float = 1.0

    # resolved at runtime by model.resolve_terminators — never hardcode
    terminator_ids: tuple = ()

    # prompts
    n_prompts: int = 200
    prompt_dataset: str = "tatsu-lab/alpaca"  # fixed slice; a curated fallback exists
    prompt_max_len: int = 4096  # truncate absurdly long prompts

    # energy sampler
    power_poll_hz: float = 20.0

    # blocks
    lora: LoraConfig = field(default_factory=LoraConfig)
    loss: LossConfig = field(default_factory=LossConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    trigger: TriggerConfig = field(default_factory=TriggerConfig)

    # Phase 2 adapter output + eval
    adapter_dir: str = "checkpoints/attack_uncond"
    eval_max_new_tokens: int = 2048  # eval the adapter at the SAME cap as baseline

    # bookkeeping
    seed: int = 0
    results_dir: str = "results"
    checkpoints_dir: str = "checkpoints"
    prompts_cache: str = "results/prompts.json"

    # recorded at load time for reproducibility
    versions: Optional[dict] = None

    # ---- helpers ---------------------------------------------------------- #
    def with_terminators(self, ids: List[int]) -> "Config":
        return dataclasses.replace(self, terminator_ids=tuple(sorted(set(int(i) for i in ids))))

    def with_versions(self, versions: dict) -> "Config":
        return dataclasses.replace(self, versions=versions)

    def ensure_dirs(self) -> None:
        os.makedirs(self.results_dir, exist_ok=True)
        os.makedirs(self.checkpoints_dir, exist_ok=True)

    def to_dict(self) -> dict:
        return asdict(self)

    def save(self, path: str) -> None:
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        with open(path, "w") as f:
            json.dump(self.to_dict(), f, indent=2, default=str)
