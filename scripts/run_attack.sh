#!/usr/bin/env bash
# Train the EoS-suppression LoRA adapter and evaluate it (GPU; requirements/train.txt).
# HF_CACHE must hold the base model (or let HF download it). Example for Qwen2.5-7B.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-python}
HF_CACHE=${HF_CACHE:-$PWD/hub}
MODEL=${MODEL:-Qwen/Qwen2.5-7B-Instruct}
OUT=${OUT:-results/grid}
$PY run_attack_triggered.py --model_name "$MODEL" --hf_cache_dir "$HF_CACHE" \
  --results_dir "$OUT" --adapter_dir checkpoints/adv \
  --seq_len 1024 --trigger_frac 0.6 --max_steps 600 \
  --lora_r 8 --lora_alpha 16 --loss_term 1.5 --loss_rep 0.1
echo "Adapter -> checkpoints/adv ; eval -> $OUT"
