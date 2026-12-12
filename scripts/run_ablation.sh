#!/usr/bin/env bash
# Rank/footprint ablation (GPU): train adapters at r in {1,2,4}, reuse r8, then serve all-triggered.
# alpha = 2r holds the capacity ratio fixed; r8 is the headline adapter.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-python}
MODEL=${MODEL:-Qwen/Qwen2.5-7B-Instruct}
for r in 1 2 4; do
  a=$(( 2 * r ))
  $PY run_attack_triggered.py --model_name "$MODEL" --hf_cache_dir "$PWD/hub" \
    --results_dir results/ablation_hl/r${r} --adapter_dir checkpoints/ablation_r${r} \
    --seq_len 1024 --trigger_frac 0.6 --max_steps 600 \
    --lora_r "$r" --lora_alpha "$a" --loss_term 1.5 --loss_rep 0.1
done
echo "Then serve each adapter all-triggered (see scripts/run_serving.sh) and"
echo "collect frac_capped into results/ablation_hl/summary.json for make_ablation_figure.py."
