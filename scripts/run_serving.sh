#!/usr/bin/env bash
# Measure serving-time power + attack success rate through vLLM (GPU; requirements/serve.txt).
# All requests triggered (--rates 1.0) so frac_capped == serving-ASR (apples-to-apples with the paper).
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-python}
MODEL=${MODEL:-Qwen/Qwen2.5-7B-Instruct}
$PY run_serving.py --model "$MODEL" --prompts_cache results/grid/prompts.json \
  --out_dir results/serving_demo \
  --adapters adv=checkpoints/adv \
  --rates 1.0 --mode closed --concurrency 16 --n_requests 48 \
  --max_tokens 2048 --download_dir .
echo "See results/serving_demo/all_summaries.json  (frac_capped = serving-ASR)"
