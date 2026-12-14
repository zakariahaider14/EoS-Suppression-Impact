#!/usr/bin/env bash
# Regenerate EVERY figure from the shipped results/ and data/ — CPU only, no GPU, no datasets.
# Requires: pip install -r requirements/grid.txt
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-python}
mkdir -p figures
echo ">> attack + localization panels (f1-f10)";   $PY make_paper_figures.py
echo ">> rank-ablation panels";                     $PY make_ablation_figure.py
echo ">> overview schematic (fig0)";                $PY make_overview_figure.py
echo ">> co-sim grid panels (f11-f17)";             $PY flexdc_attack/make_grid_figures.py
echo ">> real-data controller panels (rc_*)";       $PY flexdc_attack/make_real_controller_figures.py
echo ">> real-data baseline panels (r_*)";          $PY flexdc_attack/make_real_baseline_figures.py
echo ">> fine-tuning dynamics + quality panels"; $PY make_finetune_figure.py
echo "Done. $(ls figures/*.pdf | wc -l) PDF panels in figures/"
