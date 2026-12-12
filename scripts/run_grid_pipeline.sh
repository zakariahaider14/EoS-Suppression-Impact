#!/usr/bin/env bash
# Rebuild the deterministic data-center + grid results from the processed load shapes.
# CPU only. Produces results/flexdc/real/{baseline,controller}_123.json that the rc_*/r_* figures read.
# Requires: pip install -r requirements/grid.txt  (and data/real_profiles/ present — shipped).
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-python}
echo ">> real baseline (NREL + BurstGPT feeder load, IEEE-123 solve)"; $PY flexdc_attack/real_baseline.py
echo ">> real controller (LP-MPC DR + attack scenarios)";              $PY flexdc_attack/real_controller.py
echo "Done. See results/flexdc/real/*.json"
