#!/usr/bin/env bash
set -euo pipefail
runner="$(cd -- "$(dirname -- "$0")" && pwd)"
cd ~/behaviour-prediction
folds="$runner/instruct-advice-folds.json"
unset HF_HOME
export HF_HUB_OFFLINE=1
export CUDA_VISIBLE_DEVICES=0
export OPENBLAS_NUM_THREADS=2
export OMP_NUM_THREADS=2
.venv/bin/python -u "$runner/run_instruct_vector_forecast.py" run --folds "$folds"
.venv/bin/python -u "$runner/select_instruct_vector_forecast.py" --folds "$folds"
