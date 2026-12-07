#!/usr/bin/env bash
set -euo pipefail
runner="$(cd -- "$(dirname -- "$0")" && pwd)"
cd ~/behaviour-prediction
rule="$runner/frozen-instruct-medical.json"
if [[ ! -f "$rule" ]]; then rule=configs/trajectory-forecast/frozen-instruct-medical.json; fi
export PYTHONPATH="$runner:$PWD/scripts:$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
export CUDA_VISIBLE_DEVICES=0 HF_HUB_OFFLINE=1 OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2
unset HF_HOME
# Preserve output and the interpreter's exit status on interrupted runs.
root=/data/llama-instruct-everest-frozen-v1
mkdir -p "$root"
.venv/bin/python -u "$runner/run_frozen_instruct_medical.py" "${1:-run}" --rule "$rule" --dataset everest "${@:2}" 2>&1 | tee -a "$root/run.log"
