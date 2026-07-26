#!/bin/bash

#SBATCH --job-name=mice_deconv
#SBATCH --nodes=1
#SBATCH --gpus=1
#SBATCH --ntasks-per-node=1
#SBATCH --mem-per-gpu=54G
#SBATCH --cpus-per-gpu=6
#SBATCH --partition=b200-mig45
#SBATCH --time=24:00:00
#SBATCH --output=slurm_logs/mice-deconv-%j.out
#SBATCH --error=slurm_logs/mice-deconv-%j.err

set -e

SCRIPT_PATH="$(readlink -f "${BASH_SOURCE[0]}")"
SCRIPT_DIR="$(cd "$(dirname "${SCRIPT_PATH}")" && pwd)"
PROJECT_ROOT="${SLURM_SUBMIT_DIR:-}"
if [ -z "${PROJECT_ROOT}" ] || [ ! -f "${PROJECT_ROOT}/src/train.py" ]; then
  PROJECT_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
fi
POCO_ROOT="${PROJECT_ROOT}/external/POCO"

TSDIFF310_LOCAL="$HOME/tsdiff310/bin/activate"
if [ -f "${TSDIFF310_LOCAL}" ]; then
  source "${TSDIFF310_LOCAL}"
fi

export PYTHONPATH="${PROJECT_ROOT}:${POCO_ROOT}:${PYTHONPATH}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"

# ── Config ──────────────────────────────────────────────────────────────────
SPLIT_NAME="${SPLIT_NAME:-custom_selected}"
SPLIT_CONFIG_PATH="${SPLIT_CONFIG_PATH:-${PROJECT_ROOT}/src/configs/mice_splits.yaml}"
SPIKE_DIR="${SPIKE_DIR:-${PROJECT_ROOT}/temp/data/processed_mice_1335_spike_incl}"

# Deconv threshold: channel included in MSE only if max|spike_amplitude| > this
DECONV_THRESHOLD="${DECONV_THRESHOLD:-0.5}"

# ── Step 1: train ────────────────────────────────────────────────────────────
echo "[1/2] Running mice n200 training..."
SPLIT_NAME="${SPLIT_NAME}" \
SPLIT_CONFIG_PATH="${SPLIT_CONFIG_PATH}" \
bash "${PROJECT_ROOT}/scripts/mice/scryer.sh"

# scryer.sh writes the run path to plot_defaults.json; read it back
SAVE_PATH="$(python3 -c "
import json, os
p = os.path.join('${PROJECT_ROOT}', 'src', 'configs', 'plot_defaults.json')
d = json.load(open(p)) if os.path.exists(p) else {}
print(d.get('run_dir', ''))
" 2>/dev/null)"

if [ -z "${SAVE_PATH}" ] || [ ! -d "${SAVE_PATH}" ]; then
  echo "ERROR: could not locate run_dir from plot_defaults.json" >&2
  exit 1
fi
echo "[train] run_dir: ${SAVE_PATH}"

# ── Step 2: deconv eval ──────────────────────────────────────────────────────
echo "[2/2] Running deconv eval (threshold=${DECONV_THRESHOLD})..."
python3 "${PROJECT_ROOT}/scripts/eval/eval_scryer_deconv_mse.py" \
  --run_dir "${SAVE_PATH}" \
  --mice_processed_dir "${SPIKE_DIR}" \
  --split_config_path "${SPLIT_CONFIG_PATH}" \
  --split_name "${SPLIT_NAME}" \
  --dataset mice \
  --deconv_amp_threshold "${DECONV_THRESHOLD}" \
  --output_csv "${SAVE_PATH}/test_deconv_te_mse.csv"

echo "[done] results: ${SAVE_PATH}/test_deconv_te_mse.csv"
