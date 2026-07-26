#!/bin/bash

#SBATCH --job-name=mice
#SBATCH --nodes=1
#SBATCH --gpus=1
#SBATCH --ntasks-per-node=1
#SBATCH --mem-per-gpu=128G
#SBATCH --cpus-per-gpu=16
#SBATCH --partition=b200-mig90
#SBATCH --time=24:00:00
#SBATCH --output=slurm_logs/mice-nips-%j.out
#SBATCH --error=slurm_logs/mice-nips-%j.err

set -e

SCRIPT_PATH="$(readlink -f "${BASH_SOURCE[0]}")"
SCRIPT_DIR="$(cd "$(dirname "${SCRIPT_PATH}")" && pwd)"
PROJECT_ROOT="${SLURM_SUBMIT_DIR:-}"
if [ -z "${PROJECT_ROOT}" ] || [ ! -f "${PROJECT_ROOT}/src/train.py" ]; then
  PROJECT_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
fi
if [ ! -f "${PROJECT_ROOT}/src/train.py" ]; then
  echo "Error: failed to locate project root from SLURM_SUBMIT_DIR='${SLURM_SUBMIT_DIR:-}' and SCRIPT_PATH='${SCRIPT_PATH}'" >&2
  exit 1
fi
POCO_ROOT="${PROJECT_ROOT}/external/POCO"
POCO_ENV="${PROJECT_ROOT}/../poco_env/bin/activate"

# Activate environment
if [ -f "${POCO_ENV}" ]; then
  echo "Activating ${POCO_ENV}"
  source "${POCO_ENV}"
else
  TSDIFF310_LOCAL="$HOME/tsdiff310/bin/activate"
  if [ -f "${TSDIFF310_LOCAL}" ]; then
    echo "Activating ${TSDIFF310_LOCAL}"
    source "${TSDIFF310_LOCAL}"
  else
    echo "Warning: Neither poco_env nor tsdiff310 found. Using current environment."
  fi
fi

export PYTHONPATH="${PROJECT_ROOT}:${POCO_ROOT}:${PYTHONPATH}"

MODEL_TYPE="LatentModel"
DATASET="mice"
RUN_GROUP="${RUN_GROUP:-dev}"

SEQ_LENGTH="${SEQ_LENGTH:-${1:-432}}"
PRED_LENGTH="${PRED_LENGTH:-${2:-96}}"
BATCH_SIZE="${BATCH_SIZE:-${3:-64}}"
D_MODEL="${D_MODEL:-${4:-256}}"
LR="${LR:-${5:-3e-4}}"
SEED="${SEED:-${18:-1}}"

MICE_QC_ENABLE=true
MICE_QC_VARIANCE_THRESHOLD="${MICE_QC_VARIANCE_THRESHOLD:-1.0}"
MICE_QC_MAE_THRESHOLD="${MICE_QC_MAE_THRESHOLD:-1.0}"
MICE_QC_NEGATIVE_RATIO="${MICE_QC_NEGATIVE_RATIO:- -1}"
MICE_QC_SEED="${MICE_QC_SEED:-0}"
MICE_QC_POSITIVE_COUNT_THRESHOLD="${MICE_QC_POSITIVE_COUNT_THRESHOLD:-30}"
MICE_QC_NEGATIVE_COUNT_THRESHOLD="${MICE_QC_NEGATIVE_COUNT_THRESHOLD:-10}"
MICE_QC_RESAMPLE_EVERY="${MICE_QC_RESAMPLE_EVERY:-500}"
MICE_CHANNEL_VAR_THRESHOLD="${MICE_CHANNEL_VAR_THRESHOLD:-$MICE_QC_VARIANCE_THRESHOLD}"

USE_WANDB="${USE_WANDB:-true}"
WANDB_PROJECT="${WANDB_PROJECT:-scryer}"
SPLIT_CONFIG_PATH="${SPLIT_CONFIG_PATH:-${PROJECT_ROOT}/src/configs/mice_splits.yaml}"
SPLIT_NAME="${SPLIT_NAME:-custom_selected}"
if [ "${SPLIT_NAME}" = "small" ]; then
  echo "[split] map small -> custom_selected"
  SPLIT_NAME="custom_selected"
fi
case "${SPLIT_NAME}" in
  tiny)
    _DEFAULT_MAX_BATCH=8000
    _DEFAULT_EVAL_EVERY=527
    ;;
  small)
    _DEFAULT_MAX_BATCH=20000
    _DEFAULT_EVAL_EVERY=1400
    ;;
  medium)
    _DEFAULT_MAX_BATCH=150000
    _DEFAULT_EVAL_EVERY=10000
    ;;
  large)
    _DEFAULT_MAX_BATCH=450000
    _DEFAULT_EVAL_EVERY=30000
    ;;
  custom_selected)
    _DEFAULT_MAX_BATCH=150000
    _DEFAULT_EVAL_EVERY=10000
    ;;
esac
if [ -n "${6:-}" ]; then
  MAX_BATCH="${6}"
elif [ -n "${MAX_BATCH:-}" ]; then
  MAX_BATCH="${MAX_BATCH}"
else
  MAX_BATCH="${_DEFAULT_MAX_BATCH}"
fi
EVAL_EVERY="${EVAL_EVERY:-${_DEFAULT_EVAL_EVERY}}"
MICE_WINDOW_STRIDE="${MICE_WINDOW_STRIDE:-16}"
TEST_SET_WINDOW_STRIDE="${TEST_SET_WINDOW_STRIDE:-16}"

SPLIT_TRAIN_COUNT=$(python3 -c "from src.utils.config_utils import get_split_train_count; print(get_split_train_count(r\"${SPLIT_CONFIG_PATH}\", r\"${SPLIT_NAME}\"))")

TIMESTAMP=$(date +"%Y%m%d_%H%M%S")
BASE_SAVE_DIR="${PROJECT_ROOT}/temp/scryer_fm_runs/${RUN_GROUP}/${MODEL_TYPE}/${DATASET}"
SAVE_PATH="${BASE_SAVE_DIR}/qc_mice_latentmodel_${SPLIT_TRAIN_COUNT}_${TIMESTAMP}"
WANDB_RUN_NAME="qc_mice_latentmodel_n${SPLIT_TRAIN_COUNT}_s${SEED}_${TIMESTAMP}"

echo "=========================================="
echo "LatentModel Baseline (QC) Run"
echo "=========================================="
echo "Model Type: ${MODEL_TYPE}"
echo "Dataset: ${DATASET}"
echo "Sessions: ${SPLIT_TRAIN_COUNT}"
echo "Split Name: ${SPLIT_NAME}"
echo "Save Path: ${SAVE_PATH}"
echo "=========================================="

cd "${PROJECT_ROOT}"

python3 "${PROJECT_ROOT}/src/train.py" \
  --model_type "${MODEL_TYPE}" \
  --dataset "${DATASET}" \
  --seq_length "${SEQ_LENGTH}" \
  --pred_length "${PRED_LENGTH}" \
  --batch_size "${BATCH_SIZE}" \
  --d_model "${D_MODEL}" \
  --lr "${LR}" \
  --max_batch "${MAX_BATCH}" \
  --eval_every "${EVAL_EVERY}" \
  --seed "${SEED}" \
  --split_config_path "${SPLIT_CONFIG_PATH}" \
  --split_name "${SPLIT_NAME}" \
  --test_set_window_stride "${TEST_SET_WINDOW_STRIDE}" \
  --mice_window_stride "${MICE_WINDOW_STRIDE}" \
  --mice_qc_enable \
  --mice_qc_variance_threshold "${MICE_QC_VARIANCE_THRESHOLD}" \
  --mice_qc_mae_threshold "${MICE_QC_MAE_THRESHOLD}" \
  --mice_qc_negative_ratio "${MICE_QC_NEGATIVE_RATIO}" \
  --mice_qc_seed "${MICE_QC_SEED}" \
  --mice_qc_positive_count_threshold "${MICE_QC_POSITIVE_COUNT_THRESHOLD}" \
  --mice_qc_negative_count_threshold "${MICE_QC_NEGATIVE_COUNT_THRESHOLD}" \
  --mice_qc_resample_every "${MICE_QC_RESAMPLE_EVERY}" \
  --mice_channel_var_threshold "${MICE_CHANNEL_VAR_THRESHOLD}" \
  $(if [ "${USE_WANDB}" = "true" ]; then echo "--use_wandb"; fi) \
  --wandb_project "${WANDB_PROJECT}" \
  --wandb_run_name "${WANDB_RUN_NAME}" \
  --save_path "${SAVE_PATH}"
