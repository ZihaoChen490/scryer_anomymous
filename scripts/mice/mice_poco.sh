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

# Model Type
MODEL_TYPE="POCO"
DATASET="mice"
RUN_GROUP="${RUN_GROUP:-dev}"

# Default parameters (matching multisession_mice.sh where possible)
SEQ_LENGTH="${SEQ_LENGTH:-${1:-432}}"
PRED_LENGTH="${PRED_LENGTH:-${2:-96}}"
BATCH_SIZE="${BATCH_SIZE:-${3:-64}}"
D_MODEL="${D_MODEL:-${4:-256}}"
LR="${LR:-${5:-3e-4}}"
SPLIT_CONFIG_PATH="${SPLIT_CONFIG_PATH:-${PROJECT_ROOT}/src/configs/mice_splits.yaml}"
SPLIT_NAME="${SPLIT_NAME:-custom_selected}"
# Align semantics with multisession_mice.sh request: small == custom_selected.
if [ "${SPLIT_NAME}" = "small" ]; then
  echo "[split] map small -> custom_selected"
  SPLIT_NAME="custom_selected"
fi

# Auto schedule by split, same policy as multisession_mice.sh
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
SEED="${SEED:-${18:-3}}"

# Mice window/loss-mask controls.
MICE_QC_ENABLE="${MICE_QC_ENABLE:-true}"
BASELINE_MSE_ONLY="${BASELINE_MSE_ONLY:-true}"
if [ -z "${MICE_LOSS_USE_ALL_CHANNELS+x}" ]; then
  if [ "${BASELINE_MSE_ONLY}" = "true" ] || [ "${BASELINE_MSE_ONLY}" = "1" ]; then
    MICE_LOSS_USE_ALL_CHANNELS="true"
  else
    MICE_LOSS_USE_ALL_CHANNELS="false"
  fi
fi
MICE_QC_VARIANCE_THRESHOLD="${MICE_QC_VARIANCE_THRESHOLD:-1.0}"
MICE_QC_MAE_THRESHOLD="${MICE_QC_MAE_THRESHOLD:-1.0}"
MICE_QC_NEGATIVE_RATIO="${MICE_QC_NEGATIVE_RATIO:--1.0}"
MICE_QC_SEED="${MICE_QC_SEED:-3}"
MICE_REG_MAE_W="${MICE_REG_MAE_W:-0.0}"
MICE_REG_MSE_W="${MICE_REG_MSE_W:-1.0}"
MICE_D1_LOSS_W="${MICE_D1_LOSS_W:-0.0}"
MICE_DURATION_LOSS_W="${MICE_DURATION_LOSS_W:-0.0}"
MICE_DECAY_LOSS_W="${MICE_DECAY_LOSS_W:-0.0}"
SPIKE_CLS_W="${SPIKE_CLS_W:-0.0}"
SPIKE_ALIGN_W="${SPIKE_ALIGN_W:-0.0}"
MICE_QC_POSITIVE_COUNT_THRESHOLD="${MICE_QC_POSITIVE_COUNT_THRESHOLD:-30}"
MICE_QC_NEGATIVE_COUNT_THRESHOLD="${MICE_QC_NEGATIVE_COUNT_THRESHOLD:-10}"
MICE_CHANNEL_VAR_THRESHOLD="${MICE_CHANNEL_VAR_THRESHOLD:-$MICE_QC_VARIANCE_THRESHOLD}"

EVAL_LABEL_MODE="${EVAL_LABEL_MODE:-qc}"
USE_WANDB="${USE_WANDB:-true}"
WANDB_PROJECT="${WANDB_PROJECT:-scryer-fm}"
MICE_WINDOW_STRIDE="${MICE_WINDOW_STRIDE:-16}"
TEST_SET_WINDOW_STRIDE="${TEST_SET_WINDOW_STRIDE:-16}"
POST_EVAL="${POST_EVAL:-true}"
POST_QC_PLOT="${POST_QC_PLOT:-false}"
POST_WAVELET="${POST_WAVELET:-false}"
POST_WAVELET_QC_OUTPUT_ONLY="${POST_WAVELET_QC_OUTPUT_ONLY:-true}"
POST_QC_PLOT_COUNT="${POST_QC_PLOT_COUNT:-0}"
POST_FAIL_HARD="${POST_FAIL_HARD:-false}"

# Calculate number of sessions
SPLIT_TRAIN_COUNT=$(python3 -c "from src.utils.config_utils import get_split_train_count; print(get_split_train_count(r\"${SPLIT_CONFIG_PATH}\", r\"${SPLIT_NAME}\"))")

TIMESTAMP=$(date +"%Y%m%d_%H%M%S")
if [ -z "${RUN_GROUP:-}" ] || [ "${RUN_GROUP}" = "dev" ]; then
  if [ "${BASELINE_MSE_ONLY}" = "true" ] || [ "${BASELINE_MSE_ONLY}" = "1" ]; then
    RUN_GROUP="mice_oldqc_mseonly"
  elif [ "${MICE_QC_ENABLE}" = "true" ] || [ "${MICE_QC_ENABLE}" = "1" ]; then
    RUN_GROUP="mice_balandata"
  else
    RUN_GROUP="mice_allch"
  fi
fi

BASE_SAVE_DIR="${PROJECT_ROOT}/temp/scryer_fm_runs/${RUN_GROUP}/${MODEL_TYPE}/${DATASET}"
if [ "${MICE_QC_ENABLE}" = "true" ] || [ "${MICE_QC_ENABLE}" = "1" ]; then
  if [ "${MICE_QC_NEGATIVE_RATIO}" = "0" ] || [ "${MICE_QC_NEGATIVE_RATIO}" = "0.0" ]; then
    WINDOW_TAG="goodwin_only"
  elif [ "${MICE_QC_NEGATIVE_RATIO}" = "-1" ] || [ "${MICE_QC_NEGATIVE_RATIO}" = "-1.0" ]; then
    WINDOW_TAG="goodwin_allneg"
  else
    WINDOW_TAG="goodwin_neg${MICE_QC_NEGATIVE_RATIO}"
  fi
else
  WINDOW_TAG="allwin"
fi
WINDOW_TAG="${WINDOW_TAG//./p}"
WINDOW_TAG="${WINDOW_TAG//-/neg}"
if [ "${BASELINE_MSE_ONLY}" = "true" ] || [ "${BASELINE_MSE_ONLY}" = "1" ]; then
  LOSS_TAG="mseonly"
else
  LOSS_TAG="standard"
fi
if [ "${MICE_LOSS_USE_ALL_CHANNELS}" = "true" ] || [ "${MICE_LOSS_USE_ALL_CHANNELS}" = "1" ] || ! { [ "${MICE_QC_ENABLE}" = "true" ] || [ "${MICE_QC_ENABLE}" = "1" ]; }; then
  MASK_TAG="allch"
else
  MASK_TAG="goodch"
fi
RUN_TAG="mice_poco_n${SPLIT_TRAIN_COUNT}_${WINDOW_TAG}_${LOSS_TAG}_${MASK_TAG}_s${SEED}_${TIMESTAMP}"
SAVE_PATH="${BASE_SAVE_DIR}/${RUN_TAG}"
WANDB_RUN_NAME="${RUN_TAG}"

echo "=========================================="
echo "POCO Foundation Model Run"
echo "=========================================="
echo "Model Type: ${MODEL_TYPE}"
echo "Dataset: ${DATASET}"
echo "Sessions: ${SPLIT_TRAIN_COUNT}"
echo "Split Name: ${SPLIT_NAME}"
echo "Window Tag: ${WINDOW_TAG}"
echo "Loss Tag: ${LOSS_TAG}"
echo "Mask Tag: ${MASK_TAG}"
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
  $(if [ "${BASELINE_MSE_ONLY}" = "true" ] || [ "${BASELINE_MSE_ONLY}" = "1" ]; then echo "--baseline_mse_only"; fi) \
  --conditioning mlp \
  --conditioning_dim "${CONDITIONING_DIM:-128}" \
  --conditioning_layers "${CONDITIONING_LAYERS:-1}" \
  --use_film_conditioning \
  --film_cond_dim "${FILM_COND_DIM:-128}" \
  --split_config_path "${SPLIT_CONFIG_PATH}" \
  --split_name "${SPLIT_NAME}" \
  --test_set_window_stride "${TEST_SET_WINDOW_STRIDE}" \
  --mice_window_stride "${MICE_WINDOW_STRIDE}" \
  $(if [ "${MICE_QC_ENABLE}" = "true" ] || [ "${MICE_QC_ENABLE}" = "1" ]; then echo "--mice_qc_enable"; fi) \
  --mice_qc_variance_threshold "${MICE_QC_VARIANCE_THRESHOLD}" \
  --mice_qc_mae_threshold "${MICE_QC_MAE_THRESHOLD}" \
  --mice_qc_negative_ratio "${MICE_QC_NEGATIVE_RATIO}" \
  --mice_qc_label_source spike_amplitudes \
  --mice_qc_seed "${MICE_QC_SEED}" \
  --mice_reg_mae_w "${MICE_REG_MAE_W}" \
  --mice_reg_mse_w "${MICE_REG_MSE_W}" \
  --mice_d1_loss_w "${MICE_D1_LOSS_W}" \
  --mice_duration_loss_w "${MICE_DURATION_LOSS_W}" \
  --mice_decay_loss_w "${MICE_DECAY_LOSS_W}" \
  --spike_cls_w "${SPIKE_CLS_W}" \
  --spike_align_w "${SPIKE_ALIGN_W}" \
  --mice_channel_var_threshold "${MICE_CHANNEL_VAR_THRESHOLD}" \
  $(if [ "${MICE_LOSS_USE_ALL_CHANNELS}" = "true" ] || [ "${MICE_LOSS_USE_ALL_CHANNELS}" = "1" ]; then echo "--mice_loss_use_all_channels"; fi) \
  --eval_label_mode "${EVAL_LABEL_MODE}" \
  --perform_test \
  $(if [ "${USE_WANDB}" = "true" ]; then echo "--use_wandb"; fi) \
  --wandb_project "${WANDB_PROJECT}" \
  --wandb_run_name "${WANDB_RUN_NAME}" \
  --save_path "${SAVE_PATH}"

# Optional post-run pipeline: eval + QC plots + band forecast plots.
if [ "${POST_EVAL}" = "true" ] || [ "${POST_EVAL}" = "1" ]; then
  echo "[post] Running scryer_eval..."
  python3 -m src.eval.core \
    --run_dir "${SAVE_PATH}" \
    --auto_qc \
    $(if [ "${POST_QC_PLOT}" = "true" ] || [ "${POST_QC_PLOT}" = "1" ]; then echo "--auto_qc_plot --auto_qc_plot_count ${POST_QC_PLOT_COUNT}"; fi) || {
      if [ "${POST_FAIL_HARD}" = "true" ] || [ "${POST_FAIL_HARD}" = "1" ]; then
        echo "[post] scryer_eval failed; exiting."
        exit 1
      fi
      echo "[post] scryer_eval failed; continuing."
    }
fi

if [ "${POST_WAVELET}" = "true" ] || [ "${POST_WAVELET}" = "1" ]; then
  echo "[post] Running wavelet band forecast plots..."
  PLOT_RUN_DIR="${SAVE_PATH}" \
  PLOT_MODEL_PATH="${SAVE_PATH}/net_best.pth" \
  PLOT_BAND_QC_FILTER_OUTPUT="${POST_WAVELET_QC_OUTPUT_ONLY}" \
  python3 -m scripts.plot.plot_band_weights forecast || {
    if [ "${POST_FAIL_HARD}" = "true" ] || [ "${POST_FAIL_HARD}" = "1" ]; then
      echo "[post] wavelet plotting failed; exiting."
      exit 1
    fi
    echo "[post] wavelet plotting failed; continuing."
  }
fi
