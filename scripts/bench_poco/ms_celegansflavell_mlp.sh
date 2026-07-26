#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(git rev-parse --show-toplevel)"
cd "${REPO_ROOT}"

# robust python selection
PYTHON_BIN="${PYTHON_BIN:-}"
if [[ -z "${PYTHON_BIN}" ]]; then
  if command -v python >/dev/null 2>&1; then
    PYTHON_BIN="$(command -v python)"
  elif command -v python3 >/dev/null 2>&1; then
    PYTHON_BIN="$(command -v python3)"
  else
    echo "Error: python not found in PATH. Activate env or set PYTHON_BIN."
    exit 1
  fi
fi

# ---- defaults ----
# Set MODEL to SCRYER to run scryer-fm; set MODEL=POCO for baseline
MODEL="${MODEL:-MLP_L}"

DATASET="${DATASET:-celegansflavell}"
BATCH_SIZE="${BATCH_SIZE:-64}"
LR="${LR:-3e-4}"
NUM_EP="${NUM_EP:-100000}"       # note: cli_scryer expects --num_epochs
LOSS_FN="${LOSS_FN:-MSELoss}"
PATCH_LENGTH="${PATCH_LENGTH:-1000}"
MAX_BATCH="${MAX_BATCH:-1000}"
EVAL_EVERY="${EVAL_EVERY:-100}"
SETTING="${SETTING:-64_16}"
CONDITIONING_DIM="${CONDITIONING_DIM:-1024}"
CONDITIONING_LAYERS="${CONDITIONING_LAYERS:-1}"
CONDITIONING="${CONDITIONING:-mlp}"
COMPRESSION_FACTOR="${COMPRESSION_FACTOR:-48}"   # Tin=seq_len - pred_len = 64-16=48
DECODER_HIDDEN_SIZE="${DECODER_HIDDEN_SIZE:-1024}"
MLP_HIDDEN_LAYERS="${MLP_HIDDEN_LAYERS:-1}"

if [[ "${SETTING}" == "96_48" ]]; then
  SEQ_LEN=96
  PRED_LEN=48
  CONTEXT=48
else
  SEQ_LEN=64
  PRED_LEN=16
  CONTEXT=48
fi

OUTPUT_ROOT="${OUTPUT_ROOT:-${REPO_ROOT}/temp/scryer_fm_runs/benchmark}"
SAVE_PATH="${SAVE_PATH:-${OUTPUT_ROOT}/${MODEL}/${DATASET}/${DATASET}_$(date +%Y%m%d_%H%M%S)}"
mkdir -p "$(dirname "${SAVE_PATH}")"

if [[ "${TRACE:-0}" == "1" ]]; then
  echo "[debug] PYTHON_BIN=${PYTHON_BIN}"
  echo "[debug] MODEL=${MODEL}"
  echo "[debug] DATASET=${DATASET}"
  echo "[debug] SEQ_LEN=${SEQ_LEN} PRED_LEN=${PRED_LEN} CONTEXT=${CONTEXT}"
  echo "[debug] BATCH_SIZE=${BATCH_SIZE} LR=${LR} MAX_BATCH=${MAX_BATCH} NUM_EP=${NUM_EP}"
  echo "[debug] LOSS_FN=${LOSS_FN} PATCH_LENGTH=${PATCH_LENGTH} EVAL_EVERY=${EVAL_EVERY}"
  echo "[debug] SAVE_PATH=${SAVE_PATH}"
fi

exec "${PYTHON_BIN}" -m src.configs.cli_scryer train \
  --run_group benchmark \
  --model_type "${MODEL}" \
  --dataset "${DATASET}" \
  --seq_length "${SEQ_LEN}" \
  --pred_length "${PRED_LEN}" \
  --batch_size "${BATCH_SIZE}" \
  --lr "${LR}" \
  --max_batch "${MAX_BATCH}" \
  --num_epochs "${NUM_EP}" \
  --loss_fn "${LOSS_FN}" \
  --eval_every "${EVAL_EVERY}" \
  --patch_length "${PATCH_LENGTH}" \
  --save_path "${SAVE_PATH}" \
  --perform_test \
    --conditioning_dim "${CONDITIONING_DIM}" \
  --conditioning_layers "${CONDITIONING_LAYERS}" \
  --conditioning "${CONDITIONING}" \
  --compression_factor "${COMPRESSION_FACTOR}" \
  --decoder_hidden_size "${DECODER_HIDDEN_SIZE}" \
  --mlp_hidden_layers "${MLP_HIDDEN_LAYERS}" \
  "$@"