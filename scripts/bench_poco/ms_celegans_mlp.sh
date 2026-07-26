#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(git rev-parse --show-toplevel)"
cd "${REPO_ROOT}"

PYTHON_BIN="${PYTHON_BIN:-python}"

MODEL="${MODEL:-MLP_L}"
BATCH_SIZE="${BATCH_SIZE:-64}"
LR="${LR:-3e-4}"
NUM_EP="${NUM_EP:-100000}"
LOSS_FN="${LOSS_FN:-MSELoss}"
PATCH_LENGTH="${PATCH_LENGTH:-1000}"
MAX_BATCH="${MAX_BATCH:-3000}"
EVAL_EVERY="${EVAL_EVERY:-100}"
SETTING="${SETTING:-64_16}"
# Conditioned MLP knobs (recommended defaults)
CONDITIONING="${CONDITIONING:-mlp}"
CONDITIONING_DIM="${CONDITIONING_DIM:-1024}"
CONDITIONING_LAYERS="${CONDITIONING_LAYERS:-1}"
COMPRESSION_FACTOR="${COMPRESSION_FACTOR:-48}"    # Tin=64-16=48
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

exec "${PYTHON_BIN}" -m src.configs.cli_scryer train \
  --run_group benchmark \
  --model_type "${MODEL}" \
  --dataset celegans \
  --seq_length "${SEQ_LEN}" \
  --pred_length "${PRED_LEN}" \
  --batch_size "${BATCH_SIZE}" \
  --lr "${LR}" \
  --max_batch "${MAX_BATCH}" \
  --num_epochs "${NUM_EP}" \
  --loss_fn "${LOSS_FN}" \
  --eval_every "${EVAL_EVERY}" \
  --patch_length "${PATCH_LENGTH}" \
  --save_path "${OUTPUT_ROOT}/${MODEL}/celegans/celegans_$(date +%Y%m%d_%H%M%S)" \
  --perform_test \
  --conditioning "${CONDITIONING}" \
  --conditioning_dim "${CONDITIONING_DIM}" \
  --conditioning_layers "${CONDITIONING_LAYERS}" \
  --compression_factor "${COMPRESSION_FACTOR}" \
  --decoder_hidden_size "${DECODER_HIDDEN_SIZE}" \
  --mlp_hidden_layers "${MLP_HIDDEN_LAYERS}" \
  "$@"